"""
MargDarshak — Stage 4: Agent Decision Layer
===========================================

Connects Vision (`FrameDetections`) to Voice (`VoiceEngine`) using:
  • `agent_state` tracking (current/previous scene, active hazard, last spoken)
  • Event-based reasoning (`PATH_CLEAR`, `OBSTACLE_DETECTED`, `PERSON_DETECTED`, ...)
  • Speaks ONLY on critical situations or state changes (no repetitive spam)
  • Uses exact YOLO object labels (e.g. "Bottle ahead.", "Person ahead.")
  • Safety & uncertainty phrasing when confidence is low
  • Single window with live language toggle: English ("en"), Hindi ("hi"), Hinglish

Usage
-----
    python -m src.agent            # webcam (index 0)
    python -m src.agent video.mp4  # video file

Controls
--------
    q / Esc / X — quit
    p           — pause / resume
    l           — cycle language in the same window (en → hi → hinglish)
    space       — describe everything currently in front of you
"""

from __future__ import annotations

import re
import signal
import sys
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.camera import CameraConfig, CameraSource, draw_hud
from src.memory import MemoryConfig, TemporalMemory
from src.spatial import (
    DepthEstimator,
    DepthSummary,
    draw_spatial_hud,
    find_spatial_relations,
    format_relation_sentence,
)
from src.stairs import (
    StairDetector,
    StairPhase,
    StairStateMachine,
    StairUpdate,
    draw_stairs_hud,
)
from src.vision import Detection, FrameDetections, VisionDetector, draw_detections
from src.voice import VoiceConfig, VoiceEngine, VoicePriority


# ---------------------------------------------------------------------------
# Event Types
# ---------------------------------------------------------------------------
class EventType:
    PATH_CLEAR = "PATH_CLEAR"
    OBSTACLE_DETECTED = "OBSTACLE_DETECTED"
    OBSTACLE_APPROACHING = "OBSTACLE_APPROACHING"
    OBSTACLE_LOW_CONFIDENCE = "OBSTACLE_LOW_CONFIDENCE"
    PERSON_DETECTED = "PERSON_DETECTED"
    UNMARKED_OBSTACLE = "UNMARKED_OBSTACLE"


# ---------------------------------------------------------------------------
# Multilingual Labels & Phrases (EN / HI / Hinglish)
# ---------------------------------------------------------------------------
_FRIENDLY_EN_LABELS: dict[str, str] = {
    "dining table": "table",
    "cell phone": "phone",
    "potted plant": "plant",
    "tv": "TV",
}

_HINDI_LABELS: dict[str, str] = {
    "person": "व्यक्ति",
    "chair": "कुर्सी",
    "dining table": "मेज़",
    "couch": "सोफ़ा",
    "bed": "बिस्तर",
    "bottle": "बोतल",
    "cup": "कप",
    "laptop": "लैपटॉप",
    "cell phone": "फ़ोन",
    "bicycle": "साइकिल",
    "car": "कार",
    "motorcycle": "मोटरसाइकिल",
    "backpack": "बैग",
    "door": "दरवाज़ा",
}


_ZONE_TRANSLATIONS: dict[str, dict[str, str]] = {
    "hi": {"left": "बाएँ", "center": "सामने", "right": "दाएँ"},
    "hinglish": {"left": "left mein", "center": "saamne", "right": "right mein"},
}

_DIST_TRANSLATIONS: dict[str, dict[str, str]] = {
    "hi": {"near": "बिलकुल पास", "medium": "थोड़ी दूर", "far": "काफ़ी दूर"},
    "hinglish": {"near": "bilkul paas", "medium": "thodi door", "far": "kaafi door"},
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_HINTS = {
    "kya", "hai", "hain", "aage", "saamne", "mere", "mera", "batao",
    "rasta", "raasta", "seedhi", "seedhiyan", "kidhar", "kahan", "koi",
    "rukawat", "bhai", "chalo", "badho", "paas", "door",
}


def detect_language_from_text(text: str, fallback: str = "en") -> str:
    """Adaptively detect 'hi', 'hinglish', or 'en' from user text/speech."""
    if _DEVANAGARI_RE.search(text):
        return "hi"
    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if words & _HINGLISH_HINTS:
        return "hinglish"
    if words:
        return "en"
    return fallback


def _format_label(label: str, language: str) -> str:
    if language == "hi":
        return _HINDI_LABELS.get(label, label)
    return _FRIENDLY_EN_LABELS.get(label, label)


def _format_zone(zone: str, language: str) -> str:
    return _ZONE_TRANSLATIONS.get(language, {}).get(zone, zone)


def _format_distance(distance: str, language: str) -> str:
    return _DIST_TRANSLATIONS.get(language, {}).get(distance, distance)


def format_message(
    event: str,
    language: str = "en",
    label: str = "obstacle",
    distance: str = "near",
) -> str:
    """Format a short, clear, safety-aware spoken response using YOLO's label."""
    lang = language.lower()
    obj = _format_label(label, lang)

    if event == EventType.PATH_CLEAR:
        if lang == "hi":
            return "रास्ता साफ़ है। आगे बढ़ सकते हैं।"
        if lang == "hinglish":
            return "Raasta clear hai. Aap aage badh sakte hain."
        return "Path clear. You can go ahead."

    if event == EventType.UNMARKED_OBSTACLE:
        if lang == "hi":
            return "लगता है आगे दीवार या रुकावट है।"
        if lang == "hinglish":
            return "Lagta hai saamne wall ya obstacle hai."
        return "There appears to be a wall or obstacle ahead."

    if event == EventType.OBSTACLE_LOW_CONFIDENCE:
        if lang == "hi":
            return f"शायद आगे {obj} है।"
        if lang == "hinglish":
            return f"Shayad saamne {obj} hai."
        return f"Possible {obj} ahead."

    if event == EventType.OBSTACLE_APPROACHING:
        if lang == "hi":
            return f"{obj} पास आ रहा है।"
        if lang == "hinglish":
            return f"Saamne {obj} paas aa raha hai."
        cap_obj = obj[0].upper() + obj[1:] if obj else "Obstacle"
        return f"{cap_obj} approaching."

    if event == EventType.PERSON_DETECTED:
        if lang == "hi":
            return "आगे व्यक्ति है।"
        if lang == "hinglish":
            return "Saamne person hai."
        return "Person ahead, very close." if distance == "near" else "Person ahead."

    # OBSTACLE_DETECTED — always name the detected object (e.g., bottle, chair, table)
    if lang == "hi":
        return f"आगे {obj} है।"
    if lang == "hinglish":
        return f"Saamne {obj} hai."
    cap_obj = obj[0].upper() + obj[1:] if obj else "Obstacle"
    return f"{cap_obj} ahead."


def describe_current_scene(frame_dets: FrameDetections, language: str = "en") -> str:
    """On-demand scene description when the user asks what is ahead (Space key)."""
    lang = language.lower()
    if not frame_dets.relevant:
        return format_message(EventType.PATH_CLEAR, language=lang)

    relations = find_spatial_relations(frame_dets.relevant)
    if relations:
        return format_relation_sentence(relations[0], language=lang)

    # Sort closest first, deduplicate labels while preserving order
    ordered = sorted(frame_dets.relevant, key=lambda d: d.height_ratio, reverse=True)
    parts: list[str] = []
    seen: set[str] = set()
    for det in ordered[:3]:
        name = _format_label(det.label, lang)
        if name in seen:
            continue
        seen.add(name)
        z = _format_zone(det.zone, lang)
        dist = _format_distance(det.distance, lang)
        parts.append(f"{name} ({z}, {dist})")

    if lang == "hi":
        return "आपके सामने " + ", ".join(parts) + " है।"
    if lang == "hinglish":
        return "Aapke saamne " + ", ".join(parts) + " hai."
    return "In front of you: " + ", ".join(parts) + "."


# ---------------------------------------------------------------------------
# Decision & Config
# ---------------------------------------------------------------------------
@dataclass
class AgentConfig:
    """Tuneable reasoning thresholds."""

    language: str = "en"                    # "en" | "hi" | "hinglish"
    high_conf_threshold: float = 0.60       # Below this → uncertain phrasing
    announce_initial_clear: bool = False    # Stay silent at startup if path is clear
    announce_clear_transition: bool = False # Do not auto-announce when obstacle leaves
    proactive_near_only: bool = True        # Only auto-speak when near or approaching
    min_proactive_gap: float = 4.0          # Minimum seconds between proactive alerts
    use_memory: bool = True                 # Enable Stage 5 multi-frame confirmation


@dataclass
class AgentDecision:
    """Output of a single agent reasoning step."""

    event: str
    message: str
    priority: VoicePriority
    interrupt: bool
    should_speak: bool
    hazard: str | None = None


def create_initial_state(language: str = "en") -> dict[str, Any]:
    """Create the core agent_state dictionary."""
    return {
        "current_scene": {},
        "previous_scene": {},
        "active_hazard": None,
        "stairs_state": None,
        "last_spoken_message": None,
        "last_spoken_time": 0.0,
        "last_event": None,
        "user_question": None,
        "language": language,
    }


_FURNITURE_LABELS: set[str] = {"dining table", "chair", "couch", "bed", "tv", "laptop"}


def _has_foreground_furniture(frame_dets: FrameDetections) -> bool:
    """True when YOLO sees close/medium furniture that often has horizontal edges."""
    return any(
        d.label in _FURNITURE_LABELS and d.distance in ("near", "medium")
        for d in frame_dets.relevant
    )


# ---------------------------------------------------------------------------
# Agent Reasoning Engine
# ---------------------------------------------------------------------------
class MargDarshakAgent:
    """
    Speaks ONLY on critical situations or meaningful state changes.
    Silent when the scene is unchanged so the user isn't spammed.
    """

    def __init__(
        self,
        config: AgentConfig | None = None,
        memory: TemporalMemory | None = None,
    ):
        self.config = config or AgentConfig()
        self.state: dict[str, Any] = create_initial_state(self.config.language)
        self.memory = memory or (TemporalMemory(MemoryConfig()) if self.config.use_memory else None)

    def set_language(self, language: str) -> None:
        self.config.language = language
        self.state["language"] = language

    @staticmethod
    def _is_self_body_part(det: Detection) -> bool:
        """
        Ignore user's own hand/arm/foot at the bottom edge of the camera.
        A real person standing ahead has their upper body higher in the frame.
        """
        if det.label != "person":
            return False
        box_h = max(1, det.bbox[3] - det.bbox[1])
        est_frame_h = box_h / max(det.height_ratio, 1e-3)
        y1_ratio = det.bbox[1] / est_frame_h
        y2_ratio = det.bbox[3] / est_frame_h
        return y1_ratio >= 0.35 and y2_ratio >= 0.90

    @staticmethod
    def _pick_primary_center_hazard(detections: list[Detection]) -> Detection | None:
        """
        Return the closest object blocking the center walking path
        ('near' or 'medium' in the 'center' zone), ignoring self body parts.
        """
        blocking = [
            d for d in detections
            if d.zone == "center"
            and d.distance in ("near", "medium")
            and not MargDarshakAgent._is_self_body_part(d)
        ]
        if not blocking:
            return None
        blocking.sort(key=lambda d: d.height_ratio, reverse=True)
        return blocking[0]

    @staticmethod
    def _summarize_scene(frame_dets: FrameDetections) -> dict[str, Any]:
        return {
            "count": len(frame_dets.relevant),
            "objects": [
                {
                    "label": d.label,
                    "zone": d.zone,
                    "distance": d.distance,
                    "conf": round(d.confidence, 2),
                }
                for d in frame_dets.relevant
            ],
        }

    def step(
        self,
        frame_dets: FrameDetections,
        now: float | None = None,
        depth_summary: DepthSummary | None = None,
        stair_update: StairUpdate | None = None,
    ) -> AgentDecision:
        """Evaluate current detections and return an AgentDecision."""
        ts = time.monotonic() if now is None else now
        self.state["previous_scene"] = self.state["current_scene"]
        self.state["current_scene"] = self._summarize_scene(frame_dets)

        lang = self.state["language"]
        prev_event = self.state["last_event"]
        prev_hazard = self.state["active_hazard"]

        # Track stair state if provided (suppress false stair triggers on close furniture)
        if stair_update is not None:
            if _has_foreground_furniture(frame_dets):
                self.state["stairs_state"] = StairPhase.NONE.value
            else:
                self.state["stairs_state"] = stair_update.phase.value
                if stair_update.event is not None and stair_update.message:
                    self.state["active_hazard"] = "stairs"
                    self.state["last_event"] = stair_update.event
                    self.state["last_spoken_message"] = stair_update.message
                    self.state["last_spoken_time"] = ts
                    return AgentDecision(
                        event=stair_update.event,
                        message=stair_update.message,
                        priority=VoicePriority.URGENT,
                        interrupt=True,
                        should_speak=True,
                        hazard="stairs",
                    )

        if self.memory is not None:
            t_state = self.memory.update(frame_dets, now=ts)
            hazard_det = t_state.confirmed_hazard
            path_confirmed_clear = t_state.path_confirmed_clear
            trend = t_state.trend
        else:
            hazard_det = self._pick_primary_center_hazard(frame_dets.relevant)
            path_confirmed_clear = hazard_det is None
            trend = "none"

        if hazard_det is None and depth_summary is not None and depth_summary.unmarked_obstacle_ahead:
            event = EventType.UNMARKED_OBSTACLE
            hazard_label = "wall"
            priority = VoicePriority.HIGH
            msg = format_message(event, language=lang)
            state_changed = (prev_event != event) or (prev_hazard != hazard_label)
            should_speak = state_changed
            interrupt = state_changed
        elif hazard_det is None:
            event = EventType.PATH_CLEAR
            hazard_label = None
            priority = VoicePriority.NORMAL
            msg = format_message(event, language=lang)
            interrupt = False

            was_blocked = prev_event in (
                EventType.OBSTACLE_DETECTED,
                EventType.OBSTACLE_APPROACHING,
                EventType.OBSTACLE_LOW_CONFIDENCE,
                EventType.PERSON_DETECTED,
                EventType.UNMARKED_OBSTACLE,
            )
            should_speak = path_confirmed_clear and (
                (was_blocked and self.config.announce_clear_transition)
                or (prev_event is None and self.config.announce_initial_clear)
            )
        else:
            hazard_label = hazard_det.label
            if hazard_det.confidence < self.config.high_conf_threshold:
                event = EventType.OBSTACLE_LOW_CONFIDENCE
            elif trend == "approaching":
                event = EventType.OBSTACLE_APPROACHING
            elif hazard_det.label == "person":
                event = EventType.PERSON_DETECTED
            else:
                event = EventType.OBSTACLE_DETECTED

            is_critical = (hazard_det.distance == "near") or (trend == "approaching")
            priority = VoicePriority.URGENT if is_critical else VoicePriority.HIGH
            msg = format_message(
                event,
                language=lang,
                label=hazard_label,
                distance=hazard_det.distance,
            )
            state_changed = (prev_event != event) or (prev_hazard != hazard_label)
            since_last = ts - float(self.state["last_spoken_time"])
            gap_ok = (self.state["last_spoken_message"] is None) or (since_last >= self.config.min_proactive_gap)
            should_speak = state_changed and gap_ok and (is_critical or not self.config.proactive_near_only)
            interrupt = should_speak and priority == VoicePriority.URGENT

        self.state["active_hazard"] = hazard_label
        # Only update last_event when clear is confirmed or a hazard is confirmed,
        # so unconfirmed 1-frame drops don't reset blocked state prematurely.
        if hazard_det is not None or path_confirmed_clear or event == EventType.UNMARKED_OBSTACLE:
            self.state["last_event"] = event
        if should_speak:
            self.state["last_spoken_message"] = msg
            self.state["last_spoken_time"] = ts

        return AgentDecision(
            event=event,
            message=msg,
            priority=priority,
            interrupt=interrupt,
            should_speak=should_speak,
            hazard=hazard_label,
        )


# ---------------------------------------------------------------------------
# HUD Overlay for Agent State
# ---------------------------------------------------------------------------
def draw_agent_hud(
    frame: np.ndarray,
    decision: AgentDecision,
    language: str,
) -> np.ndarray:
    """Overlay active agent event, language, and last spoken message."""
    display = frame.copy()
    h, _w = display.shape[:2]

    is_clear = decision.event == EventType.PATH_CLEAR
    banner_color = (0, 200, 0) if is_clear else (0, 0, 255)

    cv2.putText(
        display,
        f"EVENT: {decision.event} | LANG: {language.upper()} (press 'l')",
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        banner_color,
        2,
    )
    if decision.message:
        cv2.putText(
            display,
            f"SAY: {decision.message[:60]}",
            (10, h - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
    return display


# ---------------------------------------------------------------------------
# Standalone Runner (Single Window: Camera + Vision + Agent + Voice)
# ---------------------------------------------------------------------------
def run_agent(source: int | str = 0, language: str = "en") -> None:
    """Run live Camera + YOLOv8n + Agent Decision + Multilingual Voice."""
    cam = CameraSource(source, CameraConfig())
    if not cam.open():
        sys.exit(1)

    detector = VisionDetector()
    depth_est = DepthEstimator()
    stair_det = StairDetector()
    stair_fsm = StairStateMachine()
    voice = VoiceEngine(VoiceConfig(language=language))
    voice.start()
    agent = MargDarshakAgent(AgentConfig(language=language))

    langs = ["en", "hi", "hinglish"]
    lang_idx = langs.index(language) if language in langs else 0

    print("\n[MargDarshak Agent — Stage 4-6]")
    print("  Silent until critical hazard. Controls:")
    print("  space → describe scene  |  l → switch language  |  p → pause  |  q/X → quit\n")
    voice.speak("MargDarshak ready.", priority=VoicePriority.NORMAL, language=language)

    stop_requested = False

    def _on_sigint(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True

    prev_handler = signal.signal(signal.SIGINT, _on_sigint)
    window_name = "MargDarshak — Agent (Stage 4)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    last_decision = AgentDecision(
        event=EventType.PATH_CLEAR,
        message="",
        priority=VoicePriority.NORMAL,
        interrupt=False,
        should_speak=False,
    )
    last_frame_dets = FrameDetections()

    try:
        while not stop_requested:
            ret, frame = cam.read()
            if not ret or frame is None:
                print("[Agent] No frame received — exiting.")
                break

            fps = cam.tick_fps()

            if not cam.is_paused:
                last_frame_dets = detector.detect(frame)
                depth_summary = depth_est.estimate(frame)
                stair_obs = stair_det.detect(frame, depth_map=depth_summary.depth_map)
                stair_upd = stair_fsm.update(stair_obs, language=agent.state["language"])
                relations = find_spatial_relations(last_frame_dets.relevant)
                last_decision = agent.step(
                    last_frame_dets,
                    depth_summary=depth_summary,
                    stair_update=stair_upd,
                )
                if last_decision.should_speak:
                    print(f"[{last_decision.event}] ({agent.state['language']}) {last_decision.message}")
                    voice.speak(
                        last_decision.message,
                        priority=last_decision.priority,
                        interrupt=last_decision.interrupt,
                        language=agent.state["language"],
                    )
                display = draw_hud(frame, fps, cam.is_paused)
                display = draw_detections(display, last_frame_dets)
                display = draw_spatial_hud(display, depth_summary, relations)
                display = draw_stairs_hud(display, stair_obs, stair_upd)
            else:
                display = draw_hud(frame, fps, cam.is_paused)

            display = draw_agent_hud(display, last_decision, agent.state["language"])
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("[Agent] Quit requested.")
                break
            elif key == ord("p"):
                cam.toggle_pause()
            elif key == ord(" "):
                summary = describe_current_scene(last_frame_dets, agent.state["language"])
                print(f"[ASK] ({agent.state['language']}) {summary}")
                voice.speak(
                    summary,
                    priority=VoicePriority.HIGH,
                    interrupt=True,
                    language=agent.state["language"],
                )
            elif key == ord("l"):
                lang_idx = (lang_idx + 1) % len(langs)
                new_lang = langs[lang_idx]
                agent.set_language(new_lang)
                voice.set_language(new_lang)
                confirm = {
                    "en": "English mode active.",
                    "hi": "हिंदी मोड चालू है।",
                    "hinglish": "Hinglish mode chalu hai.",
                }[new_lang]
                print(f"[Agent] Language switched to: {new_lang}")
                voice.speak(
                    confirm,
                    priority=VoicePriority.HIGH,
                    interrupt=True,
                    language=new_lang,
                )

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("[Agent] Window closed.")
                break

    except KeyboardInterrupt:
        print("\n[Agent] Interrupted.")
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        voice.stop()
        cam.release()
        cv2.destroyAllWindows()
        print("[Agent] Released.")


if __name__ == "__main__":
    src: int | str = 0
    lang = "en"
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg in ("en", "hi", "hinglish"):
            lang = arg
        else:
            try:
                src = int(arg)
            except ValueError:
                src = arg
    if len(sys.argv) > 2 and sys.argv[2] in ("en", "hi", "hinglish"):
        lang = sys.argv[2]
    run_agent(source=src, language=lang)
