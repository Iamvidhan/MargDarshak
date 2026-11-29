"""
MargDarshak — Stage 7: Stairs Detection & Progress State Machine
================================================================

Detects staircases in front of the user using horizontal step-edge clustering
(OpenCV HoughLinesP) and tracks the full stair lifecycle (Demos C–F):

    NONE → DETECTED → APPROACHING → ON_STAIRS → ENDING → NONE

Features
--------
  • Approximate remaining step count ("About 5 steps remaining.", "About 2...")
  • Always uses uncertainty phrasing when confidence is low
  • Multilingual: English ("en"), Hindi ("hi"), Hinglish ("hinglish")

Usage
-----
    python -m src.stairs            # live webcam stair detector HUD
    python -m src.stairs video.mp4  # test on a recorded stair-climbing video
"""

from __future__ import annotations

import math
import signal
import sys
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from src.camera import CameraConfig, CameraSource, draw_hud


class StairPhase(str, Enum):
    NONE = "NONE"
    DETECTED = "DETECTED"
    APPROACHING = "APPROACHING"
    ON_STAIRS = "ON_STAIRS"
    ENDING = "ENDING"


@dataclass
class StairConfig:
    """Tuneable stair detection and state-machine parameters."""

    min_step_lines: int = 4           # Distinct horizontal edges needed
    min_line_width_ratio: float = 0.24
    max_angle_deg: float = 12.0
    cluster_y_px: int = 10            # Merge edges within 10px vertically
    max_gap_cv: float = 0.58          # Allows natural perspective step spacing
    confirm_frames: int = 2           # Fast 2-frame confirmation (~0.5s on phone)
    lost_frames: int = 3


@dataclass
class StairObservation:
    """Single-frame stair geometry measurement."""

    detected: bool = False
    confidence: float = 0.0
    visible_steps: int = 0
    span_ratio: float = 0.0           # Vertical span of detected steps / ROI height
    bottom_y_ratio: float = 0.0       # Bottom-most step y / ROI height
    direction: str = "unknown"        # "up" | "down" | "unknown"
    step_y_coords: tuple[int, ...] = ()


@dataclass
class StairUpdate:
    """Output of one StairStateMachine step."""

    phase: StairPhase
    event: str | None                 # STAIRS_DETECTED / APPROACHING / STARTED / CONTINUING / ENDING
    approx_remaining: int | None
    message: str | None
    confidence: float


# ---------------------------------------------------------------------------
# Multilingual Stair Messages (EN / HI / Hinglish)
# ---------------------------------------------------------------------------
def format_stair_message(
    event: str,
    language: str = "en",
    approx_steps: int | None = None,
    confidence: float = 0.8,
    direction: str = "unknown",
) -> str:
    """Format stair guidance with appropriate uncertainty phrasing."""
    lang = language.lower()

    if event == "STAIRS_DETECTED":
        uncertain = confidence < 0.70
        if direction == "down":
            if lang == "hi":
                return "लगता है आगे नीचे जाने वाली सीढ़ियाँ हैं।" if uncertain else "आगे नीचे जाने वाली सीढ़ियाँ हैं।"
            if lang == "hinglish":
                return "Lagta hai aage neeche jaane wali seedhiyan hain." if uncertain else "Aage neeche jaane wali seedhiyan hain."
            return "I think there are stairs going down ahead." if uncertain else "Stairs going down ahead."
        if lang == "hi":
            return "लगता है आगे सीढ़ियाँ हैं।" if uncertain else "आगे सीढ़ियाँ हैं।"
        if lang == "hinglish":
            return "Lagta hai aage seedhiyan hain." if uncertain else "Aage seedhiyan hain."
        return "I think there are stairs ahead." if uncertain else "Stairs ahead."

    if event == "STAIRS_APPROACHING":
        if lang == "hi":
            return "आप सीढ़ियों के पास पहुँच रहे हैं।"
        if lang == "hinglish":
            return "Aap seedhiyon ke paas pahunch rahe hain."
        return "You are approaching the stairs."

    if event == "STAIRS_STARTED":
        if lang == "hi":
            return "आप सीढ़ियों पर हैं।"
        if lang == "hinglish":
            return "Aap seedhiyon par hain."
        return "You are on the stairs."

    if event == "STAIRS_CONTINUING":
        n = max(1, approx_steps or 1)
        if lang == "hi":
            unit = "सीढ़ी" if n == 1 else "सीढ़ियाँ"
            return f"लगभग {n} {unit} बाकी हैं।"
        if lang == "hinglish":
            unit = "step" if n == 1 else "steps"
            return f"Lagbhag {n} {unit} baaki hain."
        unit = "step" if n == 1 else "steps"
        return f"About {n} {unit} remaining."

    if event == "STAIRS_ENDING":
        if lang == "hi":
            return "सीढ़ियाँ यहाँ खत्म होती हैं।"
        if lang == "hinglish":
            return "Seedhiyan yahan khatam hoti hain."
        return "The stairs end here."

    return ""


# ---------------------------------------------------------------------------
# Visual Stair Detector (Horizontal Step-Edge Clustering)
# ---------------------------------------------------------------------------
def _cluster_y_positions(y_values: list[int], threshold_px: int) -> list[int]:
    if not y_values:
        return []
    sorted_y = sorted(y_values)
    clusters: list[list[int]] = [[sorted_y[0]]]
    for y in sorted_y[1:]:
        if y - clusters[-1][-1] <= threshold_px:
            clusters[-1].append(y)
        else:
            clusters.append([y])
    return [int(sum(c) / len(c)) for c in clusters]


class StairDetector:
    """
    Detects periodic horizontal step edges in the lower-center walking ROI
    using vertical-gradient (Sobel-Y) row energy + horizontal continuity.
    Works reliably even on low-contrast marble, wood, or concrete stairs.
    """

    def __init__(self, config: StairConfig | None = None):
        self.config = config or StairConfig()

    def detect(
        self,
        frame_bgr: np.ndarray,
        depth_map: np.ndarray | None = None,
    ) -> StairObservation:
        h, w = frame_bgr.shape[:2]
        y_start, y_end = int(h * 0.30), int(h * 0.95)
        x_start, x_end = int(w * 0.15), int(w * 0.85)
        roi = frame_bgr[y_start:y_end, x_start:x_end]
        roi_h, roi_w = roi.shape[:2]
        if roi_h < 20 or roi_w < 20:
            return StairObservation()

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Horizontal step edges have strong vertical gradient (gy) and weaker gx
        gy = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3))
        gx = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3))

        row_gy = gy.mean(axis=1)
        row_gx = gx.mean(axis=1)

        # Adaptive threshold works on both low-contrast and high-contrast stairs
        thresh = max(8.0, float(np.mean(row_gy) + 0.45 * np.std(row_gy)))
        candidate_rows = np.where((row_gy >= thresh) & (row_gy > row_gx * 1.05))[0].tolist()
        steps_y = _cluster_y_positions(candidate_rows, self.config.cluster_y_px)

        if len(steps_y) < self.config.min_step_lines:
            return StairObservation()

        gaps = np.diff(steps_y).astype(np.float32)
        mean_gap = float(np.mean(gaps))
        if mean_gap < 8.0:
            return StairObservation()

        gap_cv = float(np.std(gaps) / mean_gap)
        if gap_cv > self.config.max_gap_cv:
            return StairObservation()

        span_ratio = (steps_y[-1] - steps_y[0]) / float(roi_h)
        bottom_y_ratio = steps_y[-1] / float(roi_h)
        top_y_ratio = steps_y[0] / float(roi_h)

        # Infer direction: descending stairs sit lower with a steep depth drop ahead
        direction = "unknown"
        if depth_map is not None and depth_map.shape[:2] == (h, w):
            d_roi = depth_map[y_start:y_end, x_start:x_end]
            top_closeness = float(np.mean(d_roi[0:max(1, roi_h // 3), :]))
            bot_closeness = float(np.mean(d_roi[max(0, 2 * roi_h // 3):, :]))
            if top_y_ratio >= 0.30 and (bot_closeness - top_closeness) >= 0.22:
                direction = "down"
            elif top_y_ratio < 0.28 and span_ratio >= 0.40:
                direction = "up"
        elif top_y_ratio < 0.25 and span_ratio >= 0.45:
            direction = "up"

        count_score = min(1.0, len(steps_y) / 8.0)
        reg_score = max(0.0, 1.0 - gap_cv)
        conf = round(0.55 * count_score + 0.45 * reg_score, 2)

        abs_ys = tuple(y_start + y for y in steps_y)
        return StairObservation(
            detected=True,
            confidence=conf,
            visible_steps=len(steps_y),
            span_ratio=span_ratio,
            bottom_y_ratio=bottom_y_ratio,
            direction=direction,
            step_y_coords=abs_ys,
        )


# ---------------------------------------------------------------------------
# Stair Lifecycle State Machine
# ---------------------------------------------------------------------------
class StairStateMachine:
    """Tracks stair approach, climbing progress, and ending."""

    def __init__(self, config: StairConfig | None = None):
        self.config = config or StairConfig()
        self.phase: StairPhase = StairPhase.NONE
        self._detect_streak = 0
        self._lost_streak = 0
        self._last_reported_steps: int | None = None

    def reset(self) -> None:
        self.phase = StairPhase.NONE
        self._detect_streak = 0
        self._lost_streak = 0
        self._last_reported_steps = None

    def update(self, obs: StairObservation, language: str = "en") -> StairUpdate:
        if obs.detected:
            self._detect_streak += 1
            self._lost_streak = 0
        else:
            self._detect_streak = 0
            self._lost_streak += 1

        event: str | None = None
        approx_remaining: int | None = None

        if self.phase == StairPhase.NONE:
            if obs.detected and self._detect_streak >= self.config.confirm_frames:
                self.phase = StairPhase.DETECTED
                event = "STAIRS_DETECTED"
                self._last_reported_steps = None

        elif self.phase == StairPhase.DETECTED:
            if not obs.detected and self._lost_streak >= self.config.lost_frames:
                self.reset()
            elif obs.detected and (obs.bottom_y_ratio >= 0.72 or obs.span_ratio >= 0.45):
                self.phase = StairPhase.APPROACHING
                event = "STAIRS_APPROACHING"

        elif self.phase == StairPhase.APPROACHING:
            if not obs.detected and self._lost_streak >= self.config.lost_frames:
                self.reset()
            elif obs.detected and obs.bottom_y_ratio >= 0.85:
                self.phase = StairPhase.ON_STAIRS
                event = "STAIRS_STARTED"
                approx_remaining = obs.visible_steps
                self._last_reported_steps = obs.visible_steps

        elif self.phase == StairPhase.ON_STAIRS:
            if not obs.detected and self._lost_streak >= self.config.lost_frames:
                self.phase = StairPhase.ENDING
                event = "STAIRS_ENDING"
            elif obs.detected:
                current_steps = max(1, obs.visible_steps)
                approx_remaining = current_steps
                # Speak dynamically whenever estimated remaining steps decreases
                if self._last_reported_steps is None or current_steps < self._last_reported_steps:
                    self._last_reported_steps = current_steps
                    event = "STAIRS_CONTINUING"

        elif self.phase == StairPhase.ENDING:
            # Return to NONE after emitting STAIRS_ENDING once
            self.reset()

        msg = (
            format_stair_message(
                event,
                language=language,
                approx_steps=approx_remaining,
                confidence=obs.confidence,
                direction=obs.direction,
            )
            if event is not None
            else None
        )
        return StairUpdate(
            phase=self.phase,
            event=event,
            approx_remaining=approx_remaining,
            message=msg,
            confidence=obs.confidence,
        )


# ---------------------------------------------------------------------------
# HUD & Standalone Runner
# ---------------------------------------------------------------------------
def draw_stairs_hud(
    frame: np.ndarray,
    obs: StairObservation,
    update: StairUpdate,
) -> np.ndarray:
    """Draw detected step-edge lines and stair state-machine phase."""
    display = frame.copy()
    h, w = display.shape[:2]
    x1, x2 = int(w * 0.20), int(w * 0.80)

    for y in obs.step_y_coords:
        cv2.line(display, (x1, y), (x2, y), (255, 0, 255), 2)

    color = (0, 165, 255) if update.phase != StairPhase.NONE else (180, 180, 180)
    cv2.putText(
        display,
        f"STAIRS: {update.phase.value} | steps~{obs.visible_steps} | conf:{obs.confidence:.2f}",
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )
    if update.message:
        cv2.putText(
            display,
            update.message[:62],
            (10, h - 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 255),
            2,
        )
    return display


def run_stairs(source: int | str = 0) -> None:
    """Run live camera + StairDetector + StairStateMachine."""
    cam = CameraSource(source, CameraConfig())
    if not cam.open():
        sys.exit(1)

    detector = StairDetector()
    fsm = StairStateMachine()

    print("\n[MargDarshak Stairs — Stage 7]")
    print("  q / Esc / X → quit  |  p → pause/resume\n")

    stop_requested = False

    def _on_sigint(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True

    prev_handler = signal.signal(signal.SIGINT, _on_sigint)
    window_name = "MargDarshak — Stairs (Stage 7)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while not stop_requested:
            ret, frame = cam.read()
            if not ret or frame is None:
                break

            fps = cam.tick_fps()
            obs = detector.detect(frame)
            upd = fsm.update(obs)
            if upd.message:
                print(f"[{upd.event}] {upd.message}")

            display = draw_hud(frame, fps, cam.is_paused)
            display = draw_stairs_hud(display, obs, upd)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("p"):
                cam.toggle_pause()

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    src: int | str = 0
    if len(sys.argv) > 1:
        try:
            src = int(sys.argv[1])
        except ValueError:
            src = sys.argv[1]
    run_stairs(source=src)
