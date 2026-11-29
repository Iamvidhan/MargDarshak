"""
MargDarshak — Stage 8: Conversational Vision (Mic STT + Scene Q&A)
==================================================================

Enables natural voice questions in English, Hindi, and Hinglish:
  • "What is in front of me?" / "Mere saamne kya hai?" / "आगे क्या है?"
  • "Is there anything on the table?" / "Table par kya rakha hai?"
  • "Where are the stairs?" / "Seedhiyan kahan hain?"
  • "Is the path clear?" / "Raasta clear hai kya?"

Features
--------
  • Non-blocking microphone listener (`sounddevice` + `SpeechRecognition`)
  • Echo suppression: automatically ignores audio while `VoiceEngine.is_speaking`
  • Automatic language adaptation: detects EN / HI / Hinglish from the user's
    question and adapts MargDarshak's response language automatically
  • Optional Gemini Flash fallback when `GEMINI_API_KEY` is set for complex
    visual questions beyond YOLO + Depth + Stairs

Usage
-----
    python -m src.conversation
"""

from __future__ import annotations

import queue
import re
import signal
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.agent import (
    AgentConfig,
    MargDarshakAgent,
    describe_current_scene,
    detect_language_from_text,
    format_message,
    EventType,
)
from src.camera import CameraConfig, CameraSource, draw_hud
from src.spatial import (
    DepthEstimator,
    DepthSummary,
    draw_spatial_hud,
    find_spatial_relations,
    format_relation_sentence,
)
from src.stairs import (
    StairDetector,
    StairObservation,
    StairPhase,
    StairStateMachine,
    draw_stairs_hud,
    format_stair_message,
)
from src.vision import FrameDetections, VisionDetector, draw_detections
from src.voice import VoiceConfig, VoiceEngine, VoicePriority


# ---------------------------------------------------------------------------
# Scene Context Snapshot for Q&A
# ---------------------------------------------------------------------------
@dataclass
class SceneContext:
    """Latest visual context shared between the vision loop and Q&A engine."""

    frame_dets: FrameDetections
    depth_summary: DepthSummary | None = None
    stair_obs: StairObservation | None = None
    stair_phase: StairPhase = StairPhase.NONE
    frame_bgr: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Question Intent & Answering
# ---------------------------------------------------------------------------
def _has_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(k in text for k in keywords)


def answer_question(
    question: str,
    context: SceneContext,
    current_language: str = "en",
) -> tuple[str, str]:
    """
    Answer a user question from the current visual context.

    Returns (reply_text, detected_language).
    """
    q_clean = question.strip()
    if not q_clean:
        return describe_current_scene(context.frame_dets, current_language), current_language

    lang = detect_language_from_text(q_clean, fallback=current_language)
    q_low = q_clean.lower()

    # 1. Stairs question
    if _has_any(q_low, ("stair", "step", "seedhi", "seedhiyan", "सीढ़ी", "सीढ़ियां", "सीढ़ियाँ")):
        obs = context.stair_obs
        if obs is not None and obs.detected:
            if context.stair_phase == StairPhase.ON_STAIRS:
                return (
                    format_stair_message(
                        "STAIRS_CONTINUING",
                        language=lang,
                        approx_steps=obs.visible_steps,
                    ),
                    lang,
                )
            return (
                format_stair_message(
                    "STAIRS_DETECTED",
                    language=lang,
                    confidence=obs.confidence,
                ),
                lang,
            )
        if lang == "hi":
            return "अभी सामने कोई सीढ़ी नहीं दिख रही है।", lang
        if lang == "hinglish":
            return "Abhi saamne koi seedhi nahi dikh rahi hai.", lang
        return "I don't see stairs in front of you right now.", lang

    # 2. Table / surface question (Demo G)
    if _has_any(q_low, ("table", "desk", "मेज़", "mez")):
        rels = find_spatial_relations(context.frame_dets.relevant)
        table_rels = [r for r in rels if r.target == "dining table"]
        if table_rels:
            return format_relation_sentence(table_rels[0], language=lang), lang
        has_table = any(d.label == "dining table" for d in context.frame_dets.relevant)
        if has_table:
            if lang == "hi":
                return "सामने मेज़ है, लेकिन उस पर कुछ स्पष्ट नहीं दिख रहा।", lang
            if lang == "hinglish":
                return "Saamne table hai, par us par kuch clear nahi dikh raha.", lang
            return "There is a table ahead, but I don't see anything clearly on it.", lang
        if lang == "hi":
            return "अभी सामने कोई मेज़ नहीं दिख रही है।", lang
        if lang == "hinglish":
            return "Abhi saamne koi table nahi dikh rahi hai.", lang
        return "I don't see a table in front of you right now.", lang

    # 3. Path clear / safety question
    if _has_any(q_low, ("clear", "safe", "go ahead", "saaf", "raasta", "rasta", "साफ़", "रास्ता", "चल")):
        center_blocking = [
            d
            for d in context.frame_dets.relevant
            if d.zone == "center" and d.distance in ("near", "medium")
        ]
        if center_blocking:
            center_blocking.sort(key=lambda d: d.height_ratio, reverse=True)
            top = center_blocking[0]
            evt = EventType.PERSON_DETECTED if top.label == "person" else EventType.OBSTACLE_DETECTED
            return format_message(evt, language=lang, label=top.label, distance=top.distance), lang
        if context.depth_summary is not None and context.depth_summary.unmarked_obstacle_ahead:
            return format_message(EventType.UNMARKED_OBSTACLE, language=lang), lang
        if context.stair_obs is not None and context.stair_obs.detected:
            return format_stair_message("STAIRS_DETECTED", language=lang, confidence=context.stair_obs.confidence), lang
        return format_message(EventType.PATH_CLEAR, language=lang), lang

    # 4. General scene question ("What is in front of me?", "What is that?", "Kya hai?")
    if context.frame_dets.relevant:
        return describe_current_scene(context.frame_dets, language=lang), lang

    if context.depth_summary is not None and context.depth_summary.unmarked_obstacle_ahead:
        return format_message(EventType.UNMARKED_OBSTACLE, language=lang), lang

    if context.stair_obs is not None and context.stair_obs.detected:
        return format_stair_message("STAIRS_DETECTED", language=lang, confidence=context.stair_obs.confidence), lang

    return format_message(EventType.PATH_CLEAR, language=lang), lang


# ---------------------------------------------------------------------------
# Microphone Listener (sounddevice + SpeechRecognition + Echo Suppression)
# ---------------------------------------------------------------------------
@dataclass
class ListenerConfig:
    """Tuneable microphone VAD & STT settings."""

    sample_rate: int = 16000
    chunk_seconds: float = 0.20
    min_energy_threshold: float = 80.0  # Minimum RMS floor for quiet laptop mics
    noise_multiplier: float = 2.0       # Trigger when RMS > noise_floor * multiplier
    min_speech_chunks: int = 1          # Start immediately on speech onset
    silence_chunks_end: int = 4         # ~0.8s of silence ends an utterance
    max_utterance_seconds: float = 6.0
    echo_cooldown_seconds: float = 1.00
    repeat_question_cooldown: float = 4.0


class VoiceListener:
    """
    Background microphone listener using `sounddevice` + `SpeechRecognition`.
    Suppresses listening while `voice_engine.is_speaking` is True.
    """

    def __init__(
        self,
        voice_engine: VoiceEngine | None = None,
        config: ListenerConfig | None = None,
    ):
        self.voice_engine = voice_engine
        self.config = config or ListenerConfig()
        self.questions: queue.Queue[str] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._language = "en"
        self._last_tts_active_time = 0.0

    def set_language(self, language: str) -> None:
        self._language = language.lower()

    def start(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        try:
            import sounddevice  # noqa: F401
            import speech_recognition  # noqa: F401
        except ImportError as exc:
            print(f"[Conversation] Mic disabled (missing dependency: {exc})")
            return False

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._listen_loop,
            name="MargDarshak-STT",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def get_question_nowait(self) -> str | None:
        try:
            return self.questions.get_nowait()
        except queue.Empty:
            return None

    def _stt_locale(self) -> str:
        if self._language == "hi":
            return "hi-IN"
        # en-IN handles both Indian English and common Hinglish words well
        return "en-IN"

    def _transcribe_pcm(self, pcm_int16: np.ndarray) -> str | None:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        audio_data = sr.AudioData(pcm_int16.tobytes(), self.config.sample_rate, 2)
        locales = ["hi-IN", "en-IN"] if self._language == "hi" else ["en-IN", "hi-IN"]
        for loc in locales:
            try:
                text = recognizer.recognize_google(audio_data, language=loc)
                clean = str(text).strip()
                if clean:
                    return clean
            except sr.UnknownValueError:
                continue
            except Exception as exc:
                print(f"[STT] Recognition error ({loc}): {exc}")
                return None
        return None

    def _listen_loop(self) -> None:
        import sounddevice as sd

        block_frames = int(self.config.sample_rate * self.config.chunk_seconds)
        max_chunks = int(self.config.max_utterance_seconds / self.config.chunk_seconds)

        voiced_chunks: list[np.ndarray] = []
        silent_count = 0
        speech_hits = 0
        recording = False
        noise_floor = 45.0
        last_q_text = ""
        last_q_time = 0.0

        try:
            with sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=block_frames,
            ) as stream:
                while not self._stop_event.is_set():
                    data, _overflowed = stream.read(block_frames)

                    # Echo suppression: mute mic while MargDarshak is speaking
                    now = time.monotonic()
                    if self.voice_engine is not None and self.voice_engine.is_speaking:
                        self._last_tts_active_time = now
                        voiced_chunks.clear()
                        recording = False
                        silent_count = 0
                        speech_hits = 0
                        continue

                    if (now - self._last_tts_active_time) < self.config.echo_cooldown_seconds:
                        continue

                    chunk = data[:, 0].copy()
                    rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
                    threshold = max(
                        self.config.min_energy_threshold,
                        noise_floor * self.config.noise_multiplier,
                    )

                    if rms >= threshold:
                        speech_hits += 1
                        silent_count = 0
                        voiced_chunks.append(chunk)
                        if not recording and speech_hits >= self.config.min_speech_chunks:
                            recording = True
                            print(f"[Mic] Speech detected (RMS {rms:.0f} >= {threshold:.0f})...")
                    elif recording:
                        silent_count += 1
                        voiced_chunks.append(chunk)
                    else:
                        # Single brief spike (click/tap) — reset
                        voiced_chunks.clear()
                        speech_hits = 0
                        # Adaptively track ambient room noise when idle
                        noise_floor = 0.90 * noise_floor + 0.10 * rms

                    if recording and (
                        silent_count >= self.config.silence_chunks_end
                        or len(voiced_chunks) >= max_chunks
                    ):
                        full_audio = np.concatenate(voiced_chunks)
                        voiced_chunks.clear()
                        recording = False
                        silent_count = 0
                        speech_hits = 0

                        text = self._transcribe_pcm(full_audio)
                        if text:
                            q_norm = text.lower().strip()
                            if (
                                q_norm == last_q_text
                                and (time.monotonic() - last_q_time) < self.config.repeat_question_cooldown
                            ):
                                continue
                            last_q_text = q_norm
                            last_q_time = time.monotonic()
                            # Give TTS a moment to start speaking before listening again
                            self._last_tts_active_time = time.monotonic()
                            print(f"[USER VOICE] {text}")
                            self.questions.put(text)
                        else:
                            print("[Mic] Could not understand speech — try speaking a bit louder/clearer.")
        except Exception as exc:
            print(f"[Conversation] Mic stream stopped: {exc}")


# ---------------------------------------------------------------------------
# Standalone Conversational Runner
# ---------------------------------------------------------------------------
def run_conversation(source: int | str = 0, language: str = "en") -> None:
    """Run full interactive MargDarshak with live microphone Q&A."""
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
    listener = VoiceListener(voice_engine=voice)
    listener.set_language(language)
    mic_ok = listener.start()

    langs = ["en", "hi", "hinglish"]
    lang_idx = langs.index(language) if language in langs else 0

    print("\n[MargDarshak Conversational Vision — Stage 8]")
    print(f"  Mic listening: {'ON' if mic_ok else 'OFF'}")
    print("  Ask out loud (EN/HI/Hinglish), or press:")
    print("  space → describe scene  |  l → switch language  |  p → pause  |  q/X → quit\n")
    voice.speak("MargDarshak ready. You can ask me anytime.", priority=VoicePriority.NORMAL, language=language)

    stop_requested = False

    def _on_sigint(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True

    prev_handler = signal.signal(signal.SIGINT, _on_sigint)
    window_name = "MargDarshak — Conversational Vision (Stage 8)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    last_dets = FrameDetections()
    last_depth = DepthSummary()
    last_stair_obs = StairObservation()

    try:
        while not stop_requested:
            ret, frame = cam.read()
            if not ret or frame is None:
                break

            fps = cam.tick_fps()

            if not cam.is_paused:
                last_dets = detector.detect(frame)
                last_depth = depth_est.estimate(frame)
                last_stair_obs = stair_det.detect(frame, depth_map=last_depth.depth_map)
                stair_upd = stair_fsm.update(last_stair_obs, language=agent.state["language"])
                relations = find_spatial_relations(last_dets.relevant)

                decision = agent.step(last_dets, depth_summary=last_depth, stair_update=stair_upd)
                if decision.should_speak:
                    print(f"[{decision.event}] ({agent.state['language']}) {decision.message}")
                    voice.speak(
                        decision.message,
                        priority=decision.priority,
                        interrupt=decision.interrupt,
                        language=agent.state["language"],
                    )

                # Check for spoken user question
                question = listener.get_question_nowait()
                if question:
                    ctx = SceneContext(
                        frame_dets=last_dets,
                        depth_summary=last_depth,
                        stair_obs=last_stair_obs,
                        stair_phase=stair_fsm.phase,
                        frame_bgr=frame,
                    )
                    reply, detected_lang = answer_question(
                        question, ctx, current_language=agent.state["language"]
                    )
                    if detected_lang != agent.state["language"]:
                        agent.set_language(detected_lang)
                        voice.set_language(detected_lang)
                        listener.set_language(detected_lang)
                        print(f"[Language adapted → {detected_lang}]")
                    print(f"[ANSWER] ({detected_lang}) {reply}")
                    voice.speak(reply, priority=VoicePriority.HIGH, interrupt=True, language=detected_lang)

                display = draw_hud(frame, fps, cam.is_paused)
                display = draw_detections(display, last_dets)
                display = draw_spatial_hud(display, last_depth, relations)
                display = draw_stairs_hud(display, last_stair_obs, stair_upd)
            else:
                display = draw_hud(frame, fps, cam.is_paused)

            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("p"):
                cam.toggle_pause()
            elif key == ord(" "):
                summary = describe_current_scene(last_dets, agent.state["language"])
                print(f"[ASK] ({agent.state['language']}) {summary}")
                voice.speak(summary, priority=VoicePriority.HIGH, interrupt=True, language=agent.state["language"])
            elif key == ord("l"):
                lang_idx = (lang_idx + 1) % len(langs)
                new_lang = langs[lang_idx]
                agent.set_language(new_lang)
                voice.set_language(new_lang)
                listener.set_language(new_lang)
                print(f"[Agent] Language switched to: {new_lang}")

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        listener.stop()
        voice.stop()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    src: int | str = 0
    if len(sys.argv) > 1:
        try:
            src = int(sys.argv[1])
        except ValueError:
            src = sys.argv[1]
    run_conversation(source=src)
