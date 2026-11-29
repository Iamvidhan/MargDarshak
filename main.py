"""
MargDarshak — Stage 9: Unified Visual Assistance Agent
======================================================

Combines all 8 stages into a single real-time assistive prototype:
  • Camera Input (webcam, video file, or phone IP stream)
  • YOLOv8n Object Detection (left / center / right + distance)
  • Temporal Memory (multi-frame confirmation + approach detection)
  • MiDaS Depth + Spatial Relations (walls, "bottle on table")
  • Stairs State Machine (detected → approaching → on stairs → steps left → end)
  • Agent Decision Layer (critical-only proactive warnings + uncertainty)
  • Multilingual Voice (English, Hindi, Hinglish neural TTS + offline fallback)
  • Conversational Vision (hands-free mic Q&A + auto language adaptation)

Usage
-----
    python main.py                              # live webcam + mic
    python main.py --source stairs_demo.mp4     # test on a recorded video
    python main.py --source http://IP:8080/video
    python main.py --lang hinglish              # start in Hinglish or 'hi'
    python main.py --no-mic                     # disable mic listener

Controls (inside the window)
----------------------------
    Space       — describe what is in front of you right now
    l           — cycle language (en → hi → hinglish)
    h           — toggle debug HUD overlay on/off
    s           — save screenshot to screenshots/
    p           — pause / resume
    q / Esc / X — quit
"""

from __future__ import annotations

import argparse
import signal
import sys

import cv2

from src.agent import (
    AgentConfig,
    MargDarshakAgent,
    describe_current_scene,
    draw_agent_hud,
)
from src.camera import CameraConfig, CameraSource, draw_hud, save_screenshot
from src.conversation import SceneContext, VoiceListener, answer_question
from src.spatial import (
    DepthEstimator,
    DepthSummary,
    draw_spatial_hud,
    find_spatial_relations,
)
from src.stairs import (
    StairDetector,
    StairObservation,
    StairStateMachine,
    draw_stairs_hud,
)
from src.vision import FrameDetections, VisionDetector, draw_detections
from src.voice import VoiceConfig, VoiceEngine, VoicePriority


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MargDarshak — Camera-only Visual Assistance Agent"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (0, 1...), video file path, or http/rtsp phone stream URL.",
    )
    parser.add_argument(
        "--lang",
        choices=("en", "hi", "hinglish"),
        default="en",
        help="Initial language (auto-adapts when user speaks in another language).",
    )
    parser.add_argument(
        "--no-mic",
        action="store_true",
        help="Disable microphone voice Q&A listener.",
    )
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="Disable MiDaS depth estimation (faster on older CPUs).",
    )
    return parser.parse_args(argv)


def _resolve_source(raw: str) -> int | str:
    try:
        return int(raw)
    except ValueError:
        return raw


def run_margdarshak(
    source: int | str = 0,
    language: str = "en",
    enable_mic: bool = True,
    enable_depth: bool = True,
) -> None:
    """Run the unified MargDarshak visual assistance loop."""
    cam = CameraSource(source, CameraConfig())
    if not cam.open():
        sys.exit(1)

    detector = VisionDetector()
    depth_est = DepthEstimator() if enable_depth else None
    stair_det = StairDetector()
    stair_fsm = StairStateMachine()

    voice = VoiceEngine(VoiceConfig(language=language))
    voice.start()
    agent = MargDarshakAgent(AgentConfig(language=language))

    listener: VoiceListener | None = None
    mic_ok = False
    if enable_mic:
        listener = VoiceListener(voice_engine=voice)
        listener.set_language(language)
        mic_ok = listener.start()

    langs = ["en", "hi", "hinglish"]
    lang_idx = langs.index(language) if language in langs else 0
    show_hud = True

    print("\n" + "=" * 56)
    print("  MargDarshak — Visual Assistance Agent (Ready)")
    print("=" * 56)
    print(f"  Source : {source} | Lang: {language} | Mic: {'ON' if mic_ok else 'OFF'} | Depth: {'ON' if enable_depth else 'OFF'}")
    print("  Controls: Space=Ask | l=Lang | h=HUD | s=Screenshot | p=Pause | q/Esc/X=Quit")
    print("=" * 56 + "\n")

    greeting = {
        "en": "MargDarshak ready.",
        "hi": "मार्गदर्शक तैयार है।",
        "hinglish": "MargDarshak ready hai.",
    }.get(language, "MargDarshak ready.")
    voice.speak(greeting, priority=VoicePriority.NORMAL, language=language)

    stop_requested = False

    def _on_sigint(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True

    prev_handler = signal.signal(signal.SIGINT, _on_sigint)
    window_name = "MargDarshak — Visual Assistant"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    last_dets = FrameDetections()
    last_depth = DepthSummary()
    last_stair_obs = StairObservation()

    try:
        while not stop_requested:
            ret, frame = cam.read()
            if not ret or frame is None:
                print("[MargDarshak] No frame received — exiting.")
                break

            fps = cam.tick_fps()
            display = frame.copy()

            if not cam.is_paused:
                last_dets = detector.detect(frame)
                last_depth = depth_est.estimate(frame) if depth_est is not None else DepthSummary()
                last_stair_obs = stair_det.detect(frame, depth_map=last_depth.depth_map)
                stair_upd = stair_fsm.update(last_stair_obs, language=agent.state["language"])
                relations = find_spatial_relations(last_dets.relevant)

                decision = agent.step(
                    last_dets,
                    depth_summary=last_depth,
                    stair_update=stair_upd,
                )
                if decision.should_speak:
                    print(f"[{decision.event}] ({agent.state['language']}) {decision.message}")
                    voice.speak(
                        decision.message,
                        priority=decision.priority,
                        interrupt=decision.interrupt,
                        language=agent.state["language"],
                    )

                if listener is not None:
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
                        voice.speak(
                            reply,
                            priority=VoicePriority.HIGH,
                            interrupt=True,
                            language=detected_lang,
                        )

                if show_hud:
                    display = draw_hud(display, fps, cam.is_paused)
                    display = draw_detections(display, last_dets)
                    display = draw_spatial_hud(display, last_depth, relations)
                    display = draw_stairs_hud(display, last_stair_obs, stair_upd)
                    display = draw_agent_hud(display, decision, agent.state["language"])
            elif show_hud:
                display = draw_hud(display, fps, cam.is_paused)

            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("[MargDarshak] Quit requested.")
                break
            elif key == ord("p"):
                cam.toggle_pause()
            elif key == ord("h"):
                show_hud = not show_hud
                print(f"[MargDarshak] HUD: {'ON' if show_hud else 'OFF'}")
            elif key == ord("s"):
                save_screenshot(frame)
            elif key == ord(" "):
                summary = describe_current_scene(last_dets, agent.state["language"])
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
                if listener is not None:
                    listener.set_language(new_lang)
                confirm = {
                    "en": "English mode active.",
                    "hi": "हिंदी मोड चालू है।",
                    "hinglish": "Hinglish mode chalu hai.",
                }[new_lang]
                print(f"[MargDarshak] Language switched to: {new_lang}")
                voice.speak(
                    confirm,
                    priority=VoicePriority.HIGH,
                    interrupt=True,
                    language=new_lang,
                )

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("[MargDarshak] Window closed.")
                break

    except KeyboardInterrupt:
        print("\n[MargDarshak] Interrupted.")
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        if listener is not None:
            listener.stop()
        voice.stop()
        cam.release()
        cv2.destroyAllWindows()
        print("[MargDarshak] Released.")


if __name__ == "__main__":
    args = parse_args()
    run_margdarshak(
        source=_resolve_source(args.source),
        language=args.lang,
        enable_mic=not args.no_mic,
        enable_depth=not args.no_depth,
    )
