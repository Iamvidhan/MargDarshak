"""Unit tests for Stage 7 — Stairs Detection & State Machine."""

import numpy as np

from src.stairs import (
    StairConfig,
    StairDetector,
    StairObservation,
    StairPhase,
    StairStateMachine,
    format_stair_message,
)


def test_stair_detector_on_synthetic_steps():
    # Draw crisp horizontal stair-like stripes in lower-center ROI
    frame = np.full((480, 640, 3), 210, dtype=np.uint8)
    for idx in range(7):
        y = 180 + idx * 35
        frame[y:y + 10, 120:520] = 40

    obs = StairDetector().detect(frame)
    assert obs.detected is True
    assert obs.visible_steps >= 5
    assert obs.confidence > 0.5


def test_stair_state_machine_full_lifecycle():
    fsm = StairStateMachine(StairConfig(confirm_frames=2, lost_frames=2))

    # 1. Single flicker → ignored
    u0 = fsm.update(StairObservation(detected=True, confidence=0.65, visible_steps=7, span_ratio=0.35, bottom_y_ratio=0.60))
    assert u0.phase == StairPhase.NONE
    assert u0.event is None

    # 2. Confirmed far stairs → STAIRS_DETECTED (Demo C)
    u1 = fsm.update(StairObservation(detected=True, confidence=0.65, visible_steps=7, span_ratio=0.35, bottom_y_ratio=0.60))
    assert u1.phase == StairPhase.DETECTED
    assert u1.event == "STAIRS_DETECTED"
    assert "think there are stairs" in (u1.message or "")

    # 3. Approaching (Demo D)
    u2 = fsm.update(StairObservation(detected=True, confidence=0.80, visible_steps=7, span_ratio=0.50, bottom_y_ratio=0.75))
    assert u2.phase == StairPhase.APPROACHING
    assert u2.event == "STAIRS_APPROACHING"

    # 4. On stairs (Demo E)
    u3 = fsm.update(StairObservation(detected=True, confidence=0.85, visible_steps=7, span_ratio=0.60, bottom_y_ratio=0.88))
    assert u3.phase == StairPhase.ON_STAIRS
    assert u3.event == "STAIRS_STARTED"

    # 5. Progress (~5 steps remaining, then ~2 steps remaining)
    u4 = fsm.update(StairObservation(detected=True, confidence=0.85, visible_steps=5, span_ratio=0.50, bottom_y_ratio=0.90))
    assert u4.event == "STAIRS_CONTINUING"
    assert u4.approx_remaining == 5
    assert "About 5 steps" in (u4.message or "")

    u5 = fsm.update(StairObservation(detected=True, confidence=0.85, visible_steps=2, span_ratio=0.30, bottom_y_ratio=0.90))
    assert u5.event == "STAIRS_CONTINUING"
    assert u5.approx_remaining == 2
    assert "About 2 steps" in (u5.message or "")

    # 6. Stairs end (Demo F)
    fsm.update(StairObservation(detected=False))
    u6 = fsm.update(StairObservation(detected=False))
    assert u6.phase == StairPhase.ENDING
    assert u6.event == "STAIRS_ENDING"
    assert u6.message == "The stairs end here."


def test_multilingual_stair_messages():
    assert "सीढ़ियाँ" in format_stair_message("STAIRS_DETECTED", "hi", confidence=0.85)
    assert "seedhiyan" in format_stair_message("STAIRS_ENDING", "hinglish").lower()
    assert "About 5 steps" in format_stair_message("STAIRS_CONTINUING", "en", approx_steps=5)
    assert "going down" in format_stair_message("STAIRS_DETECTED", "en", confidence=0.85, direction="down")
    assert "neeche" in format_stair_message("STAIRS_DETECTED", "hinglish", confidence=0.85, direction="down").lower()
