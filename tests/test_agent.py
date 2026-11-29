"""Unit tests for Stage 4 — Agent Decision Layer."""

from src.agent import (
    AgentConfig,
    EventType,
    MargDarshakAgent,
    describe_current_scene,
    detect_language_from_text,
    format_message,
)
from src.vision import Detection, FrameDetections
from src.voice import VoicePriority


def _make_det(
    label: str = "chair",
    conf: float = 0.85,
    zone: str = "center",
    distance: str = "near",
    height_ratio: float = 0.55,
) -> Detection:
    return Detection(
        label=label,
        confidence=conf,
        bbox=(200, 100, 400, 400),
        zone=zone,
        distance=distance,
        height_ratio=height_ratio,
        area_ratio=0.25,
        is_relevant=True,
    )


def test_silent_when_clear_and_ignores_side_objects():
    agent = MargDarshakAgent(AgentConfig(language="en", use_memory=False))
    side_chair = _make_det(label="chair", zone="left", distance="near")
    far_person = _make_det(label="person", zone="center", distance="far", height_ratio=0.10)
    dets = FrameDetections(detections=[side_chair, far_person], relevant=[side_chair, far_person])

    dec = agent.step(dets, now=10.0)
    assert dec.event == EventType.PATH_CLEAR
    assert dec.should_speak is False


def test_person_and_bottle_use_exact_yolo_labels():
    agent = MargDarshakAgent(
        AgentConfig(language="en", use_memory=False, min_proactive_gap=0.0)
    )
    agent.step(FrameDetections(), now=1.0)

    # Person in center
    person = _make_det(label="person", conf=0.90, zone="center", distance="near")
    dec_p = agent.step(FrameDetections(detections=[person], relevant=[person]), now=2.0)
    assert dec_p.event == EventType.PERSON_DETECTED
    assert dec_p.priority == VoicePriority.URGENT
    assert dec_p.interrupt is True
    assert dec_p.should_speak is True
    assert dec_p.message == "Person ahead, very close."

    # Bottle in center replaces person (near)
    bottle = _make_det(label="bottle", conf=0.88, zone="center", distance="near", height_ratio=0.52)
    dec_b = agent.step(FrameDetections(detections=[bottle], relevant=[bottle]), now=3.0)
    assert dec_b.event == EventType.OBSTACLE_DETECTED
    assert dec_b.should_speak is True
    assert dec_b.message == "Bottle ahead."


def test_low_confidence_uses_uncertain_phrasing():
    agent = MargDarshakAgent(
        AgentConfig(language="en", high_conf_threshold=0.60, use_memory=False)
    )
    uncertain = _make_det(label="bottle", conf=0.45, zone="center", distance="near")
    dec = agent.step(FrameDetections(detections=[uncertain], relevant=[uncertain]), now=1.0)

    assert dec.event == EventType.OBSTACLE_LOW_CONFIDENCE
    assert dec.message == "Possible bottle ahead."


def test_no_repetition_when_unchanged_and_speaks_once_when_cleared():
    agent = MargDarshakAgent(AgentConfig(use_memory=False))
    chair = _make_det(label="chair", conf=0.85, zone="center", distance="near")
    blocked = FrameDetections(detections=[chair], relevant=[chair])

    d1 = agent.step(blocked, now=10.0)
    assert d1.should_speak is True

    # Still blocked by same chair → stay silent (no spam)
    for t in (11.0, 15.0, 20.0):
        dn = agent.step(blocked, now=t)
        assert dn.should_speak is False

    # Obstacle cleared → stays silent by default (no irritating Path Clear spam)
    clear1 = agent.step(FrameDetections(), now=21.0)
    assert clear1.event == EventType.PATH_CLEAR
    assert clear1.should_speak is False


def test_describe_current_scene_and_multilingual():
    bottle = _make_det(label="bottle", zone="center", distance="near", height_ratio=0.4)
    table = _make_det(label="dining table", zone="center", distance="medium", height_ratio=0.3)
    dets = FrameDetections(detections=[bottle, table], relevant=[bottle, table])

    en_desc = describe_current_scene(dets, "en")
    assert "bottle" in en_desc
    assert "table" in en_desc

    assert "बोतल" in format_message(EventType.OBSTACLE_DETECTED, "hi", label="bottle")
    assert "bottle" in format_message(EventType.OBSTACLE_DETECTED, "hinglish", label="bottle")

    hi_desc = describe_current_scene(dets, "hi")
    assert "मेज़" in hi_desc and "बोतल" in hi_desc and "center" not in hi_desc

    assert detect_language_from_text("मेरे सामने क्या है") == "hi"
    assert detect_language_from_text("mere saamne kya hai") == "hinglish"
    assert detect_language_from_text("what is in front of me") == "en"


def test_ignores_user_own_body_part_at_bottom_edge():
    agent = MargDarshakAgent(AgentConfig(language="en", use_memory=False))
    # Simulate hand/foot at bottom edge of 480px frame: y1=280 (58%), y2=470 (98%)
    foot = Detection(
        label="person",
        confidence=0.85,
        bbox=(200, 280, 420, 470),
        zone="center",
        distance="medium",
        height_ratio=190 / 480,
        area_ratio=0.14,
        is_relevant=True,
    )
    dec = agent.step(FrameDetections(detections=[foot], relevant=[foot]), now=1.0)
    assert dec.event == EventType.PATH_CLEAR
    assert dec.should_speak is False
