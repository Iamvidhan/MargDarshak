"""Unit tests for Stage 5 — Temporal Memory & Agent Integration."""

from src.agent import AgentConfig, EventType, MargDarshakAgent
from src.memory import MemoryConfig, TemporalMemory
from src.vision import Detection, FrameDetections


def _det(label: str = "person", height_ratio: float = 0.30) -> Detection:
    dist = "near" if height_ratio >= 0.50 else "medium"
    return Detection(
        label=label,
        confidence=0.90,
        bbox=(220, 100, 420, 350),
        zone="center",
        distance=dist,
        height_ratio=height_ratio,
        area_ratio=0.20,
        is_relevant=True,
    )


def test_single_frame_flicker_is_ignored():
    mem = TemporalMemory(MemoryConfig(confirm_frames=2, confirm_lookback=4))
    p = FrameDetections(detections=[_det("person")], relevant=[_det("person")])

    # 1 frame only → not confirmed
    s1 = mem.update(p, now=1.0)
    assert s1.confirmed_hazard is None

    # 2nd frame → confirmed!
    s2 = mem.update(p, now=1.2)
    assert s2.confirmed_hazard is not None
    assert s2.confirmed_hazard.label == "person"


def test_approaching_and_receding_trends():
    mem = TemporalMemory(MemoryConfig(confirm_frames=2, min_trend_samples=3, approach_delta=0.08))

    for t, hr in [(1.0, 0.25), (1.2, 0.32), (1.4, 0.42)]:
        d = _det("chair", height_ratio=hr)
        state = mem.update(FrameDetections(detections=[d], relevant=[d]), now=t)

    assert state.trend == "approaching"

    mem.clear()
    for t, hr in [(2.0, 0.50), (2.2, 0.40), (2.4, 0.30)]:
        d = _det("chair", height_ratio=hr)
        state = mem.update(FrameDetections(detections=[d], relevant=[d]), now=t)

    assert state.trend == "receding"


def test_agent_with_temporal_memory_confirms_and_detects_approach():
    agent = MargDarshakAgent(
        AgentConfig(
            language="en",
            use_memory=True,
            proactive_near_only=False,
            min_proactive_gap=0.0,
        ),
        memory=TemporalMemory(MemoryConfig(confirm_frames=2, clear_confirm_frames=3)),
    )

    # Frame 1: single flicker → silent
    d1 = agent.step(FrameDetections(detections=[_det("person", 0.28)], relevant=[_det("person", 0.28)]), now=1.0)
    assert d1.should_speak is False

    # Frame 2: confirmed → speaks "Person ahead."
    d2 = agent.step(FrameDetections(detections=[_det("person", 0.30)], relevant=[_det("person", 0.30)]), now=1.2)
    assert d2.should_speak is True
    assert d2.event == EventType.PERSON_DETECTED

    # Frame 3: growing significantly closer → speaks "Person approaching."
    d3 = agent.step(FrameDetections(detections=[_det("person", 0.45)], relevant=[_det("person", 0.45)]), now=1.4)
    assert d3.should_speak is True
    assert d3.event == EventType.OBSTACLE_APPROACHING
    assert d3.message == "Person approaching."

    # Single missed frame → does NOT falsely announce clear path
    miss = agent.step(FrameDetections(), now=1.6)
    assert miss.should_speak is False

    # After 3 consecutive clear frames → transitions to PATH_CLEAR silently
    agent.step(FrameDetections(), now=1.8)
    clear = agent.step(FrameDetections(), now=2.0)
    assert clear.event == EventType.PATH_CLEAR
    assert clear.should_speak is False
