"""
MargDarshak - Test Suite: OCR + Events + Localization
Run: python tests/test_pipeline.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time


# ── Test: OCR text classification ──
def test_ocr_classify():
    from vision.ocr import TextRecognizer

    class FakeRecognizer:
        _classify_text = TextRecognizer._classify_text

    r = FakeRecognizer()
    tests = [
        ("Room 204",    "room",    "204"),
        ("STAIRS",      "stairs",  None),
        ("EXIT",        "exit",    None),
        ("LIFT",        "lift",    None),
        ("RECEPTION",   "reception", None),
        ("LAB 3",       "lab",     None),
        ("101",         "room",    "101"),
        ("random text", "unknown", None),
    ]
    for text, expected_cat, expected_room in tests:
        cat, room = r._classify_text(text)
        assert cat == expected_cat, f"'{text}': got {cat!r}, expected {expected_cat!r}"
        if expected_room:
            assert room == expected_room, f"'{text}': room got {room!r}, expected {expected_room!r}"
    print("✓ test_ocr_classify PASSED")


# ── Test: NavigationEvent ──
def test_events():
    from vision.events import NavigationEvent, EventType

    e = NavigationEvent(
        event=EventType.STAIRS_DETECTED,
        confidence=0.91,
        direction="ahead",
    )
    assert e.is_actionable()
    msg = e.voice_message()
    assert msg is not None
    assert "stair" in msg.lower()

    d = e.to_dict()
    assert d["event"] == "STAIRS_DETECTED"
    assert d["confidence"] == 0.91
    print(f"✓ test_events PASSED — voice: '{msg}'")


# ── Test: EventCooldown ──
def test_cooldown():
    from vision.events import NavigationEvent, EventType, EventCooldown

    cd = EventCooldown(seconds=2.0)
    e  = NavigationEvent(event=EventType.STAIRS_DETECTED, confidence=0.9, direction="ahead")

    assert cd.allow(e) == True    # first time — allowed
    assert cd.allow(e) == False   # immediately after — blocked
    print("✓ test_cooldown PASSED")


# ── Test: LandmarkMatcher ──
def test_landmark_matcher():
    from localization.landmark_matcher import LandmarkMatcher

    graph_path = os.path.join(os.path.dirname(__file__), "..", "navigation", "building_graph.json")
    matcher = LandmarkMatcher(graph_path)

    nodes = matcher.get_all_nodes()
    assert len(nodes) > 0, "Graph should have nodes"

    # Room 204 lookup
    result = matcher.match_ocr({
        "text": "Room 204", "category": "room",
        "room_number": "204", "confidence": 0.95
    })
    assert result is not None, "Should match Room 204"
    assert result["node_id"] == "room_204"
    assert result["confidence"] > 0.5
    print(f"✓ test_landmark_matcher PASSED — room_204 confidence: {result['confidence']}")

    # Stairs lookup
    stair_result = matcher.match_ocr({
        "text": "STAIRS", "category": "stairs",
        "room_number": None, "confidence": 0.88
    })
    assert stair_result is not None, "Should match a staircase node"
    print(f"✓ test_landmark_matcher stairs PASSED — node: {stair_result['node_id']}")


# ── Test: IMU Tracker ──
def test_imu_tracker():
    from localization.imu_tracker import IMUTracker
    import math

    imu = IMUTracker()

    # Simulate walking (send accelerometer spikes)
    g = 9.81
    for _ in range(10):
        imu.update_accelerometer(0, g + 2.5, 0)   # spike up
        imu.update_accelerometer(0, g - 0.5, 0)   # settle

    state = imu.get_state()
    assert state["total_steps"] > 0, f"Steps should be counted, got: {state}"
    assert state["total_distance"] > 0
    print(f"✓ test_imu_tracker PASSED — steps: {state['total_steps']}, dist: {state['total_distance']}m")

    # Simulate turning
    imu.update_gyroscope(0, 0, math.radians(90))
    state2 = imu.get_state()
    assert state2["heading_deg"] != 0
    print(f"  heading after turn: {state2['heading_deg']}°")


# ── Test: ConfidenceTracker ──
def test_confidence():
    from localization.confidence import ConfidenceTracker

    ct = ConfidenceTracker(initial=0.5)
    assert ct.value == 0.5

    ct.boost(0.3)
    assert ct.value > 0.5
    assert ct.is_reliable(0.6)

    ct.penalize(0.5)
    assert ct.value < 0.6
    print(f"✓ test_confidence PASSED — value after boost+penalize: {ct.value:.2f}")


# ── Test: LocationManager (simulation) ──
def test_location_manager():
    from localization.location_manager import LocationManager

    graph_path = os.path.join(os.path.dirname(__file__), "..", "navigation", "building_graph.json")
    lm = LocationManager(graph_path, start_node="entrance")

    loc = lm.get_location()
    assert loc["node_id"] == "entrance"
    assert loc["confidence"] > 0.5

    # Simulate arriving at Room 204 via OCR
    lm.update_from_ocr([{
        "text": "Room 204", "category": "room",
        "room_number": "204", "confidence": 0.94
    }])
    loc2 = lm.get_location()
    assert loc2["node_id"] == "room_204"
    print(f"✓ test_location_manager PASSED — moved to: {loc2['node_id']} (conf: {loc2['confidence']:.2f})")

    # Route deviation test
    lm.set_expected_route(["entrance", "corridor_1", "corridor_2", "room_204"])
    lm.simulate_movement_to("washroom")  # off-route!
    deviation = lm.check_route_deviation()
    assert deviation is not None
    print(f"✓ test_route_deviation PASSED — event: {deviation.event.value}")


if __name__ == "__main__":
    print("\n=== MargDarshak Pipeline Tests ===\n")
    test_ocr_classify()
    test_events()
    test_cooldown()
    test_landmark_matcher()
    test_imu_tracker()
    test_confidence()
    test_location_manager()
    print("\n=== All tests PASSED ✓ ===\n")
