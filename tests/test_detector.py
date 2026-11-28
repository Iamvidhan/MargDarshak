"""
MargDarshak - Test Suite: Phase 1 Object Detection
Run with: python -m pytest tests/ -v
Or simply: python tests/test_detector.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np


def test_horizontal_position():
    """Test that position classifier works correctly."""
    from vision.detector import ObjectDetector
    assert ObjectDetector._horizontal_position(0, 50, 300)   == "left"
    assert ObjectDetector._horizontal_position(100, 200, 300) == "center"
    assert ObjectDetector._horizontal_position(220, 290, 300) == "right"
    print("✓ test_horizontal_position PASSED")


def test_distance_estimate():
    """Test that distance estimator works correctly."""
    from vision.detector import ObjectDetector
    # Large box → near
    assert ObjectDetector._distance_estimate(0, 400, 480)  == "near"
    # Medium box → medium
    assert ObjectDetector._distance_estimate(200, 350, 480) == "medium"
    # Small box → far
    assert ObjectDetector._distance_estimate(400, 450, 480) == "far"
    print("✓ test_distance_estimate PASSED")


def test_detector_init():
    """Test that ObjectDetector loads without crashing."""
    try:
        from vision.detector import ObjectDetector
        det = ObjectDetector()
        assert det.model_loaded
        print("✓ test_detector_init PASSED")
    except RuntimeError as e:
        print(f"⚠ SKIPPED (ultralytics not installed): {e}")


def test_blank_frame():
    """Test detection on a blank black frame (should return empty list)."""
    try:
        from vision.detector import ObjectDetector
        det = ObjectDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = det.detect(frame)
        assert isinstance(detections, list)
        print(f"✓ test_blank_frame PASSED — {len(detections)} detections on blank frame")
    except RuntimeError as e:
        print(f"⚠ SKIPPED: {e}")


def test_path_blocked_logic():
    """Test is_path_blocked logic with synthetic detections."""
    from vision.detector import ObjectDetector, OBSTACLE_CLASSES

    # Build a fake ObjectDetector without loading YOLO
    class FakeDetector:
        is_path_blocked = ObjectDetector.is_path_blocked

    fd = FakeDetector()

    clear_detections = [
        {"type": "person", "is_obstacle": True, "position": "left",   "distance": "near"}
    ]
    blocked_detections = [
        {"type": "person", "is_obstacle": True, "position": "center", "distance": "near"}
    ]

    assert ObjectDetector.is_path_blocked(None, clear_detections)   == False
    assert ObjectDetector.is_path_blocked(None, blocked_detections)  == True
    print("✓ test_path_blocked_logic PASSED")


if __name__ == "__main__":
    print("\n=== MargDarshak Phase 1 Tests ===\n")
    test_horizontal_position()
    test_distance_estimate()
    test_path_blocked_logic()
    test_detector_init()
    test_blank_frame()
    print("\n=== All Phase 1 tests done ===\n")
