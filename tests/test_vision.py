"""Unit tests for Stage 2 — Vision Module."""

import numpy as np

from src.vision import (
    Detection,
    FrameDetections,
    VisionConfig,
    VisionDetector,
    classify_zone,
    draw_detections,
    estimate_distance,
)


def test_classify_zone():
    # Frame width = 600 → thirds at 200 and 400
    assert classify_zone(10, 100, 600) == "left"      # cx = 55
    assert classify_zone(250, 350, 600) == "center"  # cx = 300
    assert classify_zone(450, 580, 600) == "right"   # cx = 515


def test_estimate_distance():
    # Frame height = 480
    dist, ratio = estimate_distance(0, 300, 480)     # 0.625 → near
    assert dist == "near"
    assert ratio > 0.5

    dist, ratio = estimate_distance(100, 260, 480)   # 0.333 → medium
    assert dist == "medium"

    dist, ratio = estimate_distance(100, 140, 480)   # 0.083 → far
    assert dist == "far"


def test_draw_detections():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    det = Detection(
        label="chair",
        confidence=0.85,
        bbox=(220, 150, 420, 400),
        zone="center",
        distance="near",
        height_ratio=250 / 480,
        area_ratio=0.16,
        is_relevant=True,
    )
    frame_dets = FrameDetections(detections=[det], relevant=[det], inference_ms=25.0)
    out = draw_detections(frame, frame_dets)
    assert out.shape == frame.shape
    assert np.any(out > 0)


def test_vision_detector_loads_and_runs():
    detector = VisionDetector(VisionConfig(model_path="yolov8n.pt", imgsz=320))
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    result = detector.detect(blank)
    assert isinstance(result, FrameDetections)
    assert result.inference_ms > 0.0
