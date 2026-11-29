"""Unit tests for Stage 6 — Spatial Understanding Module."""

import numpy as np

from src.agent import describe_current_scene
from src.spatial import (
    analyze_depth_map,
    draw_spatial_hud,
    find_spatial_relations,
    format_relation_sentence,
)
from src.vision import Detection, FrameDetections


def test_find_spatial_relations_bottle_on_table():
    table = Detection(
        label="dining table",
        confidence=0.90,
        bbox=(100, 260, 540, 460),
        zone="center",
        distance="medium",
        height_ratio=200 / 480,
        area_ratio=0.28,
        is_relevant=True,
    )
    bottle = Detection(
        label="bottle",
        confidence=0.88,
        bbox=(280, 180, 340, 275),
        zone="center",
        distance="medium",
        height_ratio=95 / 480,
        area_ratio=0.02,
        is_relevant=True,
    )
    rels = find_spatial_relations([table, bottle])
    assert len(rels) == 1
    assert rels[0].subject == "bottle"
    assert rels[0].relation == "on"
    assert rels[0].target == "dining table"

    assert format_relation_sentence(rels[0], "en") == "There is a table ahead with a bottle on it."
    assert "मेज़" in format_relation_sentence(rels[0], "hi")
    assert "bottle" in format_relation_sentence(rels[0], "hinglish")

    dets = FrameDetections(detections=[table, bottle], relevant=[table, bottle])
    assert describe_current_scene(dets, "en") == "There is a table ahead with a bottle on it."


def test_analyze_depth_map_detects_center_wall():
    # Simulate open sides (0.2) and a close wall/obstacle in center (0.90)
    depth = np.full((120, 180), 0.20, dtype=np.float32)
    depth[20:100, 60:120] = 0.90

    summary = analyze_depth_map(depth, wall_closeness=0.80, center_contrast=0.08)
    assert summary.unmarked_obstacle_ahead is True
    assert summary.center_closeness >= 0.89
    assert summary.left_closeness < 0.30

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = draw_spatial_hud(frame, summary, [])
    assert np.any(out > 0)
