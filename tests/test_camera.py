"""Unit tests for Stage 1 — Camera Input Module."""

from pathlib import Path

import cv2
import numpy as np

from src.camera import (
    CameraConfig,
    CameraSource,
    FPSTracker,
    draw_hud,
    save_screenshot,
)


def test_classify_source():
    assert CameraSource._classify_source(0) == "webcam"
    assert CameraSource._classify_source("1") == "webcam"
    assert CameraSource._classify_source("demo.mp4") == "video"
    assert CameraSource._classify_source("clip.AVI") == "video"
    assert CameraSource._classify_source("http://192.168.1.5:8080/video") == "stream"
    assert CameraSource._classify_source("rtsp://192.168.1.5:554/stream") == "stream"


def test_fps_tracker():
    tracker = FPSTracker(window=5)
    assert tracker.tick() == 0.0
    fps = tracker.tick()
    assert fps > 0.0


def test_draw_hud():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = draw_hud(frame, fps=25.5, paused=True)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    # HUD should have drawn non-zero pixels onto the black frame
    assert np.any(out > 0)


def test_save_screenshot(tmp_path: Path):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    saved_path = save_screenshot(frame, directory=str(tmp_path))
    assert Path(saved_path).exists()


def test_video_file_read_and_loop(tmp_path: Path):
    """Create a tiny synthetic .avi video and verify CameraSource reads and loops it."""
    video_path = tmp_path / "test_clip.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (160, 120))
    for i in range(3):
        img = np.full((120, 160, 3), i * 50, dtype=np.uint8)
        writer.write(img)
    writer.release()

    cam = CameraSource(str(video_path), CameraConfig(width=160, height=120))
    assert cam.source_type == "video"
    assert cam.open() is True

    # Read 4 frames (4th should loop back cleanly)
    for _ in range(4):
        ok, frame = cam.read()
        assert ok is True
        assert frame is not None
        assert frame.shape == (120, 160, 3)

    # Test pause returns cached frame
    cam.toggle_pause()
    assert cam.is_paused is True
    ok, paused_frame = cam.read()
    assert ok is True
    assert paused_frame is not None

    cam.release()
