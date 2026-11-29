"""
MargDarshak — Stage 2: Vision Module (YOLOv8n)
==============================================

Detects objects in each camera frame using pretrained YOLOv8n and enriches
every detection with:
  • zone       : "left" | "center" | "right"
  • distance   : "near" | "medium" | "far" (from bbox height ratio)
  • is_relevant: True for navigation/scene-relevant COCO classes

Usage
-----
    python -m src.vision            # webcam (index 0)
    python -m src.vision video.mp4  # video file

Controls
--------
    q / Esc / X — quit
    p           — pause / resume
"""

from __future__ import annotations

import os
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parent.parent / ".yolo_config"),
)

import cv2
import numpy as np
from ultralytics import YOLO

from src.camera import CameraConfig, CameraSource, draw_hud


# ---------------------------------------------------------------------------
# Navigation & Scene-Relevant COCO Classes
# ---------------------------------------------------------------------------
RELEVANT_CLASSES: set[str] = {
    # People & animals
    "person", "dog", "cat",
    # Indoor obstacles & furniture
    "chair", "couch", "bed", "dining table", "toilet", "bench", "potted plant",
    # Everyday tabletop / handheld objects (Demo G: table + bottle)
    "bottle", "cup", "bowl", "laptop", "cell phone", "book", "backpack",
    "handbag", "suitcase", "umbrella", "tv", "refrigerator", "oven", "sink",
    # Outdoor / street hazards
    "bicycle", "motorcycle", "car", "bus", "truck", "traffic light",
    "stop sign", "fire hydrant", "parking meter",
}


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class Detection:
    """Single detected object with spatial metadata."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    zone: str                        # "left" | "center" | "right"
    distance: str                    # "near" | "medium" | "far"
    height_ratio: float              # bbox_h / frame_h
    area_ratio: float                # bbox_area / frame_area
    is_relevant: bool


@dataclass
class FrameDetections:
    """All detections for one frame."""

    detections: list[Detection] = field(default_factory=list)
    relevant: list[Detection] = field(default_factory=list)
    inference_ms: float = 0.0


@dataclass
class VisionConfig:
    """Tuneable YOLOv8n settings."""

    model_path: str = "yolov8n.pt"
    conf_threshold: float = 0.35
    imgsz: int = 416                 # Faster CPU inference than 640
    near_ratio: float = 0.50         # >= 50% of frame height → near
    medium_ratio: float = 0.15       # >= 15% of frame height → medium


# ---------------------------------------------------------------------------
# Spatial Classification Helpers
# ---------------------------------------------------------------------------
def classify_zone(x1: int, x2: int, frame_width: int) -> str:
    """Return 'left', 'center', or 'right' based on horizontal bbox center."""
    if frame_width <= 0:
        return "center"
    cx = (x1 + x2) / 2.0
    if cx < frame_width / 3.0:
        return "left"
    if cx <= 2.0 * frame_width / 3.0:
        return "center"
    return "right"


def estimate_distance(
    y1: int,
    y2: int,
    frame_height: int,
    near_ratio: float = 0.50,
    medium_ratio: float = 0.22,
) -> tuple[str, float]:
    """Estimate coarse distance ('near', 'medium', 'far') from bbox height ratio."""
    if frame_height <= 0:
        return "far", 0.0
    h_ratio = max(0.0, (y2 - y1) / float(frame_height))
    if h_ratio >= near_ratio:
        return "near", h_ratio
    if h_ratio >= medium_ratio:
        return "medium", h_ratio
    return "far", h_ratio


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
class VisionDetector:
    """Pretrained YOLOv8n wrapper producing spatial Detection objects."""

    def __init__(self, config: VisionConfig | None = None):
        self.config = config or VisionConfig()
        model_file = Path(self.config.model_path)
        if not model_file.exists():
            print(f"[Vision] Model '{model_file}' not found locally; Ultralytics will download it.")
        self._model = YOLO(str(model_file))

    def detect(self, frame: np.ndarray) -> FrameDetections:
        """Run YOLOv8n on a BGR frame and return structured FrameDetections."""
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        results = self._model.predict(
            source=frame,
            conf=self.config.conf_threshold,
            imgsz=self.config.imgsz,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        detections: list[Detection] = []
        frame_area = float(max(1, w * h))

        if results:
            result = results[0]
            names = result.names
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = str(names.get(cls_id, cls_id))
                conf = float(box.conf[0])
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())

                zone = classify_zone(x1, x2, w)
                distance, h_ratio = estimate_distance(
                    y1,
                    y2,
                    h,
                    near_ratio=self.config.near_ratio,
                    medium_ratio=self.config.medium_ratio,
                )
                area_ratio = max(0, (x2 - x1) * (y2 - y1)) / frame_area
                relevant = label in RELEVANT_CLASSES

                detections.append(
                    Detection(
                        label=label,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        zone=zone,
                        distance=distance,
                        height_ratio=h_ratio,
                        area_ratio=area_ratio,
                        is_relevant=relevant,
                    )
                )

        relevant_list = [d for d in detections if d.is_relevant]
        return FrameDetections(
            detections=detections,
            relevant=relevant_list,
            inference_ms=inference_ms,
        )


# ---------------------------------------------------------------------------
# HUD Drawing
# ---------------------------------------------------------------------------
def _box_color(det: Detection) -> tuple[int, int, int]:
    """BGR color: red for close center hazard, orange for medium center, green otherwise."""
    if det.zone == "center" and det.distance == "near":
        return (0, 0, 255)
    if det.zone == "center" and det.distance == "medium":
        return (0, 165, 255)
    return (0, 220, 0)


def draw_detections(
    frame: np.ndarray,
    frame_dets: FrameDetections,
    show_all: bool = False,
) -> np.ndarray:
    """Draw bounding boxes and spatial tags onto a frame copy."""
    display = frame.copy()
    items = frame_dets.detections if show_all else frame_dets.relevant

    for det in items:
        x1, y1, x2, y2 = det.bbox
        color = _box_color(det)
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

        tag = f"{det.label} {det.confidence:.2f} | {det.zone} | {det.distance}"
        text_y = max(20, y1 - 8)
        cv2.putText(
            display,
            tag,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    info = f"YOLO: {frame_dets.inference_ms:.0f}ms | Relevant: {len(frame_dets.relevant)}"
    cv2.putText(
        display,
        info,
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2,
    )
    return display


# ---------------------------------------------------------------------------
# Standalone Runner
# ---------------------------------------------------------------------------
def run_vision(source: int | str = 0):
    """Run live camera + YOLOv8n detection HUD."""
    cam = CameraSource(source, CameraConfig())
    if not cam.open():
        sys.exit(1)

    detector = VisionDetector()

    print("\n[MargDarshak Vision — Stage 2]")
    print("  q / Esc / X → quit  |  p → pause/resume\n")

    stop_requested = False

    def _on_sigint(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True

    prev_handler = signal.signal(signal.SIGINT, _on_sigint)

    window_name = "MargDarshak — Vision (Stage 2)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while not stop_requested:
            ret, frame = cam.read()
            if not ret or frame is None:
                print("[Vision] No frame received — exiting.")
                break

            fps = cam.tick_fps()
            frame_dets = detector.detect(frame)

            display = draw_hud(frame, fps, cam.is_paused)
            display = draw_detections(display, frame_dets)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("[Vision] Quit requested.")
                break
            elif key == ord("p"):
                cam.toggle_pause()

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("[Vision] Window closed.")
                break

    except KeyboardInterrupt:
        print("\n[Vision] Interrupted.")
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        cam.release()
        cv2.destroyAllWindows()
        print("[Vision] Released.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        try:
            src: int | str = int(arg)
        except ValueError:
            src = arg
    else:
        src = 0
    run_vision(source=src)
