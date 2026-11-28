"""
MargDarshak - Phase 1: Object Detection Module
Uses YOLOv8 nano for lightweight real-time indoor navigation detection.

Member 2 — Computer Vision & Localization Engineer
"""

import numpy as np
from typing import List, Dict, Any

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARNING] ultralytics not installed. Run: pip install ultralytics")

# ─────────────────────────────────────────────
# COCO class IDs relevant to indoor navigation
# ─────────────────────────────────────────────
NAVIGATION_RELEVANT_CLASSES: Dict[int, str] = {
    0:  "person",
    56: "chair",
    57: "couch",
    58: "potted_plant",
    59: "bed",
    60: "dining_table",
    62: "tv",
    63: "laptop",
    67: "cell_phone",
    73: "book",
    74: "clock",
    76: "scissors",
    77: "teddy_bear",
    79: "toothbrush",
}

# Objects that could physically block a walkway
OBSTACLE_CLASSES: set = {0, 56, 57, 58, 59, 60, 63}

# Detection confidence threshold
DETECTION_THRESHOLD: float = 0.45

# Signs/keywords to watch for in text (used alongside OCR)
NAVIGATION_SIGNS: List[str] = [
    "stairs", "stair", "exit", "entrance", "lift", "elevator",
    "room", "reception", "washroom", "toilet", "lab", "office",
    "classroom", "emergency", "fire", "do not enter"
]


class ObjectDetector:
    """
    Real-time object detector for MargDarshak.

    Detects navigation-relevant objects (people, chairs, obstacles)
    from camera frames and estimates their position and distance.
    """

    def __init__(self, model_path: str = "yolov8n.pt"):
        """
        Initialize with a lightweight YOLO model.

        Args:
            model_path: Path to YOLO weights. 'yolov8n.pt' auto-downloads on first use.
        """
        if not YOLO_AVAILABLE:
            raise RuntimeError("ultralytics not installed. Run: pip install ultralytics")

        print("[MargDarshak Detector] Loading YOLO model...")
        self.model = YOLO(model_path)
        self.model_loaded = True
        print("[MargDarshak Detector] ✓ YOLO model ready.")

        # Cooldown tracker to avoid repeated identical events
        self._last_events: Dict[str, float] = {}
        self._cooldown_seconds: float = 3.0

    # ─────────────────────────────────────────
    # PUBLIC INTERFACE
    # ─────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect navigation-relevant objects in a single frame.

        Args:
            frame: BGR image (OpenCV format, e.g. from cv2.VideoCapture)

        Returns:
            List of detection dicts. Example:
            {
                "type": "person",
                "confidence": 0.91,
                "position": "center",   # left | center | right
                "distance": "near",     # near | medium | far
                "is_obstacle": True,
                "bbox": [x1, y1, x2, y2]
            }
        """
        results = self.model(frame, verbose=False)[0]
        detections = []

        frame_h, frame_w = frame.shape[:2]

        for box in results.boxes:
            class_id  = int(box.cls[0])
            confidence = float(box.conf[0])

            if confidence < DETECTION_THRESHOLD:
                continue
            if class_id not in NAVIGATION_RELEVANT_CLASSES:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append({
                "type":        NAVIGATION_RELEVANT_CLASSES[class_id],
                "class_id":    class_id,
                "confidence":  round(confidence, 3),
                "position":    self._horizontal_position(x1, x2, frame_w),
                "distance":    self._distance_estimate(y1, y2, frame_h),
                "is_obstacle": class_id in OBSTACLE_CLASSES,
                "bbox":        [round(x1), round(y1), round(x2), round(y2)],
            })

        return detections

    def is_path_blocked(self, detections: List[Dict[str, Any]]) -> bool:
        """
        Returns True if any obstacle is detected blocking the center path.

        Args:
            detections: Output of detect()
        """
        for det in detections:
            if (
                det["is_obstacle"]
                and det["position"] == "center"
                and det["distance"] in ("near", "medium")
            ):
                return True
        return False

    def annotate_frame(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draw bounding boxes on frame for visualization/debugging.

        Returns:
            Annotated frame (BGR)
        """
        try:
            import cv2
        except ImportError:
            return frame

        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = (0, 0, 255) if det["is_obstacle"] else (0, 200, 0)
            label = f"{det['type']} {det['confidence']:.2f} [{det['position']},{det['distance']}]"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, label, (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        return annotated

    # ─────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────

    @staticmethod
    def _horizontal_position(x1: float, x2: float, frame_w: int) -> str:
        """Classify object as left / center / right in the frame."""
        center_x = (x1 + x2) / 2
        if center_x < frame_w * 0.33:
            return "left"
        elif center_x > frame_w * 0.66:
            return "right"
        return "center"

    @staticmethod
    def _distance_estimate(y1: float, y2: float, frame_h: int) -> str:
        """
        Estimate relative distance using bounding-box height.
        Larger box → closer to camera → nearer.
        """
        box_h = y2 - y1
        ratio = box_h / frame_h
        if ratio > 0.55:
            return "near"
        elif ratio > 0.25:
            return "medium"
        return "far"
