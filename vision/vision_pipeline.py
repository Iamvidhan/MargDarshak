"""
MargDarshak - Phase 3: Vision Pipeline
Combines Object Detection + OCR → Structured Navigation Events.

Member 2 — Computer Vision & Localization Engineer

This is the main entry point for Member 3 (Mobile/Voice) to call.
"""

import time
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

from vision.detector  import ObjectDetector
from vision.ocr       import TextRecognizer
from vision.events    import NavigationEvent, EventType, EventCooldown


class VisionPipeline:
    """
    Main Computer Vision pipeline for MargDarshak.

    Usage:
        pipeline = VisionPipeline()
        events   = pipeline.process(frame)   # frame = numpy BGR image
        for event in events:
            if event.is_actionable():
                speak(event.voice_message())
    """

    def __init__(
        self,
        yolo_model:    str   = "yolov8n.pt",
        ocr_languages: List[str] = ["en"],
        cooldown_secs: float = 3.5,
    ):
        print("[MargDarshak VisionPipeline] Initializing...")
        self.detector  = ObjectDetector(model_path=yolo_model)
        self.recognizer = TextRecognizer(languages=ocr_languages)
        self.cooldown   = EventCooldown(seconds=cooldown_secs)

        # Processing rate limiter (don't run YOLO on every frame)
        self._last_vision_time: float = 0.0
        self._vision_interval:  float = 0.2   # run at ~5 FPS

        print("[MargDarshak VisionPipeline] ✓ Ready.")

    # ─────────────────────────────────────────
    # PUBLIC INTERFACE
    # ─────────────────────────────────────────

    def process(self, frame: np.ndarray) -> List[NavigationEvent]:
        """
        Process a single camera frame and return navigation events.

        Args:
            frame: BGR numpy image from camera

        Returns:
            List of NavigationEvent objects (may be empty)
        """
        now = time.time()

        # Rate limiting — skip frames to save CPU
        if now - self._last_vision_time < self._vision_interval:
            return []
        self._last_vision_time = now

        # Run detection and OCR in sequence
        detections = self.detector.detect(frame)
        ocr_results = self.recognizer.read_frame(frame)

        # Convert to events
        events = self._generate_events(detections, ocr_results, frame)

        return events

    def process_image_file(self, image_path: str) -> List[NavigationEvent]:
        """
        Process a static image file (useful for testing without a camera).

        Args:
            image_path: Path to PNG/JPG file.
        """
        try:
            import cv2
            frame = cv2.imread(image_path)
            if frame is None:
                raise FileNotFoundError(f"Cannot read: {image_path}")
        except ImportError:
            raise RuntimeError("opencv-python not installed. Run: pip install opencv-python")

        # Bypass rate limiter for static images
        self._last_vision_time = 0.0
        return self.process(frame)

    def get_full_snapshot(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Return full structured snapshot from a frame.
        Useful for integration with the navigation engine (Member 1).

        Returns dict with keys: timestamp, detections, ocr, events
        """
        detections  = self.detector.detect(frame)
        ocr_results = self.recognizer.read_frame(frame)
        events      = self._generate_events(detections, ocr_results, frame)

        return {
            "timestamp":  time.time(),
            "detections": detections,
            "ocr":        ocr_results,
            "events":     [e.to_dict() for e in events],
        }

    # ─────────────────────────────────────────
    # EVENT GENERATION LOGIC
    # ─────────────────────────────────────────

    def _generate_events(
        self,
        detections:  List[Dict[str, Any]],
        ocr_results: List[Dict[str, Any]],
        frame:       np.ndarray,
    ) -> List[NavigationEvent]:
        """
        Convert raw detections and OCR text into NavigationEvents.
        """
        events: List[NavigationEvent] = []

        # ── 1. Check for path blockage (highest priority) ──
        if self.detector.is_path_blocked(detections):
            blocking_obj = next(
                (d for d in detections
                 if d["is_obstacle"] and d["position"] == "center"),
                None
            )
            obj_name = blocking_obj["type"] if blocking_obj else "unknown"
            events.append(NavigationEvent(
                event=EventType.PATH_BLOCKED,
                confidence=blocking_obj["confidence"] if blocking_obj else 0.7,
                direction="ahead",
                extra={"object": obj_name},
            ))

        # ── 2. Person ahead ──
        for det in detections:
            if det["type"] == "person" and det["position"] == "center":
                events.append(NavigationEvent(
                    event=EventType.PERSON_AHEAD,
                    confidence=det["confidence"],
                    direction="ahead",
                    distance=det["distance"],
                ))
                break  # one event is enough

        # ── 3. Other obstacles ──
        for det in detections:
            if det["is_obstacle"] and det["type"] != "person":
                events.append(NavigationEvent(
                    event=EventType.OBSTACLE_DETECTED,
                    confidence=det["confidence"],
                    direction=det["position"],
                    distance=det["distance"],
                    label=det["type"],
                ))

        # ── 4. OCR-based events ──
        for result in ocr_results:
            category   = result["category"]
            text       = result["text"]
            confidence = result["confidence"]

            if category == "stairs":
                events.append(NavigationEvent(
                    event=EventType.STAIRS_DETECTED,
                    confidence=confidence,
                    direction="ahead",
                    label=text,
                    source="ocr",
                ))

            elif category == "lift":
                events.append(NavigationEvent(
                    event=EventType.LIFT_DETECTED,
                    confidence=confidence,
                    label=text,
                    source="ocr",
                ))

            elif category == "exit":
                events.append(NavigationEvent(
                    event=EventType.EXIT_DETECTED,
                    confidence=confidence,
                    label=text,
                    source="ocr",
                ))

            elif category == "entrance":
                events.append(NavigationEvent(
                    event=EventType.ENTRANCE_DETECTED,
                    confidence=confidence,
                    label=text,
                    source="ocr",
                ))

            elif category == "room":
                room_num = result.get("room_number")
                node_id  = f"room_{room_num}" if room_num else None
                events.append(NavigationEvent(
                    event=EventType.ROOM_DETECTED,
                    confidence=confidence,
                    label=text,
                    node_id=node_id,
                    source="ocr",
                ))

            elif category not in ("unknown",):
                events.append(NavigationEvent(
                    event=EventType.SIGN_DETECTED,
                    confidence=confidence,
                    label=text,
                    source="ocr",
                ))

        # ── 5. Apply cooldown filter ──
        events = [e for e in events if self.cooldown.allow(e)]

        return events
