"""
MargDarshak - On-Device Engine (No Server Version)
Everything runs ON THE ANDROID PHONE. No WiFi, no backend needed.

Architecture:
  Android Phone
    ├── CameraX → frames → ONNX Runtime (YOLO) → obstacles
    ├── ML Kit  → OCR → room signs
    ├── SensorManager → IMU → movement
    ├── SpeechRecognizer → destination
    ├── A* (Kotlin) → route
    └── TextToSpeech → voice guidance

This Python file is for PC testing only.
The real on-device version is Kotlin (see: android_integration.md)
"""

# This file replaces api.py + engine.py for on-device mode.
# On Android, Member 3 implements the same logic in Kotlin.
# This Python version lets you test the logic on PC first.

import json
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine import MargDarshakEngine  # reuses all your existing code

GRAPH_PATH = os.path.join(os.path.dirname(__file__), "navigation", "building_graph.json")


class OnDeviceEngine(MargDarshakEngine):
    """
    Same as MargDarshakEngine but designed for direct on-device use.
    No HTTP, no server — Member 3 calls this directly from Kotlin
    via Chaquopy OR reimplements the same logic natively.
    """

    def process_frame_bytes(self, jpeg_bytes: bytes) -> dict:
        """
        Accept raw JPEG bytes from Android CameraX directly.
        No HTTP multipart — just raw bytes in memory.
        """
        import cv2
        nparr = np.frombuffer(jpeg_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return self.process_frame(frame)
