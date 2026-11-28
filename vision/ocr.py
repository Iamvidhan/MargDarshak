"""
MargDarshak - Phase 2: OCR Text Recognition Module
Reads room numbers and signs from camera frames.

Member 2 — Computer Vision & Localization Engineer
"""

import re
from typing import List, Dict, Any, Optional

try:
    import easyocr  
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("[WARNING] easyocr not installed. Run: pip install easyocr")

import numpy as np

# ─────────────────────────────────────────────
# Keywords that matter for indoor navigation
# ─────────────────────────────────────────────
NAVIGATION_KEYWORDS: List[str] = [
    "room", "hall", "lab", "office", "classroom",
    "stairs", "stair", "staircase",
    "lift", "elevator",
    "exit", "emergency exit", "fire exit",
    "entrance", "reception",
    "washroom", "restroom", "toilet", "bathroom",
    "corridor", "passage",
    "do not enter", "no entry",
]

# Room-number pattern: e.g. "101", "204", "B-12", "LG-01"
ROOM_NUMBER_PATTERN = re.compile(
    r"\b([A-Z]{0,2}[-]?\d{1,4}[A-Z]?)\b", re.IGNORECASE
)

# Minimum confidence to trust an OCR result
OCR_CONFIDENCE_THRESHOLD: float = 0.50


class TextRecognizer:
    """
    OCR engine for MargDarshak.

    Reads room numbers, stair/exit/lift signs, and other
    navigation-relevant text from camera frames.
    """

    def __init__(self, languages: Optional[List[str]] = None):
        """
        Initialize EasyOCR reader.

        Args:
            languages: List of language codes. Add 'hi' for Hindi support later.
                       Defaults to ['en'] (English).
        """
        if not EASYOCR_AVAILABLE:
            raise RuntimeError("easyocr not installed. Run: pip install easyocr")

        if languages is None:
            languages = ["en"]

        print("[MargDarshak OCR] Loading EasyOCR model (first run downloads ~200 MB)...")
        self.reader = easyocr.Reader(languages, gpu=False)
        print("[MargDarshak OCR] ✓ EasyOCR ready.")

    # ─────────────────────────────────────────
    # PUBLIC INTERFACE
    # ─────────────────────────────────────────

    def read_frame(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Extract navigation-relevant text from a camera frame.

        Args:
            frame: BGR image (OpenCV format)

        Returns:
            List of OCR result dicts. Example:
            {
                "text": "Room 204",
                "confidence": 0.95,
                "category": "room",        # room | stairs | exit | lift | sign | unknown
                "room_number": "204",      # only if category == "room"
                "bbox": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
            }
        """
        raw_results = self.reader.readtext(frame)
        parsed = []

        for (bbox, text, confidence) in raw_results:
            if confidence < OCR_CONFIDENCE_THRESHOLD:
                continue

            text_clean = text.strip()
            if not text_clean:
                continue

            category, room_number = self._classify_text(text_clean)

            # Only return navigation-useful text
            if category == "unknown" and len(text_clean) < 3:
                continue

            parsed.append({
                "text":        text_clean,
                "confidence":  round(confidence, 3),
                "category":    category,
                "room_number": room_number,
                "bbox":        bbox,
            })

        return parsed

    def read_image_file(self, image_path: str) -> List[Dict[str, Any]]:
        """
        Read text from an image file on disk (useful for testing).

        Args:
            image_path: Path to PNG/JPG file.
        """
        try:
            import cv2
            frame = cv2.imread(image_path)
            if frame is None:
                raise FileNotFoundError(f"Cannot open image: {image_path}")
            return self.read_frame(frame)
        except ImportError:
            # Fallback: use easyocr directly on file
            raw = self.reader.readtext(image_path)
            return [
                {
                    "text":        t.strip(),
                    "confidence":  round(c, 3),
                    "category":    self._classify_text(t.strip())[0],
                    "room_number": self._classify_text(t.strip())[1],
                    "bbox":        b,
                }
                for b, t, c in raw
                if c >= OCR_CONFIDENCE_THRESHOLD and t.strip()
            ]

    # ─────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────

    def _classify_text(self, text: str):
        """
        Classify OCR text into a navigation category.

        Returns:
            (category: str, room_number: Optional[str])
        """
        lower = text.lower()

        # ── Keyword checks FIRST (more specific than room-number pattern) ──

        if any(kw in lower for kw in ("stair", "stairs", "staircase")):
            return "stairs", None

        if any(kw in lower for kw in ("lift", "elevator")):
            return "lift", None

        if any(kw in lower for kw in ("exit", "emergency exit", "fire exit")):
            return "exit", None

        if "entrance" in lower:
            return "entrance", None

        if "reception" in lower:
            return "reception", None

        if any(kw in lower for kw in ("washroom", "restroom", "toilet", "bathroom", "wc")):
            return "washroom", None

        if any(kw in lower for kw in ("lab", "laboratory")):
            return "lab", None

        if "office" in lower:
            return "office", None

        if any(kw in lower for kw in ("classroom", "class")):
            return "classroom", None

        # ── Room number pattern — checked LAST so keywords always win ──
        # e.g. "Room 204" → room, "204" → room, but "LAB 3" stays as lab above
        m = ROOM_NUMBER_PATTERN.search(text)
        if m and ("room" in lower or re.fullmatch(r"\d{2,4}", text.strip())):
            return "room", m.group(1)

        return "unknown", None

    def get_best_landmark(self, ocr_results: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        From a list of OCR results, return the highest-confidence navigation landmark.

        Args:
            ocr_results: Output of read_frame()

        Returns:
            Best result dict, or None if nothing useful found.
        """
        useful = [r for r in ocr_results if r["category"] != "unknown"]
        if not useful:
            return None
        return max(useful, key=lambda r: r["confidence"])
