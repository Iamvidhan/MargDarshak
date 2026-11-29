"""Conservative enclosure and location heuristics for unclassified plans."""

import re

import cv2
import numpy as np

from .ocr import normalize_label

LOCATION = re.compile(
    r"(?:[a-z]?\d{2,4}[a-z]?|"
    r"(?:(?:main|master|guest|primary|secondary|front|rear|staff|male|female) )?"
    r"(?:room|unit|bed(?: ?room)?|bath(?: ?room)?|living(?: room)?|dining(?: room)?|"
    r"kitchen|office|meeting room|conference room|hall(?:way)?|corridor|lobby|"
    r"reception|entry|entrance|exit|foyer|pantry|closet|storage(?: room)?|laundry|"
    r"utility(?: room)?|garage|deck|veranda|balcony|patio|terrace|"
    r"restroom|washroom|toilet|wc|stairs|stairwell|elevator|lift)(?: [a-z]?\d{1,4}[a-z]?)?)"
)


def location_text(text: str) -> str | None:
    normalized = normalize_label(text).strip(" .:")
    return normalized if LOCATION.fullmatch(normalized) else None


def enclosure_barriers(walls: np.ndarray, gap_px: int) -> np.ndarray:
    """Seal collinear gaps for segmentation only, keeping the added pixels separate."""
    wall_bytes = walls.astype(np.uint8)
    thick = cv2.morphologyEx(wall_bytes, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    additions = np.zeros_like(walls)
    for shape in ((1, gap_px), (gap_px, 1)):
        closed = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, np.ones(shape, np.uint8))
        additions |= closed.astype(bool)
    return additions & ~walls
