from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import Field

from .errors import NavigationError
from .schemas import ExtractionWarning, Model

MAX_IMAGE_PIXELS = 16_000_000
IMAGE_TYPES = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}


class PreprocessingConfig(Model):
    polarity: Literal["auto", "dark_on_light", "light_on_dark"] = "auto"
    threshold: Literal["otsu", "adaptive"] = "otsu"
    minimum_wall_run: int = Field(default=18, ge=5, le=500)
    wall_max_gray: int = Field(default=112, ge=0, le=254)
    ocr_remove_wall_candidates: bool = True
    ocr_max_gray: int = Field(default=192, ge=0, le=254)


@dataclass
class PreprocessingResult:
    image_path: Path
    width: int
    height: int
    source_image: np.ndarray
    normalized_color: np.ndarray
    ocr_image: np.ndarray
    ink_mask: np.ndarray
    wall_mask: np.ndarray
    fingerprint: str
    inverted: bool
    warnings: list[ExtractionWarning]
    # Every array uses identity coordinates in the source image.
    source_transform: tuple[int, int, int, int, int, int] = (1, 0, 0, 0, 1, 0)


def preprocess_floorplan(
    image_path: str | Path, config: PreprocessingConfig | None = None,
) -> PreprocessingResult:
    config = config or PreprocessingConfig()
    path = Path(image_path)
    expected_format = IMAGE_TYPES.get(path.suffix.lower())
    if expected_format is None:
        raise NavigationError("INVALID_IMAGE", "Expected a PNG or JPEG floor plan.")

    try:
        if path.stat().st_size > 64_000_000:
            raise ValueError("image file exceeds 64 MB")
        data = path.read_bytes()
        with Image.open(BytesIO(data)) as header:
            if header.format != expected_format:
                raise ValueError("file contents do not match its extension")
            width, height = header.size
            if max(width, height) > 10_000 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError("image dimensions exceed the supported limit")
        source = cv2.imdecode(
            np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if source is None or source.shape[:2] != (height, width):
            raise ValueError("image pixels could not be decoded")
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError, cv2.error) as exc:
        raise NavigationError("INVALID_IMAGE", f"Cannot read floor plan {path.name}: {exc}") from exc

    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    inverted = config.polarity == "light_on_dark" or (
        config.polarity == "auto" and float(np.median(border)) < 110
        and float(np.percentile(gray, 80)) < 150
    )
    color = cv2.bitwise_not(source) if inverted else source.copy()
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    warnings = []
    if int(gray.max()) - int(gray.min()) < 12:
        warnings.append(ExtractionWarning(
            code="LOW_CONTRAST", message="The image contains little visible line or label contrast.",
        ))

    # Geometry uses the original intensities and never closes wall gaps.
    clean = cv2.medianBlur(gray, 3)
    if config.threshold == "adaptive":
        ink = cv2.adaptiveThreshold(
            clean, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 9,
        )
    else:
        _, ink = cv2.threshold(clean, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    dark = cv2.inRange(gray, 0, config.wall_max_gray)
    run = config.minimum_wall_run
    horizontal = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, run), np.uint8))
    vertical = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((run, 1), np.uint8))
    # Keep thick oblique marks as candidates as well. Small text strokes usually
    # disappear here, but thick typography can still require review.
    thick = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    walls = (horizontal | vertical | thick) & dark
    if config.ocr_remove_wall_candidates:
        expanded = cv2.dilate(walls, np.ones((3, 3), np.uint8)) > 0
        ocr_image = np.where((gray <= config.ocr_max_gray) & ~expanded, 0, 255).astype(np.uint8)
    else:
        ocr_image = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if not np.any(walls):
        warnings.append(ExtractionWarning(
            code="NO_WALL_CANDIDATES", message="No wall lines were detected. Review the geometry.",
        ))
    return PreprocessingResult(
        path, width, height, source, color, ocr_image, ink > 0, walls > 0,
        sha256(data).hexdigest(), inverted, warnings,
    )
