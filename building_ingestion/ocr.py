from collections import defaultdict
from collections.abc import Callable
import unicodedata

import numpy as np
import pytesseract
from pydantic import Field

from .errors import NavigationError
from .schemas import Confidence, Model, Name, OCRDetection

OCRProvider = Callable[[np.ndarray, "OCRConfig"], list[OCRDetection]]


class OCRConfig(Model):
    language: Name = "eng"
    psm: int = Field(default=11, ge=3, le=13)
    min_confidence: Confidence = 0.25
    timeout_seconds: float = Field(default=30, gt=0, le=300)


def normalize_label(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def _tesseract(image: np.ndarray, config: OCRConfig) -> list[OCRDetection]:
    try:
        data = pytesseract.image_to_data(
            image, lang=config.language, config=f"--psm {config.psm}",
            output_type=pytesseract.Output.DICT, timeout=config.timeout_seconds,
        )
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError, OSError, RuntimeError) as exc:
        raise NavigationError(
            "OCR_UNAVAILABLE",
            f"Tesseract could not perform OCR with language {config.language!r}. "
            "Check the executable, language data and timeout.",
        ) from exc

    lines = defaultdict(list)
    for index, original in enumerate(data["text"]):
        text = original.strip()
        confidence = float(data["conf"][index]) / 100
        if not text or confidence < 0:
            continue
        key = tuple(data[field][index] for field in ("page_num", "block_num", "par_num", "line_num"))
        x, y, width, height = (data[field][index] for field in ("left", "top", "width", "height"))
        if min(width, height) <= 0:
            continue
        lines[key].append((text, confidence, x, y, width, height))

    detections = []
    for words in lines.values():
        phrases = [[]]
        for word in words:
            if phrases[-1]:
                _, _, x, _, width, height = phrases[-1][-1]
                if word[2] - (x + width) > max(12, 1.5 * max(height, word[5])):
                    phrases.append([])
            phrases[-1].append(word)
        for phrase in phrases:
            original = " ".join(word[0] for word in phrase)
            confidence = sum(word[1] * len(word[0]) for word in phrase) / sum(
                len(word[0]) for word in phrase
            )
            x = min(word[2] for word in phrase)
            y = min(word[3] for word in phrase)
            right = max(word[2] + word[4] for word in phrase)
            bottom = max(word[3] + word[5] for word in phrase)
            detections.append(OCRDetection(
                text=original, confidence=confidence, box=(x, y, right - x, bottom - y),
                center=((x + right) // 2, (y + bottom) // 2), source_engine="tesseract",
            ))
    return detections


def extract_labels(
    image: np.ndarray, config: OCRConfig | None = None, *, provider: OCRProvider | None = None,
) -> list[OCRDetection]:
    config = config or OCRConfig()
    if (
        not isinstance(image, np.ndarray) or image.ndim not in (2, 3)
        or image.size == 0 or image.dtype != np.uint8
        or (image.ndim == 3 and image.shape[2] not in (3, 4))
    ):
        raise NavigationError("INVALID_IMAGE", "OCR expects a nonempty uint8 grayscale or color image.")
    height, width = image.shape[:2]
    detections = []
    for detection in (provider or _tesseract)(image, config):
        x, y, box_width, box_height = detection.box
        if x + box_width > width or y + box_height > height:
            raise NavigationError("SCHEMA_INVALID", "An OCR detection box extends outside the image.")
        if detection.confidence >= config.min_confidence and any(c.isalnum() for c in detection.text):
            detections.append(detection.model_copy(update={
                "normalized_label": normalize_label(detection.text),
            }))
    return sorted(detections, key=lambda item: (item.box[1], item.box[0], item.text))
