import cv2
import numpy as np
import pytest
import pytesseract

from building_ingestion.errors import NavigationError
from building_ingestion.ocr import OCRConfig, extract_labels
from building_ingestion.schemas import OCRDetection


def test_ocr_provider_preserves_and_normalizes_original_text():
    detection = OCRDetection(
        text="Room   101", confidence=.9, box=(1, 1, 16, 12),
        center=(5, 7), source_engine="mock",
    )
    labels = extract_labels(np.zeros((30, 30), np.uint8), provider=lambda image, config: [detection])
    assert labels[0].text == "Room   101"
    assert labels[0].normalized_label == "room 101"


def test_missing_engine_is_an_error(monkeypatch):
    monkeypatch.setattr(pytesseract.pytesseract, "tesseract_cmd", "/nonexistent/tesseract")
    with pytest.raises(NavigationError, match="OCR_UNAVAILABLE"):
        extract_labels(np.zeros((30, 30), np.uint8))


@pytest.mark.real_ocr
def test_tesseract_reads_rendered_label(english_ocr):
    image = np.full((105, 370), 255, np.uint8)
    cv2.putText(image, "ROOM 101", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3, cv2.LINE_AA)
    labels = extract_labels(image, OCRConfig(psm=7))
    assert [label.normalized_label for label in labels] == ["room 101"]


def test_ocr_rejects_unsupported_channel_count():
    with pytest.raises(NavigationError, match="INVALID_IMAGE"):
        extract_labels(np.zeros((30, 30, 2), np.uint8))
