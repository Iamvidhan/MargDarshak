from pathlib import Path

import pytest
import pytesseract

from building_ingestion.fixtures import OBSTACLE, SIMPLE, generate_fixtures
from building_ingestion.pipeline import IngestionOptions
from building_ingestion.schemas import OCRDetection
from building_ingestion.semantic import SemanticConfig


@pytest.fixture(scope="session")
def fixtures(tmp_path_factory) -> Path:
    return generate_fixtures(tmp_path_factory.mktemp("floorplans"))


def options_for(scene, **kwargs):
    def ocr_provider(_image, _config):
        labels = []
        for area in scene.areas:
            if area.label_center is not None:
                x, y = area.label_center
                labels.append(OCRDetection(
                    text=area.label, box=(x - 8, y - 6, 16, 12), center=(x, y),
                    confidence=.9, source_engine="mock",
                ))
        return labels
    return IngestionOptions(semantic=SemanticConfig(convention="tinted_v1"),
                            ocr_provider=ocr_provider, **kwargs)


@pytest.fixture
def simple_options():
    return options_for(SIMPLE)


@pytest.fixture
def obstacle_options():
    return options_for(OBSTACLE)


@pytest.fixture(scope="session")
def english_ocr():
    try:
        languages = pytesseract.get_languages()
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError):
        pytest.skip("Tesseract executable is unavailable")
    if "eng" not in languages:
        pytest.skip("Tesseract English language data is unavailable")
