import cv2
import numpy as np
import pytest

from building_ingestion.errors import NavigationError
from building_ingestion.preprocessing import preprocess_floorplan


@pytest.mark.parametrize("name,data", [
    ("missing.png", None), ("empty.png", b""), ("bad.jpg", b"broken"), ("bad.bmp", b"broken"),
])
def test_invalid_images(tmp_path, name, data):
    path = tmp_path / name
    if data is not None:
        path.write_bytes(data)
    with pytest.raises(NavigationError, match="INVALID_IMAGE"):
        preprocess_floorplan(path)


@pytest.mark.parametrize("inverted", [False, True])
def test_dimensions_repeatability_walls_and_gap(tmp_path, inverted):
    image = np.full((90, 120), 255, np.uint8)
    cv2.line(image, (10, 40), (46, 40), 0, 3)
    cv2.line(image, (74, 40), (110, 40), 0, 3)
    cv2.putText(image, "101", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, .65, 0, 1)
    path = tmp_path / "plan.png"
    cv2.imwrite(str(path), 255 - image if inverted else image)
    first = preprocess_floorplan(path)
    second = preprocess_floorplan(path)
    assert (first.width, first.height) == (120, 90)
    assert first.ocr_image.shape == first.ink_mask.shape == first.wall_mask.shape == image.shape
    assert np.array_equal(first.wall_mask, second.wall_mask)
    assert first.inverted == inverted
    assert first.wall_mask[40, 30] and first.wall_mask[40, 90]
    assert not first.wall_mask[40, 60]
    assert not first.wall_mask[50:, :].any()


def test_grayscale_jpeg_and_mismatched_extension(tmp_path):
    path = tmp_path / "plan.jpg"
    cv2.imwrite(str(path), np.full((24, 32), 255, np.uint8))
    result = preprocess_floorplan(path)
    assert result.source_image.shape == (24, 32, 3)
    wrong = tmp_path / "plan.png"
    wrong.write_bytes(path.read_bytes())
    with pytest.raises(NavigationError, match="contents do not match"):
        preprocess_floorplan(wrong)
