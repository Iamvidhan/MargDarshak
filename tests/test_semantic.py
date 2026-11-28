import cv2
import numpy as np
import pytest

from building_ingestion.corrections import FloorCorrection, load_corrections
from building_ingestion.errors import NavigationError
from building_ingestion.fixtures import SIMPLE, generate_fixtures, render_scene
from building_ingestion.preprocessing import preprocess_floorplan
from building_ingestion.schemas import OCRDetection, Region
from building_ingestion.semantic import SemanticConfig, associate_labels, extract_semantic_map


def _detection(text, x, y):
    return OCRDetection(
        text=text, box=(x - 4, y - 4, 8, 8), center=(x, y),
        confidence=.9, source_engine="mock",
    )


def _region(key, x):
    return Region(
        region_id=key, floor_id="f1", type="room", source="image", geometry_source="image",
        polygon=[(x, 10), (x + 60, 10), (x + 60, 60), (x, 60)], review_status="candidate",
    )


def test_association_contains_before_nearby_and_retains_ambiguous_labels():
    regions = [_region("r1", 10), _region("r2", 60)]
    observations = associate_labels(
        [_detection("101", 55, 30), _detection("102", 65, 30), _detection("TEXT", 150, 30)],
        regions,
    )
    assert [(item.status, item.region_id) for item in observations] == [
        ("contained", "r1"), ("ambiguous", None), ("unassociated", None),
    ]
    assert observations[1].candidates == ["r1", "r2"]
    assert associate_labels([_detection("102", 65, 30)], regions, overrides={(65, 30): "r2"})[0].status == "reviewed"


def test_generic_image_yields_candidate_map_then_uses_reviewed_polygon(tmp_path):
    path = tmp_path / "outline.png"
    image = 255 * np.ones((100, 120), dtype="uint8")
    cv2.rectangle(image, (12, 12), (100, 85), 0, 4)
    cv2.imwrite(str(path), image)
    image_result = preprocess_floorplan(path)
    detection = _detection("101", 50, 40)
    draft = extract_semantic_map(image_result, [detection, _detection("STRAY", 114, 94)])
    assert len(draft.regions) == 1
    room = draft.regions[0]
    assert room.label == "101" and room.type == "unknown" and room.review_status == "candidate"
    assert not draft.walkable_mask.any()
    assert draft.floor.label_observations[1].status == "unassociated"
    correction = FloorCorrection.model_validate({
        "floor_id": "f1", "level": 1, "name": "First", "reviewed": True,
        "regions": [{"region_id": room.region_id, "type": "room", "walkable": True,
                     "label": "A101", "aliases": ["First room"]}],
        "blocked_polygons": [[(45, 25), (55, 25), (55, 32), (45, 32)]],
    })
    revised = extract_semantic_map(image_result, [detection], correction)
    assert revised.regions[0].label_source == "correction"
    assert revised.regions[0].geometry_source == "image"
    assert revised.walkable_mask[40, 50] and not revised.walkable_mask[30, 50]
    assert revised.floor.extraction_status == "reviewed"


def test_tinted_openings_are_candidates_until_reviewed_and_respect_sealed_image(tmp_path):
    generate_fixtures(tmp_path)
    config = SemanticConfig(convention="tinted_v1")
    correction = load_corrections(tmp_path / "simple_floor.corrections.json").floors[0]
    result = preprocess_floorplan(tmp_path / "simple_floor.png")
    labels = [_detection("101", 108, 83)]
    draft = extract_semantic_map(result, labels, config=config)
    assert len(draft.regions) == 4
    assert len(draft.portals) == 3
    assert all(portal.review_status == "candidate" for portal in draft.portals)
    assert not draft.walkable_mask[136, 105]
    reviewed = extract_semantic_map(result, labels, correction, config=config)
    assert len(reviewed.portals) == 3
    assert reviewed.walkable_mask[136, 105]
    assert reviewed.floor.extraction_status == "reviewed"
    render_scene(SIMPLE, tmp_path / "sealed.png", sealed=frozenset({"door-101"}))
    with pytest.raises(NavigationError, match="crosses a wall"):
        extract_semantic_map(preprocess_floorplan(tmp_path / "sealed.png"), labels, correction, config=config)
