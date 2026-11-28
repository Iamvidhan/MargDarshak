import pytest

from building_ingestion import NavigationError, find_route, ingest_building
from building_ingestion.corrections import load_corrections
from building_ingestion.fixtures import _upper_scene
from building_ingestion.ocr import OCRConfig
from building_ingestion.pipeline import IngestionOptions
from building_ingestion.semantic import SemanticConfig
from building_ingestion.validation import validate_graph
from conftest import options_for


def _ingest(fixtures, corrections=None, options=None):
    # The mock is selected from the image content, without relying on call order.
    first = options_for(_upper_scene(1)).ocr_provider
    second = options_for(_upper_scene(2)).ocr_provider

    def provider(image, config):
        return first(image, config) if (image[68:94, 74:99] == 0).any() else second(image, config)

    return ingest_building(
        [fixtures / "floor_1.png", fixtures / "floor_2.png"], "two-floors",
        corrections if corrections is not None else fixtures / "multi_floor.corrections.json",
        options or IngestionOptions(
            semantic=SemanticConfig(convention="tinted_v1"), ocr=OCRConfig(), ocr_provider=provider,
        ),
    )


def test_multifloor_stairs_and_known_accessible_elevator(fixtures):
    building = _ingest(fixtures)
    report = validate_graph(building)
    assert report.weak_components == 1
    assert report.weak_components_by_floor == {"f1": 1, "f2": 1}
    normal = find_route(building, "110", "210")
    assert [p.floor_id for p in normal.floor_paths] == ["f1", "f2"]
    assert normal.floor_transitions[0].type == "stairs"
    stairs = next(step for step in normal.steps if step.action == "take_stairs")
    assert stairs.target_floor_id == "f2" and "Main staircase" in stairs.instruction

    elevator = find_route(building, "210", "110", {"avoid_stairs": True, "wheelchair_accessible": True})
    assert elevator.floor_transitions[0].connection_id == "main-lift"
    assert elevator.floor_transitions[0].from_floor_id == "f2"
    step = next(step for step in elevator.steps if step.action == "take_elevator")
    assert step.target_floor_id == "f1" and "Main lift" in step.instruction


def test_no_guessed_vertical_and_one_way_link(fixtures):
    correction = load_corrections(fixtures / "multi_floor.corrections.json")
    stairs = correction.vertical_connections[0]
    correction.vertical_connections = []
    disconnected = _ingest(fixtures, correction)
    assert validate_graph(disconnected).weak_components == 2
    with pytest.raises(NavigationError, match="NO_ROUTE"):
        find_route(disconnected, "110", "210")

    correction.vertical_connections = [stairs]
    stairs.traversal.direction = "forward"
    one_way = _ingest(fixtures, correction)
    assert find_route(one_way, "110", "210").floor_transitions[0].to_floor_id == "f2"
    with pytest.raises(NavigationError, match="NO_ROUTE"):
        find_route(one_way, "210", "110")
    with pytest.raises(NavigationError, match="NO_ROUTE"):
        find_route(one_way, "110", "210", {"avoid_stairs": True})


def test_vertical_edges_must_agree_with_reviewed_landing_records(fixtures):
    correction = load_corrections(fixtures / "multi_floor.corrections.json")
    building = _ingest(fixtures, correction)
    edge = next(edge for edge in building.navigation_edges if edge.type == "vertical")
    edge.cost += 1
    with pytest.raises(NavigationError) as raised:
        validate_graph(building)
    assert "disagrees" in raised.value.detail.issues[0]

    correction.vertical_connections[0].landing_node_ids = ("f1-stairs", "f2-lift")
    with pytest.raises(NavigationError) as raised:
        _ingest(fixtures, correction)
    assert "matching landing nodes" in raised.value.detail.issues[0]
