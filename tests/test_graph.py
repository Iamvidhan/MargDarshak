from copy import deepcopy
from math import dist

import pytest

from building_ingestion.errors import NavigationError
from building_ingestion.geometry import clear_segment, segment_pixels
from building_ingestion.pipeline import ingest_building
from building_ingestion.schemas import NavigationEdge
from building_ingestion.storage import load_building, save_building
from building_ingestion.validation import build_validated_graph, validate_graph


def test_graph_round_trip_and_isolation(fixtures, obstacle_options, tmp_path):
    building = ingest_building(
        fixtures / "obstacle_floor.png", "obstacle",
        fixtures / "obstacle_floor.corrections.json", obstacle_options,
    )
    assert validate_graph(building).weak_components_by_floor == {"f1": 2}
    assert any(warning.code == "ISOLATED_ROOM" and "399" in warning.message
               for warning in building.extraction_warnings)
    output = tmp_path / "building.json"
    save_building(building, output)
    assert load_building(output) == building

    context = build_validated_graph(building)
    floor = context.wall_masks["f1"]
    assert all(
        not floor[y, x]
        for first, second, data in context.graph.edges(data=True)
        for x, y in segment_pixels(
            context.graph.nodes[first]["record"].point, context.graph.nodes[second]["record"].point,
        )
    )


def test_naive_horizontal_edge_through_wall_is_invalid(fixtures, obstacle_options):
    building = ingest_building(
        fixtures / "obstacle_floor.png", "obstacle",
        fixtures / "obstacle_floor.corrections.json", obstacle_options,
    )
    first = next(node for node in building.navigation_nodes if node.point == (160, 112))
    second = next(node for node in building.navigation_nodes if node.point == (320, 112))
    length = dist(first.point, second.point)
    building.navigation_edges.append(NavigationEdge(
        source=first.node_id, target=second.node_id, floor_id="f1", type="corridor", cost=length,
        pixel_length=length, provenance="derived", review_status="reviewed",
    ))
    with pytest.raises(NavigationError) as raised:
        validate_graph(building)
    assert raised.value.detail.code == "INVALID_GRAPH"
    assert "blocked" in raised.value.detail.issues[0]


def test_duplicate_nodes_and_missing_portal_arcs_are_rejected(fixtures, simple_options):
    building = ingest_building(fixtures / "simple_floor.png", "simple",
                               fixtures / "simple_floor.corrections.json", simple_options)
    duplicate = deepcopy(building)
    duplicate.navigation_nodes.append(duplicate.navigation_nodes[0])
    with pytest.raises(NavigationError) as raised:
        validate_graph(duplicate)
    assert "Duplicate node_id" in raised.value.detail.issues[0]

    building.navigation_edges = [edge for edge in building.navigation_edges if edge.portal_id != "door-101"]
    with pytest.raises(NavigationError) as raised:
        validate_graph(building)
    assert "Missing directed edge" in raised.value.detail.issues[0]


def test_diagonal_corner_blocked_by_either_side():
    import numpy as np
    mask = np.ones((3, 3), bool)
    mask[0, 1] = False
    assert not clear_segment(mask, (0, 0), (1, 1))
    assert not clear_segment(mask, (1, 1), (0, 0))


def test_one_way_door_blocks_reverse_route(fixtures, simple_options):
    from building_ingestion import find_route
    from building_ingestion.corrections import load_corrections

    correction = load_corrections(fixtures / "simple_floor.corrections.json")
    correction.floors[0].portals[0].traversal.direction = "forward"
    building = ingest_building(fixtures / "simple_floor.png", "simple", correction, simple_options)
    assert validate_graph(building).strong_components == 2
    assert find_route(building, "101", "EXIT").cost > 0
    with pytest.raises(NavigationError, match="NO_ROUTE"):
        find_route(building, "EXIT", "101")
