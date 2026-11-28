from math import dist

import networkx as nx
import pytest

from building_ingestion import NavigationError, find_route, ingest_building
from building_ingestion.corrections import load_corrections
from building_ingestion.validation import build_validated_graph


@pytest.fixture(scope="module")
def simple_building(fixtures):
    from conftest import options_for
    from building_ingestion.fixtures import SIMPLE

    return ingest_building(fixtures / "simple_floor.png", "demo",
                           fixtures / "simple_floor.corrections.json", options_for(SIMPLE))


def test_corridor_route_reaches_target_and_l_shape_turns(simple_building):
    straight = find_route(simple_building, "101", "102")
    corner = find_route(simple_building, "101", "exit")
    assert straight.floor_paths[0].floor_id == "f1"
    assert straight.steps[0].action == "proceed"
    assert straight.steps[-1].instruction == "You have arrived at 102."
    assert {"turn_left", "turn_right"} <= {step.action for step in corner.steps}
    assert len(corner.node_path) > len(straight.node_path)
    assert corner.steps[-1].instruction == "You have arrived at EXIT."
    assert all("metres" not in step.instruction for step in corner.steps)


def test_same_room_ids_alias_and_ambiguous_labels(simple_building):
    building = simple_building.model_copy(deep=True)
    start, other = building.regions[:2]
    start.aliases = ["Annex  room"]
    same = find_route(building, start.region_id, "ANNEX ROOM")
    assert len(same.node_path) == 1 and same.cost == 0
    assert same.steps[0].action == "arrive"
    other.label = start.label
    with pytest.raises(NavigationError) as raised:
        find_route(building, "101", "EXIT")
    assert raised.value.detail.code == "AMBIGUOUS_LOCATION"
    assert raised.value.detail.candidate_ids == sorted([start.region_id, other.region_id])
    with pytest.raises(NavigationError, match="UNKNOWN_LOCATION"):
        find_route(building, "", "EXIT")


def test_obstacle_uses_shortest_valid_detour_and_isolated_room_is_unreachable(fixtures, obstacle_options):
    building = ingest_building(fixtures / "obstacle_floor.png", "obstacle",
                               fixtures / "obstacle_floor.corrections.json", obstacle_options)
    route = find_route(building, "301", "302")
    graph = build_validated_graph(building).graph
    points = route.floor_paths[0].points
    assert min(y for x, y in points if 198 <= x <= 285) < 85
    assert max(y for x, y in points if 198 <= x <= 285) < 85
    assert route.cost > dist(points[0], points[-1])
    assert route.cost == pytest.approx(nx.dijkstra_path_length(
        graph, route.node_path[0], route.node_path[-1], weight="cost",
    ))
    restricted = graph.subgraph([
        node_id for node_id, data in graph.nodes(data=True)
        if not (198 <= data["record"].x <= 285 and data["record"].y < 85)
    ])
    assert route.cost < nx.dijkstra_path_length(
        restricted, route.node_path[0], route.node_path[-1], weight="cost",
    )
    with pytest.raises(NavigationError, match="NO_ROUTE"):
        find_route(building, "301", "399")


def test_removing_approved_portal_changes_routes(fixtures, simple_options):
    correction = load_corrections(fixtures / "simple_floor.corrections.json")
    correction.floors[0].portals = correction.floors[0].portals[1:]
    building = ingest_building(fixtures / "simple_floor.png", "demo", correction, simple_options)
    with pytest.raises(NavigationError, match="NO_ROUTE"):
        find_route(building, "101", "EXIT")
    assert any(portal.review_status == "candidate" for portal in building.portals)


def test_wheelchair_requires_known_accessibility(fixtures, simple_options):
    correction = load_corrections(fixtures / "simple_floor.corrections.json")
    correction.floors[0].portals[0].traversal.accessible = None
    building = ingest_building(fixtures / "simple_floor.png", "demo", correction, simple_options)
    assert find_route(building, "101", "EXIT").cost > 0
    with pytest.raises(NavigationError, match="ACCESSIBLE_ROUTE_UNAVAILABLE"):
        find_route(building, "101", "EXIT", {"wheelchair_accessible": True})
