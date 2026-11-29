import asyncio
import json
from math import dist

import pytest

from building_ingestion import export_building_graph, find_route, ingest_building
from building_ingestion.cli import main
from building_ingestion.corrections import load_corrections
from building_ingestion.http import create_navigation_router


@pytest.fixture
def building(fixtures, simple_options):
    return ingest_building(fixtures / "simple_floor.png", "export",
                           fixtures / "simple_floor.corrections.json", simple_options)


def test_exact_contract_and_route_unchanged(building):
    route = find_route(building, "101", "EXIT")
    before = building.model_dump()
    payload = export_building_graph(building)
    assert set(payload) == {"building", "version", "floors"}
    assert (payload["building"], payload["version"]) == (building.name, building.schema_version)
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert building.model_dump() == before
    assert find_route(building, "101", "EXIT") == route
    floor, = payload["floors"]
    assert set(floor) == {"floor", "nodes", "connections", "node_distances_m"}
    assert floor["floor"] == 1
    assert floor["node_distances_m"] == {}
    originals = {node.node_id: node for node in building.navigation_nodes}
    nodes = {node["id"]: node for node in floor["nodes"]}
    assert len(floor["nodes"]) == len(originals)
    assert nodes.keys() == originals.keys()
    for key, node in nodes.items():
        assert set(node) == {"id", "type", "name", "x", "y"}
        assert (node["x"], node["y"]) == originals[key].point
    for region in building.regions:
        if region.label:
            anchor = nodes[region.access_node_id]
            assert anchor["name"] == region.label
            assert anchor["type"] == ("exit" if region.label == "EXIT" else "room")
    assert {"waypoint", "corridor"} <= {node["type"] for node in nodes.values()}
    assert floor["connections"] == [[e.source, e.target, e.cost] for e in building.navigation_edges]
    assert all(a in nodes and b in nodes for a, b, _ in floor["connections"])


def test_scale_uses_geometry_instead_of_routing_cost(building):
    building.floors[0].metres_per_pixel = 0.25
    edge = building.navigation_edges[0]
    edge.cost += 100
    floor = export_building_graph(building)["floors"][0]
    nodes = {n.node_id: n.point for n in building.navigation_nodes}
    assert floor["connections"][0] == [edge.source, edge.target, edge.cost]
    assert len(floor["node_distances_m"]) == len(floor["connections"])
    for source, target, _ in floor["connections"]:
        key = source.replace("-", "%2D") + "-" + target.replace("-", "%2D")
        assert floor["node_distances_m"][key] == pytest.approx(dist(nodes[source], nodes[target]) * 0.25)


def test_floor_grouping_restricted_edges_and_vertical_records(fixtures, simple_options):
    corrections = load_corrections(fixtures / "multi_floor.corrections.json")
    corrections.floors[0].portals[0].traversal.direction = "forward"
    corrections.floors[0].portals[1].traversal.available = False
    building = ingest_building([fixtures / "floor_1.png", fixtures / "floor_2.png"],
                               "multi", corrections, simple_options)
    before = building.model_dump()
    assert any(e.type == "vertical" for e in building.navigation_edges)
    floors = export_building_graph(building)["floors"]
    assert [floor["floor"] for floor in floors] == [1, 2]
    for record, floor in zip(building.floors, floors):
        ids = {node.node_id for node in building.navigation_nodes if node.floor_id == record.floor_id}
        assert ids == {node["id"] for node in floor["nodes"]}
        assert {"stairs", "lift"} <= {node["type"] for node in floor["nodes"]}
        assert floor["connections"] == [
            [e.source, e.target, e.cost] for e in building.navigation_edges if e.floor_id == record.floor_id
        ]
        assert all(a in ids and b in ids for a, b, _ in floor["connections"])
    edge, = [e for e in building.navigation_edges if e.portal_id == "door-110"]
    assert [edge.target, edge.source, edge.cost] not in floors[0]["connections"]
    assert not any(e.portal_id == "door-stairs-1" for e in building.navigation_edges)
    assert building.model_dump() == before


def test_cli_export_uses_separate_file(building, tmp_path):
    from building_ingestion import save_building

    source, target = tmp_path / "building.json", tmp_path / "graph.json"
    save_building(building, source)
    assert main(["export-graph", "--building", str(source), "--output", str(target)]) == 0
    assert json.loads(target.read_text()) == export_building_graph(building)
    before = source.read_bytes()
    assert main(["export-graph", "--building", str(source), "--output", str(source)]) == 2
    assert source.read_bytes() == before


def test_http_returns_direct_json(building, monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    # Exercise the ASGI response without depending on the test host thread scheduler.
    async def run_inline(function, *args):
        return function(*args)

    monkeypatch.setattr("building_ingestion.http.to_thread", run_inline)

    app = fastapi.FastAPI()
    app.include_router(create_navigation_router({building.building_id: building}.get))

    async def check():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/navigation/buildings/export/graph")
            assert response.status_code == 200
            assert response.headers["content-type"] == "application/json"
            assert response.json() == export_building_graph(building)
            missing = await client.get("/api/navigation/buildings/missing/graph")
            assert missing.status_code == 404

    asyncio.run(asyncio.wait_for(check(), timeout=5))
