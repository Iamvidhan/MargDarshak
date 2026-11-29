from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest

from building_ingestion import export_building_graph, find_route, ingest_building
from building_ingestion.errors import NavigationError
from building_ingestion.geometry import segment_pixels
from building_ingestion.schemas import OCRDetection
from building_ingestion.validation import build_validated_graph

FIXTURE = Path(__file__).parent / "fixtures" / "architectural-upload.jpg"
OPTIONS = {"semantic": {"architectural_fallback": True}}


def assert_clear(building, route):
    graph = build_validated_graph(building)
    for floor in route.floor_paths:
        walls = graph.wall_masks[floor.floor_id] | graph.blocked_masks[floor.floor_id]
        assert all(not walls[y, x] for a, b in pairwise(floor.points) for x, y in segment_pixels(a, b))


@pytest.mark.real_ocr
@pytest.mark.parametrize("convention", ["unclassified", "tinted_v1"])
def test_uploaded_architectural_plan(english_ocr, convention, tmp_path):
    building = ingest_building(FIXTURE, "uploaded", options={
        "semantic": {**OPTIONS["semantic"], "convention": convention}, "debug_directory": tmp_path,
    })
    mask = cv2.imread(str(tmp_path / "f1-free.png"), cv2.IMREAD_GRAYSCALE)
    assert mask.shape == (1254, 1554)
    assert set(np.unique(mask)) == {0, 255}
    assert 0.15 < (mask > 0).mean() < 0.30
    assert not mask[[0, -1], :].any() and not mask[:, [0, -1]].any()
    assert not np.any((mask > 0) & build_validated_graph(building).wall_masks["f1"])
    assert any(w.code == "TINT_PALETTE_NOT_FOUND" for w in building.extraction_warnings) == (convention == "tinted_v1")
    floor = building.floors[0]
    assert floor.extraction_status == "review_required"
    labels = {o.detection.text: o.anchor_node_id for o in floor.label_observations if o.anchor_node_id}
    assert {"DINING", "LIVING ROOM", "BEDROOM"} <= labels.keys()
    assert not any("'" in label or '"' in label for label in labels)
    route = find_route(building, "DINING", "LIVING ROOM")
    assert route.cost > 0 and route.node_path[0] == labels["DINING"]
    assert route.node_path[-1] == labels["LIVING ROOM"]
    assert route.assurance == "review_required"
    assert_clear(building, route)
    exported = export_building_graph(building)
    assert [node["name"] for node in exported["floors"][0]["nodes"]
            if node["id"] == labels["LIVING ROOM"]] == ["LIVING ROOM"]
    assert building.portals and all(p.review_status == "candidate" for p in building.portals)
    with pytest.raises(NavigationError, match="NO_ROUTE"):
        find_route(building, "DINING", "BEDROOM")
    with pytest.raises(NavigationError, match="UNKNOWN_LOCATION"):
        find_route(building, "DINING", "missing-room")
    with pytest.raises(NavigationError, match="ACCESSIBLE_ROUTE_UNAVAILABLE"):
        find_route(building, "DINING", "LIVING ROOM", {"wheelchair_accessible": True})


def test_second_plan_only_connects_rooms_after_review(tmp_path):
    canvas = np.full((300, 460, 3), 255, np.uint8)
    dark = (0, 0, 0)
    cv2.rectangle(canvas, (30, 35), (420, 260), dark, 7)
    cv2.line(canvas, (245, 35), (245, 132), dark, 7)
    cv2.line(canvas, (245, 160), (245, 260), dark, 7)
    cv2.rectangle(canvas, (145, 110), (185, 185), dark, -1)
    path = tmp_path / "second.png"
    assert cv2.imwrite(str(path), canvas)

    def ocr(_image, _config):
        return [OCRDetection(text=text, center=(x, y), box=(x-5, y-6, 10, 12),
                             confidence=.96, source_engine="test")
                for text, x, y in [("Room 201", 90, 152), ("Hall", 208, 152),
                                   ("Office", 310, 151), ("14' × 12'", 120, 90),
                                   ("Bedroom", 443, 150)]]

    options = {**OPTIONS, "ocr_provider": ocr}
    draft = ingest_building(path, "second", options=options)
    anchors = {o.detection.text for o in draft.floors[0].label_observations if o.anchor_node_id}
    assert anchors == {"Room 201", "Hall", "Office"}
    route = find_route(draft, "Room 201", "Hall")
    assert route.cost > 118
    assert_clear(draft, route)
    with pytest.raises(NavigationError, match="NO_ROUTE"):
        find_route(draft, "Hall", "Office")
    candidate, = draft.portals
    corrections = {"floors": [{"floor_id": "f1", "level": 1, "name": "Floor 1",
                               "portals": [{"portal_id": candidate.portal_id, "type": "door"}]}]}
    confirmed = ingest_building(path, "second", corrections, options)
    assert_clear(confirmed, find_route(confirmed, "Hall", "Office"))


@pytest.mark.real_ocr
def test_real_bedroom_portal_connects_only_after_review(english_ocr):
    draft = ingest_building(FIXTURE, "review", options=OPTIONS)
    labels = {o.detection.text: o for o in draft.floors[0].label_observations if o.anchor_node_id}
    dining, bedroom = labels["DINING"], labels["BEDROOM"]
    candidate = next(p for p in draft.portals if set(p.region_ids) == {dining.region_id, bedroom.region_id})
    with pytest.raises(NavigationError, match="disconnected graph components"):
        find_route(draft, dining.anchor_node_id, bedroom.anchor_node_id)
    correction = {"floors": [{"floor_id": "f1", "level": 1, "name": "Floor 1",
                              "portals": [{"portal_id": candidate.portal_id, "type": "door"}]}]}
    approved = ingest_building(FIXTURE, "review", correction, OPTIONS)
    result = find_route(approved, "DINING", "BEDROOM")
    assert_clear(approved, result)
    assert any(e.portal_id == candidate.portal_id and (e.source, e.target) in set(pairwise(result.node_path))
               for e in approved.navigation_edges)
    assert build_validated_graph(approved).report.weak_components == 2

    # Find a short crossing between these same two rooms through solid wall ink.
    context = build_validated_graph(draft)
    left, right = (context.region_masks[key] for key in candidate.region_ids)
    wall = context.wall_masks["f1"]
    segment = next(((x, y), (u, y)) for y in range(wall.shape[0]) if left[y].any() and right[y].any()
                   for x, u in [(int(np.flatnonzero(left[y])[-1]), int(np.flatnonzero(right[y])[0]))]
                   if 0 < u - x < 140 and wall[y, x:u].any())
    correction["floors"][0]["portals"][0].update(segment=segment, region_ids=candidate.region_ids)
    with pytest.raises(NavigationError, match="crosses a wall"):
        ingest_building(FIXTURE, "review", correction, OPTIONS)
