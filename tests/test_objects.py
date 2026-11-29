import sys

import numpy as np
import pytest

from building_ingestion import ingest_building
from building_ingestion.object_detection import Detection, Prediction, detect_objects, local_yolo
from building_ingestion.object_fusion import fuse_objects
from building_ingestion.validation import build_validated_graph


def test_tiled_coordinates_clipping_deduplication_and_stable_ids():
    image = np.zeros((128, 224, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(224)

    def provider(crop, _threshold):
        offset = int(crop[0, 0, 0])
        box = (105 - offset, 20, 120 - offset, 35)
        return [Prediction("single_door", .8, box, ((box[0], 20), (box[2], 20), (box[2], 35))),
                Prediction("person", .9, (1, 2, 3, 4))]

    def run():
        return detect_objects(image, "f1", provider, source="test", tile_size=128)

    first, = run()
    assert first == run()[0]
    assert first.label == "door" and first.box == (105, 20, 120, 35)
    assert first.polygon == [(105, 20), (120, 20), (120, 35)]
    assert first.floor_id == "f1"


def test_optional_backend_has_actionable_errors(tmp_path, monkeypatch):
    missing = tmp_path / "model.pt"
    with pytest.raises(FileNotFoundError, match="MARG_YOLO_WEIGHTS"):
        local_yolo(missing)
    missing.touch()
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(RuntimeError, match="optional yolo"):
        local_yolo(missing)


def test_room_evidence_and_obstacle_geometry_preserve_graph(fixtures, simple_options):
    building = ingest_building(fixtures / "simple_floor.png", "objects",
                               fixtures / "simple_floor.corrections.json", simple_options)
    floor = building.floors[0]
    before = building.model_dump()
    detections = [Detection(id=id, label=label, confidence=.8, box=box, floor_id="f1", source="test")
                  for id, label, box in [
                      ("small", "bed", (62, 43, 84, 63)),
                      ("large", "sofa", (55, 35, 145, 117)),
                      ("wall", "chair", (45, 40, 62, 60)),
                      ("window", "window", (100, 133, 112, 145)),
                  ]]
    report = fuse_objects(building, floor, detections, build_validated_graph(building))
    proposals = {entry["detection_id"]: entry for entry in report["proposals"]}
    assert proposals["small"]["polygon"]
    assert proposals["large"]["polygon"] is None
    assert proposals["wall"]["polygon"] is None
    assert proposals["window"]["kind"] == "evidence"
    assert any(room["type"] == "bedroom" and not room["verified"] for room in report["room_types"])
    assert building.model_dump() == before
    region = next(r for r in building.regions if r.region_id == proposals["small"]["region_id"])
    region.label = "DINING"
    conflicting = fuse_objects(building, floor, detections, build_validated_graph(building))
    assert not any(room["type"] == "bedroom" for room in conflicting["room_types"])


def test_door_requires_unique_geometric_candidate_and_windows_veto(fixtures, simple_options):
    building = ingest_building(fixtures / "simple_floor.png", "pending", options=simple_options)
    floor = building.floors[0]
    candidate = building.portals[0]
    x, y = candidate.segment[0]
    door = Detection(id="door", label="door", confidence=.9,
                     box=(x - 2, y - 2, x + 3, y + 3), floor_id="f1", source="test")
    context = build_validated_graph(building)
    proposals = fuse_objects(building, floor, [door], context)["proposals"]
    assert proposals[0]["candidate_id"] == candidate.portal_id
    window = door.model_copy(update={"id": "window", "label": "window"})
    proposals = fuse_objects(building, floor, [door, window], context)["proposals"]
    assert not any(p.get("candidate_id") for p in proposals)
    assert not any(e.type == "doorway" for e in building.navigation_edges)
