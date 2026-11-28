import json

import cv2
import numpy as np
import pytest

from building_ingestion import (
    NavigationError, find_route, generate_instructions, ingest_building, load_building,
    save_building, validate_graph,
)
from building_ingestion.cli import main
from building_ingestion.corrections import load_corrections
from building_ingestion.fixtures import SIMPLE, render_scene
from building_ingestion.geometry import segment_pixels
from building_ingestion.integration import route_from_request
from building_ingestion.validation import build_validated_graph
from building_ingestion.visualization import ROUTE_COLOR, write_route_overlay


@pytest.mark.real_ocr
def test_real_image_to_reloaded_route_and_overlay(tmp_path, fixtures, english_ocr):
    image = tmp_path / "plan.png"
    image.write_bytes((fixtures / "simple_floor.png").read_bytes())
    building = ingest_building(
        image, "real-ocr", fixtures / "simple_floor.corrections.json",
        {"semantic": {"convention": "tinted_v1"}, "require_routable": True,
         "debug_directory": tmp_path / "debug", "created_at": "2026-11-27T12:00:00Z"},
    )
    labels = [
        observation.detection.text for observation in building.floors[0].label_observations
        if observation.status == "contained" and observation.detection.source_engine == "tesseract"
    ]
    assert set(labels) == {"101", "102", "EXIT"}
    assert {region.label_source for region in building.regions if region.label} == {"image"}
    assert {region.geometry_source for region in building.regions} == {"image"}
    assert all(item.source == "correction" for item in building.portals)
    assert (tmp_path / "debug" / "f1-free.png").exists()
    saved = tmp_path / "building.json"
    save_building(building, saved)
    reloaded = load_building(saved)
    assert validate_graph(reloaded).weak_components_by_floor == {"f1": 1}
    route = route_from_request(reloaded, {"start": "101", "destination": "exit"})
    assert route.steps == generate_instructions(route, reloaded)
    assert route.assurance == "reviewed"
    assert route.steps[-1].instruction == "You have arrived at EXIT."
    assert route.cost > 0

    walls = build_validated_graph(reloaded).wall_masks["f1"]
    source = cv2.imread(str(image))
    for start, end in zip(route.floor_paths[0].points, route.floor_paths[0].points[1:]):
        for x, y in segment_pixels(start, end):
            assert not walls[y, x]
            assert tuple(source[y, x]) != (15, 15, 15)
    path = write_route_overlay(route, reloaded, tmp_path / "route.png")
    with pytest.raises(NavigationError, match="INVALID_IMAGE"):
        write_route_overlay(route, reloaded, tmp_path / "route.unsupported")
    overlay = cv2.imread(str(path))
    assert overlay.shape == source.shape
    assert np.count_nonzero(np.all(overlay == ROUTE_COLOR, axis=2)) > 100
    image.unlink()
    assert find_route(load_building(saved), "101", "EXIT") == route


def test_sealing_image_prevents_approved_route(fixtures, simple_options, tmp_path):
    image = tmp_path / "sealed.png"
    render_scene(SIMPLE, image, sealed=frozenset({"door-101"}))
    corrections = load_corrections(fixtures / "simple_floor.corrections.json")
    with pytest.raises(NavigationError, match="crosses a wall"):
        ingest_building(image, "sealed", corrections, simple_options)
    corrections.floors[0].portals.pop(0)
    building = ingest_building(image, "sealed", corrections, simple_options)
    with pytest.raises(NavigationError, match="NO_ROUTE"):
        find_route(building, "101", "EXIT")


def test_unreviewed_cli_and_structured_request_errors(fixtures, simple_options, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("building_ingestion.ocr._tesseract", simple_options.ocr_provider)
    output = tmp_path / "draft.json"
    args = [
        "ingest", "--image", str(fixtures / "simple_floor.png"), "--building-id", "draft",
        "--convention", "tinted_v1", "--output", str(output),
    ]
    assert main(args) == 2
    error = json.loads(capsys.readouterr().err)
    assert error["error"]["code"] == "EXTRACTION_REVIEW_REQUIRED" and not output.exists()
    assert main([*args, "--allow-draft"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "review_required"
    with pytest.raises(NavigationError) as raised:
        route_from_request(load_building(output), {"destination": "EXIT"})
    assert raised.value.detail.code == "SCHEMA_INVALID"
    assert raised.value.detail.issues == ["start Field required"]
