"""Local-only dashboard host for the existing navigation API."""

from asyncio import to_thread
from concurrent.futures import ThreadPoolExecutor
from os import getenv
from pathlib import Path
from shutil import copyfile
from math import dist
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import cv2
import networkx as nx
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from typing import Literal

from pydantic import BaseModel, Field

from building_ingestion import NavigationError, ingest_building, route_from_request
from building_ingestion.architectural import enclosure_barriers
from building_ingestion.corrections import FloorCorrection, PortalCorrection, load_corrections
from building_ingestion.geometry import pixel_is_set, segment_pixels
from building_ingestion.object_detection import detect_objects, local_yolo
from building_ingestion.object_fusion import fuse_objects
from building_ingestion.schemas import Pixel
from building_ingestion.fixtures import generate_fixtures
from building_ingestion.http import create_navigation_router
from building_ingestion.validation import build_validated_graph

app = FastAPI(title="MargDarshak developer testing")
workspace = TemporaryDirectory(prefix="margdarshak-testing-", ignore_cleanup_errors=True)
root = Path(workspace.name)
workers = ThreadPoolExecutor(max_workers=1)
jobs = {}
buildings = {}
inputs = {}
object_reports = {}
object_reviews = {}
object_baselines = {}
app.include_router(create_navigation_router(buildings.get))

# Expected outcomes are assertions about fixture routes calculated by the engine.
SCENARIOS = {
    "simple": ("Simple floor", ("simple_floor",), "simple_floor", "101", "EXIT", None),
    "obstacle": ("Obstacle avoidance", ("obstacle_floor",), "obstacle_floor", "301", "302", "detour"),
    "stairs": ("Multi-floor stairs", ("floor_1", "floor_2"), "multi_floor", "110", "210", "stairs"),
    "lift": ("Multi-floor elevator", ("floor_1", "floor_2"), "multi_floor", "110", "210", "elevator"),
    "accessible": ("Accessible navigation", ("floor_1", "floor_2"), "multi_floor", "110", "210", "elevator"),
    "invalid": ("Invalid destination", ("simple_floor",), "simple_floor", "101", "missing-room", "UNKNOWN_LOCATION"),
    "unreachable": ("Unreachable destination", ("obstacle_floor",), "obstacle_floor", "301", "399", "NO_ROUTE"),
    "review": ("Manual review required", ("simple_floor",), None, "101", "EXIT", "review"),
}


class DemoRequest(BaseModel):
    scenario: str
    name: str | None = None
    floor: int | None = None


def error(code, message, status=422, **details):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, **details}})


@app.exception_handler(NavigationError)
async def navigation_error(_request, exc):
    return JSONResponse(status_code=422, content={"error": exc.detail.model_dump(mode="json")})


@app.get("/api/testing/scenarios")
async def scenarios():
    return [{"id": key, "name": item[0]} for key, item in SCENARIOS.items()]


def _scenario_result(key, building):
    _, _, _, start, destination, expected = SCENARIOS[key]
    if expected == "review":
        passed = any(f.extraction_status == "review_required" for f in building.floors) and not any(
            e.type == "doorway" for e in building.navigation_edges
        )
        return {"passed": passed, "observed": building.floors[0].extraction_status}
    payload = {"start": start, "destination": destination, "preferences": {
        "avoid_stairs": key == "lift", "wheelchair_accessible": key == "accessible",
    }}
    started = perf_counter()
    try:
        route = route_from_request(building, payload)
    except NavigationError as exc:
        return {"passed": exc.detail.code == expected, "observed": exc.detail.code,
                "request": payload, "error": exc.detail.model_dump(mode="json")}
    if expected == "detour":
        points = [point for path in route.floor_paths for point in path.points if 198 <= point[0] <= 285]
        passed = bool(points) and all(y < 85 for _, y in points)
    elif expected in ("stairs", "elevator"):
        passed = [transition.type for transition in route.floor_transitions] == [expected]
    else:
        passed = expected is None and route.cost > 0
    return {"passed": passed, "observed": expected if passed and expected else "route returned",
            "request": payload, "route": route.model_dump(mode="json"),
            "elapsed_ms": round((perf_counter() - started) * 1000, 1)}


def begin(name, paths, corrections, convention, scenario=None):
    key = paths[0].parent.name
    inputs[key] = (paths, corrections, convention)
    jobs[key] = {"status": "queued", "stage": "Queued", "history": ["Queued"]}

    def run():
        history = ["Queued"]

        def update(stage):
            history.append(stage)
            jobs[key] = {"status": "running", "stage": stage, "history": history.copy()}

        try:
            started = perf_counter()
            building = ingest_building(paths, key, corrections, {
                "name": name, "semantic": {"convention": convention, "architectural_fallback": True},
                "debug_directory": paths[0].parent / "debug", "on_stage": update,
            })
            context = build_validated_graph(building)
            # Highlight nodes outside each floor's largest weak component.
            disconnected = {}
            wall_counts = {}
            components = {}
            for floor in building.floors:
                wall_counts[floor.floor_id] = cv2.connectedComponents(
                    context.wall_masks[floor.floor_id].astype("uint8"), connectivity=8,
                )[0] - 1
                nodes = [n.node_id for n in building.navigation_nodes if n.floor_id == floor.floor_id]
                groups = sorted(nx.weakly_connected_components(context.graph.subgraph(nodes)),
                                key=lambda group: (-len(group), min(group)))
                components[floor.floor_id] = [sorted(group) for group in groups]
                largest = groups[0] if groups else set()
                disconnected[floor.floor_id] = [node for node in nodes if node not in largest]
            result = _scenario_result(scenario, building) if scenario else None
            buildings[key] = building
            jobs[key] = {"status": "ready", "stage": "Complete", "history": [*history, "Complete"],
                         "building_id": key, "validation": context.report.model_dump(mode="json"),
                         "disconnected": disconnected, "components": components, "wall_counts": wall_counts, "scenario": result,
                         "elapsed_ms": round((perf_counter() - started) * 1000, 1)}
        except NavigationError as exc:
            jobs[key] = {"status": "failed", "stage": history[-1], "history": history,
                         "error": exc.detail.model_dump(mode="json")}
        except Exception:
            import logging
            logging.exception("Local testing ingestion failed")
            jobs[key] = {"status": "failed", "stage": history[-1], "history": history,
                         "error": {"code": "INTERNAL_ERROR", "message": "See the backend log for the failure."}}

    workers.submit(run)
    return {"job_id": key}


@app.post("/api/testing/demo", status_code=202)
async def demo(request: DemoRequest):
    item = SCENARIOS.get(request.scenario)
    if item is None:
        return error("UNKNOWN_SCENARIO", "Choose a listed demo.", 404)
    name, images, annotation, *_ = item
    directory = generate_fixtures(root / uuid4().hex)
    corrections = load_corrections(directory / f"{annotation}.corrections.json" if annotation else None)
    if len(images) == 1 and request.floor is not None:
        if corrections.floors:
            corrections.floors[0].level = request.floor
        else:
            corrections = load_corrections({"floors": [
                {"floor_id": "f1", "name": f"Floor {request.floor}", "level": request.floor}
            ]})
    return begin(request.name or name, [directory / f"{image}.png" for image in images],
                 corrections, "tinted_v1", request.scenario)


@app.post("/api/testing/upload", status_code=202)
async def upload(image: UploadFile = File(...), name: str = Form(...), floor: int = Form(...),
                 convention: str = Form("unclassified"), corrections: UploadFile | None = File(None)):
    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        return error("INVALID_IMAGE", "Upload a PNG or JPEG floor plan.")
    if convention not in {"unclassified", "tinted_v1"} or not name.strip():
        return error("SCHEMA_INVALID", "Provide a building name and a supported drawing convention.")
    data = await image.read(64_000_001)
    if len(data) > 64_000_000:
        return error("INVALID_IMAGE", "Image exceeds 64 MB.", 413)
    directory = root / uuid4().hex
    directory.mkdir()
    path = directory / f"floor{suffix}"
    path.write_bytes(data)
    if corrections is not None:
        annotation = directory / "corrections.json"
        content = await corrections.read(2_000_001)
        if len(content) > 2_000_000:
            return error("SCHEMA_INVALID", "Corrections exceed 2 MB.", 413)
        annotation.write_bytes(content)
        declared = load_corrections(annotation)
        if len(declared.floors) != 1:
            return error("SCHEMA_INVALID", "An uploaded floor requires one correction floor.")
        declared.floors[0].level = floor
    else:
        declared = load_corrections({"floors": [{"floor_id": "f1", "level": floor, "name": f"Floor {floor}"}]})
    return begin(name.strip(), [path], declared, convention)


@app.get("/api/testing/jobs/{key}")
async def job(key: str):
    return jobs.get(key) or error("UNKNOWN_JOB", "This job is unavailable.", 404)


@app.get("/api/testing/buildings/{key}")
async def internal(key: str):
    building = buildings.get(key)
    return building.model_dump(mode="json") if building else error("BUILDING_NOT_FOUND", "Load a building first.", 404)


@app.post("/api/testing/buildings/{key}/route")
async def route(key: str, payload: dict):
    building = buildings.get(key)
    if building is None:
        return error("BUILDING_NOT_FOUND", "Load a building first.", 404)
    return route_from_request(building, payload).model_dump(mode="json")


@app.get("/api/testing/buildings/{key}/images/{floor_id}/{layer}")
async def image(key: str, floor_id: str, layer: str):
    building = buildings.get(key)
    floor = next((f for f in building.floors if f.floor_id == floor_id), None) if building else None
    if floor and layer == "original":
        return FileResponse(floor.image_path)
    if floor and layer in {"ocr", "ink", "walls", "blocked", "free", "unknown"}:
        return FileResponse(root / key / "debug" / f"{floor_id}-{layer}.png")
    return error("IMAGE_NOT_FOUND", "The requested diagnostic layer is unavailable.", 404)


class DoorReview(BaseModel):
    floor_id: str
    candidate_id: str | None = None
    segment: tuple[Pixel, Pixel] | None = None


@app.get("/api/testing/buildings/{key}/corrections")
async def corrections_export(key: str):
    if key not in buildings:
        return error("BUILDING_NOT_FOUND", "Load a building first.", 404)
    return inputs[key][1].model_dump(mode="json", exclude_unset=True)


@app.post("/api/testing/buildings/{key}/doors", status_code=202)
async def review_door(key: str, request: DoorReview):
    building = buildings.get(key)
    if building is None:
        return error("BUILDING_NOT_FOUND", "Load a building first.", 404)
    floor = next((floor for floor in building.floors if floor.floor_id == request.floor_id), None)
    if floor is None or bool(request.candidate_id) == bool(request.segment):
        return error("INVALID_OPENING", "Choose a candidate or mark two endpoints on a valid floor.")
    if request.candidate_id:
        candidate = next((p for p in building.portals if p.portal_id == request.candidate_id
                          and p.floor_id == floor.floor_id and p.review_status == "candidate"), None)
        if candidate is None:
            return error("INVALID_OPENING", "The opening candidate is unavailable.")
        change = PortalCorrection(portal_id=candidate.portal_id, type="door",
                                  segment=candidate.segment, region_ids=candidate.region_ids)
    else:
        segment = request.segment
        graph = build_validated_graph(building)
        masks = {r.region_id: graph.region_masks[r.region_id] for r in building.regions
                 if r.floor_id == floor.floor_id and r.region_id in graph.region_masks}
        sides = [[region for region, mask in masks.items() if pixel_is_set(mask, point)] for point in segment]
        if any(len(side) != 1 for side in sides) or sides[0] == sides[1]:
            return error("INVALID_OPENING", "Mark one walkable point on each side of the doorway.")
        walls = graph.wall_masks[floor.floor_id]
        gap = min(161, max(31, int(min(floor.width, floor.height) * .105) | 1))
        if dist(*segment) > gap:
            return error("INVALID_OPENING", "Mark the two sides closer to the doorway.")
        barriers = enclosure_barriers(walls, gap)
        first, second = sides[0][0], sides[1][0]
        for x, y in segment_pixels(*segment):
            if walls[y, x]:
                return error("INVALID_OPENING", "Marked segment crosses a detected wall.")
            if not (masks[first][y, x] or masks[second][y, x] or barriers[y, x]):
                return error("INVALID_OPENING", "Marked segment leaves the interior or its inferred boundary.")
        change = PortalCorrection(portal_id=f"manual-{uuid4().hex}", type="door",
                                  segment=segment, region_ids=(first, second))

    corrections, target = editable_corrections(key, building, floor.floor_id)
    target.portals = [p for p in target.portals if p.portal_id != change.portal_id] + [change]
    return rebuild(key, building, corrections)


def editable_corrections(key, building, floor_id):
    corrections = inputs[key][1].model_copy(deep=True)
    if not corrections.floors:
        corrections.floors = [FloorCorrection(floor_id=f.floor_id, level=f.level, name=f.name,
                                              metres_per_pixel=f.metres_per_pixel) for f in building.floors]
    return corrections, next(f for f in corrections.floors if f.floor_id == floor_id)


def rebuild(key, building, corrections):
    paths, _, convention = inputs[key]
    directory = root / uuid4().hex
    directory.mkdir()
    new_paths = [directory / path.name for path in paths]
    for path, new_path in zip(paths, new_paths):
        copyfile(path, new_path)
    return begin(building.name, new_paths, corrections, convention)


class ObjectQuery(BaseModel):
    floor_id: str
    confidence: float = Field(default=.25, ge=.01, le=1)
    tiled: bool = True


class ObjectReview(BaseModel):
    floor_id: str
    detection_id: str
    action: Literal["approve", "reject"]


def graph_summary(key):
    validation = jobs[key]["validation"]
    return {field: validation[field] for field in ("node_count", "edge_count", "weak_components")}


@app.post("/api/testing/buildings/{key}/objects")
async def analyze_objects(key: str, query: ObjectQuery):
    building = buildings.get(key)
    floor = next((f for f in building.floors if f.floor_id == query.floor_id), None) if building else None
    if floor is None:
        return error("FLOOR_NOT_FOUND", "Select a loaded floor.", 404)
    weights = getenv("MARG_YOLO_WEIGHTS")
    if not weights:
        return error("DETECTOR_UNAVAILABLE", "Optional YOLO is disabled. Configure MARG_YOLO_WEIGHTS.", 503)

    def analyze():
        provider, device = local_yolo(weights, getenv("MARG_YOLO_DEVICE", "auto"))
        image = cv2.imread(floor.image_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None or image.shape[:2] != (floor.height, floor.width):
            raise ValueError("The source image dimensions no longer match the floor.")
        started = perf_counter()
        detections = detect_objects(image, query.floor_id, provider, source=Path(weights).name,
                                    confidence=query.confidence, tile_size=640 if query.tiled else None)
        elapsed_ms = (perf_counter() - started) * 1000
        report = fuse_objects(building, floor, detections, build_validated_graph(building))
        current = graph_summary(key)
        return {**report, "detections": [d.model_dump(mode="json") for d in detections],
                "model": Path(weights).name, "device": device, "inference_ms": round(elapsed_ms, 1),
                "opencv_graph": object_baselines.get(key, current), "current_graph": current}

    try:
        report = await to_thread(analyze)
    except (FileNotFoundError, RuntimeError, ImportError) as exc:
        return error("DETECTOR_UNAVAILABLE", str(exc), 503)
    except Exception:
        import logging
        logging.exception("Local object detection failed")
        return error("DETECTOR_FAILED", "Check the local checkpoint, device, and backend log.")
    report["reviews"] = object_reviews.get(key, {})
    object_reports[key, query.floor_id] = report
    return report


@app.post("/api/testing/buildings/{key}/objects/review")
async def review_object(key: str, request: ObjectReview):
    building = buildings.get(key)
    report = object_reports.get((key, request.floor_id))
    proposal = next((p for p in report["proposals"] if p["detection_id"] == request.detection_id), None) if report else None
    if building is None or proposal is None:
        return error("OBJECT_NOT_FOUND", "Run detection on this floor first.", 404)
    decisions = object_reviews.setdefault(key, {})
    if request.action == "reject":
        decisions[request.detection_id] = "rejected"
        return {"review": "rejected"}
    if decisions.get(request.detection_id) == "approved":
        return error("ALREADY_APPROVED", "This detection already has a correction.")
    if proposal.get("candidate_id"):
        result = await review_door(key, DoorReview(floor_id=request.floor_id, candidate_id=proposal["candidate_id"]))
    elif proposal.get("polygon"):
        corrections, floor = editable_corrections(key, building, request.floor_id)
        floor.blocked_polygons.append([tuple(point) for point in proposal["polygon"]])
        # Assignment marks the field as set for corrections export.
        floor.blocked_polygons = list(floor.blocked_polygons)
        result = rebuild(key, building, corrections)
    else:
        return error("UNVALIDATED_OBJECT", proposal["reason"])
    if isinstance(result, dict):
        job_id = result["job_id"]
        object_baselines[job_id] = report["opencv_graph"]
        object_reviews[job_id] = {**decisions, request.detection_id: "approved"}
    return result
