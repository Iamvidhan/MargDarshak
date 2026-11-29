"""Local-only dashboard host for the existing navigation API."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import networkx as nx
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from building_ingestion import NavigationError, ingest_building, route_from_request
from building_ingestion.corrections import load_corrections
from building_ingestion.fixtures import generate_fixtures
from building_ingestion.http import create_navigation_router
from building_ingestion.validation import build_validated_graph

app = FastAPI(title="MargDarshak developer testing")
workspace = TemporaryDirectory(prefix="margdarshak-testing-", ignore_cleanup_errors=True)
root = Path(workspace.name)
workers = ThreadPoolExecutor(max_workers=1)
jobs = {}
buildings = {}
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
    jobs[key] = {"status": "queued", "stage": "Queued", "history": ["Queued"]}

    def run():
        history = ["Queued"]

        def update(stage):
            history.append(stage)
            jobs[key] = {"status": "running", "stage": stage, "history": history.copy()}

        try:
            started = perf_counter()
            building = ingest_building(paths, key, corrections, {
                "name": name, "semantic": {"convention": convention},
                "debug_directory": paths[0].parent / "debug", "on_stage": update,
            })
            context = build_validated_graph(building)
            # Highlight nodes outside each floor's largest weak component.
            disconnected = {}
            for floor in building.floors:
                nodes = [n.node_id for n in building.navigation_nodes if n.floor_id == floor.floor_id]
                largest = max(nx.weakly_connected_components(context.graph.subgraph(nodes)), key=len, default=set())
                disconnected[floor.floor_id] = [node for node in nodes if node not in largest]
            result = _scenario_result(scenario, building) if scenario else None
            buildings[key] = building
            jobs[key] = {"status": "ready", "stage": "Complete", "history": [*history, "Complete"],
                         "building_id": key, "validation": context.report.model_dump(mode="json"),
                         "disconnected": disconnected, "scenario": result,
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
