import argparse
import json
from pathlib import Path
import sys

from .adapters import export_building_graph
from .errors import NavigationError
from .fixtures import generate_fixtures
from .integration import route_from_request
from .pipeline import ingest_building
from .schemas import Building
from .storage import load_building, save_building
from .validation import validate_graph
from .visualization import write_graph_overlays, write_route_overlay

DEFAULT_OUTPUT = Path("navigation-output")


def _print(value, *, stream=None):
    print(json.dumps(value, indent=2, ensure_ascii=False), file=stream or sys.stdout)


def _write_json(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value.model_dump_json(indent=2) if hasattr(value, "model_dump_json") else json.dumps(value, indent=2)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def _ingest(args):
    options = json.loads(args.options.read_text(encoding="utf-8")) if args.options else {}
    if not isinstance(options, dict):
        raise NavigationError("SCHEMA_INVALID", "The ingestion options JSON must be an object.")
    if args.convention:
        semantic = options.setdefault("semantic", {})
        if not isinstance(semantic, dict):
            raise NavigationError("SCHEMA_INVALID", "The semantic options must be an object.")
        semantic["convention"] = args.convention
    if args.debug_dir:
        options["debug_directory"] = args.debug_dir
    options["require_routable"] = not args.allow_draft
    building = ingest_building(args.image, args.building_id, args.corrections, options)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_building(building, args.output)
    overlays = write_graph_overlays(building, args.debug_dir) if args.debug_dir else []
    reviewed = all(floor.extraction_status != "review_required" for floor in building.floors)
    has_portal = any(edge.type == "doorway" for edge in building.navigation_edges)
    return {
        "status": "routable" if reviewed and has_portal else "review_required",
        "building": str(args.output), "graph_overlays": [str(path) for path in overlays],
        "warnings": [warning.model_dump(mode="json") for warning in building.extraction_warnings],
    }


def _route(args):
    building = load_building(args.building)
    result = route_from_request(building, {
        "start": args.start, "destination": args.destination, "initial_heading": args.heading,
        "preferences": {"avoid_stairs": args.avoid_stairs, "wheelchair_accessible": args.wheelchair_accessible},
    })
    path = _write_json(args.output, result)
    overlay = write_route_overlay(result, building, args.overlay) if args.overlay else None
    return {
        "route": str(path), "overlay": str(overlay) if overlay else None, "cost": result.cost,
        "cost_unit": result.cost_unit, "assurance": result.assurance,
        "instructions": [step.instruction for step in result.steps],
    }


def _demo(output: Path):
    fixtures = generate_fixtures(output / "fixtures")
    cases = (
        ("simple", ["simple_floor"], "simple_floor", [("101", "EXIT", "route", {})]),
        ("obstacle", ["obstacle_floor"], "obstacle_floor", [("301", "302", "route", {})]),
        ("multi", ["floor_1", "floor_2"], "multi_floor", [
            ("110", "210", "route-stairs", {}),
            ("110", "210", "route-lift", {"wheelchair_accessible": True}),
        ]),
    )
    draft = ingest_building(
        fixtures / "simple_floor.png", "draft", options={"semantic": {"convention": "tinted_v1"}},
    )
    draft_dir = output / "draft"
    draft_dir.mkdir(parents=True, exist_ok=True)
    save_building(draft, draft_dir / "building.json")
    write_graph_overlays(draft, draft_dir)
    review = {
        "status": draft.floors[0].extraction_status,
        "building": str(draft_dir / "building.json"),
        "opening_candidates": [portal.portal_id for portal in draft.portals],
        "traversable_portals": len({edge.portal_id for edge in draft.navigation_edges if edge.portal_id}),
    }
    scenarios = {}
    for name, image_names, correction_name, requests in cases:
        directory = output / name
        directory.mkdir(parents=True, exist_ok=True)
        images = [fixtures / f"{image}.png" for image in image_names]
        building = ingest_building(
            images, name, fixtures / f"{correction_name}.corrections.json",
            {
                "semantic": {"convention": "tinted_v1"}, "debug_directory": directory / "debug",
                "require_routable": True,
            },
        )
        building_path = directory / "building.json"
        save_building(building, building_path)
        building = load_building(building_path)
        report = validate_graph(building)
        _write_json(directory / "validation.json", report)
        write_graph_overlays(building, directory / "debug")
        routes = []
        for start, destination, filename, preferences in requests:
            route = route_from_request(building, {
                "start": start, "destination": destination, "preferences": preferences,
            })
            _write_json(directory / f"{filename}.json", route)
            write_route_overlay(route, building, directory / f"{filename}.png")
            routes.append({
                "start": start, "destination": destination, "cost": route.cost, "assurance": route.assurance,
                "transitions": [item.model_dump(mode="json") for item in route.floor_transitions],
                "instructions": [step.instruction for step in route.steps],
            })
        scenarios[name] = {"building": str(building_path), "routes": routes}
    summary = {"status": "routable", "ocr": "tesseract", "draft": review, "scenarios": scenarios}
    _write_json(output / "summary.json", summary)
    return summary


def _parser():
    parser = argparse.ArgumentParser(description="Ingest, validate and route on a MargDarshak floor plan.")
    commands = parser.add_subparsers(dest="command", required=True)
    fixtures = commands.add_parser("generate-fixtures", help="render reproducible plans and correction files")
    fixtures.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "fixtures")

    ingest = commands.add_parser("ingest", help="run image preprocessing, OCR, semantic extraction and graph validation")
    ingest.add_argument("--image", type=Path, action="append", required=True, help="repeat for each floor in order")
    ingest.add_argument("--building-id", required=True)
    ingest.add_argument("--corrections", type=Path)
    ingest.add_argument("--options", type=Path, help="JSON ingestion options")
    ingest.add_argument("--convention", choices=["unclassified", "tinted_v1"])
    ingest.add_argument("--allow-draft", action="store_true", help="write a partial review artifact when needed")
    ingest.add_argument("--debug-dir", type=Path)
    ingest.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "building.json")

    validate = commands.add_parser("validate", help="rebuild and validate the saved directed graph")
    validate.add_argument("--building", type=Path, required=True)

    route = commands.add_parser("route", help="use room names, aliases or stable IDs")
    route.add_argument("--building", type=Path, required=True)
    route.add_argument("--from", dest="start", required=True)
    route.add_argument("--to", dest="destination", required=True)
    route.add_argument("--heading", type=float, help="initial heading in degrees, east=0, south=90")
    route.add_argument("--avoid-stairs", action="store_true")
    route.add_argument("--wheelchair-accessible", action="store_true")
    route.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "route.json")
    route.add_argument("--overlay", type=Path)

    export = commands.add_parser("export-graph", help="export the frontend and voice graph JSON")
    export.add_argument("--building", type=Path, required=True)
    export.add_argument("--output", type=Path)

    demo = commands.add_parser("demo", help="run all fixtures with real Tesseract including two-floor routes")
    demo.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "demo")
    schema = commands.add_parser("schema", help="print the building JSON Schema")
    schema.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "generate-fixtures":
            result = {"fixtures": str(generate_fixtures(args.output_dir))}
        elif args.command == "ingest":
            result = _ingest(args)
        elif args.command == "validate":
            result = validate_graph(load_building(args.building)).model_dump(mode="json")
        elif args.command == "route":
            result = _route(args)
        elif args.command == "export-graph":
            if args.output and (
                args.output.resolve() == args.building.resolve()
                or (args.output.exists() and args.building.exists() and args.output.samefile(args.building))
            ):
                raise NavigationError("SCHEMA_INVALID", "Choose a separate graph export path.")
            payload = export_building_graph(load_building(args.building))
            result = {"graph": str(_write_json(args.output, payload))} if args.output else payload
        elif args.command == "demo":
            result = _demo(args.output_dir)
        else:
            schema = Building.model_json_schema()
            result = {"schema": str(_write_json(args.output, schema))} if args.output else schema
    except NavigationError as exc:
        _print({"error": exc.detail.model_dump(mode="json")}, stream=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        error = NavigationError("SCHEMA_INVALID", str(exc))
        _print({"error": error.detail.model_dump(mode="json")}, stream=sys.stderr)
        return 2
    _print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
