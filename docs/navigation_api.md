# Navigation API

The pure Python entry points work in a worker, a CLI, or a web service. The repository has no web server. Voice and frontend callers can share the same serialized route contract.

```python
from building_ingestion import (
    generate_instructions, ingest_building, load_building, route_from_request,
    save_building, validate_graph,
)

building = ingest_building(
    ["navigation-output/fixtures/simple_floor.png"],
    "demo",
    corrections="navigation-output/fixtures/simple_floor.corrections.json",
    options={"semantic": {"convention": "tinted_v1"}, "require_routable": True},
)
save_building(building, "navigation-output/building.json")
building = load_building("navigation-output/building.json")
report = validate_graph(building)
route = route_from_request(building, {"start": "101", "destination": "EXIT"})
payload = route.model_dump(mode="json")
steps = generate_instructions(route, building, initial_heading=90)
```

| Entry point | Contract |
| --- | --- |
| `ingest_building(floorplan_paths, building_id, corrections=None, options=None)` | Accepts a path or ordered sequence of paths. Corrections may be a path, dictionary, or `Corrections` value. Options accept an `IngestionOptions` value or dictionary. Returns a validated `Building`, which can contain draft geometry. Set `require_routable=True` to require route-ready extraction. |
| `load_building(path)`, `save_building(building, path)` | Read and write building JSON and validate references, geometry, directions and connectivity. Save replaces the destination atomically. Its parent directory must exist. |
| `validate_graph(building)` | Returns a `GraphReport` with counts, connected components and graph warnings. |
| `find_route(building, start, destination, preferences=None)` | Returns `RouteResult` with map-relative initial instructions. Accepts a stable region ID, name or alias. Preferences are a `RoutePreferences` value or dictionary. |
| `generate_instructions(route, building, initial_heading=None)` | Regenerates a list of `RouteStep` values for a validated graph path. |
| `route_from_request(building, request)` | Accepts a `RouteRequest` value or dictionary, calls the route planner, and applies the optional heading. Use `model_dump(mode="json")` for JSON-compatible output. |

Ingestion options include nested `preprocessing`, `ocr`, `semantic` and `graph` models, optional `name`, `created_at`, `debug_directory`, and an `ocr_provider(image, config)` callable for Python tests. `created_at` defaults to current UTC. Supply a fixed timestamp when byte-for-byte reproducibility matters. Given the same input, settings, correction file, and dependency versions, segmentation, graph selection and route costs are deterministic.

## Request and response

This request runs against the miniature building in [the building schema](building_schema.md).

```json
{
  "start": "Reception",
  "destination": "102",
  "preferences": {"avoid_stairs": true, "wheelchair_accessible": true},
  "initial_heading": null
}
```

```json
{
  "building_id": "example",
  "start_id": "room-101",
  "destination_id": "room-102",
  "node_path": ["a", "b"],
  "floor_paths": [
    {"floor_id": "f1", "points": [[1, 1], [3, 1]], "node_ids": ["a", "b"],
     "metres_per_pixel": null, "distance_unit": "px"}
  ],
  "floor_transitions": [],
  "cost": 2.0,
  "cost_unit": "relative_cost",
  "warnings": [],
  "assurance": "reviewed",
  "steps": [
    {"action": "proceed", "instruction": "Proceed toward 102.", "start_node_id": "a", "end_node_id": "b",
     "floor_id": "f1", "distance": 2.0, "distance_unit": "px", "target_landmark": "102",
     "transition_type": null, "target_floor_id": null},
    {"action": "arrive", "instruction": "You have arrived at 102.", "start_node_id": "b", "end_node_id": "b",
     "floor_id": "f1", "distance": null, "distance_unit": null, "target_landmark": "102",
     "transition_type": null, "target_floor_id": null}
  ]
}
```

Lookup checks the exact stable ID first, then normalized labels and aliases. Normalization folds case and Unicode compatibility forms and collapses spaces. Ambiguous results return IDs sorted for a user-facing clarification. Same-room paths contain one node, zero relative cost and an arrival step.

A* uses zero as its heuristic because cross-floor connections and custom relative costs have no common geometric lower bound. `avoid_stairs` excludes stairs links. Wheelchair routing requires confirmed accessibility for both requested regions and each chosen edge. It can use an explicitly accessible lift.

## Voice handoff

- Read each `step.instruction` and use `action`, `target_landmark`, and `target_floor_id` for structured dialogue. Use `floor_transitions` to identify the exact stairs or elevator and its landing node IDs.
- Heading uses map degrees, clockwise from rightward east. `0` points right, `90` down, `180` left, and `270` up. Supply an initial heading only when the person's orientation is known relative to that map. Otherwise the first step gives a neutral direction or landmark. A floor transition resets heading, since the next plan may be independently oriented.
- After the initial leg, relative turns use consecutive path vectors. Turns smaller than 15° are straight, 15° through under 50° are slight, 50° through under 155° are left or right, and 155° or more is a turn-around. Instruction smoothing groups minor offsets only when a chord clears the same approved region. The route polyline keeps its original graph vertices.
- Spoken distances use measured `metres_per_pixel` when supplied. Pixel distances remain technical output. The engine plans between room access waypoints on a static map. It provides no live position, heading, or progress updates.

## Frontend handoff

Draw each `floor_paths` entry over its floor image using the source `width` and `height`. Points are integer pixels with a top-left origin. Scale x and y with the displayed image and apply the same fit offsets to the polyline. An entry is one continuous visit to a floor, so a floor ID can repeat. Use `floor_transitions` to draw landing markers and link floor views. Keep `cost` separate from physical distance and show relevant `warnings` and `assurance`. The CLI can render PNGs for inspection.

## Errors and service adapter

Catch `NavigationError` and serialize `error.detail.model_dump(mode="json")`. Its fields are `code`, `message`, `candidate_ids`, and `issues`. For example:

```json
{
  "error": {
    "code": "AMBIGUOUS_LOCATION",
    "message": "The destination 'Office' matches multiple regions.",
    "candidate_ids": ["f1:room:40:45", "f2:room:30:50"],
    "issues": []
  }
}
```

| Code | Meaning | Suggested HTTP status |
| --- | --- | --- |
| `INVALID_IMAGE` | Missing, malformed, unsupported, or mismatched image | 422 |
| `OCR_UNAVAILABLE` | Tesseract failed, timed out, or lacks the requested language | 503 |
| `EXTRACTION_REVIEW_REQUIRED` | Geometry or a region access point needs review | 422 |
| `SCHEMA_INVALID` | Invalid request, corrections, options or building JSON | 422 |
| `UNKNOWN_LOCATION` | Unknown ID, name, or alias | 404 |
| `AMBIGUOUS_LOCATION` | Multiple possible locations with candidate IDs | 409 |
| `NO_ROUTE` | No graph path under the requested constraints | 422 |
| `INVALID_GRAPH` | Graph structure or geometry is inconsistent | 422 |
| `ACCESSIBLE_ROUTE_UNAVAILABLE` | The location or an otherwise reachable path lacks confirmed accessibility | 422 |

An HTTP handler can load a building by its server-side ID, pass the request body to `route_from_request`, and return the result or the error envelope shown above. An ingestion handler can resolve uploaded image references on the server and call `ingest_building`. Keep file paths and stack traces in service logs when adapting local ingestion failures to HTTP.
