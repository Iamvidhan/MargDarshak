# Building JSON schema 1.0

`Building` is a Pydantic model. Export the machine-readable schema with `python -m building_ingestion.cli schema --output navigation-output/building.schema.json`. Use `save_building` and `load_building` to run graph validation in addition to type checks. A saved building contains all geometry needed to reproduce the graph and calculate routes without source images or OCR. The source image is used for display.

## Fields

| Record | Fields and meaning |
| --- | --- |
| Building | `schema_version` is `"1.0"`. `building_id` is a stable identifier and `name` is a display label. `coordinate_system`, `floors`, `regions`, `portals`, `navigation_nodes`, `navigation_edges`, `vertical_connections`, `extraction_warnings`, and `metadata` hold the records below. |
| Coordinate system | `origin: top_left`, `x_axis: right`, `y_axis: down`, `unit: px`. Each point is an integer `[x,y]`. |
| Floor | `floor_id`, integer `level`, display `name`, `image_path`, `width`, `height`, optional positive `metres_per_pixel`, and `extraction_status`. `wall_spans` encode the wall candidates used as exclusions. `blocked_spans` encode additional reviewed exclusions. `label_observations` records OCR associations. |
| Label observation | `detection` holds original `text`, `confidence` in 0–1, `box` as `[left,top,width,height]`, `center`, `source_engine`, and optional `normalized_label`. `region_id` is the assigned region if any. `candidates` lists possible regions. `status` is `contained`, `nearby`, `ambiguous`, `unassociated`, or `reviewed`. |
| Region | `region_id`, `floor_id`, `type` (room, corridor, lobby, stairs, elevator, unknown), simple `polygon`, optional `label`, `aliases`, `confidence`, `source`, `geometry_source`, optional `label_source`, `accessible`, `review_status`, `walkable`, `walkable_spans`, and optional `access_node_id`. The outline is display geometry. Routing uses the approved raster, which can omit holes and obstacles inside that outline. |
| Portal | `portal_id`, `floor_id`, `type` (door, opening, entrance, unknown), two ordered pixel endpoints in `segment`, matching ordered `region_ids`, optional `confidence`, `source`, `review_status`, and `traversal`. |
| Node | `node_id`, `floor_id`, `x`, `y`, `type` (waypoint, junction, room_entrance, stairs_landing, elevator_landing), `region_id`, and `source`. A validated node has a walkable region on its floor. `access_node_id` on a region selects its query point. |
| Edge | Directed `source` and `target` node IDs, `type` (corridor, doorway, room_access, vertical), finite nonnegative `cost`, `accessible`, `provenance`, and `review_status`. Horizontal edges carry `floor_id` and optional `pixel_length`; doorway edges additionally carry `portal_id`. Vertical edges carry `vertical_connection_id`. |
| Vertical connection | `connection_id`, `type` (stairs or elevator), display `name`, two ordered `landing_node_ids`, `cost`, `traversal`, `source`, and `review_status`. Landing types and region types match the connection, and the nodes occupy different floors. |
| Traversal | `direction` (both, forward, reverse), `available` (default true), and `accessible` (true, false, or null). Forward follows the listed order. Reverse swaps it. |
| Extraction warning | `code`, `severity` (info, warning, error), `message`, optional `floor_id`, `object_ref`, `confidence`, and `review_status`. |
| Metadata | `extraction_tool_version`, ISO 8601 `created_at` with timezone, optional per-floor SHA-256 `image_fingerprints`, `limitations`, and per-floor `review_summary`. |

Identifiers use ASCII letters, digits, underscores, periods, colons and hyphens and begin with a letter or digit. Floor IDs support up to 80 characters and other IDs up to 128. Stored IDs are case-sensitive. Source and provenance values are `image`, `correction`, and `derived`. Object review values are `candidate`, `supported_convention`, and `reviewed`. Floor extraction status and route assurance use `review_required`, `supported_convention`, or `reviewed`.

A raster span is `[row_y, x_inclusive, x_exclusive]`. Spans within each mask are ordered by row and column and have disjoint non-touching runs within a row. Every region raster is inside its outline, outside wall and blocked spans, and disjoint from other regions on that floor. A drawable floor uses one source image. Paths and overlays preserve these pixel coordinates even when a measured scale exists.

### Directed edges and costs

Every confirmed available portal of a known type generates one arc for a one-way direction or two opposite arcs for `both`. The doorway edge endpoints match the portal's ordered points and regions. Every reviewed available vertical connection generates the corresponding one or two arcs between its declared landings. Those edges match the connection's ID, cost, direction, provenance, review status, and derived accessibility. Candidate portals, unavailable links and unreviewed vertical records produce zero arcs.

Built horizontal edges use Euclidean pixel length as relative cost. Explicit vertical costs are relative weights. A route's total `relative_cost` sums its chosen edge weights. Use a measured `metres_per_pixel` to calculate a horizontal distance, with each floor converted separately. Accessibility requires affirmative region and connection declarations for wheelchair routing. An unknown declaration is encoded as `null`.

## Complete example

This miniature building contains two traversable rectangles and one reviewed doorway. It can be loaded and routed as written. Overlay rendering uses a source image matching the referenced dimensions.

```json
{
  "schema_version": "1.0",
  "building_id": "example",
  "name": "Two rooms",
  "coordinate_system": {"origin": "top_left", "x_axis": "right", "y_axis": "down", "unit": "px"},
  "floors": [
    {"floor_id": "f1", "level": 1, "name": "Floor 1", "image_path": "example.png",
     "width": 5, "height": 3, "metres_per_pixel": null, "extraction_status": "reviewed",
     "wall_spans": [[0, 2, 3], [2, 2, 3]], "blocked_spans": [], "label_observations": []}
  ],
  "regions": [
    {"region_id": "room-101", "floor_id": "f1", "type": "room", "label": "101", "aliases": ["Reception"],
     "polygon": [[0, 0], [1, 0], [1, 2], [0, 2]], "source": "correction", "geometry_source": "correction",
     "label_source": "correction", "accessible": true, "review_status": "reviewed", "walkable": true,
     "walkable_spans": [[0, 0, 2], [1, 0, 2], [2, 0, 2]], "access_node_id": "a"},
    {"region_id": "room-102", "floor_id": "f1", "type": "room", "label": "102",
     "polygon": [[3, 0], [4, 0], [4, 2], [3, 2]], "source": "correction", "geometry_source": "correction",
     "label_source": "correction", "accessible": true, "review_status": "reviewed", "walkable": true,
     "walkable_spans": [[0, 3, 5], [1, 3, 5], [2, 3, 5]], "access_node_id": "b"}
  ],
  "portals": [
    {"portal_id": "door", "floor_id": "f1", "type": "door", "segment": [[1, 1], [3, 1]],
     "region_ids": ["room-101", "room-102"], "source": "correction", "review_status": "reviewed",
     "traversal": {"direction": "both", "available": true, "accessible": true}}
  ],
  "navigation_nodes": [
    {"node_id": "a", "floor_id": "f1", "x": 1, "y": 1, "type": "room_entrance", "region_id": "room-101"},
    {"node_id": "b", "floor_id": "f1", "x": 3, "y": 1, "type": "room_entrance", "region_id": "room-102"}
  ],
  "navigation_edges": [
    {"source": "a", "target": "b", "floor_id": "f1", "type": "doorway", "cost": 2, "pixel_length": 2,
     "accessible": true, "provenance": "correction", "review_status": "reviewed", "portal_id": "door"},
    {"source": "b", "target": "a", "floor_id": "f1", "type": "doorway", "cost": 2, "pixel_length": 2,
     "accessible": true, "provenance": "correction", "review_status": "reviewed", "portal_id": "door"}
  ],
  "vertical_connections": [],
  "extraction_warnings": [],
  "metadata": {
    "extraction_tool_version": "1.0.0",
    "created_at": "2026-11-27T12:00:00Z",
    "image_fingerprints": {},
    "limitations": ["Illustrative scale-free plan."],
    "review_summary": {"f1": "reviewed"}
  }
}
```
