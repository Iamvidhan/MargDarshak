# Floor-plan ingestion

The pipeline accepts PNG and JPEG drawings in the original pixel coordinates. Each input image represents one floor. Supply images in the same order as the corrections file's `floors` array. Without that array, floors are named Floor 1, Floor 2, and so on. Floor levels are metadata. Stairs and elevator links use declared landing IDs.

## From pixels to graph

1. **Preprocess.** The image loader checks the header, dimensions, and decoded pixels. It normalizes polarity, produces an Otsu or adaptive ink mask, and uses directional runs and thick marks to identify wall candidates. Geometry processing leaves gaps in wall strokes open. OCR normally gets a separate high-contrast input with wall candidates removed. Set `preprocessing.ocr_remove_wall_candidates` to `false` to try local contrast enhancement when stripping walls also removes characters.
2. **Read and associate labels.** Tesseract runs with sparse-text mode (`ocr.psm=11`) and English data by default. A detection keeps its text, bounding box, center, confidence, and engine. Polygon containment takes precedence over a nearby hit. Nearby associations carry review warnings. Overlaps, conflicting text, and unassociated detections remain visible in the exported observations. Region footprints come from segmentation or reviewed geometry.
3. **Extract regions and opening candidates.** The default `unclassified` mode extracts enclosed areas as candidates. Turn on `tinted_v1` for a plan that follows the palette below. Its connected tint components can become walkable. An interruption in a wall stroke with regions on opposite sides can be proposed as an opening. It becomes graph connectivity when a correction approves it.
4. **Apply corrections.** The reviewer supplies needed geometry and confirms doors, restrictions, and landing IDs. Wall candidates from the image and explicitly blocked polygons are excluded from walkability. A reviewed portal's endpoints must lie in their respective walkable regions, and the segment must clear every excluded pixel and any third walkable region.
5. **Build and validate the graph.** A sampled grid connects nearby points within each approved raster region. Segment checks include pixels touching a diagonal corner. Reviewed portals connect regions, and reviewed landing pairs connect floors. Validation rebuilds the directed graph from JSON and checks the same geometry, connection direction, and provenance. A connectivity report lists weak components per floor and building-wide, strong components, and rooms without a traversable portal.

Wall candidates and confidence scores express an interpretation of the drawing. The region scores, `0.80` for supported tints and `0.35` for unclassified candidates, and the opening score of `0.40` are fixed indicators of provenance. Tesseract confidence is the engine's word confidence aggregated by character count. Review status describes the provenance of accepted geometry. Verify OCR text and warnings before relying on the map.

## Plan conventions and fixtures

The generator uses OpenCV to render compact scene descriptions. It has no random input. Run `python -m building_ingestion.cli generate-fixtures` to write four PNGs and three annotation JSON files to `navigation-output/fixtures/`. Ingestion consumes only those images and the selected corrections file. The fixture definitions also support tests that close individual painted openings.

| Fixture | Image-derived geometry | Declared annotations | Expected connectivity |
| --- | --- | --- | --- |
| `simple_floor.png` | Rooms 101, 102, EXIT and one L-shaped corridor | Three door segments and known accessibility | 101 to 102 and 101 to EXIT, with corridor turns on the EXIT route |
| `obstacle_floor.png` | Rooms 301, 302, 399 and the corridor around a solid wall | Doors for 301 and 302 | 301 to 302 goes above the wall on the shorter grid path. 399 is isolated. |
| `floor_1.png`, `floor_2.png` | Rooms 110 and 210, two corridors, and separate stair and lift areas | Six doors, four landing points, explicit stairs and elevator correspondence | 110 to 210 uses the stairs by default and the lift with confirmed-accessibility requirements |

Use the palette below for the opt-in `tinted_v1` convention. A pixel matches within five levels per channel. Leave neutral separation around region boundaries and draw dark wall strokes with clear gaps. The generator uses light tints, darker gray labels distinguishable from walls, and black wall strokes. Small holes caused by text are repaired locally.

| Region type | RGB |
| --- | --- |
| room | 255, 246, 235 |
| corridor | 219, 243, 224 |
| lobby | 228, 231, 248 |
| stairs | 253, 229, 214 |
| elevator | 251, 222, 250 |

## Review and correct a plan

1. Run `ingest --allow-draft --debug-dir navigation-output/debug` with the required image, building ID, and output flags. Add `--convention tinted_v1` only for a matching plan. The command reports `review_required` when it writes a draft. Inspect the OCR, wall, free, blocked and unknown masks, then check the graph overlay and exported region, portal and observation IDs.
2. Create a corrections JSON file with one floor record per image. Start from the generated `*.corrections.json` that matches the building layout, or use the shape below. Coordinates stay in source pixels. Existing image-derived IDs use `floor_id:type:left:top`, where `left` and `top` are the component bounds. Components sharing both bounds receive an ordinal suffix. Keep your reviewed IDs when adding geometry for other tools to reference.
3. Re-ingest with `--corrections` and run `validate`. Inspect the rendered paths and confirm any disconnected areas are intentional. Strict ingest requires all floors to have reviewable geometry and at least one traversable reviewed portal somewhere in the building. Disconnected routes still return `NO_ROUTE`.

A correction may edit an existing region or define a new polygon. For a new or redrawn polygon, include `walkable: true` if the shape is approved for routing. An existing ID changes only the fields supplied. Set an explicit label or use a label override keyed by an observed OCR center. `region_id: null` on a label override dismisses that OCR observation. The override is tied to one matching observation at the given center.

```json
{
  "schema_version": "1.0",
  "floors": [
    {
      "floor_id": "f1",
      "level": 1,
      "name": "Ground floor",
      "reviewed": true,
      "regions": [
        {"region_id": "office", "type": "room", "label": "101", "aliases": ["Reception"],
         "polygon": [[20, 20], [85, 20], [85, 85], [20, 85]], "walkable": true, "accessible": true},
        {"region_id": "hall", "type": "corridor",
         "polygon": [[20, 100], [180, 100], [180, 145], [20, 145]], "walkable": true, "accessible": true}
      ],
      "portals": [
        {"portal_id": "office-door", "type": "door", "region_ids": ["office", "hall"],
         "segment": [[50, 80], [50, 105]], "traversal": {"direction": "both", "accessible": true}}
      ],
      "blocked_polygons": [[[120, 125], [145, 125], [145, 145], [120, 145]]],
      "waypoints": [
        {"node_id": "hall-a", "region_id": "hall", "point": [55, 110]},
        {"node_id": "hall-b", "region_id": "hall", "point": [90, 110]}
      ],
      "connections": [
        {"source": "hall-a", "target": "hall-b", "traversal": {"accessible": true}}
      ]
    }
  ]
}
```

The sample coordinates apply to a drawing with an open doorway at those locations. Set `remove: true` with the observed candidate `portal_id` to dismiss a gap. To reuse a gap candidate's geometry, give its ID and an approved type such as `door`. A declared portal can use `available: false` to close an opening and `direction: forward` or `reverse` to restrict traversal. Forward follows the order of `segment` and `region_ids`. Waypoint links are additive and stay within a single region. Use a portal to impose inter-region restrictions.

For multi-floor routing, declare `stairs_landing` or `elevator_landing` waypoints inside matching regions. Then supply top-level `vertical_connections` that name exactly one pair of those landing IDs. For example, the demo declares `main-lift` between `f1-lift` and `f2-lift` with a relative cost of 60 and `traversal.accessible: true`. Review accessibility for both landings, the connected regions, the pathways, and the doors as well.

## Limits

Unclassified drawings, thin or fragmented walls, text resembling a wall, unlabeled circulation, and low image quality may need additional review. Pixel-based sampling can miss narrow or off-grid connections. Try a smaller `graph.grid_spacing_px` or add safe reviewed waypoints. Inputs are limited to 16 million pixels and a 10,000-pixel side. Use a larger grid spacing if a plan exceeds the 75,000-grid-node limit per floor. If the floor's raster region budget is exceeded, use a smaller source image and review corrections in the new pixel coordinates. The CLI accepts nested tuning settings from `--options FILE`.

An approved grid describes a static drawing. Door state, closures and accessible facilities reflect the supplied declarations. The package provides no real-time localization, live heading or environmental sensing. Keep measured scales and accessibility review in the building's annotation workflow.

## Provisional architectural floor plans

The testing dashboard enables `semantic.architectural_fallback` for
unclassified uploads. Python callers and CLI options can enable the same
setting. The fallback operates on the structural wall mask. The OCR-cleaned
image remains a separate input to Tesseract.

The fallback temporarily closes aligned gaps between thick wall strokes to
find interior regions and discards all components that touch the image border.
The inferred barrier pixels are excluded from ordinary graph edges and appear
in the blocked mask. This deliberately treats window and door gaps the same until
review. Use a candidate portal ID from the Openings tab in an existing corrections
file to confirm a crossing. An approved portal still has to clear original
walls and explicitly blocked polygons. Providing explicit walkable region
corrections takes precedence over automatic enclosure.

Generic room names and room numbers can become location anchors on nearby
visible grid nodes. A region can contain several distinct anchors, for example
DINING and LIVING ROOM in an open-plan interior. OCR dimensions and fragments
remain inspectable and do not get anchors. Each accepted OCR observation can
carry an optional `anchor_node_id` in internal JSON. Routes still use the
existing region IDs, ordered node paths, and consumer graph format.

Routes on this geometry carry `review_required` assurance. Open decks,
incomplete boundaries, tiny regions, and some disconnected rooms may require
manual drawings or confirmed doorways. The fallback does not infer wheelchair
accessibility or turn plan dimension labels into a metric scale.
