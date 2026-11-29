from dataclasses import dataclass
from math import dist

import cv2
import numpy as np
from pydantic import Field

from .errors import NavigationError
from .geometry import clear_segment, mask_to_spans, pixel_is_set
from .schemas import (
    Direction, ExtractionWarning, Floor, Model, NavigationEdge, NavigationNode, Pixel, Portal,
    Region,
)
from .semantic import SemanticMap


class GraphConfig(Model):
    grid_spacing_px: int = Field(default=8, ge=2, le=100)


@dataclass
class NavigationGraph:
    floor: Floor
    regions: list[Region]
    portals: list[Portal]
    nodes: list[NavigationNode]
    edges: list[NavigationEdge]
    warnings: list[ExtractionWarning]


def directions(first, second, direction: Direction):
    if direction in ("both", "forward"):
        yield first, second
    if direction in ("both", "reverse"):
        yield second, first


def accessible_if_known(*values: bool | None) -> bool | None:
    if False in values:
        return False
    return None if None in values else True


def _visible_neighbors(
    point: Pixel, grid: dict[Pixel, str], mask: np.ndarray, spacing: int,
):
    nearby = sorted(grid, key=lambda candidate: (dist(point, candidate), candidate))
    attached = 0
    for candidate in nearby:
        if attached and (dist(point, candidate) > 1.6 * spacing or attached >= 8):
            break
        if clear_segment(mask, point, candidate):
            yield grid[candidate]
            attached += 1


def _center(region: Region) -> Pixel:
    moments = cv2.moments(np.asarray(region.polygon, np.int32))
    return round(moments["m10"] / moments["m00"]), round(moments["m01"] / moments["m00"])


def build_navigation_graph(
    semantic_map: SemanticMap, config: GraphConfig | None = None,
) -> NavigationGraph:
    config = config or GraphConfig()
    semantic = semantic_map
    floor = semantic.floor.model_copy(update={
        "wall_spans": mask_to_spans(semantic.wall_mask),
        "blocked_spans": mask_to_spans(semantic.blocked_mask),
    })
    floor_id = floor.floor_id
    spacing = config.grid_spacing_px
    regions = {region.region_id: region.model_copy() for region in semantic.regions}
    nodes: dict[str, NavigationNode] = {}
    edges: dict[tuple[str, str], NavigationEdge] = {}
    grids: dict[str, dict[Pixel, str]] = {}
    warnings = list(semantic.warnings)

    def add_node(node_id, point, region_id, node_type="waypoint", source="derived"):
        if node_id in nodes:
            raise NavigationError("INVALID_GRAPH", f"Duplicate node ID {node_id}.")
        nodes[node_id] = NavigationNode(
            node_id=node_id, floor_id=floor_id, x=point[0], y=point[1], type=node_type,
            region_id=region_id, source=source,
        )
        return node_id

    def add_edges(
        first, second, *, kind="corridor", direction="both", accessible=None,
        provenance="derived", review="supported_convention", portal_id=None,
    ):
        length = dist(nodes[first].point, nodes[second].point)
        for source, target in directions(first, second, direction):
            if source == target or (source, target) in edges:
                raise NavigationError("INVALID_GRAPH", f"Duplicate or self edge {source} -> {target}.")
            edges[source, target] = NavigationEdge(
                source=source, target=target, floor_id=floor_id, type=kind, cost=length,
                pixel_length=length, accessible=accessible, provenance=provenance,
                review_status=review, portal_id=portal_id,
            )

    for index, (region_id, mask) in enumerate(semantic.region_masks.items()):
        region = regions[region_id]
        region.walkable_spans = mask_to_spans(mask)
        grid = {}
        ys, xs = np.nonzero(mask[::spacing, ::spacing])
        if len(nodes) + len(xs) > 75_000:
            raise NavigationError("EXTRACTION_REVIEW_REQUIRED", "Increase grid spacing for this floor.")
        for y, x in zip(ys, xs):
            px, py = int(x) * spacing, int(y) * spacing
            grid[px, py] = add_node(f"{floor_id}:grid:{index}:{px}:{py}", (px, py), region_id)
        if not grid and mask.any():
            ys, xs = np.nonzero(mask)
            point = int(xs[0]), int(ys[0])
            grid[point] = add_node(f"{floor_id}:grid:{index}:{point[0]}:{point[1]}", point, region_id)
        for x, y in grid:
            for dx, dy in [(spacing, 0), (0, spacing), (spacing, spacing), (-spacing, spacing)]:
                target = (x + dx, y + dy)
                if target in grid and clear_segment(mask, (x, y), target):
                    add_edges(
                        grid[x, y], grid[target], accessible=region.accessible, review=region.review_status,
                    )
        if grid and (region.type != "corridor" or region.label or region.aliases):
            observations = [item for item in floor.label_observations if item.region_id == region_id]
            point = observations[0].detection.center if observations else _center(region)
            region.access_node_id = grid[min(grid, key=lambda candidate: (dist(point, candidate), candidate))]
        if region_id in semantic.provisional_regions:
            used = set()
            for item in floor.label_observations:
                if item.region_id != region_id:
                    continue
                point = item.detection.center
                node_id = next((key for key in _visible_neighbors(point, grid, mask, spacing)
                                if key not in used and dist(point, nodes[key].point) <= 2 * spacing), None)
                if node_id is not None:
                    item.anchor_node_id = node_id
                    used.add(node_id)
        grids[region_id] = grid

    def attach(node_id, point, region_id, kind, source):
        mask = semantic.region_masks.get(region_id)
        if mask is None or not pixel_is_set(mask, point):
            raise NavigationError("SCHEMA_INVALID", f"Node {node_id} must be inside an approved region.")
        add_node(node_id, point, region_id, kind, source)
        neighbors = list(_visible_neighbors(point, grids[region_id], mask, spacing))
        region = regions[region_id]
        for neighbor in neighbors:
            add_edges(
                node_id, neighbor, kind="room_access", accessible=region.accessible,
                review=region.review_status,
            )
        if not neighbors:
            warnings.append(ExtractionWarning(
                code="UNATTACHED_NODE", message=f"Node {node_id} has no visible grid waypoint.",
                floor_id=floor_id, object_ref=node_id, review_status=regions[region_id].review_status,
            ))
        return node_id

    for index, portal in enumerate(semantic.portals):
        if portal.review_status == "candidate" or not portal.traversal.available or portal.type == "unknown":
            continue
        first, second = [
            attach(f"{floor_id}:portal:{index}:{side}", point, key, "room_entrance", portal.source)
            for side, (point, key) in enumerate(zip(portal.segment, portal.region_ids))
        ]
        add_edges(
            first, second, kind="doorway", direction=portal.traversal.direction,
            accessible=accessible_if_known(
                portal.traversal.accessible, *(regions[key].accessible for key in portal.region_ids),
            ),
            provenance=portal.source, review=portal.review_status, portal_id=portal.portal_id,
        )

    for change in semantic.corrections.waypoints:
        region = regions.get(change.region_id)
        landing_region = {"stairs_landing": "stairs", "elevator_landing": "elevator"}.get(change.type)
        if region is None or (landing_region and region.type != landing_region):
            raise NavigationError("SCHEMA_INVALID", f"Waypoint {change.node_id} has the wrong region type.")
        attach(change.node_id, change.point, change.region_id, change.type, "correction")

    explicit_ids = {change.node_id for change in semantic.corrections.waypoints}
    seen_connections = set()
    for link in semantic.corrections.connections:
        first, second = nodes.get(link.source), nodes.get(link.target)
        pair = frozenset((link.source, link.target))
        if not {link.source, link.target} <= explicit_ids or pair in seen_connections or len(pair) != 2:
            raise NavigationError("SCHEMA_INVALID", "Each explicit connection needs two distinct declared waypoints.")
        seen_connections.add(pair)
        if first.region_id != second.region_id:
            raise NavigationError("SCHEMA_INVALID", "Use a reviewed portal for connections between regions.")
        region = regions[first.region_id]
        if not clear_segment(semantic.region_masks[region.region_id], first.point, second.point):
            raise NavigationError("INVALID_GRAPH", f"Waypoint edge {first.node_id} -> {second.node_id} is blocked.")
        if link.traversal.available:
            add_edges(
                first.node_id, second.node_id, kind="room_access", direction=link.traversal.direction,
                accessible=accessible_if_known(link.traversal.accessible, region.accessible),
                provenance="correction", review="reviewed",
            )

    return NavigationGraph(floor, list(regions.values()), semantic.portals, list(nodes.values()),
                           list(edges.values()), warnings)
