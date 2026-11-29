from collections import Counter, defaultdict
from dataclasses import dataclass
from math import dist, isclose, isfinite

import networkx as nx
import numpy as np

from .errors import NavigationError
from .geometry import (
    MAX_REGION_MASK_PIXELS, clear_segment, inside, pixel_is_set, polygon_mask, segment_pixels,
    spans_to_mask, validate_polygon,
)
from .graph_builder import accessible_if_known, directions
from .preprocessing import MAX_IMAGE_PIXELS
from .schemas import Building, ExtractionWarning, Model


class GraphReport(Model):
    node_count: int
    edge_count: int
    weak_components_by_floor: dict[str, int]
    weak_components: int
    strong_components: int
    warnings: list[ExtractionWarning]


@dataclass
class ValidatedGraph:
    graph: nx.DiGraph
    report: GraphReport
    region_masks: dict[str, np.ndarray]
    wall_masks: dict[str, np.ndarray]
    blocked_masks: dict[str, np.ndarray]


def _index(records, field):
    index = {}
    for record in records:
        value = getattr(record, field)
        if value in index:
            _invalid(f"Duplicate {field} {value}.")
        index[value] = record
    return index


def _invalid(issue):
    raise NavigationError("INVALID_GRAPH", "Building graph validation failed.", issues=[issue])


def _prepare_masks(floors, regions):
    walls, blocked, masks = {}, {}, {}
    used = {}
    region_counts = Counter(region.floor_id for region in regions.values() if region.walkable)
    for key, floor in floors.items():
        if region_counts[key] * floor.width * floor.height > MAX_REGION_MASK_PIXELS:
            _invalid(f"Floor {key} exceeds the supported raster region budget.")
        if floor.width * floor.height > MAX_IMAGE_PIXELS:
            _invalid(f"Floor {key} exceeds the supported image size.")
        try:
            walls[key] = spans_to_mask(floor.wall_spans, floor.width, floor.height)
            blocked[key] = spans_to_mask(floor.blocked_spans, floor.width, floor.height)
        except ValueError as exc:
            _invalid(f"Floor {key}: {exc}")
        used[key] = np.zeros((floor.height, floor.width), bool)

    for key, region in regions.items():
        floor = floors.get(region.floor_id)
        if floor is None:
            _invalid(f"Region {key} belongs to an unknown floor.")
        try:
            validate_polygon(region.polygon, floor.width, floor.height)
            if not region.walkable:
                if region.walkable_spans or region.access_node_id:
                    _invalid(f"Unapproved region {key} has traversable geometry.")
                continue
            if region.review_status == "candidate" or region.type == "unknown":
                _invalid(f"Candidate or unknown region {key} cannot be walkable.")
            mask = spans_to_mask(region.walkable_spans, floor.width, floor.height)
            outline = polygon_mask(region.polygon, floor.width, floor.height)
        except NavigationError:
            raise
        except ValueError as exc:
            _invalid(f"Region {key}: {exc}")
        if (mask & (~outline | walls[floor.floor_id] | blocked[floor.floor_id])).any():
            _invalid(f"Region {key} has walkable pixels outside its outline or in blocked geometry.")
        if (mask & used[floor.floor_id]).any():
            _invalid(f"Walkable geometry for {key} overlaps another region.")
        used[floor.floor_id] |= mask
        masks[key] = mask
    return walls, blocked, masks


def _validate_portals(portals, regions, floors, masks, walls, blocked):
    allowed = {}
    for key, portal in portals.items():
        floor = floors.get(portal.floor_id)
        first, second = portal.region_ids
        if (
            floor is None or first == second or portal.segment[0] == portal.segment[1]
            or any(region_id not in regions or regions[region_id].floor_id != portal.floor_id
                   for region_id in (first, second))
            or not all(inside(point, floor.width, floor.height) for point in portal.segment)
        ):
            _invalid(f"Portal {key} has invalid endpoints, regions or floor.")
        if portal.review_status == "candidate":
            continue
        if not all(
            region_id in masks and pixel_is_set(masks[region_id], point)
            for region_id, point in zip(portal.region_ids, portal.segment)
        ):
            _invalid(f"Portal {key} has an endpoint outside its approved region.")
        pixels = list(segment_pixels(*portal.segment))
        if any(walls[portal.floor_id][y, x] or blocked[portal.floor_id][y, x] for x, y in pixels):
            _invalid(f"Portal {key} crosses a wall or blocked pixel.")
        if any(
            mask[y, x] for other, mask in masks.items()
            if other not in portal.region_ids and regions[other].floor_id == portal.floor_id
            for x, y in pixels
        ):
            _invalid(f"Portal {key} crosses a third approved region.")
        if portal.traversal.available and portal.type != "unknown":
            ends = tuple(zip(portal.region_ids, portal.segment))
            allowed[key] = set(directions(*ends, portal.traversal.direction))
    return allowed


def _validate_verticals(verticals, nodes):
    allowed = {}
    for key, connection in verticals.items():
        first, second = (nodes.get(node_id) for node_id in connection.landing_node_ids)
        expected_type = "stairs_landing" if connection.type == "stairs" else "elevator_landing"
        if (
            first is None or second is None or first.floor_id == second.floor_id
            or first.type != expected_type or second.type != expected_type
        ):
            _invalid(f"Vertical connection {key} must name matching landing nodes on different floors.")
        if connection.type == "stairs" and connection.traversal.accessible is True:
            _invalid(f"Stairs connection {key} cannot be wheelchair accessible.")
        if connection.traversal.available and connection.review_status == "reviewed":
            allowed[key] = set(directions(first.node_id, second.node_id, connection.traversal.direction))
    return allowed


def build_validated_graph(building: Building) -> ValidatedGraph:
    floors = _index(building.floors, "floor_id")
    if not floors:
        _invalid("The building must contain at least one floor.")
    regions = _index(building.regions, "region_id")
    portals = _index(building.portals, "portal_id")
    nodes = _index(building.navigation_nodes, "node_id")
    verticals = _index(building.vertical_connections, "connection_id")
    walls, blocked, masks = _prepare_masks(floors, regions)
    graph = nx.DiGraph()
    for floor in floors.values():
        for observation in floor.label_observations:
            if observation.anchor_node_id is not None:
                anchor = nodes.get(observation.anchor_node_id)
                if anchor is None or anchor.floor_id != floor.floor_id or anchor.region_id != observation.region_id:
                    _invalid("A location anchor must belong to its observation's region and floor.")
            x, y, w, h = observation.detection.box
            confirmed = [observation.region_id] if observation.region_id else []
            if x + w > floor.width or y + h > floor.height or any(
                key not in regions or regions[key].floor_id != floor.floor_id
                for key in confirmed + observation.candidates
            ):
                _invalid(f"Floor {floor.floor_id} contains an invalid OCR observation.")

    for key, node in nodes.items():
        region = regions.get(node.region_id)
        if (
            node.floor_id not in floors or region is None or region.floor_id != node.floor_id
            or node.region_id not in masks or not pixel_is_set(masks[node.region_id], node.point)
        ):
            _invalid(f"Node {key} must belong to walkable geometry on its floor.")
        landing_region = {"stairs_landing": "stairs", "elevator_landing": "elevator"}.get(node.type)
        if landing_region and region.type != landing_region:
            _invalid(f"Landing node {key} is in the wrong region type.")
        graph.add_node(key, record=node)

    for key, region in regions.items():
        if region.access_node_id is not None:
            node = nodes.get(region.access_node_id)
            if node is None or node.region_id != key:
                _invalid(f"Region {key} has an invalid access node.")

    allowed_portals = _validate_portals(portals, regions, floors, masks, walls, blocked)
    allowed_verticals = _validate_verticals(verticals, nodes)
    for edge in building.navigation_edges:
        pair = (edge.source, edge.target)
        label = f"{edge.source} -> {edge.target}"
        if pair[0] == pair[1] or not all(node_id in nodes for node_id in pair) or graph.has_edge(*pair):
            _invalid(f"Edge {label} is duplicate, a self edge or references an unknown node.")
        if not isfinite(edge.cost) or edge.cost < 0:
            _invalid(f"Edge {label} must have a finite nonnegative cost.")
        if edge.review_status == "candidate":
            _invalid(f"Candidate edge {label} cannot be traversed.")
        first, second = (nodes[key] for key in pair)
        first_region, second_region = (regions[node.region_id] for node in (first, second))
        if edge.type == "vertical":
            key = edge.vertical_connection_id
            if edge.floor_id is not None or edge.pixel_length is not None or edge.portal_id is not None:
                _invalid(f"Vertical edge {label} carries horizontal fields.")
            if key not in allowed_verticals or pair not in allowed_verticals[key]:
                _invalid(f"Vertical edge {label} diverges from its declared connection.")
            connection = verticals[key]
            expected = accessible_if_known(
                connection.type == "elevator", connection.traversal.accessible,
                first_region.accessible, second_region.accessible,
            )
            if (
                edge.cost != connection.cost or edge.accessible != expected
                or edge.provenance != connection.source or edge.review_status != connection.review_status
            ):
                _invalid(f"Vertical edge {label} disagrees with its declared connection.")
            allowed_verticals[key].remove(pair)
        else:
            if first.floor_id != second.floor_id or edge.floor_id != first.floor_id or edge.vertical_connection_id:
                _invalid(f"Horizontal edge {label} references the wrong floor or a vertical connection.")
            distance = dist(first.point, second.point)
            if edge.pixel_length is not None and not isclose(edge.pixel_length, distance):
                _invalid(f"Edge {label} has an incorrect pixel length.")
            if edge.type == "doorway":
                key = edge.portal_id
                ends = ((first.region_id, first.point), (second.region_id, second.point))
                if key not in allowed_portals or ends not in allowed_portals[key]:
                    _invalid(f"Doorway {label} does not match an approved portal and direction.")
                portal = portals[key]
                expected = accessible_if_known(
                    portal.traversal.accessible, first_region.accessible, second_region.accessible,
                )
                if (
                    first.type != "room_entrance" or second.type != "room_entrance"
                    or edge.accessible != expected or edge.provenance != portal.source
                    or edge.review_status != portal.review_status
                ):
                    _invalid(f"Doorway {label} disagrees with its portal.")
                allowed_portals[key].remove(ends)
            elif (
                edge.portal_id is not None or first.region_id != second.region_id
                or not clear_segment(masks[first.region_id], first.point, second.point)
            ):
                _invalid(f"Edge {label} crosses unapproved geometry or a blocked corner.")
            elif edge.accessible is True and first_region.accessible is not True:
                _invalid(f"Edge {label} claims accessibility in an unconfirmed region.")
        graph.add_edge(*pair, record=edge, cost=edge.cost)

    for identifier, arcs in (*allowed_verticals.items(), *allowed_portals.items()):
        if arcs:
            _invalid(f"Missing directed edge(s) for approved connection {identifier}.")
    if any(warning.floor_id not in floors for warning in building.extraction_warnings if warning.floor_id is not None):
        _invalid("An extraction warning references an unknown floor.")
    if not building.metadata.image_fingerprints.keys() <= floors.keys() or any(
        key not in floors or floors[key].extraction_status != status
        for key, status in building.metadata.review_summary.items()
    ):
        _invalid("Image fingerprints or review metadata disagree with the floor records.")
    return ValidatedGraph(graph, _connectivity(graph, floors, regions), masks, walls, blocked)


def _connectivity(graph, floors, regions):
    warnings = []
    groups = defaultdict(list)
    for node_id, data in graph.nodes(data=True):
        groups[data["record"].floor_id].append(node_id)
    floor_components = {}
    component_by_node = {}
    for floor_id in floors:
        components = list(nx.weakly_connected_components(graph.subgraph(groups[floor_id])))
        count = len(components)
        floor_components[floor_id] = count
        for index, component in enumerate(components):
            component_by_node.update((node_id, index) for node_id in component)
        if count != 1:
            code = "DISCONNECTED_FLOOR" if count else "NO_FLOOR_NODES"
            warnings.append(ExtractionWarning(
                code=code, message=f"{floor_id} has {count} weakly connected components.",
                floor_id=floor_id,
            ))
    portal_components = defaultdict(set)
    for source, target, data in graph.edges(data=True):
        if data["record"].type != "doorway":
            continue
        for node_id in (source, target):
            region_id = graph.nodes[node_id]["record"].region_id
            portal_components[region_id].add(component_by_node[node_id])

    for region in regions.values():
        if (
            region.type == "room"
            and component_by_node.get(region.access_node_id) not in portal_components[region.region_id]
        ):
            warnings.append(ExtractionWarning(
                code="ISOLATED_ROOM",
                message=f"Room {region.label or region.region_id} has no reachable traversable portal.",
                floor_id=region.floor_id, object_ref=region.region_id,
            ))
    weak = nx.number_weakly_connected_components(graph)
    if weak > 1 and len(floors) > 1:
        warnings.append(ExtractionWarning(
            code="DISCONNECTED_BUILDING", message=f"The building has {weak} weakly connected components.",
        ))
    return GraphReport(
        node_count=graph.number_of_nodes(), edge_count=graph.number_of_edges(),
        weak_components_by_floor=floor_components, weak_components=weak,
        strong_components=nx.number_strongly_connected_components(graph), warnings=warnings,
    )


def validate_graph(building: Building) -> GraphReport:
    return build_validated_graph(building).report
