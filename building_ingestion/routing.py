from itertools import pairwise
from math import fsum

import networkx as nx
from pydantic import ValidationError

from .architectural import location_text
from .errors import NavigationError
from .instructions import _route_instructions
from .ocr import normalize_label
from .schemas import Building, FloorPath, FloorTransition, RoutePreferences, RouteResult
from .validation import build_validated_graph


def _resolve(building, location, role):
    if not isinstance(location, str) or not location.strip():
        raise NavigationError("UNKNOWN_LOCATION", f"Provide a {role} ID, label or alias.")
    regions = {region.region_id: region for region in building.regions}
    token = location.strip()
    if token in regions:
        return regions[token], regions[token].access_node_id

    node = next((node for node in building.navigation_nodes if node.node_id == token), None)
    if node is not None:
        return regions[node.region_id], node.node_id

    normalized = normalize_label(token)
    matches = {
        region.region_id
        for region in regions.values()
        if any(normalize_label(alias) == normalized for alias in ([region.label] if region.label else []) + region.aliases)
    }
    anchors = {}
    for floor in building.floors:
        for observation in floor.label_observations:
            if observation.anchor_node_id:
                if token == observation.anchor_node_id:
                    return regions[observation.region_id], observation.anchor_node_id
                if location_text(observation.detection.text) == location_text(token) and location_text(token):
                    anchors[observation.anchor_node_id] = observation.region_id
            if observation.status == "ambiguous" and normalize_label(observation.detection.text) == normalized:
                matches.update(observation.candidates)
    if len(anchors) == 1 and matches <= set(anchors.values()):
        node_id, region_id = next(iter(anchors.items()))
        return regions[region_id], node_id
    if len(matches) > 1 or anchors:
        raise NavigationError(
            "AMBIGUOUS_LOCATION", f"The {role} {location!r} matches multiple regions.",
            candidate_ids=sorted(matches | anchors.keys()),
        )
    if matches:
        region = regions[matches.pop()]
        return region, region.access_node_id
    raise NavigationError("UNKNOWN_LOCATION", f"Unknown {role} {location!r}.")


def find_route(
    building: Building, start: str, destination: str,
    preferences: RoutePreferences | dict | None = None,
) -> RouteResult:
    context = build_validated_graph(building)
    graph = context.graph
    try:
        prefs = RoutePreferences.model_validate(preferences or {})
    except ValidationError as exc:
        raise NavigationError("SCHEMA_INVALID", f"Invalid route preferences: {exc}") from exc
    origin, origin_node = _resolve(building, start, "start")
    target, target_node = _resolve(building, destination, "destination")
    if origin_node is None or target_node is None:
        raise NavigationError(
            "EXTRACTION_REVIEW_REQUIRED",
            "The start or destination lacks an approved navigation waypoint.",
            issues=[region.region_id for region, node in ((origin, origin_node), (target, target_node)) if node is None],
        )
    verticals = {item.connection_id: item for item in building.vertical_connections}

    def traversable(source, target):
        edge = graph[source][target]["record"]
        if prefs.wheelchair_accessible and edge.accessible is not True:
            return False
        connection = verticals.get(edge.vertical_connection_id)
        return not (prefs.avoid_stairs and connection is not None and connection.type == "stairs")

    if prefs.wheelchair_accessible and (origin.accessible is not True or target.accessible is not True):
        raise NavigationError("ACCESSIBLE_ROUTE_UNAVAILABLE", "The start or destination lacks confirmed accessibility.")
    view = nx.subgraph_view(graph, filter_edge=traversable)
    try:
        # Vertical links and reviewed relative costs have no common spatial
        # lower bound. Zero is admissible for every supported cost profile.
        path = nx.astar_path(view, origin_node, target_node, heuristic=None, weight="cost")
    except nx.NetworkXNoPath as exc:
        if prefs.wheelchair_accessible and nx.has_path(graph, origin_node, target_node):
            raise NavigationError(
                "ACCESSIBLE_ROUTE_UNAVAILABLE", "No route uses only confirmed accessible connections.",
            ) from exc
        if not nx.has_path(graph.to_undirected(as_view=True), origin_node, target_node):
            reason = "Locations are in disconnected graph components. Review the intervening openings."
        else:
            reason = "Edge directions or selected routing constraints prevent this route."
        raise NavigationError("NO_ROUTE", reason) from exc

    floors = {floor.floor_id: floor for floor in building.floors}
    floor_paths = []
    transitions = []
    costs = []

    def begin_floor(node):
        floor_paths.append(FloorPath(
            floor_id=node.floor_id, node_ids=[node.node_id], points=[node.point],
            metres_per_pixel=floors[node.floor_id].metres_per_pixel,
        ))

    begin_floor(graph.nodes[path[0]]["record"])
    for source, target_id in pairwise(path):
        edge = graph[source][target_id]["record"]
        costs.append(edge.cost)
        next_node = graph.nodes[target_id]["record"]
        if edge.type == "vertical":
            link = verticals[edge.vertical_connection_id]
            transitions.append(FloorTransition(
                connection_id=link.connection_id, type=link.type,
                from_floor_id=floor_paths[-1].floor_id, to_floor_id=next_node.floor_id,
                from_node_id=source, to_node_id=target_id,
            ))
            begin_floor(next_node)
        else:
            floor_paths[-1].node_ids.append(target_id)
            floor_paths[-1].points.append(next_node.point)

    try:
        cost = fsum(costs)
    except OverflowError as exc:
        raise NavigationError("INVALID_GRAPH", "The route's relative cost exceeds the supported range.") from exc
    used_floors = {path.floor_id for path in floor_paths}
    statuses = {floors[floor_id].extraction_status for floor_id in used_floors}
    warnings = [item for item in building.extraction_warnings if item.floor_id is None or item.floor_id in used_floors]
    assurance = "reviewed"
    if "review_required" in statuses:
        assurance = "review_required"
    elif "supported_convention" in statuses:
        assurance = "supported_convention"
    route = RouteResult(
        building_id=building.building_id, start_id=origin.region_id, destination_id=target.region_id,
        node_path=list(path), floor_paths=floor_paths, floor_transitions=transitions, cost=cost,
        warnings=warnings, assurance=assurance,
    )
    route.steps = _route_instructions(route, building, context, None)
    return route
