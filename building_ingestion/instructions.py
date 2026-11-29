from dataclasses import dataclass
from itertools import pairwise
from math import atan2, degrees, dist, isfinite

from .errors import NavigationError
from .geometry import clear_segment
from .schemas import Building, NavigationNode, Pixel, RouteResult, RouteStep
from .validation import ValidatedGraph, build_validated_graph

SMOOTHING_TOLERANCE_PX = 3.0


def _heading(first: Pixel, second: Pixel) -> float:
    return degrees(atan2(second[1] - first[1], second[0] - first[0]))


def turn_action(incoming: float, outgoing: float) -> str:
    delta = (outgoing - incoming + 180) % 360 - 180
    magnitude = abs(delta)
    if magnitude < 15:
        return "continue_straight"
    if magnitude >= 155:
        return "turn_around"
    side = "right" if delta > 0 else "left"
    return f"slight_{side}" if magnitude < 50 else f"turn_{side}"


def _deviation(point: Pixel, start: Pixel, end: Pixel) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    scale = dx * dx + dy * dy
    if not scale:
        return dist(start, point)
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / scale
    t = max(0, min(1, t))
    return dist(point, (start[0] + t * dx, start[1] + t * dy))


@dataclass
class _Leg:
    start: NavigationNode
    end: NavigationNode
    length: float
    landmark: str | None = None

    @property
    def heading(self) -> float:
        return _heading(self.start.point, self.end.point)


def _smoothed_legs(nodes, mask):
    if len(nodes) < 2:
        return []
    cumulative = [0.0]
    for first, second in pairwise(nodes):
        cumulative.append(cumulative[-1] + dist(first.point, second.point))
    cuts = [0]
    groups = [(0, len(nodes) - 1)]
    while groups:
        left, right = groups.pop()
        if right == left + 1:
            cuts.append(right)
            continue
        start, end = nodes[left].point, nodes[right].point
        deviation, split = max(
            (_deviation(nodes[index].point, start, end), index) for index in range(left + 1, right)
        )
        if deviation <= SMOOTHING_TOLERANCE_PX and clear_segment(mask, start, end):
            # A tiny out-and-back has no meaningful spoken heading.
            cuts.append(right)
        else:
            if deviation == 0:
                split = (left + right) // 2
            groups.extend([(split, right), (left, split)])
    return [
        _Leg(nodes[left], nodes[right], cumulative[right] - cumulative[left])
        for left, right in pairwise(cuts) if nodes[left].point != nodes[right].point
    ]


def _route_instructions(route: RouteResult, building: Building, context: ValidatedGraph, initial_heading):
    graph = context.graph
    regions = {region.region_id: region for region in building.regions}
    floors = {floor.floor_id: floor for floor in building.floors}
    connections = {connection.connection_id: connection for connection in building.vertical_connections}
    if (
        route.building_id != building.building_id or not route.node_path
        or route.start_id not in regions or route.destination_id not in regions
        or any(node not in graph for node in route.node_path)
        or graph.nodes[route.node_path[0]]["record"].region_id != route.start_id
        or graph.nodes[route.node_path[-1]]["record"].region_id != route.destination_id
        or any(not graph.has_edge(first, second) for first, second in pairwise(route.node_path))
    ):
        raise NavigationError("INVALID_GRAPH", "Instructions need a route on this building's validated graph.")
    steps = []
    pending_segments = []
    run = []
    previous_heading = initial_heading % 360 if initial_heading is not None else None

    def flush_run():
        if run:
            legs = _smoothed_legs(run, context.region_masks[run[0].region_id])
            if legs and legs[-1].end.type == "room_entrance":
                legs[-1].landmark = "the doorway"
            pending_segments.extend(legs)
            run.clear()

    def emit_segments():
        nonlocal previous_heading
        for segment in pending_segments:
            floor = floors[segment.start.floor_id]
            action = "proceed" if previous_heading is None else turn_action(previous_heading, segment.heading)
            previous_heading = segment.heading
            text = {
                "proceed": "Proceed in the direction shown on the map",
                "continue_straight": "Continue straight",
                "slight_left": "Bear slightly left",
                "slight_right": "Bear slightly right",
                "turn_left": "Turn left",
                "turn_right": "Turn right",
                "turn_around": "Turn around",
            }[action]
            if segment.landmark:
                text = "Proceed" if action == "proceed" else text
                text += f" toward {segment.landmark}"
            distance, unit = round(segment.length, 2), "px"
            scaled = segment.length * floor.metres_per_pixel if floor.metres_per_pixel else None
            if scaled is not None and isfinite(scaled):
                distance, unit = round(scaled, 2), "m"
                if scaled >= 0.5:
                    text += f" for about {round(scaled, 1):g} metres"
            steps.append(RouteStep(
                action=action, instruction=text + ".", floor_id=floor.floor_id,
                start_node_id=segment.start.node_id, end_node_id=segment.end.node_id,
                distance=distance, distance_unit=unit, target_landmark=segment.landmark,
            ))
        pending_segments.clear()

    for source, target in pairwise(route.node_path):
        first = graph.nodes[source]["record"]
        second = graph.nodes[target]["record"]
        edge = graph[source][target]["record"]
        if edge.type == "vertical":
            flush_run()
            emit_segments()
            connection = connections[edge.vertical_connection_id]
            action = "take_stairs" if connection.type == "stairs" else "take_elevator"
            steps.append(RouteStep(
                action=action, floor_id=first.floor_id, start_node_id=source, end_node_id=target,
                transition_type=connection.type, target_floor_id=second.floor_id, target_landmark=connection.name,
                instruction=f"Take {connection.name} to {floors[second.floor_id].name}.",
            ))
            previous_heading = None
        elif edge.type == "doorway":
            flush_run()
            landmark = regions[second.region_id].label
            pending_segments.append(_Leg(first, second, dist(first.point, second.point), landmark))
        else:
            if not run:
                run.append(first)
            run.append(second)
            if second.type in ("junction", "stairs_landing", "elevator_landing", "room_entrance"):
                flush_run()
    flush_run()
    emit_segments()

    destination = regions[route.destination_id]
    last = graph.nodes[route.node_path[-1]]["record"]
    label = next(
        (o.detection.text.rstrip(" .:") for o in floors[last.floor_id].label_observations if o.anchor_node_id == last.node_id),
        destination.label or destination.region_id,
    )
    text = f"You are already at {label}." if len(route.node_path) == 1 else f"You have arrived at {label}."
    steps.append(RouteStep(
        action="arrive", instruction=text, floor_id=last.floor_id, start_node_id=last.node_id,
        end_node_id=last.node_id, target_landmark=label,
    ))
    return steps


def generate_instructions(
    route: RouteResult, building: Building, initial_heading: float | None = None,
) -> list[RouteStep]:
    if initial_heading is not None and not isfinite(initial_heading):
        raise NavigationError("SCHEMA_INVALID", "Initial heading must be finite degrees.")
    return _route_instructions(route, building, build_validated_graph(building), initial_heading)
