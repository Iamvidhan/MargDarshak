"""Serialize validated navigation graphs for frontend and voice consumers."""

from math import dist, isfinite

from .errors import NavigationError
from .ocr import normalize_label
from .schemas import Building
from .validation import build_validated_graph

ROOM_LABEL_TYPES = {
    "reception": "reception",
    "washroom": "washroom",
    "restroom": "washroom",
    "toilet": "washroom",
    "exit": "exit",
    "main exit": "exit",
    "entrance": "entrance",
    "main entrance": "entrance",
}


def export_building_graph(building: Building) -> dict:
    """Return the horizontal graph grouped by floor, with ordered edge tuples."""
    context = build_validated_graph(building)
    floors = {floor.floor_id: floor for floor in building.floors}
    regions = {region.region_id: region for region in building.regions}
    portals = {portal.portal_id: portal for portal in building.portals}
    output = {
        key: {"floor": floor.level, "nodes": [], "connections": [], "node_distances_m": {}}
        for key, floor in floors.items()
    }
    anchor_labels = {o.anchor_node_id: o.detection.text for floor in building.floors
                     for o in floor.label_observations if o.anchor_node_id}
    entrance_nodes = set()
    for edge in building.navigation_edges:
        if edge.type == "doorway" and portals[edge.portal_id].type == "entrance":
            entrance_nodes.update((edge.source, edge.target))

    for node in building.navigation_nodes:
        region = regions[node.region_id]
        label = anchor_labels.get(node.node_id, region.label)
        anchor = node.node_id == region.access_node_id or node.node_id in anchor_labels
        node_type = "waypoint"
        name = node.node_id
        if node.node_id in entrance_nodes:
            node_type = "entrance"
        elif node.type == "stairs_landing" or region.type == "stairs":
            node_type = "stairs"
        elif node.type == "elevator_landing" or region.type == "elevator":
            node_type = "lift"
        elif region.type in ("corridor", "lobby"):
            node_type = "corridor"
        elif anchor and region.type == "room":
            types = {
                ROOM_LABEL_TYPES[normalized]
                for label in [label, *region.aliases] if label
                if (normalized := normalize_label(label)) in ROOM_LABEL_TYPES
            }
            node_type = types.pop() if len(types) == 1 else "room"
        if (anchor or node_type in ("stairs", "lift", "entrance")) and label:
            name = label
        output[node.floor_id]["nodes"].append({
            "id": node.node_id, "type": node_type, "name": name, "x": node.x, "y": node.y,
        })

    for edge in building.navigation_edges:
        if edge.type == "vertical":
            continue
        floor = floors[edge.floor_id]
        payload = output[edge.floor_id]
        payload["connections"].append([edge.source, edge.target, edge.cost])
        if floor.metres_per_pixel is not None:
            first = context.graph.nodes[edge.source]["record"]
            second = context.graph.nodes[edge.target]["record"]
            metres = dist(first.point, second.point) * floor.metres_per_pixel
            if not isfinite(metres):
                raise NavigationError("SCHEMA_INVALID", "Scaled graph distance exceeds the supported range.")
            source, target = (key.replace("-", "%2D") for key in (edge.source, edge.target))
            payload["node_distances_m"][f"{source}-{target}"] = metres

    return {"building": building.name, "version": building.schema_version, "floors": list(output.values())}
