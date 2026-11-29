"""Geometric evidence for review. Navigation changes require explicit corrections."""

from collections import defaultdict

import numpy as np

from .geometry import pixel_is_set, polygon_mask, segment_pixels, validate_polygon
from .object_detection import Detection
from .schemas import Building, Floor
from .validation import ValidatedGraph

OBSTACLES = frozenset({"bed", "sofa", "chair", "table", "toilet", "sink", "bathtub"})
ROOM_EVIDENCE = {
    "bedroom": ({"bed"}, {"bedroom", "bed room"}),
    "bathroom": ({"toilet", "sink"}, {"bathroom", "bath room", "washroom", "toilet"}),
    "living room": ({"sofa"}, {"living room", "lounge"}),
    "dining room": ({"table", "chair"}, {"dining", "dining room"}),
}


def _contains(box, point):
    a, b, c, d = box
    return a <= point[0] < c and b <= point[1] < d


def _associate(detection, masks):
    a, b, c, d = detection.box
    shares = [(int(mask[b:d, a:c].sum()), key) for key, mask in masks.items()]
    matches = [key for area, key in shares if area >= (c - a) * (d - b) * .65]
    return matches[0] if len(matches) == 1 else None


def _obstacle(detection, floor, mask, protected):
    a, b, c, d = detection.box
    polygon = detection.polygon or [(a, b), (c - 1, b), (c - 1, d - 1), (a, d - 1)]
    if len(polygon) > 512:
        return None
    try:
        validate_polygon(polygon, floor.width, floor.height)
    except ValueError:
        return None
    blocked = polygon_mask(polygon, floor.width, floor.height)
    if not blocked.any() or np.any(blocked & ~mask) or blocked.sum() > mask.sum() * .20:
        return None
    if any(pixel_is_set(blocked, point) for point in protected):
        return None
    return polygon


def fuse_objects(building: Building, floor: Floor, detections: list[Detection], graph: ValidatedGraph) -> dict:
    regions = {r.region_id: r for r in building.regions if r.floor_id == floor.floor_id}
    masks = {key: graph.region_masks[key] for key in regions if key in graph.region_masks}
    portals = [p for p in building.portals if p.floor_id == floor.floor_id]
    nodes = {node.node_id: node for node in building.navigation_nodes if node.floor_id == floor.floor_id}
    protected = [
        nodes[key].point for key in [
            *(r.access_node_id for r in regions.values()),
            *(o.anchor_node_id for o in floor.label_observations),
        ] if key in nodes
    ]
    protected.extend(n.point for n in nodes.values() if n.source == "correction")
    protected.extend(point for p in portals for point in p.segment)
    windows = [d for d in detections if d.label == "window"]
    by_region = defaultdict(list)
    proposals = []
    for detection in detections:
        region = _associate(detection, masks)
        if region:
            by_region[region].append(detection)
        proposal = {"detection_id": detection.id, "region_id": region, "kind": "evidence",
                    "reason": "Inspection only"}
        if detection.label in OBSTACLES:
            polygon = _obstacle(detection, floor, masks[region], protected) if region else None
            proposal.update(kind="obstacle", polygon=polygon,
                            reason="Review required" if polygon else "Outside one region, oversized, or intersects a protected point")
        elif detection.label == "door":
            matches = []
            for portal in portals:
                if portal.review_status != "candidate":
                    continue
                pixels = list(segment_pixels(*portal.segment))
                if any(_contains(detection.box, point) for point in pixels) and not any(
                    _contains(window.box, point) for window in windows for point in pixels
                ):
                    matches.append(portal.portal_id)
            proposal.update(kind="door", candidate_id=matches[0] if len(matches) == 1 else None,
                            reason="Review required" if len(matches) == 1 else "No unique geometric opening clear of window evidence")
        elif detection.label == "window":
            proposal.update(reason="Window evidence is never traversable")
        proposals.append(proposal)

    rooms = []
    for region_id, objects in by_region.items():
        names = [o.detection.text for o in floor.label_observations if o.region_id == region_id
                 and o.status in {"contained", "reviewed"}]
        if regions[region_id].label:
            names.append(regions[region_id].label)
        classes = {d.label for d in objects}
        named_types = {room for room, (_, labels) in ROOM_EVIDENCE.items()
                       if any(label in name.lower() for name in names for label in labels)}
        for room, (expected, labels) in ROOM_EVIDENCE.items():
            matching = [name for name in names if any(label in name.lower() for label in labels)]
            if (not named_types or room in named_types) and (
                expected <= classes or (matching and (expected & classes))
            ):
                rooms.append({"region_id": region_id, "type": room, "verified": False,
                              "ocr_labels": sorted(set(matching)),
                              "object_ids": [d.id for d in objects if d.label in expected]})
    return {"proposals": proposals, "room_types": rooms}
