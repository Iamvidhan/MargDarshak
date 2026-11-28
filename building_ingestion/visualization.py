"""Diagnostic PNG rendering in the same coordinate system as the source images."""

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .errors import NavigationError
from .preprocessing import PreprocessingResult
from .schemas import Building, Floor, RouteResult
from .semantic import SemanticMap
from .validation import build_validated_graph

ROUTE_COLOR = (255, 123, 0)  # BGR blue
START_COLOR = (44, 146, 22)
END_COLOR = (26, 40, 215)
TRANSITION_COLOR = (178, 42, 160)


def _write(image, path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not cv2.imwrite(str(output), image):
            raise OSError("the image writer did not save the file")
    except (OSError, cv2.error) as exc:
        raise NavigationError("INVALID_IMAGE", f"Cannot write diagnostic image {output.name}.") from exc
    return output


def _background(building: Building, floor: Floor) -> np.ndarray:
    try:
        data = Path(floor.image_path).read_bytes()
        fingerprint = building.metadata.image_fingerprints.get(floor.floor_id)
        if fingerprint is not None and sha256(data).hexdigest() != fingerprint:
            raise ValueError("image bytes changed since ingestion")
        image = cv2.imdecode(
            np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if image is None or image.shape[:2] != (floor.height, floor.width):
            raise ValueError("image dimensions differ from the building record")
        return image
    except (OSError, ValueError, cv2.error) as exc:
        raise NavigationError("INVALID_IMAGE", f"Cannot render floor {floor.floor_id}: {exc}") from exc


def write_floor_diagnostics(
    preprocessing: PreprocessingResult, semantic: SemanticMap, directory: str | Path,
) -> None:
    outputs = {
        "ocr": preprocessing.ocr_image, "ink": preprocessing.ink_mask, "walls": semantic.wall_mask,
        "free": semantic.walkable_mask, "blocked": semantic.blocked_mask, "unknown": semantic.unknown_mask,
    }
    for name, image in outputs.items():
        if image.dtype == np.bool_:
            image = image.astype(np.uint8) * 255
        _write(image, Path(directory) / f"{semantic.floor.floor_id}-{name}.png")


def write_graph_overlays(building: Building, directory: str | Path) -> list[Path]:
    context = build_validated_graph(building)
    regions = {region.region_id: region for region in building.regions}
    output = []
    for floor in building.floors:
        floor_id = floor.floor_id
        image = _background(building, floor)
        free = np.zeros(image.shape[:2], bool)
        for key, mask in context.region_masks.items():
            if regions[key].floor_id == floor_id:
                free |= mask
        tinted = image.copy()
        tinted[free] = (140, 218, 140)
        tinted[context.wall_masks[floor_id]] = (32, 38, 174)
        tinted[context.blocked_masks[floor_id]] = (147, 45, 165)
        image = cv2.addWeighted(image, .45, tinted, .55, 0)

        for edge in building.navigation_edges:
            if edge.floor_id == floor_id and edge.type != "doorway":
                start = context.graph.nodes[edge.source]["record"].point
                end = context.graph.nodes[edge.target]["record"].point
                cv2.line(image, start, end, (169, 172, 157), 1)
        for node in building.navigation_nodes:
            if node.floor_id == floor_id:
                cv2.circle(image, node.point, 1, (62, 91, 70), -1)
        for portal in building.portals:
            if portal.floor_id == floor_id:
                active = (
                    portal.review_status != "candidate" and portal.traversal.available
                    and portal.type != "unknown"
                )
                color = (48, 151, 30) if active else (20, 143, 228)
                cv2.line(image, *portal.segment, color, 3, cv2.LINE_AA)

        for observation in floor.label_observations:
            x, y, width, height = observation.detection.box
            color = (105, 74, 28) if observation.region_id else (30, 126, 214)
            cv2.rectangle(image, (x - 1, y - 1), (x + width, y + height), color, 1)
        for region in building.regions:
            if region.floor_id == floor_id and region.label and region.label_source == "correction":
                point = region.polygon[0]
                cv2.putText(image, region.label, (point[0], max(12, point[1] - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, .42, (69, 53, 30), 1, cv2.LINE_AA)
        output.append(_write(image, Path(directory) / f"{floor_id}-graph.png"))
    return output


def write_route_overlay(route: RouteResult, building: Building, path: str | Path) -> Path:
    floors = {floor.floor_id: floor for floor in building.floors}
    nodes = {node.node_id: node for node in building.navigation_nodes}
    images = {}
    for floor_path in route.floor_paths:
        floor_id = floor_path.floor_id
        if floor_id not in images:
            images[floor_id] = _background(building, floors[floor_id])
        image = images[floor_id]
        if len(floor_path.points) >= 2:
            points = np.asarray(floor_path.points, np.int32)
            cv2.polylines(image, [points], False, (255, 255, 255), 6, cv2.LINE_AA)
            cv2.polylines(image, [points], False, ROUTE_COLOR, 3, cv2.LINE_AA)
    for transition in route.floor_transitions:
        for node_id in (transition.from_node_id, transition.to_node_id):
            node = nodes[node_id]
            cv2.circle(images[node.floor_id], node.point, 7, TRANSITION_COLOR, -1, cv2.LINE_AA)
    start, end = nodes[route.node_path[0]], nodes[route.node_path[-1]]
    for node, color in ((start, START_COLOR), (end, END_COLOR)):
        cv2.circle(images[node.floor_id], node.point, 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(images[node.floor_id], node.point, 5, color, -1, cv2.LINE_AA)

    if len(images) == 1:
        return _write(next(iter(images.values())), path)
    heading, gap = 30, 10
    height = max(image.shape[0] for image in images.values()) + heading
    width = sum(image.shape[1] for image in images.values()) + gap * (len(images) - 1)
    composite = np.full((height, width, 3), (244, 246, 248), np.uint8)
    left = 0
    for floor_id, image in images.items():
        h, w = image.shape[:2]
        composite[heading:heading + h, left:left + w] = image
        cv2.putText(composite, floors[floor_id].name, (left + 12, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (48, 48, 48), 1, cv2.LINE_AA)
        left += w + gap
    return _write(composite, path)
