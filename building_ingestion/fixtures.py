"""Render the small, opt-in tinted fixture convention used by tests and the demo."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .schemas import Pixel
from .semantic import PALETTE

WIDTH, HEIGHT = 480, 340


@dataclass(frozen=True)
class Area:
    key: str
    kind: str
    rectangles: tuple[tuple[Pixel, Pixel], ...]
    label: str | None = None
    label_center: Pixel | None = None

    def region_id(self, floor_id: str) -> str:
        left = min(rect[0][0] for rect in self.rectangles)
        top = min(rect[0][1] for rect in self.rectangles)
        return f"{floor_id}:{self.kind}:{left}:{top}"


@dataclass(frozen=True)
class Door:
    key: str
    wall_center: Pixel
    segment: tuple[Pixel, Pixel]
    areas: tuple[str, str]


@dataclass(frozen=True)
class Scene:
    areas: tuple[Area, ...]
    walls: tuple[tuple[Pixel, Pixel], ...]
    doors: tuple[Door, ...]
    solid_wall_rectangles: tuple[tuple[Pixel, Pixel], ...] = ()


SIMPLE = Scene(
    areas=(
        Area("a", "room", (((55, 35), (153, 128)),), "101", (108, 83)),
        Area("b", "room", (((185, 35), (290, 128)),), "102", (240, 83)),
        Area("exit", "room", (((229, 239), (330, 308)),), "EXIT", (278, 270)),
        Area("hall", "corridor", (((35, 143), (397, 196)), ((345, 194), (397, 308)))),
    ),
    walls=(
        ((28, 136), (404, 136)), ((28, 136), (28, 203)), ((28, 203), (337, 203)),
        ((404, 136), (404, 315)), ((337, 203), (337, 315)), ((337, 315), (404, 315)),
        ((48, 28), (160, 28)), ((48, 28), (48, 136)), ((160, 28), (160, 136)),
        ((178, 28), (297, 28)), ((178, 28), (178, 136)), ((297, 28), (297, 136)),
        ((222, 232), (337, 232)), ((222, 232), (222, 315)), ((222, 315), (337, 315)),
    ),
    doors=(
        Door("door-101", (105, 136), ((105, 122), (105, 151)), ("a", "hall")),
        Door("door-102", (239, 136), ((239, 122), (239, 151)), ("b", "hall")),
        Door("door-exit", (337, 274), ((320, 274), (354, 274)), ("exit", "hall")),
    ),
)

OBSTACLE = Scene(
    areas=(
        Area("left", "room", (((32, 65), (82, 167)),), "301", (56, 112)),
        Area("right", "room", (((397, 65), (452, 167)),), "302", (425, 112)),
        Area("closed", "room", (((171, 285), (300, 325)),), "399", (234, 305)),
        Area("hall", "corridor", (((97, 34), (382, 260)),)),
    ),
    walls=(
        ((90, 27), (389, 27)), ((90, 27), (90, 267)), ((389, 27), (389, 267)),
        ((90, 267), (389, 267)), ((25, 58), (90, 58)), ((25, 58), (25, 174)),
        ((25, 174), (90, 174)), ((389, 58), (459, 58)), ((459, 58), (459, 174)),
        ((389, 174), (459, 174)), ((164, 278), (307, 278)), ((164, 278), (164, 332)),
        ((307, 278), (307, 332)), ((164, 332), (307, 332)),
    ),
    doors=(
        Door("door-left", (90, 113), ((76, 113), (104, 113)), ("left", "hall")),
        Door("door-right", (389, 113), ((404, 113), (375, 113)), ("right", "hall")),
    ),
    solid_wall_rectangles=(((198, 85), (285, 189)),),
)


def _upper_scene(floor: int) -> Scene:
    room_left = 53 if floor == 1 else 80
    room_label = "110" if floor == 1 else "210"
    return Scene(
        areas=(
            Area("room", "room", (((room_left, 37), (room_left + 110, 124)),), room_label, (room_left + 55, 81)),
            Area("hall", "corridor", (((35, 142), (436, 211)),)),
            Area("stairs", "stairs", (((245, 228), (330, 308)),), "STAIR", (287, 275)),
            Area("lift", "elevator", (((352, 228), (436, 308)),), "LIFT", (394, 283)),
        ),
        walls=(
            ((28, 134), (443, 134)), ((28, 134), (28, 219)),
            ((443, 134), (443, 315)), ((28, 219), (443, 219)),
            ((room_left - 7, 30), (room_left + 117, 30)),
            ((room_left - 7, 30), (room_left - 7, 134)),
            ((room_left + 117, 30), (room_left + 117, 134)),
            ((238, 219), (238, 315)), ((337, 219), (337, 315)),
            ((238, 315), (337, 315)), ((345, 219), (345, 315)),
            ((345, 315), (443, 315)),
        ),
        doors=(
            Door(f"door-{room_label}", (room_left + 55, 134),
                 ((room_left + 55, 118), (room_left + 55, 150)), ("room", "hall")),
            Door(f"door-stairs-{floor}", (288, 219), ((288, 236), (288, 203)), ("stairs", "hall")),
            Door(f"door-lift-{floor}", (394, 219), ((394, 236), (394, 203)), ("lift", "hall")),
        ),
    )


def render_scene(scene: Scene, path: Path, *, sealed: frozenset[str] = frozenset()) -> None:
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    for start, end in scene.walls:
        cv2.line(image, start, end, (15, 15, 15), 5)
    for start, end in scene.solid_wall_rectangles:
        cv2.rectangle(image, start, end, (15, 15, 15), -1)
    for door in scene.doors:
        if door.key not in sealed:
            x, y = door.wall_center
            cv2.rectangle(image, (x - 9, y - 9), (x + 9, y + 9), (255, 255, 255), -1)
    for area in scene.areas:
        for start, end in area.rectangles:
            # The obstacle wall is printed over the corridor tint.
            cv2.rectangle(image, start, end, PALETTE[area.kind], -1)
        if area.label is not None and area.label_center is not None:
            font = cv2.FONT_HERSHEY_SIMPLEX
            room_width = area.rectangles[0][1][0] - area.rectangles[0][0][0]
            expanded = 1.02 if len(area.label) < 5 and room_width >= 70 else .72
            (width, height), _ = cv2.getTextSize(area.label, font, expanded, 2)
            x, y = area.label_center
            cv2.putText(image, area.label, (x - width // 2, y + height // 2), font,
                        expanded, (135, 135, 135), 2, cv2.LINE_AA)
    for start, end in scene.solid_wall_rectangles:
        cv2.rectangle(image, start, end, (15, 15, 15), -1)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write fixture {path}")


def _annotations(scene: Scene, floor: int) -> dict:
    floor_id = f"f{floor}"
    keys = {area.key: area.region_id(floor_id) for area in scene.areas}
    return {
        "floor_id": floor_id, "level": floor, "name": f"Floor {floor}", "reviewed": True,
        "regions": [
            {"region_id": keys[area.key], "accessible": area.kind != "stairs"}
            for area in scene.areas
        ],
        "portals": [
            {
                "portal_id": door.key, "region_ids": [keys[key] for key in door.areas],
                "segment": door.segment, "traversal": {"accessible": "stairs" not in door.areas},
            }
            for door in scene.doors
        ],
        "waypoints": [
            {"node_id": f"{floor_id}-{key}", "region_id": keys[key], "point": [x, 244],
             "type": kind}
            for key, x, kind in (("stairs", 288, "stairs_landing"), ("lift", 394, "elevator_landing"))
            if key in keys
        ],
    }


def generate_fixtures(directory: str | Path) -> Path:
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    first, second = _upper_scene(1), _upper_scene(2)
    scenes = {"simple_floor": SIMPLE, "obstacle_floor": OBSTACLE, "floor_1": first, "floor_2": second}
    for name, scene in scenes.items():
        render_scene(scene, output / f"{name}.png")
    corrections = {
        "simple_floor": {"floors": [_annotations(SIMPLE, 1)]},
        "obstacle_floor": {"floors": [_annotations(OBSTACLE, 1)]},
        "multi_floor": {
            "floors": [_annotations(first, 1), _annotations(second, 2)],
            "vertical_connections": [
                {
                    "connection_id": "main-stairs", "type": "stairs", "name": "Main staircase",
                    "landing_node_ids": ["f1-stairs", "f2-stairs"], "cost": 40,
                    "traversal": {"accessible": False},
                },
                {
                    "connection_id": "main-lift", "type": "elevator", "name": "Main lift",
                    "landing_node_ids": ["f1-lift", "f2-lift"], "cost": 60,
                    "traversal": {"accessible": True},
                },
            ],
        },
    }
    for name, correction in corrections.items():
        (output / f"{name}.corrections.json").write_text(
            json.dumps(correction, indent=2) + "\n", encoding="utf-8",
        )
    return output
