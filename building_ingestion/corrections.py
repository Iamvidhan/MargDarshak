import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from .errors import NavigationError
from .schemas import (
    FloorIdentifier, Identifier, Model, Name, Nonnegative, Pixel, Polygon, PortalType,
    RegionType, Traversal, VerticalType,
)


class RegionCorrection(Model):
    region_id: Identifier
    polygon: Polygon | None = None
    type: RegionType | None = None
    label: Name | None = None
    aliases: list[Name] | None = None
    walkable: bool | None = None
    accessible: bool | None = None


class PortalCorrection(Model):
    portal_id: Identifier
    remove: bool = False
    type: PortalType = "door"
    segment: tuple[Pixel, Pixel] | None = None
    region_ids: tuple[Identifier, Identifier] | None = None
    traversal: Traversal = Field(default_factory=Traversal)


class LabelCorrection(Model):
    center: Pixel
    region_id: Identifier | None  # null explicitly ignores the OCR label.


class WaypointCorrection(Model):
    node_id: Identifier
    point: Pixel
    region_id: Identifier
    type: Literal["waypoint", "junction", "stairs_landing", "elevator_landing"] = "waypoint"


class WaypointConnection(Model):
    source: Identifier
    target: Identifier
    traversal: Traversal = Field(default_factory=Traversal)


class FloorCorrection(Model):
    floor_id: FloorIdentifier
    level: int
    name: Name
    metres_per_pixel: Annotated[float, Field(gt=0)] | None = None
    reviewed: bool = False
    regions: list[RegionCorrection] = Field(default_factory=list)
    portals: list[PortalCorrection] = Field(default_factory=list)
    blocked_polygons: list[Polygon] = Field(default_factory=list)
    labels: list[LabelCorrection] = Field(default_factory=list)
    waypoints: list[WaypointCorrection] = Field(default_factory=list)
    connections: list[WaypointConnection] = Field(default_factory=list)


class VerticalCorrection(Model):
    connection_id: Identifier
    type: VerticalType
    name: Name
    landing_node_ids: tuple[Identifier, Identifier]
    cost: Nonnegative
    traversal: Traversal = Field(default_factory=Traversal)


class Corrections(Model):
    schema_version: Literal["1.0"] = "1.0"
    floors: list[FloorCorrection] = Field(default_factory=list)
    vertical_connections: list[VerticalCorrection] = Field(default_factory=list)


def load_corrections(value: Corrections | dict | str | Path | None) -> Corrections:
    if value is None:
        return Corrections()
    try:
        if isinstance(value, (str, Path)):
            value = json.loads(Path(value).read_text(encoding="utf-8"))
        if isinstance(value, Corrections):
            value = value.model_dump(exclude_unset=True)
        return Corrections.model_validate(value)
    except (OSError, ValueError, ValidationError) as exc:
        raise NavigationError("SCHEMA_INVALID", f"Invalid corrections: {exc}") from exc
