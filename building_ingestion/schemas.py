from datetime import datetime, timezone
from math import isfinite
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_serializer, model_validator

SCHEMA_VERSION = "1.0"
TOOL_VERSION = "1.0.0"

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")]
FloorIdentifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,79}$")]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Confidence = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Dimension = Annotated[int, Field(ge=1, le=10_000)]
Pixel = tuple[int, int]
Polygon = Annotated[list[Pixel], Field(min_length=3, max_length=512)]
Span = tuple[int, int, int]
RegionType = Literal["room", "corridor", "lobby", "stairs", "elevator", "unknown"]
PortalType = Literal["door", "opening", "entrance", "unknown"]
VerticalType = Literal["stairs", "elevator"]
Direction = Literal["both", "forward", "reverse"]
Review = Literal["candidate", "supported_convention", "reviewed"]
Source = Literal["image", "correction", "derived"]
Assurance = Literal["review_required", "supported_convention", "reviewed"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_assignment=True)


class CoordinateSystem(Model):
    origin: Literal["top_left"] = "top_left"
    x_axis: Literal["right"] = "right"
    y_axis: Literal["down"] = "down"
    unit: Literal["px"] = "px"


class Traversal(Model):
    direction: Direction = "both"
    available: bool = True
    accessible: bool | None = None


class OCRDetection(Model):
    text: Name
    confidence: Confidence
    box: tuple[int, int, int, int]  # Left, top, width, height.
    center: Pixel
    source_engine: Name
    normalized_label: Name | None = None

    @model_validator(mode="after")
    def check_box(self):
        x, y, width, height = self.box
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise ValueError("OCR box must be nonempty and start inside the image")
        if not (x <= self.center[0] < x + width and y <= self.center[1] < y + height):
            raise ValueError("OCR center must be inside the box")
        return self


class LabelObservation(Model):
    detection: OCRDetection
    region_id: Identifier | None = None
    anchor_node_id: Identifier | None = None
    candidates: list[Identifier] = Field(default_factory=list)
    status: Literal["contained", "nearby", "ambiguous", "unassociated", "reviewed"]

    @model_serializer(mode="wrap")
    def serialize_observation(self, handler):
        payload = handler(self)
        if self.anchor_node_id is None:
            payload.pop("anchor_node_id", None)
        return payload


class Floor(Model):
    floor_id: FloorIdentifier
    level: int
    name: Name
    image_path: Name
    width: Dimension
    height: Dimension
    metres_per_pixel: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    extraction_status: Assurance
    wall_spans: list[Span] = Field(default_factory=list)
    blocked_spans: list[Span] = Field(default_factory=list)
    label_observations: list[LabelObservation] = Field(default_factory=list)


class Region(Model):
    region_id: Identifier
    floor_id: FloorIdentifier
    type: RegionType
    polygon: Polygon
    label: Name | None = None
    aliases: list[Name] = Field(default_factory=list)
    confidence: Confidence | None = None
    source: Source
    geometry_source: Source
    label_source: Source | None = None
    accessible: bool | None = None
    review_status: Review
    walkable: bool = False
    walkable_spans: list[Span] = Field(default_factory=list)
    access_node_id: Identifier | None = None


class Portal(Model):
    portal_id: Identifier
    floor_id: FloorIdentifier
    type: PortalType = "door"
    segment: tuple[Pixel, Pixel]
    region_ids: tuple[Identifier, Identifier]
    confidence: Confidence | None = None
    source: Source
    review_status: Review
    traversal: Traversal = Field(default_factory=Traversal)


class NavigationNode(Model):
    node_id: Identifier
    floor_id: FloorIdentifier
    x: int
    y: int
    type: Literal["waypoint", "junction", "room_entrance", "stairs_landing", "elevator_landing"]
    region_id: Identifier | None = None
    source: Source = "derived"

    @property
    def point(self) -> Pixel:
        return self.x, self.y


class NavigationEdge(Model):
    source: Identifier
    target: Identifier
    floor_id: Identifier | None = None
    type: Literal["corridor", "doorway", "room_access", "vertical"]
    cost: Nonnegative
    pixel_length: Nonnegative | None = None
    accessible: bool | None = None
    provenance: Source
    review_status: Review
    portal_id: Identifier | None = None
    vertical_connection_id: Identifier | None = None


class VerticalConnection(Model):
    connection_id: Identifier
    type: VerticalType
    name: Name
    landing_node_ids: tuple[Identifier, Identifier]
    cost: Nonnegative
    traversal: Traversal = Field(default_factory=Traversal)
    source: Source = "correction"
    review_status: Review = "reviewed"


class ExtractionWarning(Model):
    code: Name
    severity: Literal["info", "warning", "error"] = "warning"
    message: Name
    floor_id: Identifier | None = None
    object_ref: str | None = None
    confidence: Confidence | None = None
    review_status: Review | None = None


class Metadata(Model):
    extraction_tool_version: str = TOOL_VERSION
    created_at: AwareDatetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    image_fingerprints: dict[FloorIdentifier, Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    review_summary: dict[FloorIdentifier, Assurance] = Field(default_factory=dict)


class Building(Model):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    building_id: Identifier
    name: Name
    coordinate_system: CoordinateSystem = Field(default_factory=CoordinateSystem)
    floors: Annotated[list[Floor], Field(min_length=1)]
    regions: list[Region] = Field(default_factory=list)
    portals: list[Portal] = Field(default_factory=list)
    navigation_nodes: list[NavigationNode] = Field(default_factory=list)
    navigation_edges: list[NavigationEdge] = Field(default_factory=list)
    vertical_connections: list[VerticalConnection] = Field(default_factory=list)
    extraction_warnings: list[ExtractionWarning] = Field(default_factory=list)
    metadata: Metadata = Field(default_factory=Metadata)


class RoutePreferences(Model):
    avoid_stairs: bool = False
    wheelchair_accessible: bool = False


class RouteRequest(Model):
    start: Name
    destination: Name
    preferences: RoutePreferences = Field(default_factory=RoutePreferences)
    initial_heading: float | None = None

    @model_validator(mode="after")
    def check_heading(self):
        if self.initial_heading is not None and not isfinite(self.initial_heading):
            raise ValueError("initial_heading must be finite")
        return self


class FloorPath(Model):
    floor_id: FloorIdentifier
    points: list[Pixel]
    node_ids: list[Identifier]
    metres_per_pixel: float | None
    distance_unit: Literal["px"] = "px"


class FloorTransition(Model):
    connection_id: Identifier
    type: VerticalType
    from_floor_id: FloorIdentifier
    to_floor_id: FloorIdentifier
    from_node_id: Identifier
    to_node_id: Identifier


class RouteStep(Model):
    action: Literal[
        "proceed", "continue_straight", "slight_left", "slight_right", "turn_left", "turn_right",
        "turn_around", "take_stairs", "take_elevator", "arrive",
    ]
    instruction: Name
    start_node_id: Identifier | None = None
    end_node_id: Identifier | None = None
    floor_id: FloorIdentifier
    distance: Nonnegative | None = None
    distance_unit: Literal["px", "m"] | None = None
    target_landmark: Name | None = None
    transition_type: VerticalType | None = None
    target_floor_id: Identifier | None = None


class RouteResult(Model):
    building_id: Identifier
    start_id: Identifier
    destination_id: Identifier
    node_path: list[Identifier]
    floor_paths: list[FloorPath]
    floor_transitions: list[FloorTransition]
    cost: Nonnegative
    cost_unit: Literal["relative_cost"] = "relative_cost"
    warnings: list[ExtractionWarning]
    assurance: Assurance
    steps: list[RouteStep] = Field(default_factory=list)
