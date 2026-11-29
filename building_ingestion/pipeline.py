from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import AwareDatetime, Field, ValidationError

from .corrections import Corrections, FloorCorrection, load_corrections
from .errors import NavigationError
from .graph_builder import GraphConfig, accessible_if_known, build_navigation_graph, directions
from .ocr import OCRConfig, OCRProvider, extract_labels
from .preprocessing import PreprocessingConfig, preprocess_floorplan
from .schemas import Building, Metadata, Model, Name, NavigationEdge, VerticalConnection
from .semantic import SemanticConfig, extract_semantic_map
from .validation import validate_graph
from .visualization import write_floor_diagnostics


class IngestionOptions(Model):
    name: Name | None = None
    created_at: AwareDatetime | None = None
    debug_directory: Path | None = Field(default=None, exclude=True)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    semantic: SemanticConfig = Field(default_factory=SemanticConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    ocr_provider: OCRProvider | None = Field(default=None, exclude=True)
    require_routable: bool = False
    on_stage: Callable[[str], None] | None = Field(default=None, exclude=True)


def _extra_vertical_edges(connections, nodes, regions):
    by_id = {node.node_id: node for node in nodes}
    by_region = {region.region_id: region for region in regions}
    for connection in connections:
        if not connection.traversal.available or connection.review_status != "reviewed":
            continue
        for source, target in directions(*connection.landing_node_ids, connection.traversal.direction):
            first, second = by_id.get(source), by_id.get(target)
            if first is None or second is None:
                raise NavigationError(
                    "INVALID_GRAPH", f"Vertical connection {connection.connection_id} names an unknown landing.",
                )
            yield NavigationEdge(
                source=source, target=target, type="vertical", cost=connection.cost,
                provenance=connection.source, review_status=connection.review_status,
                vertical_connection_id=connection.connection_id,
                accessible=accessible_if_known(
                    connection.type == "elevator", connection.traversal.accessible,
                    by_region[first.region_id].accessible, by_region[second.region_id].accessible,
                ),
            )


def ingest_building(
    floorplan_paths: Sequence[str | Path] | str | Path, building_id: str,
    corrections: Corrections | dict | str | Path | None = None,
    options: IngestionOptions | dict | None = None,
) -> Building:
    paths = [floorplan_paths] if isinstance(floorplan_paths, (str, Path)) else list(floorplan_paths)
    if not paths:
        raise NavigationError("INVALID_IMAGE", "Provide at least one floor plan image.")
    try:
        config = options if isinstance(options, IngestionOptions) else IngestionOptions.model_validate(options or {})
    except ValidationError as exc:
        raise NavigationError("SCHEMA_INVALID", f"Invalid ingestion options: {exc}") from exc
    declarations = load_corrections(corrections)
    floor_corrections = declarations.floors or [
        FloorCorrection(floor_id=f"f{index}", level=index, name=f"Floor {index}")
        for index in range(1, len(paths) + 1)
    ]
    if len(floor_corrections) != len(paths) or len({floor.floor_id for floor in floor_corrections}) != len(paths):
        raise NavigationError("SCHEMA_INVALID", "Declare one distinct floor ID per image in input order.")

    on_stage = config.on_stage or (lambda _stage: None)
    graphs = []
    fingerprints = {}
    for path, correction in zip(paths, floor_corrections):
        on_stage(f"Preprocessing · {correction.floor_id}")
        images = preprocess_floorplan(path, config.preprocessing)
        on_stage(f"OCR · {correction.floor_id}")
        detections = extract_labels(images.ocr_image, config.ocr, provider=config.ocr_provider)
        on_stage(f"Semantic mapping · {correction.floor_id}")
        semantic = extract_semantic_map(images, detections, correction, config=config.semantic)
        if config.debug_directory is not None:
            write_floor_diagnostics(images, semantic, config.debug_directory)
        on_stage(f"Graph generation · {correction.floor_id}")
        graphs.append(build_navigation_graph(semantic, config.graph))
        fingerprints[correction.floor_id] = images.fingerprint

    nodes = [node for graph in graphs for node in graph.nodes]
    edges = [edge for graph in graphs for edge in graph.edges]
    regions = [region for graph in graphs for region in graph.regions]
    floors = [graph.floor for graph in graphs]
    try:
        verticals = [VerticalConnection.model_validate(item.model_dump()) for item in declarations.vertical_connections]
        edges.extend(_extra_vertical_edges(verticals, nodes, regions))
        metadata = Metadata(
            image_fingerprints=fingerprints,
            limitations=[
                "Wall detection and OCR depend on the drawing and image quality.",
                "Portal and vertical connectivity require explicit confirmation.",
                "The route is based on the plan geometry and contains no live localization.",
            ],
            review_summary={floor.floor_id: floor.extraction_status for floor in floors},
            **({"created_at": config.created_at} if config.created_at is not None else {}),
        )
        building = Building(
            building_id=building_id, name=config.name or building_id, floors=floors, regions=regions,
            portals=[portal for graph in graphs for portal in graph.portals], navigation_nodes=nodes,
            navigation_edges=edges, vertical_connections=verticals, metadata=metadata,
            extraction_warnings=[warning for graph in graphs for warning in graph.warnings],
        )
    except ValidationError as exc:
        raise NavigationError("SCHEMA_INVALID", f"Invalid building data: {exc}") from exc
    on_stage("Graph validation")
    report = validate_graph(building)
    building.extraction_warnings.extend(report.warnings)
    if config.require_routable:
        needs_review = [floor.floor_id for floor in floors if floor.extraction_status == "review_required"]
        if needs_review or not any(edge.type == "doorway" for edge in edges):
            raise NavigationError(
                "EXTRACTION_REVIEW_REQUIRED",
                "Approve geometry and at least one valid portal before exporting a routable building.",
                issues=needs_review or ["No approved traversable portal."],
            )
    return building
