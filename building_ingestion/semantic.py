from dataclasses import dataclass, replace
from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from .architectural import enclosure_barriers, location_text
from .corrections import FloorCorrection
from .errors import NavigationError
from .geometry import MAX_REGION_MASK_PIXELS, pixel_is_set, polygon_mask, segment_pixels, validate_polygon
from .ocr import normalize_label
from .preprocessing import PreprocessingResult
from .schemas import (
    ExtractionWarning, Floor, LabelObservation, Model, OCRDetection, Pixel, Portal, Region,
)

# BGR values in the documented, opt-in fixture convention.
PALETTE = {
    "room": (235, 246, 255), "corridor": (224, 243, 219),
    "lobby": (248, 231, 228), "stairs": (214, 229, 253), "elevator": (250, 222, 251),
}


class SemanticConfig(Model):
    convention: Literal["unclassified", "tinted_v1"] = "unclassified"
    architectural_fallback: bool = False
    minimum_region_pixels: int = Field(default=150, ge=4)
    label_proximity_px: float = Field(default=12, ge=0, le=100)


@dataclass
class SemanticMap:
    floor: Floor
    regions: list[Region]
    portals: list[Portal]
    wall_mask: np.ndarray
    blocked_mask: np.ndarray
    walkable_mask: np.ndarray
    unknown_mask: np.ndarray
    region_masks: dict[str, np.ndarray]
    warnings: list[ExtractionWarning]
    corrections: FloorCorrection
    provisional_regions: frozenset[str] = frozenset()


def _solid_shape(mask: np.ndarray) -> list[Pixel] | None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    for tolerance in (0.0, 0.5, 1.0, 2.0, 4.0):
        shape = cv2.approxPolyDP(contour, tolerance, True).reshape(-1, 2).tolist()
        if not 3 <= len(shape) <= 512:
            continue
        polygon = [tuple(point) for point in shape]
        try:
            validate_polygon(polygon, mask.shape[1], mask.shape[0])
        except ValueError:
            continue
        return polygon
    # The associated raster retains the exact component, including narrow spurs
    # and holes that cannot be represented by a single simple polygon.
    x, y, width, height = cv2.boundingRect(contour)
    if width > 1 and height > 1:
        return [(x, y), (x + width - 1, y), (x + width - 1, y + height - 1), (x, y + height - 1)]
    return None


def _detect_regions(result: PreprocessingResult, config: SemanticConfig, floor_id: str):
    convention = config.convention == "tinted_v1"
    if convention:
        masks = {}
        gray = cv2.cvtColor(result.normalized_color, cv2.COLOR_BGR2GRAY)
        for kind, color in PALETTE.items():
            lower, upper = np.clip(np.array(color) - 5, 0, 255), np.clip(np.array(color) + 5, 0, 255)
            raw = cv2.inRange(result.normalized_color, tuple(lower.tolist()), tuple(upper.tolist()))
            # Repair small holes from text inside a tint while preserving obstructions.
            closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)) > 0
            tint_gray = int(cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_BGR2GRAY)[0, 0])
            masks[kind] = (raw > 0) | (closed & (gray < tint_gray - 5))
    else:
        masks = {"unknown": ~result.wall_mask}

    regions = {}
    region_masks = {}
    id_counts: dict[str, int] = {}
    for kind, mask in masks.items():
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (mask & ~result.wall_mask).astype(np.uint8), connectivity=4,
        )
        for index in range(1, count):
            x, y, width, height, area = (int(value) for value in stats[index])
            if area < config.minimum_region_pixels:
                continue
            if not convention and (x == 0 or y == 0 or x + width == result.width or y + height == result.height):
                continue
            local = labels[y:y + height, x:x + width] == index
            outline = _solid_shape(local)
            if outline is None:
                continue
            polygon = [(px + x, py + y) for px, py in outline]
            base_id = f"{floor_id}:{kind}:{x}:{y}"
            count_for_id = id_counts.get(base_id, 0) + 1
            id_counts[base_id] = count_for_id
            region_id = base_id if count_for_id == 1 else f"{base_id}:{count_for_id}"
            regions[region_id] = Region(
                region_id=region_id, floor_id=floor_id, type=kind, polygon=polygon, source="image",
                geometry_source="image", confidence=.80 if convention else .35, walkable=convention,
                review_status="supported_convention" if convention else "candidate",
            )
            if len(regions) * mask.size > MAX_REGION_MASK_PIXELS:
                raise NavigationError("EXTRACTION_REVIEW_REQUIRED", "The floor has too many raster regions for its size.")
            region_masks[region_id] = labels == index
    return regions, region_masks


def _apply_regions(regions, masks, correction, width, height):
    seen = set()
    for change in correction.regions:
        key = change.region_id
        if key in seen:
            raise ValueError(f"Duplicate region correction {key}.")
        seen.add(key)
        region = regions.get(key)
        updates = change.model_dump(exclude_unset=True, exclude={"region_id"})
        for field in ("polygon", "type", "walkable", "aliases"):
            if field in updates and updates[field] is None:
                raise ValueError(f"Use an explicit value for {key}.{field}.")
        if region is None and (change.polygon is None or change.type is None):
            raise ValueError(f"New region {key} requires a polygon and type.")
        if change.polygon is not None:
            validate_polygon(change.polygon, width, height)
            if key not in masks and (len(masks) + 1) * width * height > MAX_REGION_MASK_PIXELS:
                raise NavigationError("EXTRACTION_REVIEW_REQUIRED", "The floor has too many raster regions for its size.")
            masks[key] = polygon_mask(change.polygon, width, height)
            updates["geometry_source"] = "correction"
            updates["confidence"] = None
        if "label" in updates:
            updates["label_source"] = "correction"
        # A reviewer must explicitly authorize a previously walkable tint's
        # changed boundary, or a candidate geometry becoming walkable.
        if "polygon" in updates and "walkable" not in updates:
            updates["walkable"] = False
        record = region.model_dump() if region else {
            "region_id": key, "floor_id": correction.floor_id, "geometry_source": "correction",
        }
        record.update(updates, source="correction", review_status="reviewed")
        regions[key] = Region.model_validate(record)
        if regions[key].walkable and regions[key].type == "unknown":
            raise ValueError(f"Walkable region {key} needs a confirmed type.")


def associate_labels(
    detections: list[OCRDetection], regions: list[Region], proximity_px: float = 12,
    overrides: dict[Pixel, str | None] | None = None,
) -> list[LabelObservation]:
    contours = {
        region.region_id: np.asarray(region.polygon, np.int32)
        for region in regions
    }
    observations = []
    for detection in detections:
        if overrides is not None and detection.center in overrides:
            observations.append(LabelObservation(
                detection=detection, region_id=overrides[detection.center], status="reviewed",
            ))
            continue
        distances = [
            (region_id, cv2.pointPolygonTest(contour, detection.center, True))
            for region_id, contour in contours.items()
        ]
        hits = [key for key, distance in distances if distance >= 0]
        candidates = hits or [key for key, distance in distances if distance >= -proximity_px]
        status = "unassociated"
        if len(candidates) > 1:
            status = "ambiguous"
        elif candidates:
            status = "contained" if hits else "nearby"
        observations.append(LabelObservation(
            detection=detection, status=status, candidates=sorted(candidates),
            region_id=candidates[0] if len(candidates) == 1 else None,
        ))
    return observations


def _label_overrides(detections, regions, correction):
    overrides = {}
    for item in correction.labels:
        if item.center in overrides or sum(d.center == item.center for d in detections) != 1:
            raise ValueError(f"Label override at {item.center} needs one matching OCR observation.")
        if item.region_id is not None and item.region_id not in regions:
            raise ValueError(f"Label override refers to unknown region {item.region_id}.")
        overrides[item.center] = item.region_id
    return overrides


def _opening_candidates(walls, masks, floor_id, gap_px=31, probe_px=16, rejected=None):
    candidates = {}

    def reject(reason):
        if rejected is not None:
            rejected[reason] = rejected.get(reason, 0) + 1

    for kernel in ((1, gap_px), (gap_px, 1)):
        axis = 0 if kernel[0] == 1 else 1
        # Closing is used only to propose interruptions in a wall stroke.
        closed = cv2.morphologyEx(walls.astype(np.uint8), cv2.MORPH_CLOSE, np.ones(kernel, np.uint8))
        gap = closed.astype(bool) & ~walls
        count, _, stats, centers = cv2.connectedComponentsWithStats(gap.astype(np.uint8), connectivity=4)
        height, width = walls.shape
        for i in range(1, count):
            x, y, w, h, _ = (int(value) for value in stats[i])
            if x == 0 or y == 0 or x + w == width or y + h == height:
                reject('image boundary')
                continue
            if (axis == 0 and w < max(5, h)) or (axis == 1 and h < max(5, w)):
                reject('gap too small or inconsistent with wall direction')
                continue
            cx, cy = (int(round(value)) for value in centers[i])
            ends = []
            for sign in (-1, 1):
                for offset in range(2, probe_px + 1):
                    point = (cx, cy + sign * offset) if axis == 0 else (cx + sign * offset, cy)
                    matches = [key for key, mask in masks.items() if pixel_is_set(mask, point)]
                    if len(matches) == 1:
                        ends.append((point, matches[0]))
                        break
            if len(ends) != 2 or ends[0][1] == ends[1][1]:
                reject('no two distinct interior regions')
                continue
            if any(walls[py, px] for px, py in segment_pixels(ends[0][0], ends[1][0])):
                reject('crosses detected wall')
                continue
            portal_id = f"{floor_id}:gap:{axis}:{cx}:{cy}"
            candidates[portal_id] = Portal(
                portal_id=portal_id, floor_id=floor_id, type="unknown", segment=(ends[0][0], ends[1][0]),
                region_ids=(ends[0][1], ends[1][1]), confidence=.4, source="image",
                review_status="candidate",
            )
            if len(candidates) >= 100:
                return candidates
    return candidates


def _apply_portals(portals, correction, regions, masks, forbidden):
    seen = set()
    for change in correction.portals:
        key = change.portal_id
        if key in seen:
            raise ValueError(f"Duplicate portal correction {key}.")
        seen.add(key)
        candidate = portals.get(key)
        if change.remove:
            if candidate is None or change.model_fields_set - {"portal_id", "remove"}:
                raise ValueError(f"Removing {key} requires a known candidate ID and no other fields.")
            del portals[key]
            continue
        segment = change.segment or (candidate.segment if candidate else None)
        region_ids = change.region_ids or (candidate.region_ids if candidate else None)
        if segment is None or region_ids is None or segment[0] == segment[1] or region_ids[0] == region_ids[1]:
            raise ValueError(f"Portal {key} needs two distinct endpoints and regions.")
        for point, region_id in zip(segment, region_ids):
            if region_id not in regions or not regions[region_id].walkable:
                raise ValueError(f"Portal {key} needs two walkable regions.")
            if not pixel_is_set(masks[region_id], point):
                raise ValueError(f"Portal {key} endpoint {point} is outside walkable region {region_id}.")
        pixels = list(segment_pixels(*segment))
        if any(forbidden[y, x] for x, y in pixels):
            raise ValueError(f"Portal {key} crosses a wall or blocked pixel.")
        if any(mask[y, x] for other, mask in masks.items() if other not in region_ids for x, y in pixels):
            raise ValueError(f"Portal {key} crosses a third walkable region.")
        portals[key] = Portal(
            portal_id=key, floor_id=correction.floor_id, type=change.type, segment=segment,
            region_ids=region_ids, source="correction", review_status="reviewed", traversal=change.traversal,
        )
    # A nearby observation of the same approved opening supplies no additional connectivity.
    reviewed = [portal for portal in portals.values() if portal.review_status == "reviewed"]
    for key, portal in list(portals.items()):
        if portal.review_status != "candidate":
            continue
        midpoint = np.mean(portal.segment, axis=0)
        if any(
            set(other.region_ids) == set(portal.region_ids)
            and np.linalg.norm(midpoint - np.mean(other.segment, axis=0)) <= 15
            for other in reviewed
        ):
            del portals[key]


def extract_semantic_map(
    preprocessing_result: PreprocessingResult, ocr_detections: list[OCRDetection],
    corrections: FloorCorrection | None = None, *, config: SemanticConfig | None = None,
) -> SemanticMap:
    result = preprocessing_result
    config = config or SemanticConfig()
    correction = corrections or FloorCorrection(floor_id="f1", level=1, name="Floor 1")
    floor_id = correction.floor_id
    warnings = [warning.model_copy(update={"floor_id": floor_id}) for warning in result.warnings]

    def warn(code, message, object_ref=None, *, severity="warning"):
        warnings.append(ExtractionWarning(
            code=code, message=message, floor_id=floor_id, object_ref=object_ref, severity=severity,
        ))

    try:
        regions, masks = _detect_regions(result, config, floor_id)
        palette_empty = config.convention == "tinted_v1" and not any(r.walkable for r in regions.values())
        fallback = config.architectural_fallback and (config.convention == "unclassified" or palette_empty)
        virtual = np.zeros_like(result.wall_mask)
        provisional = set()
        gap = 31
        if fallback and not any(change.walkable for change in correction.regions):
            if palette_empty:
                warn("TINT_PALETTE_NOT_FOUND", "No walkable regions matched the tint palette. Trying architectural enclosure.")
            gap = min(161, max(31, int(min(result.width, result.height) * .105) | 1))
            virtual = enclosure_barriers(result.wall_mask, gap)
            closed_regions, closed_masks = _detect_regions(
                replace(result, wall_mask=result.wall_mask | virtual),
                config.model_copy(update={"convention": "unclassified", "minimum_region_pixels": max(
                    config.minimum_region_pixels, int(result.wall_mask.size * .0025),
                )}), floor_id,
            )
            # Keep IDs for original drafts readable by existing corrections.
            regions = {**regions, **closed_regions}
            masks = {**masks, **closed_masks}
            for key, region in closed_regions.items():
                region.type = "room"  # Generic enclosed space, not an inferred room function.
                region.walkable = True
                region.review_status = "supported_convention"
                provisional.add(key)
            if provisional:
                warn("PROVISIONAL_GEOMETRY",
                     "Enclosed geometry is provisional. Inferred barriers and unverified openings require review.")
            else:
                warn("NO_ENCLOSED_SPACE",
                     "Structural strokes do not enclose a usable interior. Supply reviewed walkable polygons.")
        _apply_regions(regions, masks, correction, result.width, result.height)
        provisional = {key for key in provisional if regions[key].walkable and not
                       any(c.region_id == key and c.polygon is not None for c in correction.regions)}

        blocked = np.zeros_like(result.wall_mask)
        for polygon in correction.blocked_polygons:
            validate_polygon(polygon, result.width, result.height)
            blocked |= polygon_mask(polygon, result.width, result.height)
        # Inferred barriers exclude pixels from ordinary edges. An explicit
        # reviewed portal may bridge them, but never a detected or blocked wall.
        forbidden = result.wall_mask | blocked
        walkable_masks = {
            key: mask & polygon_mask(regions[key].polygon, result.width, result.height) & ~(forbidden | virtual)
            for key, mask in masks.items() if regions[key].walkable
        }
        walkable = np.zeros_like(forbidden)
        for mask in walkable_masks.values():
            walkable |= mask
        rejected = {} if provisional else None
        portals = _opening_candidates(result.wall_mask, walkable_masks, floor_id, gap, 30 if provisional else 16, rejected)
        for reason, count in (rejected or {}).items():
            warn("OPENINGS_REJECTED", f"{count} gap fragments rejected: {reason}.", severity="info")
        _apply_portals(portals, correction, regions, walkable_masks, forbidden)
        for portal in portals.values():
            if portal.review_status == "candidate" or not portal.traversal.available or portal.type == "unknown":
                continue
            for x, y in segment_pixels(*portal.segment):
                walkable[y, x] = True
                virtual[y, x] = False

        overrides = _label_overrides(ocr_detections, regions, correction)
        if provisional:
            confirmed = [region for key, region in regions.items() if key not in provisional and region.walkable]
            observations = []
            for detection in ocr_detections:
                if detection.center in overrides or not location_text(detection.text):
                    observation = associate_labels([detection], confirmed, config.label_proximity_px, overrides)[0]
                    if detection.center not in overrides and observation.region_id is None:
                        warn("OCR_REJECTED_LOCATION", f"{detection.text!r} is not a recognized location label.")
                    observations.append(observation)
                    continue
                matches = [key for key in provisional if pixel_is_set(walkable_masks[key], detection.center)]
                if len(matches) == 1:
                    observations.append(LabelObservation(
                        detection=detection, region_id=matches[0], candidates=matches, status="contained",
                    ))
                else:
                    observations.extend(associate_labels([detection], confirmed, config.label_proximity_px))
        else:
            observations = associate_labels(
                ocr_detections, list(regions.values()), config.label_proximity_px, overrides,
            )
    except NavigationError:
        raise
    except ValueError as exc:
        raise NavigationError("SCHEMA_INVALID", f"Invalid semantic corrections on {floor_id}: {exc}") from exc

    for observation in observations:
        if observation.status in ("ambiguous", "unassociated", "nearby"):
            warn(
                f"OCR_{observation.status.upper()}",
                f"Label {observation.detection.text!r} has association {observation.status}.",
                observation.region_id,
            )
    for key, region in regions.items():
        if region.label_source == "correction":
            continue
        matches = [item for item in observations if item.region_id == key]
        reviewed = [item for item in matches if item.status == "reviewed"]
        contained = [item for item in matches if item.status == "contained"]
        choices = reviewed or contained or matches
        distinct = {normalize_label(item.detection.text) for item in choices}
        if len(distinct) == 1:
            best = max(choices, key=lambda item: item.detection.confidence)
            region.label = best.detection.text
            region.label_source = "correction" if best.status == "reviewed" else "image"
        elif choices:
            warn("OCR_LABEL_CONFLICT", f"Multiple OCR labels overlap region {key}.", key)

    has_pending_portals = any(
        p.review_status == "candidate" or p.type == "unknown" for p in portals.values()
    )
    if has_pending_portals:
        warn("UNREVIEWED_OPENINGS", "Candidate openings are excluded from routing until reviewed.")
    if not walkable.any():
        warn("NO_WALKABLE_GEOMETRY", "Approve walkable polygons or enable a supported image convention.",
             severity="error")
    if not ocr_detections:
        warn("NO_OCR_LABELS", "OCR returned no usable labels. Review room names before routing by label.")

    status = "review_required"
    if walkable.any() and not provisional and not has_pending_portals and all(r.review_status != "candidate" for r in regions.values()):
        if correction.reviewed:
            status = "reviewed"
        elif config.convention == "tinted_v1":
            status = "supported_convention"
    floor = Floor(
        floor_id=floor_id, level=correction.level, name=correction.name,
        image_path=str(result.image_path), width=result.width, height=result.height,
        metres_per_pixel=correction.metres_per_pixel, extraction_status=status,
        label_observations=observations,
    )
    return SemanticMap(
        floor, list(regions.values()), list(portals.values()), result.wall_mask, blocked | virtual, walkable,
        ~(forbidden | virtual | walkable), walkable_masks, warnings, correction, frozenset(provisional),
    )
