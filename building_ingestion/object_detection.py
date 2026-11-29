"""Optional local detector. Provider coordinates are relative to the supplied crop."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .schemas import Confidence, FloorIdentifier, Model, Pixel


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    box: tuple[float, float, float, float]
    polygon: tuple[tuple[float, float], ...] = ()


Provider = Callable[[np.ndarray, float], Iterable[Prediction]]


class Detection(Model):
    id: str
    floor_id: FloorIdentifier
    label: str
    confidence: Confidence
    box: tuple[int, int, int, int]  # x1, y1, x2, y2; upper bound exclusive.
    polygon: list[Pixel] | None = None
    source: str


ALIASES = {
    **{name: "door" for name in ("single_door", "double_door", "sliding_door", "opening_symbol")},
    **{name: "window" for name in ("bay_window", "blind_window")},
    "stair": "staircase", "stairs": "staircase", "lift": "elevator",
    "bathtub": "bathtub", "bath_tub": "bathtub", "washing_basin": "sink", "washbasin": "sink",
    "squatting_toilet": "toilet", "squat_toilet": "toilet", "urinal": "toilet",
}
SUPPORTED = frozenset("door window bed sofa chair table toilet sink bathtub staircase elevator".split())
_INFERENCE_LOCK = Lock()


def _offsets(length: int, size: int) -> list[int]:
    end = max(0, length - size)
    return sorted({*range(0, end, size * 3 // 4), end})


def detect_objects(
    image: np.ndarray, floor_id: str, provider: Provider, *, source: str,
    confidence: float = .25, tile_size: int | None = None,
) -> list[Detection]:
    height, width = image.shape[:2]
    if min(height, width) == 0 or (tile_size is not None and tile_size < 128):
        raise ValueError("Provide a non-empty image and tile size of at least 128 px.")
    xs = _offsets(width, tile_size) if tile_size else [0]
    ys = _offsets(height, tile_size) if tile_size else [0]
    if len(xs) * len(ys) > 256:
        raise ValueError("Use a larger tile size for this image.")
    found = {}
    for y in ys:
        for x in xs:
            crop = image[y:y + tile_size, x:x + tile_size] if tile_size else image
            h, w = crop.shape[:2]
            for prediction in provider(crop, confidence):
                raw = prediction.label.lower().replace(" ", "_").replace("-", "_")
                label = ALIASES.get(raw, raw)
                if label not in SUPPORTED or not confidence <= prediction.confidence <= 1:
                    continue
                if not all(isfinite(value) for value in prediction.box):
                    continue
                a, b, c, d = prediction.box
                x1, x2 = (x + min(w, max(0, round(value))) for value in (a, c))
                y1, y2 = (y + min(h, max(0, round(value))) for value in (b, d))
                if x2 <= x1 or y2 <= y1:
                    continue
                box = (x1, y1, x2, y2)
                key = sha256(repr((floor_id, label, box, source)).encode()).hexdigest()[:20]
                polygon = [(x + min(w - 1, max(0, round(px))), y + min(h - 1, max(0, round(py))))
                           for px, py in prediction.polygon if isfinite(px) and isfinite(py)]
                detection = Detection(id=key, floor_id=floor_id, label=label, box=box,
                                      confidence=prediction.confidence, polygon=polygon or None, source=source)
                found.setdefault(label, []).append(detection)

    kept = []
    for group in found.values():
        group.sort(key=lambda detection: (-detection.confidence, detection.box))
        boxes = [(a, b, c - a, d - b) for a, b, c, d in (item.box for item in group)]
        indices = cv2.dnn.NMSBoxes(boxes, [d.confidence for d in group], 0, .45)
        kept.extend(group[int(index)] for index in np.asarray(indices).reshape(-1))
    return sorted(kept, key=lambda item: (item.label, item.box))


@lru_cache(maxsize=2)
def _load_model(weights: Path):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if not any(name in model.names.values() for name in ("door", "single_door", "double_door", "window", "bay_window")):
        raise ValueError("Choose an architectural checkpoint with door or window classes.")
    return model


def local_yolo(weights: str | Path, device: str = "auto") -> tuple[Provider, str]:
    path = Path(weights).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() != ".pt":
        raise FileNotFoundError("Set MARG_YOLO_WEIGHTS to an existing local architectural .pt checkpoint.")
    try:
        import torch
        import ultralytics  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Local YOLO runtime unavailable. Install the optional yolo extra.") from exc
    selected = ("0" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    def predict(image, confidence):
        with _INFERENCE_LOCK:
            model = _load_model(path)
            result, = model.predict(image, device=selected, conf=confidence, imgsz=640, verbose=False)
            boxes = result.boxes
            masks = result.masks.xy if result.masks is not None else ()
            return [
                Prediction(result.names[int(cls)], float(score), tuple(box),
                           tuple(map(tuple, masks[i])) if len(masks) else ())
                for i, (box, score, cls) in enumerate(zip(
                    boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist(),
                ))
            ]

    return predict, selected
