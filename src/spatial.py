"""
MargDarshak — Stage 6: Spatial Understanding Module
===================================================

Adds two critical spatial capabilities on top of Stage 2 YOLO:

  1. Monocular Depth (MiDaS_small, throttled ~2 FPS):
     Detects **walls, closed doors, pillars, and unmarked obstacles** right in
     front of the user even when COCO YOLO has no class label for them.
  2. Spatial Object Relations:
     Infers relations like "bottle on table" (Demo G) from bounding-box
     geometry, and formats natural EN / HI / Hinglish descriptions.

Usage
-----
    python -m src.spatial            # live webcam + depth map + relations
    python -m src.spatial video.mp4  # video file

Controls
--------
    q / Esc / X — quit
    p           — pause / resume
"""

from __future__ import annotations

import os
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.camera import CameraConfig, CameraSource, draw_hud
from src.vision import Detection, FrameDetections, VisionDetector, draw_detections


# ---------------------------------------------------------------------------
# Spatial Relation Rules (e.g., "bottle on table")
# ---------------------------------------------------------------------------
_SURFACE_LABELS: set[str] = {
    "dining table", "couch", "bed", "chair", "bench",
}

_PORTABLE_LABELS: set[str] = {
    "bottle", "cup", "bowl", "laptop", "cell phone", "book",
    "backpack", "handbag", "umbrella",
}

_FRIENDLY_EN: dict[str, str] = {
    "dining table": "table",
    "cell phone": "phone",
}

_HINDI_MAP: dict[str, str] = {
    "dining table": "मेज़",
    "table": "मेज़",
    "bottle": "बोतल",
    "cup": "कप",
    "laptop": "लैपटॉप",
    "cell phone": "फ़ोन",
    "book": "किताब",
    "chair": "कुर्सी",
    "couch": "सोफ़ा",
    "bed": "बिस्तर",
    "backpack": "बैग",
}


@dataclass
class SpatialRelation:
    """Geometric relationship between two detected objects."""

    subject: str       # e.g., "bottle"
    relation: str      # e.g., "on"
    target: str        # e.g., "dining table"
    zone: str          # "left" | "center" | "right"


def find_spatial_relations(detections: list[Detection]) -> list[SpatialRelation]:
    """
    Infer 'subject on target' relations from YOLO bounding boxes.
    """
    surfaces = [d for d in detections if d.label in _SURFACE_LABELS]
    items = [d for d in detections if d.label in _PORTABLE_LABELS]
    relations: list[SpatialRelation] = []

    for item in items:
        ix1, iy1, ix2, iy2 = item.bbox
        iw = max(1, ix2 - ix1)
        for surf in surfaces:
            sx1, sy1, sx2, sy2 = surf.bbox
            sh = max(1, sy2 - sy1)

            # Horizontal overlap relative to item width
            overlap_x = max(0, min(ix2, sx2) - max(ix1, sx1))
            if overlap_x / float(iw) < 0.35:
                continue

            # Item bottom should sit near/above the surface's vertical span
            if (sy1 - 0.15 * sh) <= iy2 <= (sy2 + 0.05 * sh) and iy1 < sy2:
                relations.append(
                    SpatialRelation(
                        subject=item.label,
                        relation="on",
                        target=surf.label,
                        zone=surf.zone,
                    )
                )
                break

    return relations


def format_relation_sentence(rel: SpatialRelation, language: str = "en") -> str:
    """Format a natural sentence like 'There is a table ahead with a bottle on it.'"""
    lang = language.lower()
    if lang == "hi":
        subj = _HINDI_MAP.get(rel.subject, rel.subject)
        targ = _HINDI_MAP.get(rel.target, rel.target)
        return f"आगे {targ} है और उस पर {subj} रखी है।"
    if lang == "hinglish":
        subj = _FRIENDLY_EN.get(rel.subject, rel.subject)
        targ = _FRIENDLY_EN.get(rel.target, rel.target)
        return f"Saamne {targ} hai aur us par {subj} rakhi hai."
    subj = _FRIENDLY_EN.get(rel.subject, rel.subject)
    targ = _FRIENDLY_EN.get(rel.target, rel.target)
    return f"There is a {targ} ahead with a {subj} on it."


# ---------------------------------------------------------------------------
# Depth Estimation (MiDaS Small, throttled)
# ---------------------------------------------------------------------------
@dataclass
class DepthConfig:
    """Tuneable monocular depth settings."""

    model_type: str = "MiDaS_small"
    throttle_seconds: float = 0.50   # ~2 FPS depth updates
    wall_closeness: float = 0.80     # Normalized closeness threshold for wall/obstacle
    center_contrast: float = 0.08    # Center must be closer than sides (unless very close)


@dataclass
class DepthSummary:
    """Compact spatial closeness metrics derived from a depth map."""

    left_closeness: float = 0.0
    center_closeness: float = 0.0
    right_closeness: float = 0.0
    unmarked_obstacle_ahead: bool = False
    inference_ms: float = 0.0
    depth_map: np.ndarray | None = field(default=None, repr=False)


def analyze_depth_map(
    norm_depth: np.ndarray,
    wall_closeness: float = 0.80,
    center_contrast: float = 0.08,
) -> DepthSummary:
    """
    Compute left/center/right closeness from a normalized [0, 1] depth map
    (where 1.0 = closest to camera).
    """
    h, w = norm_depth.shape[:2]
    y1, y2 = int(h * 0.25), int(h * 0.80)
    x1, x2 = int(w / 3.0), int(2.0 * w / 3.0)

    left_roi = norm_depth[y1:y2, 0:x1]
    center_roi = norm_depth[y1:y2, x1:x2]
    right_roi = norm_depth[y1:y2, x2:w]

    left_c = float(np.percentile(left_roi, 75)) if left_roi.size else 0.0
    center_c = float(np.percentile(center_roi, 75)) if center_roi.size else 0.0
    right_c = float(np.percentile(right_roi, 75)) if right_roi.size else 0.0

    side_min = min(left_c, right_c)
    is_blocked = (
        center_c >= wall_closeness
        and ((center_c - side_min) >= center_contrast or center_c >= 0.88)
    )

    return DepthSummary(
        left_closeness=left_c,
        center_closeness=center_c,
        right_closeness=right_c,
        unmarked_obstacle_ahead=is_blocked,
        depth_map=norm_depth,
    )


class DepthEstimator:
    """Throttled MiDaS_small monocular depth estimator."""

    def __init__(self, config: DepthConfig | None = None):
        self.config = config or DepthConfig()
        self._model = None
        self._transform = None
        self._device = "cpu"
        self._load_failed = False
        self._last_run = 0.0
        self._last_summary = DepthSummary()

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._load_failed:
            return False
        try:
            import torch

            hub_dir = Path(__file__).resolve().parent.parent / ".torch_hub"
            os.makedirs(hub_dir, exist_ok=True)
            torch.hub.set_dir(str(hub_dir))

            # Pre-trust MiDaS and its EfficientNet backbone so torch.hub never prompts stdin
            trusted_file = hub_dir / "trusted_list"
            existing = trusted_file.read_text(encoding="utf-8") if trusted_file.exists() else ""
            for repo in ("intel-isl_MiDaS", "rwightman_gen-efficientnet-pytorch"):
                if repo not in existing:
                    existing += f"{repo}\n"
            trusted_file.write_text(existing, encoding="utf-8")

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = torch.hub.load(
                "intel-isl/MiDaS",
                self.config.model_type,
                trust_repo=True,
            )
            self._model.to(self._device).eval()

            midas_transforms = torch.hub.load(
                "intel-isl/MiDaS",
                "transforms",
                trust_repo=True,
            )
            self._transform = midas_transforms.small_transform
            return True
        except Exception as exc:
            print(f"[Spatial] MiDaS load failed (depth disabled): {exc}")
            self._load_failed = True
            return False

    def estimate(self, frame_bgr: np.ndarray, now: float | None = None) -> DepthSummary:
        """
        Return DepthSummary for `frame_bgr`, throttled to `throttle_seconds`.
        """
        ts = time.monotonic() if now is None else now
        if (ts - self._last_run) < self.config.throttle_seconds and self._last_summary.depth_map is not None:
            return self._last_summary

        if not self._ensure_loaded():
            return DepthSummary()

        import torch

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        input_batch = self._transform(rgb).to(self._device)

        with torch.no_grad():
            prediction = self._model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth_raw = prediction.cpu().numpy().astype(np.float32)
        d_min, d_max = float(depth_raw.min()), float(depth_raw.max())
        if d_max - d_min > 1e-6:
            norm_depth = (depth_raw - d_min) / (d_max - d_min)
        else:
            norm_depth = np.zeros_like(depth_raw, dtype=np.float32)

        summary = analyze_depth_map(
            norm_depth,
            wall_closeness=self.config.wall_closeness,
            center_contrast=self.config.center_contrast,
        )
        summary.inference_ms = (time.perf_counter() - t0) * 1000.0

        self._last_run = ts
        self._last_summary = summary
        return summary


# ---------------------------------------------------------------------------
# HUD & Standalone Runner
# ---------------------------------------------------------------------------
def draw_spatial_hud(
    frame: np.ndarray,
    depth_summary: DepthSummary,
    relations: list[SpatialRelation],
) -> np.ndarray:
    """Draw mini depth heatmap in top-right and spatial info on frame."""
    display = frame.copy()
    h, w = display.shape[:2]

    if depth_summary.depth_map is not None:
        heat_gray = (np.clip(depth_summary.depth_map, 0.0, 1.0) * 255).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat_gray, cv2.COLORMAP_INFERNO)
        mini_w, mini_h = max(120, w // 4), max(90, h // 4)
        mini = cv2.resize(heat_color, (mini_w, mini_h))
        display[10:10 + mini_h, w - mini_w - 10:w - 10] = mini

    status = "WALL/OBSTACLE" if depth_summary.unmarked_obstacle_ahead else "DEPTH OK"
    color = (0, 0, 255) if depth_summary.unmarked_obstacle_ahead else (0, 255, 200)
    cv2.putText(
        display,
        f"{status} (C:{depth_summary.center_closeness:.2f}) | {depth_summary.inference_ms:.0f}ms",
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )

    if relations:
        rel_text = format_relation_sentence(relations[0], language="en")
        cv2.putText(
            display,
            rel_text[:62],
            (10, h - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
    return display


def run_spatial(source: int | str = 0) -> None:
    """Run live Camera + YOLOv8n + MiDaS Depth + Spatial Relations."""
    cam = CameraSource(source, CameraConfig())
    if not cam.open():
        sys.exit(1)

    detector = VisionDetector()
    depth_est = DepthEstimator()

    print("\n[MargDarshak Spatial — Stage 6]")
    print("  q / Esc / X → quit  |  p → pause/resume\n")

    stop_requested = False

    def _on_sigint(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True

    prev_handler = signal.signal(signal.SIGINT, _on_sigint)
    window_name = "MargDarshak — Spatial (Stage 6)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while not stop_requested:
            ret, frame = cam.read()
            if not ret or frame is None:
                break

            fps = cam.tick_fps()
            frame_dets = detector.detect(frame)
            depth_summary = depth_est.estimate(frame)
            relations = find_spatial_relations(frame_dets.relevant)

            display = draw_hud(frame, fps, cam.is_paused)
            display = draw_detections(display, frame_dets)
            display = draw_spatial_hud(display, depth_summary, relations)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("p"):
                cam.toggle_pause()

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    src: int | str = 0
    if len(sys.argv) > 1:
        try:
            src = int(sys.argv[1])
        except ValueError:
            src = sys.argv[1]
    run_spatial(source=src)
