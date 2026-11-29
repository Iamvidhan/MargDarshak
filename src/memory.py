"""
MargDarshak — Stage 5: Temporal Memory Module
=============================================

Gives MargDarshak short-term visual memory over a sliding window of frames so
it reasons over *changes in time* rather than single isolated frames:

  1. Multi-frame confirmation : requires N recent frames before confirming a
                                hazard or confirming that the path cleared
                                (eliminates 1-frame YOLO flicker).
  2. Approach / recede trend  : compares bbox height_ratio over the window to
                                detect if an obstacle/person is getting closer.
  3. Temporal summary         : feeds `TemporalState` into `MargDarshakAgent`.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

from src.vision import Detection, FrameDetections


@dataclass
class MemoryConfig:
    """Tuneable temporal window and confirmation thresholds."""

    window_size: int = 12             # Sliding window length (frames)
    confirm_frames: int = 2           # Detections needed in last `lookback` frames
    confirm_lookback: int = 4
    clear_confirm_frames: int = 3     # Consecutive clear frames before PATH_CLEAR
    approach_delta: float = 0.08      # +8% frame height growth → approaching
    min_trend_samples: int = 3        # Minimum frames to compute approach/recede


@dataclass
class FrameSnapshot:
    """Compact summary of one frame stored in short-term memory."""

    timestamp: float
    center_hazard: Detection | None
    all_labels: tuple[str, ...]


@dataclass
class TemporalState:
    """Output of temporal analysis for the current frame."""

    confirmed_hazard: Detection | None
    path_confirmed_clear: bool
    trend: str                        # "approaching" | "receding" | "stationary" | "none"
    frames_seen: int


class TemporalMemory:
    """Sliding-window short-term visual memory."""

    def __init__(self, config: MemoryConfig | None = None):
        self.config = config or MemoryConfig()
        self._history: deque[FrameSnapshot] = deque(maxlen=self.config.window_size)

    def clear(self) -> None:
        self._history.clear()

    @staticmethod
    def _pick_center_hazard(detections: list[Detection]) -> Detection | None:
        blocking = [
            d for d in detections
            if d.zone == "center" and d.distance in ("near", "medium")
        ]
        if not blocking:
            return None
        blocking.sort(key=lambda d: d.height_ratio, reverse=True)
        return blocking[0]

    def update(
        self,
        frame_dets: FrameDetections,
        now: float | None = None,
    ) -> TemporalState:
        """Record current frame and compute confirmed hazard + motion trend."""
        ts = time.monotonic() if now is None else now
        hazard = self._pick_center_hazard(frame_dets.relevant)
        labels = tuple(d.label for d in frame_dets.relevant)

        self._history.append(
            FrameSnapshot(
                timestamp=ts,
                center_hazard=hazard,
                all_labels=labels,
            )
        )

        confirmed_hazard = self._confirm_hazard(hazard)
        path_clear = self._confirm_clear()
        trend, samples = self._compute_trend(confirmed_hazard)

        return TemporalState(
            confirmed_hazard=confirmed_hazard,
            path_confirmed_clear=path_clear,
            trend=trend,
            frames_seen=samples,
        )

    def _confirm_hazard(self, current_hazard: Detection | None) -> Detection | None:
        """Require `confirm_frames` matches in the last `confirm_lookback` frames."""
        if current_hazard is None:
            return None
        recent = list(self._history)[-self.config.confirm_lookback:]
        matches = sum(
            1
            for snap in recent
            if snap.center_hazard is not None
            and snap.center_hazard.label == current_hazard.label
        )
        if matches >= self.config.confirm_frames:
            return current_hazard
        return None

    def _confirm_clear(self) -> bool:
        """Require `clear_confirm_frames` consecutive frames with no center hazard."""
        n = self.config.clear_confirm_frames
        if len(self._history) < n:
            return False
        recent = list(self._history)[-n:]
        return all(snap.center_hazard is None for snap in recent)

    def _compute_trend(self, confirmed_hazard: Detection | None) -> tuple[str, int]:
        """Compare earliest vs latest height_ratio of the confirmed hazard."""
        if confirmed_hazard is None:
            return "none", 0

        ratios = [
            snap.center_hazard.height_ratio
            for snap in self._history
            if snap.center_hazard is not None
            and snap.center_hazard.label == confirmed_hazard.label
        ]
        if len(ratios) < self.config.min_trend_samples:
            return "stationary", len(ratios)

        delta = ratios[-1] - ratios[0]
        if delta >= self.config.approach_delta:
            return "approaching", len(ratios)
        if delta <= -self.config.approach_delta:
            return "receding", len(ratios)
        return "stationary", len(ratios)
