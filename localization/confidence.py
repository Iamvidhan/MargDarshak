"""
MargDarshak - Confidence Scoring Utilities
Tracks and updates the confidence in our location estimate.

Member 2 — Computer Vision & Localization Engineer
"""

import time
from typing import Optional


class ConfidenceTracker:
    """
    Maintains a smoothed confidence score for location estimates.

    Confidence rises when we see matching landmarks.
    Confidence decays over time when we lose visual reference.

    Scale: 0.0 (no idea) → 1.0 (fully confirmed)
    """

    # Decay rate: how fast confidence drops per second without updates
    DECAY_RATE:    float = 0.03     # lose 3% per second
    BOOST_AMOUNT:  float = 0.25     # gain 25% on a good landmark hit
    MIN_CONFIDENCE: float = 0.10
    MAX_CONFIDENCE: float = 1.00

    def __init__(self, initial: float = 0.5):
        self._value:     float = initial
        self._last_update: float = time.time()

    @property
    def value(self) -> float:
        """Current confidence (with time-decay applied)."""
        self._apply_decay()
        return round(self._value, 3)

    def boost(self, amount: Optional[float] = None):
        """
        Increase confidence after a successful landmark match.

        Args:
            amount: Boost amount (0.0–1.0). Defaults to BOOST_AMOUNT.
        """
        self._apply_decay()
        self._value = min(self.MAX_CONFIDENCE, self._value + (amount or self.BOOST_AMOUNT))
        self._last_update = time.time()

    def penalize(self, amount: float = 0.15):
        """
        Decrease confidence (e.g. after route deviation or low-quality detection).
        """
        self._apply_decay()
        self._value = max(self.MIN_CONFIDENCE, self._value - amount)
        self._last_update = time.time()

    def reset(self, value: float = 0.5):
        """Reset confidence to a base value."""
        self._value = max(self.MIN_CONFIDENCE, min(self.MAX_CONFIDENCE, value))
        self._last_update = time.time()

    def is_reliable(self, threshold: float = 0.60) -> bool:
        """Returns True if confidence is above the given threshold."""
        return self.value >= threshold

    def label(self) -> str:
        """Human-readable confidence label."""
        v = self.value
        if v >= 0.80:
            return "HIGH"
        elif v >= 0.55:
            return "MEDIUM"
        elif v >= 0.35:
            return "LOW"
        return "VERY LOW"

    def _apply_decay(self):
        """Apply time-based decay since last update."""
        now     = time.time()
        elapsed = now - self._last_update
        decay   = self.DECAY_RATE * elapsed
        self._value = max(self.MIN_CONFIDENCE, self._value - decay)
        self._last_update = now
