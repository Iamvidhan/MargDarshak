"""
MargDarshak - Phase 5: IMU Movement Tracker
Estimates user movement using accelerometer + gyroscope data.

On Android (Member 3's side), sensor readings are sent to this module.
On PC (testing), we simulate movement.

Member 2 — Computer Vision & Localization Engineer
"""

import math
import time
from collections import deque
from typing import Optional, Deque, Dict, Any


# Step detection constants
STEP_THRESHOLD:    float = 1.2    # m/s² above gravity to count as a step
STEP_COOLDOWN_MS:  float = 400    # min ms between counted steps
STEP_LENGTH_M:     float = 0.65   # average step length in meters

# Gyroscope threshold to detect turns
TURN_THRESHOLD_DEG_S: float = 30.0  # degrees/second


class IMUTracker:
    """
    Lightweight step counter and heading estimator using phone IMU data.

    This is NOT a full inertial navigation system.
    It gives rough estimates suitable for hackathon-level localization:
    - Is the user moving?
    - Approximately how far have they walked?
    - Have they turned significantly?

    For production, use ARCore / Android visual-inertial odometry.
    """

    def __init__(self, step_length_m: float = STEP_LENGTH_M):
        self.step_length_m = step_length_m

        # State
        self.total_steps:    int   = 0
        self.total_distance: float = 0.0   # meters
        self.heading_deg:    float = 0.0   # degrees from start (not compass)
        self.is_moving:      bool  = False

        # Recent sensor readings buffer (for smoothing)
        self._accel_buffer: Deque = deque(maxlen=20)
        self._gyro_buffer:  Deque = deque(maxlen=20)

        # Step detection
        self._last_step_time: float = 0.0
        self._above_threshold: bool = False

        # Session tracking
        self._session_start: float = time.time()

    # ─────────────────────────────────────────
    # PUBLIC INTERFACE
    # ─────────────────────────────────────────

    def update_accelerometer(self, x: float, y: float, z: float):
        """
        Feed a new accelerometer reading.

        Args:
            x, y, z: Raw accelerometer values in m/s² (phone axes).
                      Should arrive at ~50 Hz from Android SensorManager.
        """
        magnitude = math.sqrt(x*x + y*y + z*z)
        self._accel_buffer.append((magnitude, time.time()))
        self._detect_step(magnitude)

    def update_gyroscope(self, x: float, y: float, z: float):
        """
        Feed a new gyroscope reading.

        Args:
            x, y, z: Angular velocity in rad/s.
        """
        # Use z-axis for yaw (rotation around vertical axis)
        yaw_deg_s = math.degrees(z)
        self._gyro_buffer.append((yaw_deg_s, time.time()))
        self._update_heading(yaw_deg_s)

    def get_state(self) -> Dict[str, Any]:
        """
        Return the current movement state estimate.

        Returns:
            {
                "is_moving":      True,
                "total_steps":    12,
                "total_distance": 7.8,     # meters
                "heading_deg":    15.3,    # relative heading
                "movement_level": "walking" | "slow" | "stopped"
            }
        """
        return {
            "is_moving":      self.is_moving,
            "total_steps":    self.total_steps,
            "total_distance": round(self.total_distance, 2),
            "heading_deg":    round(self.heading_deg % 360, 1),
            "movement_level": self._movement_level(),
        }

    def estimated_node_progress(
        self,
        current_node_distance: float
    ) -> float:
        """
        Estimate how far along the user is toward the next node.

        Args:
            current_node_distance: Distance in meters between current and next node.

        Returns:
            Progress fraction 0.0 → 1.0
        """
        if current_node_distance <= 0:
            return 1.0
        progress = self.total_distance / current_node_distance
        return min(progress, 1.0)

    def reset_distance(self):
        """Reset step/distance counters (call after reaching a node)."""
        self.total_steps    = 0
        self.total_distance = 0.0

    def reset_heading(self):
        """Reset relative heading (call after a confirmed turn)."""
        self.heading_deg = 0.0

    def inject_simulated_movement(self, steps: int, heading_change_deg: float = 0.0):
        """
        Simulate movement for PC testing (no real phone sensors).

        Args:
            steps: Number of steps to simulate.
            heading_change_deg: Rotation in degrees (positive = right turn).
        """
        self.total_steps    += steps
        self.total_distance += steps * self.step_length_m
        self.heading_deg    += heading_change_deg
        self.is_moving       = steps > 0

    # ─────────────────────────────────────────
    # INTERNAL HELPERS
    # ─────────────────────────────────────────

    def _detect_step(self, magnitude: float):
        """Simple peak-detection step counter."""
        gravity   = 9.81
        deviation = abs(magnitude - gravity)
        now       = time.time()

        if deviation > STEP_THRESHOLD:
            if not self._above_threshold:
                # Rising edge — potential step
                self._above_threshold = True
            # else: still above threshold, waiting for dip
        else:
            if self._above_threshold:
                # Falling edge — count step if cooldown passed
                if (now - self._last_step_time) * 1000 >= STEP_COOLDOWN_MS:
                    self.total_steps    += 1
                    self.total_distance += self.step_length_m
                    self._last_step_time = now
                self._above_threshold = False

        # Moving state: steps in last 2 seconds
        recent = [t for _, t in self._accel_buffer if now - t < 2.0]
        self.is_moving = len(recent) > 5 and self.total_steps > 0

    def _update_heading(self, yaw_deg_s: float, dt: float = 0.02):
        """Integrate gyroscope yaw for relative heading."""
        if abs(yaw_deg_s) > TURN_THRESHOLD_DEG_S:
            self.heading_deg += yaw_deg_s * dt

    def _movement_level(self) -> str:
        """Classify movement into walking / slow / stopped."""
        if not self.is_moving:
            return "stopped"
        # Rough cadence: steps per second
        if len(self._accel_buffer) < 2:
            return "slow"
        timestamps = [t for _, t in self._accel_buffer]
        elapsed = timestamps[-1] - timestamps[0]
        if elapsed <= 0:
            return "slow"
        cadence = self.total_steps / max(elapsed, 1)
        return "walking" if cadence >= 0.8 else "slow"
