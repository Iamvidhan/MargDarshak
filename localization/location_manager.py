"""
MargDarshak - Phase 6: Location Manager
Fuses OCR landmarks + IMU movement to estimate the user's current node.

Member 2 — Computer Vision & Localization Engineer

CONTRACT with Member 1 (Navigation/Map):
    INPUT:  camera frames + sensor data
    OUTPUT: {
                "node_id":        "corridor_2",
                "confidence":     0.81,
                "last_landmark":  "Room 204",
                "heading_deg":    15.0,
                "movement_level": "walking"
            }

CONTRACT with Member 3 (Mobile/Voice):
    Call update_from_vision(events) each pipeline cycle.
    Call update_from_imu(x, y, z) on each sensor tick.
    Read get_location() to know where the user is.
"""

import time
from typing import Optional, List, Dict, Any

from localization.landmark_matcher import LandmarkMatcher
from localization.imu_tracker      import IMUTracker
from localization.confidence       import ConfidenceTracker
from vision.events                 import NavigationEvent, EventType


class LocationManager:
    """
    Main location tracking class for MargDarshak.

    Maintains the current estimated node and updates it
    when visual landmarks or IMU movement data arrive.
    """

    def __init__(self, graph_path: str, start_node: Optional[str] = None):
        """
        Args:
            graph_path: Path to building_graph.json
            start_node: Initial known node (e.g. "entrance")
        """
        self.matcher    = LandmarkMatcher(graph_path)
        self.imu        = IMUTracker()
        self.confidence = ConfidenceTracker(initial=0.9 if start_node else 0.4)

        # Current location state
        self._current_node:    Optional[str] = start_node
        self._last_landmark:   Optional[str] = None
        self._last_update_time: float        = time.time()

        # Route tracking
        self._expected_route: List[str] = []

        print(f"[LocationManager] ✓ Started at node: {start_node or 'unknown'}")

    # ─────────────────────────────────────────
    # PUBLIC INTERFACE
    # ─────────────────────────────────────────

    def get_location(self) -> Dict[str, Any]:
        """
        Return the current estimated location.

        Returns:
            {
                "node_id":        "corridor_2",   # None if unknown
                "confidence":     0.81,
                "last_landmark":  "Room 204",
                "heading_deg":    15.0,
                "movement_level": "walking"
            }
        """
        imu_state = self.imu.get_state()
        return {
            "node_id":        self._current_node,
            "confidence":     self.confidence.value,
            "last_landmark":  self._last_landmark,
            "heading_deg":    imu_state["heading_deg"],
            "movement_level": imu_state["movement_level"],
        }

    def update_from_vision(self, events: List[NavigationEvent]):
        """
        Process navigation events from the VisionPipeline.
        Updates location estimate when a landmark is detected.

        Args:
            events: List of NavigationEvent from VisionPipeline.process()
        """
        for event in events:
            if event.event == EventType.ROOM_DETECTED and event.node_id:
                # High-confidence landmark match
                self._set_node(event.node_id, event.label, event.confidence)

            elif event.event == EventType.LANDMARK_DETECTED and event.node_id:
                self._set_node(event.node_id, event.label, event.confidence * 0.85)

            elif event.event == EventType.STAIRS_DETECTED:
                # We're near stairs — find staircase node
                node = self.matcher._find_node_by_type("stairs")
                if node:
                    self._set_node(node["id"], "Staircase", event.confidence * 0.7)

            elif event.event == EventType.EXIT_DETECTED:
                node = self.matcher._find_node_by_type("exit")
                if node:
                    self._set_node(node["id"], "Exit", event.confidence * 0.7)

    def update_from_ocr(self, ocr_results: List[Dict[str, Any]]):
        """
        Update location from raw OCR results (alternative to events).

        Args:
            ocr_results: Output of TextRecognizer.read_frame()
        """
        match = self.matcher.match_best_ocr(ocr_results)
        if match and match["confidence"] >= 0.50:
            self._set_node(
                match["node_id"],
                match["node_label"],
                match["confidence"]
            )

    def update_imu_accel(self, x: float, y: float, z: float):
        """Feed accelerometer data to the IMU tracker."""
        self.imu.update_accelerometer(x, y, z)

    def update_imu_gyro(self, x: float, y: float, z: float):
        """Feed gyroscope data to the IMU tracker."""
        self.imu.update_gyroscope(x, y, z)

    def set_expected_route(self, route: List[str]):
        """
        Tell the LocationManager what route Member 1 has planned.
        Used for route deviation detection.

        Args:
            route: Ordered list of node IDs, e.g. ["entrance", "corridor_1", "room_204"]
        """
        self._expected_route = route
        print(f"[LocationManager] Route set: {' → '.join(route)}")

    def check_route_deviation(self) -> Optional[NavigationEvent]:
        """
        Check if the user has deviated from the planned route.

        Returns:
            NavigationEvent of type ROUTE_DEVIATION, or None if on route.
        """
        if not self._expected_route or not self._current_node:
            return None

        if self._current_node not in self._expected_route:
            self.confidence.penalize(0.10)
            return NavigationEvent(
                event=EventType.ROUTE_DEVIATION,
                confidence=self.confidence.value,
                label=self._current_node,
            )
        return None

    def set_start_node(self, node_id: str):
        """Manually set the starting node (e.g. at app launch)."""
        self._current_node = node_id
        self.confidence.reset(0.90)
        print(f"[LocationManager] Start node set: {node_id}")

    def simulate_movement_to(self, node_id: str, landmark_label: str = ""):
        """
        Simulate arriving at a node (for PC testing without a camera).
        """
        self._set_node(node_id, landmark_label, 0.95)
        self.imu.inject_simulated_movement(steps=10)

    # ─────────────────────────────────────────
    # INTERNAL HELPERS
    # ─────────────────────────────────────────

    def _set_node(self, node_id: str, label: str, confidence: float):
        """Update current node and boost confidence."""
        changed = self._current_node != node_id
        self._current_node  = node_id
        self._last_landmark = label or node_id
        self._last_update_time = time.time()

        # Landmark confirmed → boost confidence
        self.confidence.boost(confidence * 0.3)

        if changed:
            print(f"[LocationManager] 📍 Node updated: {node_id} "
                  f"(landmark: {label!r}, conf: {self.confidence.value:.2f})")

        # Reset IMU distance counter on new landmark confirmation
        self.imu.reset_distance()
