"""
MargDarshak - Central Integration Engine
Connects Member 1 (Navigation) + Member 2 (CV) + Member 3 (Voice/App)

This is the SINGLE class that Member 3's Android backend calls.
Member 3 doesn't touch vision/ or localization/ directly — only this.

Flow:
    Android Camera Frame
           ↓
    engine.process_frame(frame)
           ↓
    [Member 2] VisionPipeline → events
    [Member 2] LocationManager → current node
    [Member 1] NavigationGraph → route + next instruction
           ↓
    engine returns: { instruction, events, location }
           ↓
    Member 3 speaks the instruction via TTS
"""

import json
import heapq
import time
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

from vision.vision_pipeline      import VisionPipeline
from vision.events                import NavigationEvent, EventType
from localization.location_manager import LocationManager


# ══════════════════════════════════════════════════
# Member 1's Navigation Graph (A* pathfinding)
# We implement a simple version here so integration
# works even before Member 1 finishes their module.
# Member 1 can replace this with their full version.
# ══════════════════════════════════════════════════

class NavigationGraph:
    """
    Simple A* navigation graph.
    Member 1 owns and will improve this.
    We include a working version here for integration.
    """

    def __init__(self, graph_path: str):
        with open(graph_path, "r") as f:
            data = json.load(f)

        self.nodes: Dict[str, Dict] = {}
        self.edges: Dict[str, List[Tuple[str, float]]] = {}

        for floor in data.get("floors", []):
            for node in floor.get("nodes", []):
                nid = node["id"]
                self.nodes[nid] = node
                self.edges[nid] = []

            for conn in floor.get("connections", []):
                a, b = conn[0], conn[1]
                weight = conn[2] if len(conn) > 2 else 1.0
                self.edges[a].append((b, weight))
                self.edges[b].append((a, weight))

        print(f"[NavigationGraph] ✓ Loaded {len(self.nodes)} nodes")

    def find_route(self, start: str, destination: str) -> List[str]:
        """A* pathfinding. Returns list of node IDs."""
        if start == destination:
            return [start]
        if start not in self.nodes or destination not in self.nodes:
            return []

        # heuristic: Euclidean distance if x/y available, else 0
        def h(node_id):
            n = self.nodes.get(node_id, {})
            d = self.nodes.get(destination, {})
            dx = n.get("x", 0) - d.get("x", 0)
            dy = n.get("y", 0) - d.get("y", 0)
            return (dx**2 + dy**2) ** 0.5

        open_set = [(0 + h(start), 0, start, [start])]
        visited  = set()

        while open_set:
            _, cost, current, path = heapq.heappop(open_set)
            if current in visited:
                continue
            visited.add(current)
            if current == destination:
                return path
            for neighbor, weight in self.edges.get(current, []):
                if neighbor not in visited:
                    new_cost = cost + weight
                    heapq.heappush(open_set,
                        (new_cost + h(neighbor), new_cost, neighbor, path + [neighbor]))
        return []

    def block_edge(self, node_a: str, node_b: str):
        """Temporarily remove an edge (called when PATH_BLOCKED event fires)."""
        self.edges[node_a] = [(n, w) for n, w in self.edges[node_a] if n != node_b]
        self.edges[node_b] = [(n, w) for n, w in self.edges[node_b] if n != node_a]
        print(f"[NavigationGraph] ⚠ Blocked edge: {node_a} ↔ {node_b}")

    def route_to_instructions(self, route: List[str]) -> List[str]:
        """Convert route node list → human-readable step instructions."""
        if len(route) <= 1:
            return ["You have arrived."]

        instructions = []
        for i in range(len(route) - 1):
            curr = self.nodes.get(route[i],   {})
            nxt  = self.nodes.get(route[i+1], {})
            nxt_type = nxt.get("type", "")
            nxt_name = nxt.get("name", route[i+1])

            if nxt_type == "stairs":
                instructions.append(f"Head toward {nxt_name}. Watch your step on the stairs.")
            elif nxt_type == "lift":
                instructions.append(f"Proceed to the {nxt_name}.")
            elif nxt_type == "room":
                instructions.append(f"Continue to {nxt_name}.")
            elif nxt_type == "corridor":
                instructions.append(f"Walk along the corridor.")
            elif nxt_type in ("exit", "entrance"):
                instructions.append(f"Head toward the {nxt_name}.")
            else:
                instructions.append(f"Move toward {nxt_name}.")

        instructions.append("You have arrived at your destination.")
        return instructions


# ══════════════════════════════════════════════════
# MAIN INTEGRATION ENGINE
# ══════════════════════════════════════════════════

class MargDarshakEngine:
    """
    Central engine. Member 3 interacts ONLY with this class.

    Typical usage by Member 3 (Android backend):

        engine = MargDarshakEngine("navigation/building_graph.json")
        engine.set_destination("room_204", start_node="entrance")

        # On every camera frame (sent from Android):
        result = engine.process_frame(frame_bytes)
        if result["speak"]:
            android_tts.speak(result["speak"])
    """

    def __init__(self, graph_path: str, start_node: str = "entrance"):
        print("[MargDarshak Engine] Initializing...")
        self.graph   = NavigationGraph(graph_path)
        self.vision  = VisionPipeline()
        self.locator = LocationManager(graph_path, start_node=start_node)

        self.destination:    Optional[str] = None
        self.current_route:  List[str]     = []
        self.route_step:     int           = 0
        self._arrived:       bool          = False
        self._blocked_since: Optional[float] = None

        print("[MargDarshak Engine] ✓ Ready.")

    # ─────────────────────────────────────────
    # STEP 1: Member 3 sets the destination
    # ─────────────────────────────────────────
    def set_destination(self, destination_node: str,
                        start_node: Optional[str] = None) -> Dict[str, Any]:
        """
        Called by Member 3 after speech recognition resolves destination.

        Example:
            User says "Room 204 jaana hai"
            Member 3 resolves → destination_node = "room_204"
            Member 3 calls:  engine.set_destination("room_204")

        Returns first instruction to speak.
        """
        self.destination = destination_node
        self._arrived    = False

        if start_node:
            self.locator.set_start_node(start_node)

        current = self.locator.get_location()["node_id"] or "entrance"
        self.current_route = self.graph.find_route(current, destination_node)
        self.route_step    = 0

        self.locator.set_expected_route(self.current_route)

        instructions = self.graph.route_to_instructions(self.current_route)
        first_instruction = instructions[0] if instructions else "Starting navigation."

        print(f"[Engine] Route: {' → '.join(self.current_route)}")
        return {
            "route":       self.current_route,
            "instruction": first_instruction,
            "speak":       first_instruction,
            "total_steps": len(self.current_route),
        }

    # ─────────────────────────────────────────
    # STEP 2: Member 3 feeds camera frames
    # ─────────────────────────────────────────
    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Called by Member 3 on every camera frame (~5–10 FPS).

        Args:
            frame: BGR numpy image (from Android CameraX via bytes)

        Returns:
            {
                "speak":       "Stairs ahead.",   # speak this via TTS (None = silent)
                "location":    { node_id, confidence, ... },
                "events":      [ { event, confidence, ... }, ... ],
                "route":       ["entrance", "corridor_1", ...],
                "arrived":     False,
                "rerouted":    False,
            }
        """
        result = {
            "speak":    None,
            "location": None,
            "events":   [],
            "route":    self.current_route,
            "arrived":  self._arrived,
            "rerouted": False,
        }

        if self._arrived or not self.destination:
            return result

        # ── A: Run vision pipeline ──
        events = self.vision.process(frame)
        self.locator.update_from_vision(events)
        result["events"] = [e.to_dict() for e in events]

        # ── B: Get current location ──
        location = self.locator.get_location()
        result["location"] = location
        current_node = location["node_id"]

        # ── C: Check arrival ──
        if current_node == self.destination:
            self._arrived   = True
            result["arrived"] = True
            result["speak"] = f"You have arrived at your destination."
            return result

        # ── D: Handle PATH_BLOCKED → reroute ──
        blocked_event = next((e for e in events if e.event == EventType.PATH_BLOCKED), None)
        if blocked_event and current_node:
            # Find next node in route and block that edge
            idx = self._route_index(current_node)
            if idx is not None and idx + 1 < len(self.current_route):
                next_node = self.current_route[idx + 1]
                self.graph.block_edge(current_node, next_node)

                # Recalculate route around blockage
                new_route = self.graph.find_route(current_node, self.destination)
                if new_route and new_route != self.current_route:
                    self.current_route = new_route
                    self.locator.set_expected_route(new_route)
                    result["route"]    = new_route
                    result["rerouted"] = True
                    result["speak"]    = "Path is blocked. I've found another route. " + \
                                         self.graph.route_to_instructions(new_route)[0]
                    return result

        # ── E: Speak safety events (stairs, person, obstacle) ──
        priority_events = [EventType.STAIRS_DETECTED, EventType.PERSON_AHEAD,
                           EventType.LIFT_DETECTED, EventType.EXIT_DETECTED]
        for event in events:
            if event.event in priority_events and event.is_actionable():
                msg = event.voice_message()
                if msg:
                    result["speak"] = msg
                    return result

        # ── F: Check route deviation ──
        deviation = self.locator.check_route_deviation()
        if deviation and current_node:
            new_route = self.graph.find_route(current_node, self.destination)
            if new_route:
                self.current_route = new_route
                self.locator.set_expected_route(new_route)
                result["route"]    = new_route
                result["rerouted"] = True
                result["speak"]    = deviation.voice_message()
            return result

        # ── G: Progress update (next step instruction) ──
        if current_node:
            idx = self._route_index(current_node)
            if idx is not None and idx > self.route_step:
                self.route_step = idx
                instructions = self.graph.route_to_instructions(self.current_route[idx:])
                if instructions:
                    result["speak"] = instructions[0]

        # ── H: Unknown location fallback ──
        if location["confidence"] < 0.35:
            result["speak"] = "I'm not sure where you are. Please walk toward a room sign."

        return result

    # ─────────────────────────────────────────
    # STEP 3: Member 3 sends IMU data
    # ─────────────────────────────────────────
    def update_sensors(self, accel: Dict, gyro: Dict):
        """
        Called by Member 3 at ~50Hz with Android sensor data.

        Args:
            accel: {"x": float, "y": float, "z": float}
            gyro:  {"x": float, "y": float, "z": float}
        """
        self.locator.update_imu_accel(accel["x"], accel["y"], accel["z"])
        self.locator.update_imu_gyro(gyro["x"],  gyro["y"],  gyro["z"])

    # ─────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────
    def _route_index(self, node_id: str) -> Optional[int]:
        try:
            return self.current_route.index(node_id)
        except ValueError:
            return None

    def get_status(self) -> Dict[str, Any]:
        """Full status dump — useful for Member 3's debug UI."""
        loc = self.locator.get_location()
        return {
            "current_node": loc["node_id"],
            "confidence":   loc["confidence"],
            "destination":  self.destination,
            "route":        self.current_route,
            "route_step":   self.route_step,
            "arrived":      self._arrived,
            "movement":     loc["movement_level"],
            "last_landmark": loc["last_landmark"],
        }
