"""
MargDarshak - Phase 4: Landmark Matcher
Matches OCR-detected signs to nodes in the building navigation graph.

Member 2 — Computer Vision & Localization Engineer
"""

import json
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path


class LandmarkMatcher:
    """
    Matches visual landmarks (detected room signs, stair signs, etc.)
    to nodes in the building's navigation graph.

    Example:
        Camera sees "Room 204"
        → OCR extracts "Room 204", category="room", room_number="204"
        → LandmarkMatcher looks up node with label "204" or id "room_204"
        → Returns {"node_id": "room_204", "confidence": 0.94}
    """

    def __init__(self, graph_path: str):
        """
        Args:
            graph_path: Path to building_graph.json
        """
        self.graph_path = graph_path
        self.graph: Dict[str, Any] = {}
        self._nodes: List[Dict[str, Any]] = []
        self._load_graph()

    # ─────────────────────────────────────────
    # PUBLIC INTERFACE
    # ─────────────────────────────────────────

    def match_ocr(self, ocr_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Try to match a single OCR result to a graph node.

        Args:
            ocr_result: Dict from TextRecognizer.read_frame()

        Returns:
            Match dict or None:
            {
                "node_id":    "room_204",
                "node_label": "Room 204",
                "confidence": 0.91,
                "match_type": "exact" | "partial" | "type_only"
            }
        """
        category    = ocr_result.get("category", "unknown")
        text        = ocr_result.get("text", "").lower().strip()
        room_number = ocr_result.get("room_number")
        confidence  = ocr_result.get("confidence", 0.5)

        # 1. Direct room number match (highest accuracy)
        if room_number:
            node = self._find_node_by_room_number(room_number)
            if node:
                return {
                    "node_id":    node["id"],
                    "node_label": node.get("name", node["id"]),
                    "confidence": round(confidence * 0.95, 3),
                    "match_type": "exact",
                }

        # 2. Category/type match (e.g. "stairs" → first staircase node)
        if category in ("stairs", "lift", "exit", "entrance", "reception", "washroom"):
            node = self._find_node_by_type(category)
            if node:
                return {
                    "node_id":    node["id"],
                    "node_label": node.get("name", node["id"]),
                    "confidence": round(confidence * 0.75, 3),
                    "match_type": "type_only",
                }

        # 3. Partial text match against node names
        node = self._fuzzy_match_name(text)
        if node:
            return {
                "node_id":    node["id"],
                "node_label": node.get("name", node["id"]),
                "confidence": round(confidence * 0.65, 3),
                "match_type": "partial",
            }

        return None

    def match_best_ocr(self, ocr_results: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        From a list of OCR results, return the best (highest-confidence) match.

        Args:
            ocr_results: Output of TextRecognizer.read_frame()
        """
        matches = []
        for result in ocr_results:
            m = self.match_ocr(result)
            if m:
                matches.append(m)

        if not matches:
            return None
        return max(matches, key=lambda m: m["confidence"])

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Return full node info from the graph by ID."""
        for node in self._nodes:
            if node["id"] == node_id:
                return node
        return None

    def get_all_nodes(self) -> List[Dict[str, Any]]:
        """Return all navigation nodes."""
        return list(self._nodes)

    def reload(self):
        """Reload graph from disk (useful during development)."""
        self._load_graph()

    # ─────────────────────────────────────────
    # INTERNAL HELPERS
    # ─────────────────────────────────────────

    def _load_graph(self):
        """Load building_graph.json and flatten nodes."""
        path = Path(self.graph_path)
        if not path.exists():
            print(f"[LandmarkMatcher] WARNING: Graph file not found: {self.graph_path}")
            self.graph = {}
            self._nodes = []
            return

        with open(path, "r", encoding="utf-8") as f:
            self.graph = json.load(f)

        self._nodes = []
        for floor in self.graph.get("floors", []):
            for node in floor.get("nodes", []):
                node["_floor"] = floor.get("floor", 1)
                self._nodes.append(node)

        print(f"[LandmarkMatcher] ✓ Loaded {len(self._nodes)} nodes from {self.graph_path}")

    def _find_node_by_room_number(self, room_number: str) -> Optional[Dict[str, Any]]:
        """Find a node whose name or ID contains the room number."""
        rn_lower = room_number.lower()
        for node in self._nodes:
            nid   = node.get("id", "").lower()
            name  = node.get("name", "").lower()
            label = node.get("label", "").lower()
            # Exact number match in id or name
            if rn_lower in nid or rn_lower in name or rn_lower in label:
                return node
        return None

    def _find_node_by_type(self, node_type: str) -> Optional[Dict[str, Any]]:
        """Return the first node matching the given type."""
        type_map = {
            "stairs":    ["stairs", "staircase", "stair"],
            "lift":      ["lift", "elevator"],
            "exit":      ["exit", "emergency_exit"],
            "entrance":  ["entrance", "entry"],
            "reception": ["reception"],
            "washroom":  ["washroom", "restroom", "toilet"],
        }
        accepted_types = type_map.get(node_type, [node_type])
        for node in self._nodes:
            if node.get("type", "").lower() in accepted_types:
                return node
        return None

    def _fuzzy_match_name(self, text: str) -> Optional[Dict[str, Any]]:
        """Simple substring match against node names."""
        for node in self._nodes:
            name = node.get("name", "").lower()
            if text in name or name in text:
                return node
        return None
