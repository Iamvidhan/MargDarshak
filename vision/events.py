"""
MargDarshak - Phase 3: Navigation Events System
Defines standardized events that the vision module emits.

Member 2 — Computer Vision & Localization Engineer
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional, Any, Dict
import time


# ─────────────────────────────────────────────
# Event Types
# ─────────────────────────────────────────────
class EventType(str, Enum):
    # Localization
    LANDMARK_DETECTED   = "LANDMARK_DETECTED"
    ROOM_DETECTED       = "ROOM_DETECTED"
    UNKNOWN_LOCATION    = "UNKNOWN_LOCATION"

    # Structural
    STAIRS_DETECTED     = "STAIRS_DETECTED"
    LIFT_DETECTED       = "LIFT_DETECTED"
    DOOR_DETECTED       = "DOOR_DETECTED"
    EXIT_DETECTED       = "EXIT_DETECTED"
    ENTRANCE_DETECTED   = "ENTRANCE_DETECTED"

    # Obstacles / Safety
    OBSTACLE_DETECTED   = "OBSTACLE_DETECTED"
    PATH_BLOCKED        = "PATH_BLOCKED"
    PERSON_AHEAD        = "PERSON_AHEAD"

    # Movement
    USER_MOVING         = "USER_MOVING"
    USER_STOPPED        = "USER_STOPPED"

    # Route
    ROUTE_DEVIATION     = "ROUTE_DEVIATION"
    ON_ROUTE            = "ON_ROUTE"

    # Generic
    SIGN_DETECTED       = "SIGN_DETECTED"


# Confidence thresholds for acting on an event
CONFIDENCE_HIGH   = 0.80   # Act confidently
CONFIDENCE_MEDIUM = 0.55   # Act with caveat ("appears to be...")
CONFIDENCE_LOW    = 0.35   # Flag but don't act


# ─────────────────────────────────────────────
# Event Dataclass
# ─────────────────────────────────────────────
@dataclass
class NavigationEvent:
    """
    Structured event emitted by MargDarshak's CV/localization pipeline.

    The voice/guidance layer consumes these events to produce speech.
    """
    event:       EventType
    confidence:  float
    direction:   Optional[str] = None   # ahead | left | right | behind
    distance:    Optional[str] = None   # near | medium | far
    label:       Optional[str] = None   # e.g. "Room 204", "EXIT"
    node_id:     Optional[str] = None   # building graph node ID
    source:      str           = "vision"   # vision | imu | fusion
    timestamp:   float         = field(default_factory=time.time)
    extra:       Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["event"] = self.event.value
        return d

    def is_actionable(self) -> bool:
        """Returns True if confidence is high enough to trigger voice guidance."""
        return self.confidence >= CONFIDENCE_MEDIUM

    def voice_message(self) -> Optional[str]:
        """
        Generate a simple voice message string for this event.
        The full TTS layer (Member 3) will use this or override with richer phrasing.
        """
        c = self.confidence

        if self.event == EventType.STAIRS_DETECTED:
            if c >= CONFIDENCE_HIGH:
                return f"Stairs {'ahead' if self.direction == 'ahead' else self.direction or 'ahead'}."
            else:
                return "Stairs may be ahead, please be careful."

        elif self.event == EventType.PATH_BLOCKED:
            obj = self.extra.get("object", "something")
            return f"Path appears blocked by {obj}. Finding another route."

        elif self.event == EventType.PERSON_AHEAD:
            return "Person ahead, please slow down."

        elif self.event == EventType.OBSTACLE_DETECTED:
            obj = self.label or "an obstacle"
            pos = self.direction or self.extra.get("position", "")
            return f"{obj.capitalize()} detected {pos}." if pos else f"{obj.capitalize()} detected."

        elif self.event == EventType.ROOM_DETECTED:
            room = self.label or "a room"
            return f"{room} is nearby."

        elif self.event == EventType.LANDMARK_DETECTED:
            return f"I can see {self.label}." if self.label else "Landmark detected."

        elif self.event == EventType.EXIT_DETECTED:
            return "Exit sign detected."

        elif self.event == EventType.LIFT_DETECTED:
            return "Lift ahead."

        elif self.event == EventType.UNKNOWN_LOCATION:
            return "I'm not sure where you are. Please walk toward a room sign."

        elif self.event == EventType.ROUTE_DEVIATION:
            return "You seem to have left the route. Recalculating."

        elif self.event == EventType.USER_STOPPED:
            return None   # Usually silent

        return None


# ─────────────────────────────────────────────
# Event Cooldown Manager
# (prevents spamming the same voice message)
# ─────────────────────────────────────────────
class EventCooldown:
    """
    Tracks recent events and suppresses duplicates within a cooldown window.

    Example:
        cooldown = EventCooldown(seconds=4.0)
        if cooldown.allow(event):
            speak(event.voice_message())
    """

    def __init__(self, seconds: float = 4.0):
        self._cooldown = seconds
        self._last_seen: Dict[str, float] = {}

    def allow(self, event: NavigationEvent) -> bool:
        """
        Returns True if this event type has not been emitted recently.
        Resets the timer when True is returned.
        """
        key = f"{event.event.value}_{event.direction or ''}_{event.label or ''}"
        now = time.time()
        last = self._last_seen.get(key, 0.0)
        if now - last >= self._cooldown:
            self._last_seen[key] = now
            return True
        return False

    def reset(self, event_type: Optional[EventType] = None):
        """Clear cooldown for a specific event type (or all if None)."""
        if event_type is None:
            self._last_seen.clear()
        else:
            keys_to_clear = [k for k in self._last_seen if k.startswith(event_type.value)]
            for k in keys_to_clear:
                del self._last_seen[k]
