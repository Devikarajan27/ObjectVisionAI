"""
Scene Understanding & Spatial Analysis Engine.
Computes object proximity graphs, spatial relationships, zone intrusion detection,
and scene summary statistics for high-level robotic awareness.
"""

import math
import time
import logging
from typing import List, Optional, Dict, Tuple, Any, Set
from dataclasses import dataclass, field
from .tracker import SpatialTarget
from .motion import MotionField
from .config import SceneConfig, ZoneDefinition

logger = logging.getLogger(__name__)


@dataclass
class SpatialRelationship:
    """Describes a spatial relationship between two tracked objects."""
    subject_id: int
    subject_class: str
    relation: str  # e.g., "LEFT_OF", "RIGHT_OF", "ABOVE", "BELOW", "NEAR", "APPROACHING"
    object_id: int
    object_class: str
    distance_px: float

    def __str__(self) -> str:
        return f"{self.subject_class}#{self.subject_id} {self.relation} {self.object_class}#{self.object_id}"


@dataclass
class ZoneEvent:
    """Represents an object entering/exiting a defined zone."""
    zone_name: str
    track_id: int
    class_name: str
    event_type: str  # "ENTRY" or "EXIT" or "INSIDE"


@dataclass
class SceneState:
    """Complete scene understanding output for a single frame."""
    # Object counts
    object_counts: Dict[str, int] = field(default_factory=dict)  # class_name → count
    total_objects: int = 0
    moving_count: int = 0
    stationary_count: int = 0

    # Spatial relationships between objects
    relationships: List[SpatialRelationship] = field(default_factory=list)

    # Zone intrusion detection
    zone_events: List[ZoneEvent] = field(default_factory=list)
    objects_in_zones: Dict[str, List[int]] = field(default_factory=dict)  # zone_name → [track_ids]

    # Scene-level metrics
    closest_object_id: int = -1
    closest_object_class: str = ""
    closest_object_depth: float = 1.0
    scene_motion_energy: float = 0.0

    latency_ms: float = 0.0


class SceneAnalyzer:
    """
    High-level scene understanding engine for robotic spatial awareness.
    """

    def __init__(self, config: SceneConfig):
        self.config = config
        self.latency_ms: float = 0.0
        # Track which objects were in which zones last frame (for entry/exit events)
        self._prev_zone_occupants: Dict[str, Set[int]] = {}

    def process(
        self,
        spatial_targets: List[SpatialTarget],
        motion_field: Optional[MotionField] = None,
        frame_width: int = 640,
        frame_height: int = 480
    ) -> SceneState:
        """
        Analyzes the current frame's spatial targets and produces a SceneState.
        """
        t_start = time.perf_counter()
        state = SceneState()

        if not self.config.enable_scene_analysis or not spatial_targets:
            state.latency_ms = (time.perf_counter() - t_start) * 1000.0
            self.latency_ms = state.latency_ms
            return state

        # ── Object Counts ──
        state.total_objects = len(spatial_targets)
        for t in spatial_targets:
            cname = t.detection.class_name
            state.object_counts[cname] = state.object_counts.get(cname, 0) + 1
            if t.is_moving:
                state.moving_count += 1
            else:
                state.stationary_count += 1

        # ── Closest Object to Camera (by depth) ──
        if spatial_targets:
            nearest = min(spatial_targets, key=lambda t: t.relative_depth)
            state.closest_object_id = nearest.track_id
            state.closest_object_class = nearest.detection.class_name
            state.closest_object_depth = nearest.relative_depth

        # ── Scene Motion Energy ──
        if motion_field:
            state.scene_motion_energy = motion_field.global_energy

        # ── Spatial Relationships ──
        if self.config.track_relationships:
            state.relationships = self._compute_relationships(spatial_targets)

        # ── Zone Intrusion Detection ──
        if self.config.zones:
            state.zone_events, state.objects_in_zones = self._check_zones(spatial_targets)

        t_end = time.perf_counter()
        state.latency_ms = (t_end - t_start) * 1000.0
        self.latency_ms = state.latency_ms

        return state

    def _compute_relationships(self, targets: List[SpatialTarget]) -> List[SpatialRelationship]:
        """Computes pairwise spatial relationships between tracked objects."""
        relationships: List[SpatialRelationship] = []
        n = len(targets)
        pair_count = 0

        for i in range(n):
            for j in range(i + 1, n):
                if pair_count >= self.config.max_relationship_pairs:
                    break

                t1 = targets[i]
                t2 = targets[j]
                cx1, cy1 = t1.detection.center
                cx2, cy2 = t2.detection.center

                dist = math.hypot(cx2 - cx1, cy2 - cy1)
                dx = cx2 - cx1
                dy = cy2 - cy1

                # Determine primary spatial relation
                if dist < self.config.proximity_threshold_px:
                    rel = "NEAR"
                elif abs(dx) > abs(dy):
                    rel = "LEFT_OF" if dx > 0 else "RIGHT_OF"
                else:
                    rel = "ABOVE" if dy > 0 else "BELOW"

                relationships.append(SpatialRelationship(
                    subject_id=t1.track_id,
                    subject_class=t1.detection.class_name,
                    relation=rel,
                    object_id=t2.track_id,
                    object_class=t2.detection.class_name,
                    distance_px=dist
                ))

                # Check if objects are approaching each other (both moving toward each other)
                if t1.is_moving and t2.is_moving and dist < self.config.proximity_threshold_px * 2:
                    # Simplified: if both are moving and getting close
                    relationships.append(SpatialRelationship(
                        subject_id=t1.track_id,
                        subject_class=t1.detection.class_name,
                        relation="APPROACHING",
                        object_id=t2.track_id,
                        object_class=t2.detection.class_name,
                        distance_px=dist
                    ))

                pair_count += 1

        return relationships

    def _check_zones(
        self, targets: List[SpatialTarget]
    ) -> Tuple[List[ZoneEvent], Dict[str, List[int]]]:
        """Checks which objects are inside defined zones and generates entry/exit events."""
        events: List[ZoneEvent] = []
        objects_in_zones: Dict[str, List[int]] = {}
        current_zone_occupants: Dict[str, Set[int]] = {}

        for zone in self.config.zones:
            current_ids: Set[int] = set()
            objects_in_zones[zone.name] = []

            for t in targets:
                cx, cy = t.detection.center
                if zone.x1 <= cx <= zone.x2 and zone.y1 <= cy <= zone.y2:
                    current_ids.add(t.track_id)
                    objects_in_zones[zone.name].append(t.track_id)

                    events.append(ZoneEvent(
                        zone_name=zone.name,
                        track_id=t.track_id,
                        class_name=t.detection.class_name,
                        event_type="INSIDE"
                    ))

            # Detect ENTRY events (new IDs not in previous frame)
            prev_ids = self._prev_zone_occupants.get(zone.name, set())
            for tid in current_ids - prev_ids:
                t_match = next((t for t in targets if t.track_id == tid), None)
                if t_match and zone.alert_on_entry:
                    events.append(ZoneEvent(
                        zone_name=zone.name,
                        track_id=tid,
                        class_name=t_match.detection.class_name,
                        event_type="ENTRY"
                    ))

            # Detect EXIT events
            for tid in prev_ids - current_ids:
                events.append(ZoneEvent(
                    zone_name=zone.name,
                    track_id=tid,
                    class_name="unknown",
                    event_type="EXIT"
                ))

            current_zone_occupants[zone.name] = current_ids

        self._prev_zone_occupants = current_zone_occupants
        return events, objects_in_zones
