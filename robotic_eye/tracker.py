"""
Robotic Spatial Coordinate & Target Tracking Engine v2.
Person-priority tracking with persistent IDs, velocity computation,
and motion/depth integration.
"""

import math
import time
import collections
from typing import List, Optional, Tuple, Dict, Any
from .detector import DetectionResult
from .config import TrackerConfig


class SpatialTarget:
    """Enriched target with persistent tracking, velocity, depth, and motion data."""
    def __init__(
        self,
        detection: DetectionResult,
        dx_normalized: float,
        dy_normalized: float,
        distance_from_center_px: float,
        spatial_area_ratio: float,
        is_primary_target: bool = False,
        track_id: int = -1,
        velocity_px: float = 0.0,
        velocity_direction_deg: float = 0.0,
        relative_depth: float = 0.5,
        motion_score: float = 0.0,
        is_moving: bool = False
    ):
        self.detection = detection
        self.dx = dx_normalized
        self.dy = dy_normalized
        self.distance_px = distance_from_center_px
        self.area_ratio = spatial_area_ratio
        self.is_primary_target = is_primary_target
        self.track_id = track_id
        self.velocity_px = velocity_px
        self.velocity_direction_deg = velocity_direction_deg
        self.relative_depth = relative_depth
        self.motion_score = motion_score
        self.is_moving = is_moving

    def to_dict(self) -> Dict[str, Any]:
        res = self.detection.to_dict()
        res.update({
            "dx_normalized": round(self.dx, 3),
            "dy_normalized": round(self.dy, 3),
            "distance_px": round(self.distance_px, 1),
            "area_ratio": round(self.area_ratio, 4),
            "is_primary": self.is_primary_target,
            "track_id": self.track_id,
            "velocity_px": round(self.velocity_px, 2),
            "velocity_direction_deg": round(self.velocity_direction_deg, 1),
            "relative_depth": round(self.relative_depth, 3),
            "motion_score": round(self.motion_score, 2),
            "is_moving": self.is_moving,
        })
        return res


class RoboticTargetTracker:
    """
    Translates 2D detections into real-time control metrics.
    Person-priority mode: always locks onto the closest person if available.
    """

    def __init__(self, config: TrackerConfig):
        self.config = config
        self.prev_primary_dx: Optional[float] = None
        self.prev_primary_dy: Optional[float] = None
        self.tracking_latency_ms: float = 0.0
        self._position_history: Dict[int, collections.deque] = {}
        self._disappeared: Dict[int, int] = {}
        self._active_ids: set = set()

    def process(
        self,
        detections: List[DetectionResult],
        frame_width: int,
        frame_height: int,
        motion_field=None,
        depth_field=None
    ) -> Tuple[List[SpatialTarget], Optional[SpatialTarget], float]:
        t_start = time.perf_counter()

        if frame_width <= 0 or frame_height <= 0:
            return [], None, 0.0

        center_x = frame_width / 2.0
        center_y = frame_height / 2.0
        total_frame_area = float(frame_width * frame_height)

        # Filter by class target list if defined
        candidate_detections = detections
        if self.config.target_classes:
            targets_lower = [t.lower() for t in self.config.target_classes]
            candidate_detections = [
                d for d in detections if d.class_name.lower() in targets_lower
            ]

        spatial_targets: List[SpatialTarget] = []
        primary_target: Optional[SpatialTarget] = None
        min_distance_person = float("inf")
        min_distance_any = float("inf")
        closest_person: Optional[SpatialTarget] = None
        closest_any: Optional[SpatialTarget] = None
        current_frame_ids: set = set()

        for det in candidate_detections:
            cx, cy = det.center
            tid = det.track_id

            offset_x_px = cx - center_x
            offset_y_px = cy - center_y
            dx_norm = offset_x_px / center_x if center_x > 0 else 0.0
            dy_norm = offset_y_px / center_y if center_y > 0 else 0.0
            dist_px = math.hypot(offset_x_px, offset_y_px)
            area_ratio = det.area / total_frame_area if total_frame_area > 0 else 0.0

            # ── Velocity computation ──
            velocity_px = 0.0
            velocity_dir_deg = 0.0
            if tid >= 0:
                current_frame_ids.add(tid)
                if tid not in self._position_history:
                    self._position_history[tid] = collections.deque(
                        maxlen=self.config.velocity_history_length
                    )
                self._position_history[tid].append((cx, cy))
                self._disappeared[tid] = 0

                hist = self._position_history[tid]
                if len(hist) >= 2:
                    dx_total = hist[-1][0] - hist[0][0]
                    dy_total = hist[-1][1] - hist[0][1]
                    n_frames = len(hist) - 1
                    vx = dx_total / n_frames
                    vy = dy_total / n_frames
                    velocity_px = math.hypot(vx, vy)
                    velocity_dir_deg = math.degrees(math.atan2(vy, vx)) % 360.0

            # ── Motion score ──
            motion_score = 0.0
            if motion_field and hasattr(motion_field, 'object_motion_scores') and tid in motion_field.object_motion_scores:
                motion_score = motion_field.object_motion_scores[tid]
            is_moving = motion_score > self.config.motion_threshold or velocity_px > self.config.motion_threshold

            # ── Depth ──
            relative_depth = 0.5
            if depth_field and hasattr(depth_field, 'object_depths') and tid in depth_field.object_depths:
                relative_depth = depth_field.object_depths[tid]

            target = SpatialTarget(
                detection=det,
                dx_normalized=dx_norm,
                dy_normalized=dy_norm,
                distance_from_center_px=dist_px,
                spatial_area_ratio=area_ratio,
                track_id=tid,
                velocity_px=velocity_px,
                velocity_direction_deg=velocity_dir_deg,
                relative_depth=relative_depth,
                motion_score=motion_score,
                is_moving=is_moving
            )
            spatial_targets.append(target)

            # ── Person-priority primary target selection ──
            is_person = det.class_name.lower() == "person"

            if self.config.person_priority and is_person:
                if dist_px < min_distance_person:
                    min_distance_person = dist_px
                    closest_person = target

            if dist_px < min_distance_any:
                min_distance_any = dist_px
                closest_any = target

        # Select primary: prefer person if person_priority is on, else closest to center
        if self.config.person_priority and closest_person is not None:
            primary_target = closest_person
        elif self.config.lock_closest_to_center:
            primary_target = closest_any
        elif spatial_targets:
            primary_target = max(spatial_targets, key=lambda t: t.detection.confidence)

        # Apply EMA smoothing
        if primary_target is not None:
            primary_target.is_primary_target = True
            alpha = self.config.smoothing_factor
            if self.prev_primary_dx is not None and self.prev_primary_dy is not None:
                primary_target.dx = alpha * primary_target.dx + (1.0 - alpha) * self.prev_primary_dx
                primary_target.dy = alpha * primary_target.dy + (1.0 - alpha) * self.prev_primary_dy
            self.prev_primary_dx = primary_target.dx
            self.prev_primary_dy = primary_target.dy
        else:
            self.prev_primary_dx = None
            self.prev_primary_dy = None

        # Evict disappeared tracks
        for tid in list(self._disappeared.keys()):
            if tid not in current_frame_ids:
                self._disappeared[tid] += 1
                if self._disappeared[tid] > self.config.max_disappeared:
                    self._position_history.pop(tid, None)
                    self._disappeared.pop(tid, None)

        self._active_ids = current_frame_ids
        t_end = time.perf_counter()
        self.tracking_latency_ms = (t_end - t_start) * 1000.0
        return spatial_targets, primary_target, self.tracking_latency_ms
