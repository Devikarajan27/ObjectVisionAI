"""
Heads-Up Display (HUD) Visualizer v2 for Robotic Eye.
Clean, fast rendering focused on:
  - Colored center DOTS on every detected object (different color per class)
  - Class name labels near each dot
  - Person focus: bigger dot + tracking ring that follows the person
  - Minimal but informative telemetry panel
  - All overlays move with objects in real-time
"""

import math
import cv2
import numpy as np
from typing import List, Optional
from .tracker import SpatialTarget
from .config import (
    HUDConfig, ZoneDefinition,
    CLASS_COLOR_PALETTE, PERSON_COLOR, PERSON_DOT_COLOR,
)


class RoboticHUD:
    """Fast, clean robotic eye HUD focused on object dots and person tracking."""

    def __init__(self, config: HUDConfig):
        self.config = config
        self._pulse_phase: float = 0.0
        # Cache class → color mapping
        self._class_color_map: dict = {}
        self._class_color_counter: int = 0

    def _get_class_color(self, class_name: str):
        """Returns a consistent color for a given class name."""
        if class_name.lower() == "person":
            return PERSON_COLOR
        if class_name not in self._class_color_map:
            idx = self._class_color_counter % len(CLASS_COLOR_PALETTE)
            self._class_color_map[class_name] = CLASS_COLOR_PALETTE[idx]
            self._class_color_counter += 1
        return self._class_color_map[class_name]

    def draw(
        self,
        frame: np.ndarray,
        spatial_targets: List[SpatialTarget],
        primary_target: Optional[SpatialTarget],
        fps: float,
        grab_ms: float,
        infer_ms: float,
        track_ms: float,
        motion_field=None,
        depth_field=None,
        scene_state=None,
        zones=None
    ) -> np.ndarray:
        """Renders all HUD overlays onto a frame copy."""
        if not self.config.enable_hud or frame is None:
            return frame

        canvas = frame.copy()
        h, w = canvas.shape[:2]
        center_x, center_y = int(w / 2), int(h / 2)

        # Advance pulse animation
        self._pulse_phase = (self._pulse_phase + 0.12) % (2 * math.pi)

        # 0. Optional motion heatmap overlay
        if self.config.show_motion_heatmap and motion_field and motion_field.flow_rgb is not None:
            cv2.addWeighted(motion_field.flow_rgb, 0.3, canvas, 0.7, 0, canvas)

        # 1. Zone overlays
        if self.config.show_zone_overlay and zones:
            self._draw_zones(canvas, zones, scene_state)

        # 2. Optical center crosshair (subtle)
        self._draw_crosshair(canvas, center_x, center_y)

        # 3. ──── MAIN FEATURE: Object dots + labels for ALL objects ────
        for target in spatial_targets:
            is_primary = (target is primary_target)
            self._draw_object_dot(canvas, target, is_primary)

        # 4. Lock vector from center to primary target
        if primary_target and self.config.show_spatial_vectors:
            self._draw_lock_vector(canvas, center_x, center_y, primary_target)

        # 5. Mini depth map
        if self.config.show_depth_map and depth_field and depth_field.depth_colorized is not None:
            self._draw_mini_depth_map(canvas, depth_field.depth_colorized)

        # 6. Object inventory panel
        if self.config.show_object_inventory and spatial_targets:
            self._draw_object_inventory(canvas, spatial_targets)

        # 7. Scene graph
        if self.config.show_scene_graph and scene_state and scene_state.relationships:
            self._draw_scene_graph(canvas, scene_state)

        # 8. Telemetry panel (top-left)
        motion_ms = motion_field.latency_ms if motion_field else 0.0
        depth_ms = depth_field.latency_ms if depth_field else 0.0
        scene_ms = scene_state.latency_ms if scene_state else 0.0
        self._draw_telemetry_panel(
            canvas, fps, grab_ms, infer_ms, track_ms, motion_ms, depth_ms, scene_ms,
            primary_target, len(spatial_targets)
        )

        return canvas

    # ────────────────────────────────────────────────────────
    # CORE: Object dot markers + labels (main visual feature)
    # ────────────────────────────────────────────────────────
    def _draw_object_dot(self, canvas: np.ndarray, target: SpatialTarget, is_primary: bool):
        det = target.detection
        cx, cy = int(det.center[0]), int(det.center[1])
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        is_person = det.class_name.lower() == "person"

        # Get class-specific color
        class_color = self._get_class_color(det.class_name)

        # ── Draw bounding box (thin, subtle) ──
        cv2.rectangle(canvas, (x1, y1), (x2, y2), class_color, 1, cv2.LINE_AA)

        # ── Draw center DOT on the object ──
        if self.config.show_object_dots:
            dot_r = self.config.dot_radius

            if is_person and self.config.person_focus:
                # Person gets a BIGGER pulsing dot + tracking rings
                pulse = abs(math.sin(self._pulse_phase))
                big_r = dot_r + 4
                ring_r = big_r + int(6 * pulse)

                # Outer pulsing ring
                cv2.circle(canvas, (cx, cy), ring_r, PERSON_DOT_COLOR, 2, cv2.LINE_AA)
                # Middle ring
                cv2.circle(canvas, (cx, cy), big_r + 2, class_color, 1, cv2.LINE_AA)
                # Solid center dot
                cv2.circle(canvas, (cx, cy), big_r, PERSON_DOT_COLOR, -1, cv2.LINE_AA)
                # Inner highlight
                cv2.circle(canvas, (cx, cy), max(3, big_r - 4), (255, 255, 255), -1, cv2.LINE_AA)

                # If primary, draw extra focus brackets
                if is_primary:
                    self._draw_focus_brackets(canvas, x1, y1, x2, y2, PERSON_DOT_COLOR)

            else:
                # Regular object: clean colored dot
                cv2.circle(canvas, (cx, cy), dot_r, class_color, -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), dot_r + 2, class_color, 1, cv2.LINE_AA)
                # Tiny white center
                cv2.circle(canvas, (cx, cy), max(2, dot_r - 3), (255, 255, 255), -1, cv2.LINE_AA)

        # ── Class label near the dot ──
        if self.config.show_class_labels:
            label_parts = []
            if self.config.show_track_ids and target.track_id >= 0:
                label_parts.append(f"#{target.track_id}")
            label_parts.append(det.class_name)
            label_parts.append(f"{int(det.confidence * 100)}%")
            label = " ".join(label_parts)

            # Position label above the bounding box
            label_y = max(y1 - 6, 14)

            # Draw label background for readability
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
            )
            cv2.rectangle(
                canvas,
                (x1, label_y - text_h - 3),
                (x1 + text_w + 4, label_y + 3),
                class_color, -1
            )
            # Text in contrasting color (black on bright bg)
            cv2.putText(
                canvas, label,
                (x1 + 2, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (0, 0, 0), 1, cv2.LINE_AA
            )

        # ── Moving indicator (pulsing dot at top-right) ──
        if self.config.show_moving_indicator and target.is_moving:
            pulse_r = int(3 + 2 * abs(math.sin(self._pulse_phase)))
            cv2.circle(canvas, (x2 - 6, y1 + 6), pulse_r,
                       self.config.motion_color, -1, cv2.LINE_AA)

        # ── Velocity arrow ──
        if self.config.show_velocity_vectors and target.velocity_px > 1.5:
            arrow_scale = min(target.velocity_px * 3.0, 50.0)
            angle_rad = math.radians(target.velocity_direction_deg)
            tip_x = int(cx + arrow_scale * math.cos(angle_rad))
            tip_y = int(cy + arrow_scale * math.sin(angle_rad))
            cv2.arrowedLine(canvas, (cx, cy), (tip_x, tip_y),
                            self.config.motion_color, 2, cv2.LINE_AA, tipLength=0.3)

    def _draw_focus_brackets(self, canvas, x1, y1, x2, y2, color):
        """Draw corner brackets for the primary person target."""
        corner_len = min(20, int((x2 - x1) / 3))
        t = 2
        if corner_len > 0:
            for (px, py), (dx1, dy1), (dx2, dy2) in [
                ((x1, y1), (corner_len, 0), (0, corner_len)),
                ((x2, y1), (-corner_len, 0), (0, corner_len)),
                ((x1, y2), (corner_len, 0), (0, -corner_len)),
                ((x2, y2), (-corner_len, 0), (0, -corner_len)),
            ]:
                cv2.line(canvas, (px, py), (px + dx1, py + dy1), color, t, cv2.LINE_AA)
                cv2.line(canvas, (px, py), (px + dx2, py + dy2), color, t, cv2.LINE_AA)

    # ────────────────────────────────────────────────────────
    # Supporting HUD elements
    # ────────────────────────────────────────────────────────
    def _draw_crosshair(self, canvas: np.ndarray, cx: int, cy: int):
        color = self.config.hud_color
        size = 14
        gap = 4
        cv2.line(canvas, (cx - size, cy), (cx - gap, cy), color, 1, cv2.LINE_AA)
        cv2.line(canvas, (cx + gap, cy), (cx + size, cy), color, 1, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy - size), (cx, cy - gap), color, 1, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy + gap), (cx, cy + size), color, 1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 2, color, -1, cv2.LINE_AA)

    def _draw_lock_vector(self, canvas: np.ndarray, cx: int, cy: int, target: SpatialTarget):
        tx, ty = int(target.detection.center[0]), int(target.detection.center[1])
        color = self.config.target_lock_color

        # Thin dashed line from center to target
        self._draw_dashed_line(canvas, (cx, cy), (tx, ty), color, 6, 4, 1)

        # Offset info at midpoint
        offset_str = f"dx:{target.dx:+.2f} dy:{target.dy:+.2f}"
        mid_x = int((cx + tx) / 2)
        mid_y = int((cy + ty) / 2)
        cv2.putText(canvas, offset_str, (mid_x + 4, mid_y - 4),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

    def _draw_dashed_line(self, canvas, pt1, pt2, color, dash=6, gap=4, thickness=1):
        x1, y1 = pt1
        x2, y2 = pt2
        total = math.hypot(x2 - x1, y2 - y1)
        if total < 1:
            return
        dx = (x2 - x1) / total
        dy = (y2 - y1) / total
        dist = 0.0
        drawing = True
        while dist < total:
            seg = dash if drawing else gap
            end = min(dist + seg, total)
            if drawing:
                cv2.line(canvas,
                         (int(x1 + dx * dist), int(y1 + dy * dist)),
                         (int(x1 + dx * end), int(y1 + dy * end)),
                         color, thickness, cv2.LINE_AA)
            dist = end
            drawing = not drawing

    def _draw_zones(self, canvas, zones, scene_state):
        for zone in zones:
            has_intruder = False
            if scene_state and zone.name in scene_state.objects_in_zones:
                has_intruder = len(scene_state.objects_in_zones[zone.name]) > 0
            color = self.config.zone_alert_color if has_intruder else self.config.zone_color
            overlay = canvas.copy()
            cv2.rectangle(overlay, (zone.x1, zone.y1), (zone.x2, zone.y2), color, -1)
            cv2.addWeighted(overlay, 0.1, canvas, 0.9, 0, canvas)
            cv2.rectangle(canvas, (zone.x1, zone.y1), (zone.x2, zone.y2), color, 1, cv2.LINE_AA)
            status = "ALERT" if has_intruder else "CLEAR"
            cv2.putText(canvas, f"[{zone.name.upper()}] {status}", (zone.x1 + 4, zone.y1 + 14),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

    def _draw_mini_depth_map(self, canvas, depth_colorized):
        h, w = canvas.shape[:2]
        mini_w = min(140, w // 5)
        mini_h = min(105, h // 5)
        mini = cv2.resize(depth_colorized, (mini_w, mini_h))
        x_off = w - mini_w - 8
        y_off = h - mini_h - 8
        cv2.rectangle(canvas, (x_off - 1, y_off - 13), (x_off + mini_w + 1, y_off + mini_h + 1),
                       self.config.hud_color, 1, cv2.LINE_AA)
        cv2.putText(canvas, "DEPTH", (x_off, y_off - 3),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.3, self.config.hud_color, 1, cv2.LINE_AA)
        canvas[y_off:y_off + mini_h, x_off:x_off + mini_w] = mini

    def _draw_object_inventory(self, canvas, spatial_targets: List[SpatialTarget]):
        """Compact object count inventory on the right side."""
        h, w = canvas.shape[:2]
        color = self.config.hud_color

        counts: dict = {}
        for t in spatial_targets:
            cn = t.detection.class_name
            counts[cn] = counts.get(cn, 0) + 1

        lines = [f"OBJECTS: {len(spatial_targets)}"]
        for cname, count in sorted(counts.items()):
            c = self._get_class_color(cname)
            lines.append((cname, count, c))

        x = w - 130
        y = 18
        line_h = 15

        # Backdrop
        panel_h = (len(lines)) * line_h + 8
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x - 5, y - 13), (w - 4, y + panel_h - 13), (10, 12, 18), -1)
        cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)

        # Header
        cv2.putText(canvas, lines[0], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)

        # Class lines with color dots
        for i, item in enumerate(lines[1:], 1):
            cname, count, c = item
            iy = y + i * line_h
            cv2.circle(canvas, (x + 4, iy - 4), 4, c, -1, cv2.LINE_AA)
            cv2.putText(canvas, f"  {cname}: {count}", (x + 8, iy),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.33, color, 1, cv2.LINE_AA)

    def _draw_scene_graph(self, canvas, scene_state):
        h, w = canvas.shape[:2]
        color = self.config.hud_color
        lines = ["SCENE:"]
        for rel in scene_state.relationships[:6]:
            lines.append(str(rel))
        x = 15
        y = h - len(lines) * 13 - 8
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x - 5, y - 12), (x + 300, y + len(lines) * 13), (10, 12, 18), -1)
        cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)
        for i, line in enumerate(lines):
            cv2.putText(canvas, line, (x, y + i * 13),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)

    def _draw_telemetry_panel(
        self, canvas, fps, grab_ms, infer_ms, track_ms,
        motion_ms, depth_ms, scene_ms,
        primary_target, total_objects
    ):
        total_ms = grab_ms + infer_ms + track_ms + motion_ms + depth_ms + scene_ms

        lines = [
            "ROBOTIC EYE v2",
            f"FPS: {fps:.1f}  Latency: {total_ms:.1f}ms",
            f"  Infer: {infer_ms:.1f}ms  Track: {track_ms:.1f}ms",
        ]
        if motion_ms > 0.1:
            lines[-1] += f"  Flow: {motion_ms:.1f}ms"

        if primary_target:
            pname = primary_target.detection.class_name
            pid = primary_target.track_id
            lines.append(f"LOCK: #{pid} {pname} | dx:{primary_target.dx:+.2f} dy:{primary_target.dy:+.2f}")
        else:
            lines.append("LOCK: SEARCHING...")

        lines.append(f"Tracking {total_objects} objects")

        x, y = 12, 18
        line_h = 15
        panel_w = 280
        panel_h = len(lines) * line_h + 8

        overlay = canvas.copy()
        cv2.rectangle(overlay, (x - 5, y - 14), (x + panel_w, y + panel_h - 12), (10, 12, 18), -1)
        cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)

        color = self.config.hud_color
        for i, line in enumerate(lines):
            tc = self.config.target_lock_color if "LOCK:" in line and "SEARCHING" not in line else color
            cv2.putText(canvas, line, (x, y + i * line_h),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.36, tc, 1, cv2.LINE_AA)
