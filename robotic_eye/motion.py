"""
Dense Optical Flow & Motion Detection Engine.
Computes per-pixel motion vectors, global scene motion energy,
and per-object motion scoring for tracked bounding boxes.
"""

import time
import logging
import cv2
import numpy as np
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass, field
from .config import MotionConfig

logger = logging.getLogger(__name__)


@dataclass
class MotionField:
    """Output of the motion detection engine for a single frame."""
    heatmap: Optional[np.ndarray] = None  # Motion magnitude heatmap (same size as frame, float32)
    flow_rgb: Optional[np.ndarray] = None  # HSV-colorized flow visualization (uint8 BGR)
    global_energy: float = 0.0  # Overall scene motion intensity (0.0 = static)
    object_motion_scores: Dict[int, float] = field(default_factory=dict)  # track_id → motion score
    motion_regions: List[Tuple[int, int, int, int]] = field(default_factory=list)  # Bounding rects of motion blobs
    latency_ms: float = 0.0


class MotionDetector:
    """
    Computes dense optical flow between consecutive frames to detect and quantify motion.
    Supports Farneback dense flow and frame differencing with running average background model.
    """

    def __init__(self, config: MotionConfig):
        self.config = config
        self.prev_gray: Optional[np.ndarray] = None
        self.bg_model: Optional[np.ndarray] = None  # Running average background (float32)
        self.latency_ms: float = 0.0

    def process(
        self,
        frame: np.ndarray,
        bboxes_with_ids: Optional[List[Tuple[int, Tuple[float, float, float, float]]]] = None
    ) -> MotionField:
        """
        Computes motion field for the current frame.

        Args:
            frame: Current BGR frame (uint8).
            bboxes_with_ids: List of (track_id, (x1, y1, x2, y2)) for per-object motion scoring.

        Returns:
            MotionField with heatmap, energy, per-object scores, and motion region bounding boxes.
        """
        t_start = time.perf_counter()
        result = MotionField()

        h_orig, w_orig = frame.shape[:2]
        scale = self.config.flow_scale

        # Downscale for performance
        small_w = max(int(w_orig * scale), 64)
        small_h = max(int(h_orig * scale), 48)
        small_frame = cv2.resize(frame, (small_w, small_h))
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            self.bg_model = gray.astype(np.float32)
            result.latency_ms = (time.perf_counter() - t_start) * 1000.0
            self.latency_ms = result.latency_ms
            return result

        # ── Dense Optical Flow (Farneback) ──
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )

        # Compute magnitude and angle
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # Build motion heatmap (upscale to original frame size)
        heatmap_small = mag.astype(np.float32)
        result.heatmap = cv2.resize(heatmap_small, (w_orig, h_orig))

        # Build flow visualization (HSV → BGR)
        hsv = np.zeros((small_h, small_w, 3), dtype=np.uint8)
        hsv[..., 0] = (ang * 180.0 / np.pi / 2.0).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        result.flow_rgb = cv2.cvtColor(cv2.resize(hsv, (w_orig, h_orig)), cv2.COLOR_HSV2BGR)

        # ── Global Scene Motion Energy ──
        result.global_energy = float(np.mean(mag))

        # ── Frame Differencing for Motion Region Detection ──
        cv2.accumulateWeighted(gray.astype(np.float32), self.bg_model, 1.0 - self.config.history_alpha)
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self.bg_model))
        _, thresh = cv2.threshold(diff, int(self.config.motion_threshold * 10), 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) >= self.config.min_contour_area * (scale ** 2):
                x, y, w, h_c = cv2.boundingRect(cnt)
                # Scale back to original resolution
                result.motion_regions.append((
                    int(x / scale), int(y / scale),
                    int((x + w) / scale), int((y + h_c) / scale)
                ))

        # ── Per-Object Motion Scoring ──
        if bboxes_with_ids and result.heatmap is not None:
            for track_id, (bx1, by1, bx2, by2) in bboxes_with_ids:
                ix1 = max(0, int(bx1))
                iy1 = max(0, int(by1))
                ix2 = min(w_orig, int(bx2))
                iy2 = min(h_orig, int(by2))
                if ix2 > ix1 and iy2 > iy1:
                    region = result.heatmap[iy1:iy2, ix1:ix2]
                    result.object_motion_scores[track_id] = float(np.mean(region))
                else:
                    result.object_motion_scores[track_id] = 0.0

        self.prev_gray = gray.copy()

        t_end = time.perf_counter()
        result.latency_ms = (t_end - t_start) * 1000.0
        self.latency_ms = result.latency_ms

        return result
