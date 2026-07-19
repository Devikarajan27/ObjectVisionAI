"""
Monocular Depth Estimation Engine.
Uses MiDaS models (via PyTorch Hub) to compute per-pixel relative depth maps
and extract per-object depth estimates from bounding boxes.
"""

import time
import logging
import cv2
import numpy as np
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass, field
from .config import DepthConfig

logger = logging.getLogger(__name__)


@dataclass
class DepthField:
    """Output of the depth estimation engine for a single frame."""
    depth_map: Optional[np.ndarray] = None  # Normalized relative depth (0.0=near, 1.0=far), float32
    depth_colorized: Optional[np.ndarray] = None  # Colormapped depth visualization (uint8 BGR)
    object_depths: Dict[int, float] = field(default_factory=dict)  # track_id → relative depth (0.0=near, 1.0=far)
    latency_ms: float = 0.0


class DepthEstimator:
    """
    Monocular depth estimation using MiDaS models from PyTorch Hub.
    Produces relative inverse-depth maps and per-object depth rankings.
    """

    def __init__(self, config: DepthConfig):
        self.config = config
        self.model = None
        self.transform = None
        self.device = None
        self.latency_ms: float = 0.0
        self._initialized = False

        if config.enable_depth:
            self._init_model()

    def _init_model(self):
        """Loads MiDaS model from PyTorch Hub (auto-downloads on first run)."""
        try:
            import torch

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model_type = self.config.depth_model

            logger.info(f"Loading MiDaS depth model '{model_type}' on device '{self.device}'...")

            # Load model from torch hub
            self.model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
            self.model.to(self.device)
            self.model.eval()

            # Load corresponding transform
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            if model_type == "DPT_Large" or model_type == "DPT_Hybrid":
                self.transform = midas_transforms.dpt_transform
            else:
                self.transform = midas_transforms.small_transform

            self._initialized = True
            logger.info(f"MiDaS depth model '{model_type}' loaded successfully.")

        except ImportError:
            logger.warning("PyTorch not available. Depth estimation disabled.")
            self._initialized = False
        except Exception as e:
            logger.warning(f"Failed to load MiDaS model: {e}. Depth estimation disabled.")
            self._initialized = False

    def process(
        self,
        frame: np.ndarray,
        bboxes_with_ids: Optional[List[Tuple[int, Tuple[float, float, float, float]]]] = None
    ) -> DepthField:
        """
        Computes depth map for the current frame.

        Args:
            frame: Current BGR frame (uint8).
            bboxes_with_ids: List of (track_id, (x1, y1, x2, y2)) for per-object depth extraction.

        Returns:
            DepthField with normalized depth map, colorized visualization, and per-object depths.
        """
        result = DepthField()

        if not self._initialized or not self.config.enable_depth or frame is None:
            return result

        t_start = time.perf_counter()
        h_orig, w_orig = frame.shape[:2]

        try:
            import torch

            # Optionally downscale input for speed
            scale = self.config.inference_scale
            if scale < 1.0:
                proc_frame = cv2.resize(frame, (int(w_orig * scale), int(h_orig * scale)))
            else:
                proc_frame = frame

            # Convert BGR to RGB for MiDaS
            rgb = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)

            # Apply MiDaS transform
            input_batch = self.transform(rgb).to(self.device)

            # Inference
            with torch.no_grad():
                prediction = self.model(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=(h_orig, w_orig),
                    mode="bicubic",
                    align_corners=False
                ).squeeze()

            depth_raw = prediction.cpu().numpy()

            # MiDaS outputs inverse depth (higher = closer). Normalize to 0-1 range.
            d_min = depth_raw.min()
            d_max = depth_raw.max()
            if d_max - d_min > 1e-6:
                # Invert so that 0.0 = near, 1.0 = far
                depth_normalized = 1.0 - (depth_raw - d_min) / (d_max - d_min)
            else:
                depth_normalized = np.zeros_like(depth_raw)

            result.depth_map = depth_normalized.astype(np.float32)

            # Colorize depth map
            depth_uint8 = (depth_normalized * 255).astype(np.uint8)
            result.depth_colorized = cv2.applyColorMap(depth_uint8, self.config.depth_colormap)

            # ── Per-Object Depth Extraction ──
            if bboxes_with_ids and result.depth_map is not None:
                for track_id, (bx1, by1, bx2, by2) in bboxes_with_ids:
                    ix1 = max(0, int(bx1))
                    iy1 = max(0, int(by1))
                    ix2 = min(w_orig, int(bx2))
                    iy2 = min(h_orig, int(by2))
                    if ix2 > ix1 and iy2 > iy1:
                        region = result.depth_map[iy1:iy2, ix1:ix2]
                        result.object_depths[track_id] = float(np.median(region))
                    else:
                        result.object_depths[track_id] = 0.5

        except Exception as e:
            logger.warning(f"Depth estimation error: {e}")

        t_end = time.perf_counter()
        result.latency_ms = (t_end - t_start) * 1000.0
        self.latency_ms = result.latency_ms

        return result
