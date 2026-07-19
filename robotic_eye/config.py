"""
Configuration models for Robotic Eye Object Detection Engine v2.
Optimized for speed + accuracy balance with YOLO26/YOLO11 models.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ─────────────────────────────────────────────────────────────
# Model Tier Mapping — includes YOLO26 (NMS-free, fastest) and YOLO11
# ─────────────────────────────────────────────────────────────
YOLO_MODEL_TIERS = {
    # YOLO26: NMS-free architecture, ~43% faster CPU inference than YOLO11
    "yolo26n": "yolo26n.pt",   # Nano — fastest, edge/robotic
    "yolo26s": "yolo26s.pt",   # Small — best speed/accuracy for real-time
    "yolo26m": "yolo26m.pt",   # Medium
    "yolo26l": "yolo26l.pt",   # Large
    "yolo26x": "yolo26x.pt",   # XLarge
    # YOLO11: mature, proven, NMS-based
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
    "yolo11m": "yolo11m.pt",
    "yolo11l": "yolo11l.pt",
    "yolo11x": "yolo11x.pt",
}

# Default: YOLO11s — proven, fast, accurate enough for real-time multi-object
DEFAULT_MODEL_TIER = "yolo11s"
DEFAULT_MODEL_PATH = "yolo11s.pt"


# ─────────────────────────────────────────────────────────────
# Per-Class Color Palette (BGR format) — 20 visually distinct colors
# ─────────────────────────────────────────────────────────────
CLASS_COLOR_PALETTE = [
    (0, 255, 127),    # Spring Green
    (255, 100, 50),   # Coral Blue
    (50, 200, 255),   # Gold
    (255, 50, 200),   # Magenta
    (100, 255, 50),   # Lime
    (200, 100, 255),  # Lavender
    (50, 255, 255),   # Yellow
    (255, 150, 100),  # Sky Blue
    (100, 50, 255),   # Red-Orange
    (255, 255, 50),   # Cyan
    (50, 100, 255),   # Orange
    (150, 255, 150),  # Mint
    (255, 50, 100),   # Pink-Blue
    (100, 255, 200),  # Aqua
    (200, 50, 255),   # Purple
    (50, 255, 100),   # Neon Green
    (255, 200, 50),   # Light Blue
    (255, 50, 50),    # Blue
    (50, 200, 150),   # Teal
    (200, 200, 50),   # Cyan-Green
]

# Special color for person class (always bright distinct)
PERSON_COLOR = (0, 140, 255)  # Bright Orange (BGR)
PERSON_DOT_COLOR = (0, 200, 255)  # Bright Yellow-Orange (BGR)


@dataclass
class CameraConfig:
    source: str = "0"
    width: int = 640
    height: int = 480
    fps: int = 60
    api_preference: Optional[str] = None
    buffer_size: int = 1


@dataclass
class DetectorConfig:
    model_path: str = DEFAULT_MODEL_PATH
    model_tier: str = DEFAULT_MODEL_TIER
    conf_threshold: float = 0.35  # Slightly lower for better multi-object recall
    iou_threshold: float = 0.45
    img_size: int = 640
    device: str = "auto"
    half_precision: bool = True
    max_det: int = 100
    classes: Optional[List[int]] = None

    # Multi-Object Tracking (MOT)
    enable_tracking: bool = True
    tracker_type: str = "botsort"


@dataclass
class TrackerConfig:
    target_classes: Optional[List[str]] = None
    lock_closest_to_center: bool = True
    smoothing_factor: float = 0.35
    max_disappeared: int = 30
    velocity_history_length: int = 10
    motion_threshold: float = 2.0
    person_priority: bool = True  # Always prioritize person as primary target


@dataclass
class MotionConfig:
    enable_motion_detection: bool = False  # OFF by default for speed
    optical_flow_method: str = "farneback"
    motion_threshold: float = 2.5
    min_contour_area: int = 500
    flow_scale: float = 0.5
    history_alpha: float = 0.92


@dataclass
class DepthConfig:
    enable_depth: bool = False  # OFF by default for speed
    depth_model: str = "MiDaS_small"
    depth_colormap: int = 2
    inference_scale: float = 0.5


@dataclass
class ZoneDefinition:
    name: str = "zone"
    x1: int = 0
    y1: int = 0
    x2: int = 320
    y2: int = 240
    alert_on_entry: bool = True


@dataclass
class SceneConfig:
    enable_scene_analysis: bool = False  # OFF by default for speed
    proximity_threshold_px: float = 100.0
    zones: List[ZoneDefinition] = field(default_factory=list)
    track_relationships: bool = True
    max_relationship_pairs: int = 20


@dataclass
class HUDConfig:
    enable_hud: bool = True
    show_fps: bool = True
    show_latency_breakdown: bool = True
    show_spatial_vectors: bool = True
    show_track_ids: bool = True
    show_velocity_vectors: bool = False  # OFF for speed
    show_motion_heatmap: bool = False
    show_depth_map: bool = False
    show_scene_graph: bool = False
    show_zone_overlay: bool = False
    show_object_inventory: bool = True
    show_moving_indicator: bool = True
    show_depth_badge: bool = False

    # Object Dot Markers (NEW — main visual feature)
    show_object_dots: bool = True  # Colored dots on all detected objects
    dot_radius: int = 8  # Radius of center dots
    show_class_labels: bool = True  # Object name labels near dots
    person_focus: bool = True  # Highlight persons with bigger dot + focus ring

    hud_color: Tuple[int, int, int] = (0, 255, 127)
    target_lock_color: Tuple[int, int, int] = (0, 75, 255)
    motion_color: Tuple[int, int, int] = (255, 180, 0)
    zone_color: Tuple[int, int, int] = (0, 255, 255)
    zone_alert_color: Tuple[int, int, int] = (0, 0, 255)


@dataclass
class SystemConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker_cfg: TrackerConfig = field(default_factory=TrackerConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    hud: HUDConfig = field(default_factory=HUDConfig)
    enable_web_stream: bool = False
    stream_port: int = 8080
    stream_host: str = "0.0.0.0"
