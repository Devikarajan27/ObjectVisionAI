"""
Robotic Eye Object Detection & Spatial Tracking Engine v2.
"""

from .config import (
    SystemConfig, CameraConfig, DetectorConfig, TrackerConfig,
    MotionConfig, DepthConfig, SceneConfig, ZoneDefinition, HUDConfig,
    YOLO_MODEL_TIERS, DEFAULT_MODEL_TIER, DEFAULT_MODEL_PATH,
    CLASS_COLOR_PALETTE, PERSON_COLOR, PERSON_DOT_COLOR,
)
from .camera import ThreadedCamera
from .detector import YOLODetector, DetectionResult
from .motion import MotionDetector, MotionField
from .depth import DepthEstimator, DepthField
from .tracker import RoboticTargetTracker, SpatialTarget
from .scene import SceneAnalyzer, SceneState, SpatialRelationship, ZoneEvent
from .hud import RoboticHUD
from .streamer import MJPEGStreamer
from .pipeline import RoboticEyePipeline

__all__ = [
    "SystemConfig", "CameraConfig", "DetectorConfig", "TrackerConfig",
    "MotionConfig", "DepthConfig", "SceneConfig", "ZoneDefinition", "HUDConfig",
    "YOLO_MODEL_TIERS", "DEFAULT_MODEL_TIER", "DEFAULT_MODEL_PATH",
    "CLASS_COLOR_PALETTE", "PERSON_COLOR", "PERSON_DOT_COLOR",
    "ThreadedCamera",
    "YOLODetector", "DetectionResult",
    "MotionDetector", "MotionField",
    "DepthEstimator", "DepthField",
    "RoboticTargetTracker", "SpatialTarget",
    "SceneAnalyzer", "SceneState", "SpatialRelationship", "ZoneEvent",
    "RoboticHUD", "MJPEGStreamer", "RoboticEyePipeline",
]
