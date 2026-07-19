"""
Robotic Eye Pipeline Orchestrator v2.
Main loop managing camera, YOLO detection+tracking, motion detection, depth estimation,
spatial tracking, scene analysis, HUD rendering, streaming, and robotic control callbacks.
"""

import time
import cv2
import logging
from typing import Optional, Callable, List
from .config import SystemConfig
from .camera import ThreadedCamera
from .detector import YOLODetector
from .motion import MotionDetector, MotionField
from .depth import DepthEstimator, DepthField
from .tracker import RoboticTargetTracker, SpatialTarget
from .scene import SceneAnalyzer, SceneState
from .hud import RoboticHUD
from .streamer import MJPEGStreamer

logger = logging.getLogger(__name__)

# Callback type signature for robotic control integration (enriched with scene state)
RoboticControlCallback = Callable[
    [Optional[SpatialTarget], List[SpatialTarget], Optional[SceneState]], None
]


class RoboticEyePipeline:
    """
    Complete real-time vision engine loop with all subsystems.
    """

    def __init__(self, config: SystemConfig):
        self.config = config

        # Core subsystems
        self.camera = ThreadedCamera(config.camera)
        self.detector = YOLODetector(config.detector)
        self.tracker = RoboticTargetTracker(config.tracker_cfg)
        self.hud = RoboticHUD(config.hud)

        # New v2 subsystems (conditionally initialized)
        self.motion_detector: Optional[MotionDetector] = None
        if config.motion.enable_motion_detection:
            self.motion_detector = MotionDetector(config.motion)
            logger.info("Motion Detection Engine: ENABLED")

        self.depth_estimator: Optional[DepthEstimator] = None
        if config.depth.enable_depth:
            self.depth_estimator = DepthEstimator(config.depth)
            logger.info("Depth Estimation Engine: ENABLED")

        self.scene_analyzer: Optional[SceneAnalyzer] = None
        if config.scene.enable_scene_analysis:
            self.scene_analyzer = SceneAnalyzer(config.scene)
            logger.info("Scene Analysis Engine: ENABLED")

        # Web streamer
        self.streamer: Optional[MJPEGStreamer] = None
        if config.enable_web_stream:
            self.streamer = MJPEGStreamer(config.stream_host, config.stream_port)

        self.running = False
        self.control_callback: Optional[RoboticControlCallback] = None

    def register_callback(self, callback: RoboticControlCallback):
        """
        Registers a callback function invoked every frame with enriched spatial and scene metrics.
        Signature: callback(primary_target, all_targets, scene_state)
        """
        self.control_callback = callback

    def run(self, show_gui: bool = True):
        """Executes the main pipeline loop."""
        logger.info("═══════════════════════════════════════════════")
        logger.info("  ROBOTIC EYE ENGINE v2 — Initializing...")
        logger.info("═══════════════════════════════════════════════")

        self.camera.start()
        if self.streamer:
            self.streamer.start()

        self.running = True
        frame_width, frame_height = self.camera.get_resolution()
        logger.info(f"Pipeline active. Resolution: {frame_width}x{frame_height}")

        try:
            while self.running:
                # ── 1. Grab latest frame ──
                ret, frame, grab_ms = self.camera.read()
                if not ret or frame is None:
                    time.sleep(0.002)
                    continue

                fw, fh = frame.shape[1], frame.shape[0]

                # ── 2. YOLO detection (with tracking if enabled) ──
                detections, infer_ms = self.detector.predict(frame)

                # Build bbox list with track IDs for downstream modules
                bboxes_with_ids = [
                    (d.track_id, (d.x1, d.y1, d.x2, d.y2)) for d in detections
                ]

                # ── 3. Motion detection (optical flow) ──
                motion_field: Optional[MotionField] = None
                if self.motion_detector:
                    motion_field = self.motion_detector.process(frame, bboxes_with_ids)

                # ── 4. Depth estimation (MiDaS) ──
                depth_field: Optional[DepthField] = None
                if self.depth_estimator:
                    depth_field = self.depth_estimator.process(frame, bboxes_with_ids)

                # ── 5. Spatial tracking (merge detection + motion + depth) ──
                spatial_targets, primary_target, track_ms = self.tracker.process(
                    detections, fw, fh,
                    motion_field=motion_field,
                    depth_field=depth_field
                )

                # ── 6. Scene analysis (proximity, relationships, zones) ──
                scene_state: Optional[SceneState] = None
                if self.scene_analyzer:
                    scene_state = self.scene_analyzer.process(
                        spatial_targets, motion_field, fw, fh
                    )

                # ── 7. Robotic control callback ──
                if self.control_callback:
                    try:
                        self.control_callback(primary_target, spatial_targets, scene_state)
                    except Exception as e:
                        logger.error(f"Error in robotic control callback: {e}")

                # ── 8. Render HUD ──
                annotated_frame = self.hud.draw(
                    frame,
                    spatial_targets,
                    primary_target,
                    self.camera.fps_actual,
                    grab_ms,
                    infer_ms,
                    track_ms,
                    motion_field=motion_field,
                    depth_field=depth_field,
                    scene_state=scene_state,
                    zones=self.config.scene.zones if self.config.scene.zones else None
                )

                # ── 9. Push to web streamer ──
                if self.streamer:
                    self.streamer.update_frame(annotated_frame)

                # ── 10. GUI display ──
                if show_gui:
                    cv2.imshow("Robotic Eye v2 - Advanced Vision Engine", annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27 or key == ord('q'):
                        logger.info("Exit request received from GUI.")
                        break

        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received.")
        finally:
            self.stop(show_gui)

    def stop(self, show_gui: bool = True):
        """Cleanly stops all sub-systems."""
        self.running = False
        if self.streamer:
            self.streamer.stop()
        self.camera.stop()
        if show_gui:
            cv2.destroyAllWindows()
        logger.info("Robotic Eye Pipeline v2 terminated.")
