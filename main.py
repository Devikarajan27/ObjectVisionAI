"""
Robotic Eye v2 - Advanced Real-Time Object Detection, Tracking & Scene Understanding
Main CLI Entrypoint.
"""

import sys
import logging
import argparse
from typing import Optional, List
from robotic_eye import (
    SystemConfig, RoboticEyePipeline, SpatialTarget,
    ZoneDefinition, YOLO_MODEL_TIERS, DEFAULT_MODEL_TIER
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("main")


def robotic_actuator_callback(primary_target, all_targets, scene_state):
    """Example hardware callback — receives enriched spatial + scene data every frame."""
    if primary_target:
        # Uncomment for actuator debug output:
        # logger.debug(
        #     f"[ACTUATOR] #{primary_target.track_id} '{primary_target.detection.class_name}' | "
        #     f"dx:{primary_target.dx:+.2f} dy:{primary_target.dy:+.2f} | "
        #     f"speed:{primary_target.velocity_px:.1f}px/f"
        # )
        pass


def parse_zone(zone_str: str) -> ZoneDefinition:
    parts = zone_str.split(",")
    if len(parts) != 5:
        raise argparse.ArgumentTypeError(f"Zone must be 'name,x1,y1,x2,y2', got: '{zone_str}'")
    return ZoneDefinition(name=parts[0].strip(), x1=int(parts[1]), y1=int(parts[2]),
                          x2=int(parts[3]), y2=int(parts[4]))


def main():
    parser = argparse.ArgumentParser(
        description="Robotic Eye v2 — Real-Time Multi-Object Detection & Tracking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                     # Default (yolo11s, fast + accurate)
  python main.py --model-tier yolo11n                # Fastest (nano)
  python main.py --model-tier yolo26s                # YOLO26 small (NMS-free, fastest arch)
  python main.py --target-class person cup bottle     # Filter specific classes
  python main.py --enable-motion --enable-depth       # Enable advanced features
  python main.py --web-stream                         # Enable web streaming
  python main.py --zone restricted,100,50,500,300     # Zone intrusion detection
        """
    )

    # Model & Inference
    parser.add_argument("--source", type=str, default="0", help="Video source")
    parser.add_argument("--model", type=str, default=None, help="Explicit model weights path")
    parser.add_argument("--model-tier", type=str, default=DEFAULT_MODEL_TIER,
                        choices=list(YOLO_MODEL_TIERS.keys()),
                        help=f"Model tier (default: {DEFAULT_MODEL_TIER})")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--no-fp16", action="store_true")

    # Tracking
    parser.add_argument("--target-class", type=str, nargs="*", default=None)
    parser.add_argument("--no-tracking", action="store_true")
    parser.add_argument("--tracker", type=str, default="botsort",
                        choices=["botsort", "bytetrack"])
    parser.add_argument("--no-person-priority", action="store_true",
                        help="Don't prioritize person as primary target")

    # Optional heavy features (OFF by default)
    parser.add_argument("--enable-motion", action="store_true", help="Enable optical flow motion detection")
    parser.add_argument("--enable-depth", action="store_true", help="Enable MiDaS depth estimation")
    parser.add_argument("--enable-scene", action="store_true", help="Enable scene analysis")
    parser.add_argument("--depth-model", type=str, default="MiDaS_small",
                        choices=["MiDaS_small", "DPT_Large", "DPT_Hybrid"])

    # HUD toggles
    parser.add_argument("--show-motion-heatmap", action="store_true")
    parser.add_argument("--show-depth-map", action="store_true")
    parser.add_argument("--show-velocity", action="store_true", help="Show velocity arrows")
    parser.add_argument("--no-dots", action="store_true", help="Disable center dots on objects")

    # Zones & Streaming
    parser.add_argument("--zone", type=parse_zone, action="append", default=[])
    parser.add_argument("--web-stream", action="store_true")
    parser.add_argument("--stream-port", type=int, default=8080)
    parser.add_argument("--no-gui", action="store_true")

    args = parser.parse_args()

    logger.info("═══════════════════════════════════════════════")
    logger.info("  ROBOTIC EYE v2 — System Configuration")
    logger.info("═══════════════════════════════════════════════")

    config = SystemConfig()

    # Camera
    config.camera.source = args.source

    # Detector
    config.detector.model_tier = args.model_tier
    if args.model:
        config.detector.model_path = args.model
    else:
        config.detector.model_path = YOLO_MODEL_TIERS.get(args.model_tier, "yolo11s.pt")
    config.detector.device = args.device
    config.detector.conf_threshold = args.conf
    config.detector.half_precision = not args.no_fp16
    config.detector.enable_tracking = not args.no_tracking
    config.detector.tracker_type = args.tracker

    # Tracker
    config.tracker_cfg.target_classes = args.target_class
    config.tracker_cfg.person_priority = not args.no_person_priority

    # Heavy features (OFF by default)
    config.motion.enable_motion_detection = args.enable_motion
    config.depth.enable_depth = args.enable_depth
    config.depth.depth_model = args.depth_model
    config.scene.enable_scene_analysis = args.enable_scene
    config.scene.zones = args.zone

    # HUD
    config.hud.show_motion_heatmap = args.show_motion_heatmap
    config.hud.show_depth_map = args.show_depth_map
    config.hud.show_velocity_vectors = args.show_velocity
    config.hud.show_object_dots = not args.no_dots
    config.hud.show_zone_overlay = len(args.zone) > 0
    config.hud.show_scene_graph = args.enable_scene

    # Streaming
    config.enable_web_stream = args.web_stream
    config.stream_port = args.stream_port

    # Log summary
    logger.info(f"  Model     : {config.detector.model_path} (tier: {config.detector.model_tier})")
    logger.info(f"  Device    : {config.detector.device}")
    logger.info(f"  Tracking  : {'ON (' + config.detector.tracker_type + ')' if config.detector.enable_tracking else 'OFF'}")
    logger.info(f"  Person 1st: {'ON' if config.tracker_cfg.person_priority else 'OFF'}")
    logger.info(f"  Motion    : {'ON' if config.motion.enable_motion_detection else 'OFF'}")
    logger.info(f"  Depth     : {'ON' if config.depth.enable_depth else 'OFF'}")
    logger.info(f"  Scene     : {'ON' if config.scene.enable_scene_analysis else 'OFF'}")
    logger.info(f"  Obj Dots  : {'ON' if config.hud.show_object_dots else 'OFF'}")

    try:
        pipeline = RoboticEyePipeline(config)
        pipeline.register_callback(robotic_actuator_callback)
        pipeline.run(show_gui=not args.no_gui)
    except Exception as e:
        logger.critical(f"Pipeline execution failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
