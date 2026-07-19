# 🤖 Robotic Eye v2 — Advanced Real-Time Object Detection, Tracking & Scene Understanding Engine

A full-spectrum Python vision engine designed for **robotic eyes**, **drone tracking**, **autonomous navigation**, and **real-time spatial awareness**. Features YOLOv11 models (nano → xlarge), persistent multi-object tracking (BoT-SORT), dense optical flow motion detection, monocular depth estimation (MiDaS), scene understanding with spatial relationship mapping, and zone-based intrusion detection.

---

## ⚡ Feature Matrix

| Feature | Module | Description |
|---------|--------|-------------|
| **YOLOv11 Detection** | `detector.py` | 5 model tiers (nano→xlarge, 2.6M→56.9M params) with auto-CUDA/MPS |
| **BoT-SORT Tracking** | `detector.py` | Persistent object IDs across frames, survives occlusion |
| **Dense Optical Flow** | `motion.py` | Per-pixel Farneback flow, per-object motion scoring, scene energy |
| **Monocular Depth** | `depth.py` | MiDaS relative depth maps, per-object distance ranking |
| **Velocity Vectors** | `tracker.py` | Speed (px/frame) and heading direction (0-360°) from position history |
| **Scene Understanding** | `scene.py` | Proximity graph, spatial relationships, zone intrusion detection |
| **Cybernetic HUD** | `hud.py` | Track IDs, velocity arrows, depth badges, motion heatmap, scene graph |
| **Zero-Buffer Camera** | `camera.py` | Threaded capture purging stale frames for lowest latency |
| **Web Streaming** | `streamer.py` | MJPEG server for headless/remote robotic monitoring |

---

## 📁 Repository Structure

```
Object Detection/
│
├── robotic_eye/               # Core Python Package
│   ├── __init__.py            # Package initializer & exports
│   ├── config.py              # All configuration dataclasses
│   ├── camera.py              # Threaded zero-buffer camera engine
│   ├── detector.py            # YOLOv11 + BoT-SORT inference engine
│   ├── motion.py              # Dense optical flow & motion detection
│   ├── depth.py               # MiDaS monocular depth estimation
│   ├── tracker.py             # Spatial tracking with velocity & depth
│   ├── scene.py               # Scene understanding & zone detection
│   ├── hud.py                 # Full cybernetic HUD renderer
│   ├── streamer.py            # MJPEG web streaming server
│   └── pipeline.py            # Main vision pipeline orchestrator
│
├── main.py                    # CLI application entrypoint
├── requirements.txt           # Dependency requirements
└── README.md                  # Documentation
```

---

## 🚀 Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Run with Maximum Accuracy (YOLOv11x)

```bash
python main.py
```

### 3. Lightweight Mode for CPU / Raspberry Pi

```bash
python main.py --model-tier nano --no-motion
```

### 4. Full Feature Suite (GPU Recommended)

```bash
python main.py --model-tier xlarge --enable-depth --show-depth-map --show-motion-heatmap --web-stream
```

### 5. Target Specific Objects

```bash
python main.py --target-class person cell phone bottle
```

### 6. Zone Intrusion Detection

```bash
python main.py --zone restricted,100,50,500,400 --zone workbench,0,0,200,200
```

### 7. Headless Robot (No GUI, Web Stream Only)

```bash
python main.py --no-gui --web-stream --stream-port 8080
```

Open browser: `http://localhost:8080`

---

## 🎯 Model Tiers

| Tier | Weights | Params | GFLOPs | Use Case |
|------|---------|--------|--------|----------|
| `nano` | `yolo11n.pt` | 2.6M | 6.5 | Edge devices, Raspberry Pi, real-time on CPU |
| `small` | `yolo11s.pt` | 9.4M | 21.5 | Balanced speed/accuracy |
| `medium` | `yolo11m.pt` | 20.1M | 68.0 | General purpose |
| `large` | `yolo11l.pt` | 25.3M | 86.9 | High accuracy |
| `xlarge` | `yolo11x.pt` | 56.9M | 194.9 | Maximum accuracy (default) |

---

## 🦾 Robotics Integration

The engine provides an enriched callback with spatial vectors, velocity, depth, and full scene state:

```python
from robotic_eye import SystemConfig, RoboticEyePipeline, SpatialTarget, SceneState

def my_controller(primary_target, all_targets, scene_state):
    if primary_target:
        # Spatial error for servo actuation
        dx = primary_target.dx          # -1.0 (left) to +1.0 (right)
        dy = primary_target.dy          # -1.0 (top) to +1.0 (bottom)
        
        # Depth & motion awareness
        depth = primary_target.relative_depth    # 0.0 (near) to 1.0 (far)
        speed = primary_target.velocity_px       # pixels per frame
        heading = primary_target.velocity_direction_deg  # 0-360°
        moving = primary_target.is_moving        # bool
        track_id = primary_target.track_id       # persistent ID
        
        # Scene-level awareness
        if scene_state:
            total = scene_state.total_objects
            moving_count = scene_state.moving_count
            energy = scene_state.scene_motion_energy
            
            # Check zone intrusions
            for event in scene_state.zone_events:
                if event.event_type == "ENTRY":
                    print(f"ALERT: {event.class_name} entered {event.zone_name}!")

config = SystemConfig()
pipeline = RoboticEyePipeline(config)
pipeline.register_callback(my_controller)
pipeline.run()
```

---

## 📜 License

MIT License — Free for educational, research, and robotic applications.
