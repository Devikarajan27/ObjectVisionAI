"""
High-Performance YOLO Inference Engine v2.
Supports YOLOv11 model tiers (nano → xlarge) with integrated BoT-SORT / ByteTrack
multi-object tracking for persistent ID assignment across frames.
"""

import time
import logging
import numpy as np
import cv2
from typing import List, Dict, Any, Tuple, Optional
from .config import DetectorConfig, YOLO_MODEL_TIERS

logger = logging.getLogger(__name__)


class DetectionResult:
    """Represents a single detected object in 2D image coordinates with optional tracking ID."""

    def __init__(
        self,
        bbox: Tuple[float, float, float, float],
        confidence: float,
        class_id: int,
        class_name: str,
        track_id: int = -1
    ):
        self.x1, self.y1, self.x2, self.y2 = bbox
        self.confidence = float(confidence)
        self.class_id = int(class_id)
        self.class_name = str(class_name)
        self.track_id = int(track_id)  # -1 means no tracking ID assigned

    @property
    def center(self) -> Tuple[float, float]:
        """Returns the (cx, cy) pixel coordinates of the bounding box centroid."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def area(self) -> float:
        """Returns bounding box area in pixels."""
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": [round(self.x1, 2), round(self.y1, 2), round(self.x2, 2), round(self.y2, 2)],
            "confidence": round(self.confidence, 3),
            "class_id": self.class_id,
            "class_name": self.class_name,
            "track_id": self.track_id,
            "center": [round(self.center[0], 1), round(self.center[1], 1)],
            "area": round(self.area, 1)
        }


class YOLODetector:
    """
    Low-latency detection wrapper with integrated multi-object tracking.
    Supports PyTorch YOLO (.pt) with BoT-SORT/ByteTrack, and ONNX (.onnx) fallback.
    """

    def __init__(self, config: DetectorConfig):
        self.config = config
        self.backend_type = "pytorch" if not config.model_path.endswith(".onnx") else "onnx"
        self.model = None
        self.class_names: Dict[int, str] = {}
        self.device = self._resolve_device(config.device)
        self.inference_latency_ms: float = 0.0

        # Resolve model tier to actual weights path if using tier system
        self._resolve_model_path()
        self._init_model()

    def _resolve_model_path(self):
        """Maps model_tier string to actual weights filename if model_path not explicitly set."""
        if self.config.model_tier in YOLO_MODEL_TIERS:
            # Only override if model_path is still a default or matches a tier pattern
            tier_path = YOLO_MODEL_TIERS[self.config.model_tier]
            if self.config.model_path in YOLO_MODEL_TIERS.values() or self.config.model_path == "yolov8n.pt" or self.config.model_path == "yolo11x.pt":
                self.config.model_path = tier_path
                logger.info(f"Model tier '{self.config.model_tier}' resolved to weights: {tier_path}")

    def _resolve_device(self, preferred_device: str) -> str:
        """Determines execution device (CUDA, CPU, MPS)."""
        if preferred_device != "auto":
            return preferred_device

        try:
            import torch
            if torch.cuda.is_available():
                logger.info(f"CUDA Hardware Acceleration Detected: {torch.cuda.get_device_name(0)}")
                return "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                logger.info("Apple Silicon MPS Acceleration Detected.")
                return "mps"
        except ImportError:
            pass

        logger.info("Defaulting to CPU execution provider.")
        return "cpu"

    def _init_model(self):
        """Initializes model weights and execution backends."""
        if self.backend_type == "pytorch":
            try:
                from ultralytics import YOLO
                logger.info(f"Loading PyTorch YOLO model from '{self.config.model_path}' on device '{self.device}'...")
                self.model = YOLO(self.config.model_path)

                # Fuse layers for inference optimization if available
                try:
                    self.model.fuse()
                except Exception:
                    pass

                self.class_names = self.model.names if hasattr(self.model, "names") else {}
                logger.info(f"Model loaded successfully with {len(self.class_names)} target classes.")
                logger.info(f"Tracking: {'ENABLED (' + self.config.tracker_type + ')' if self.config.enable_tracking else 'DISABLED'}")

            except ImportError as e:
                logger.error("Ultralytics package missing. Install via `pip install ultralytics`.")
                raise e
        else:
            self._init_onnx_backend()

    def _init_onnx_backend(self):
        """Initializes ONNX Runtime session."""
        try:
            import onnxruntime as ort
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if self.device == "cuda" else ['CPUExecutionProvider']
            logger.info(f"Loading ONNX model from '{self.config.model_path}' with providers: {providers}")
            self.model = ort.InferenceSession(self.config.model_path, providers=providers)
            self.class_names = {i: f"class_{i}" for i in range(80)}
        except ImportError as e:
            logger.error("ONNXRuntime missing. Install via `pip install onnxruntime` or `onnxruntime-gpu`.")
            raise e

    def predict(self, frame: np.ndarray) -> Tuple[List[DetectionResult], float]:
        """
        Executes real-time inference (with optional tracking) on a given input frame.
        Returns:
            (detections, inference_latency_ms)
        """
        if frame is None:
            return [], 0.0

        t_start = time.perf_counter()

        if self.backend_type == "pytorch":
            if self.config.enable_tracking:
                results = self._track_pytorch(frame)
            else:
                results = self._predict_pytorch(frame)
        else:
            results = self._predict_onnx(frame)

        t_end = time.perf_counter()
        self.inference_latency_ms = (t_end - t_start) * 1000.0

        return results, self.inference_latency_ms

    def _build_predict_kwargs(self, frame: np.ndarray) -> dict:
        """Builds shared keyword arguments for predict/track calls."""
        kwargs = {
            "source": frame,
            "conf": self.config.conf_threshold,
            "iou": self.config.iou_threshold,
            "imgsz": self.config.img_size,
            "device": self.device,
            "max_det": self.config.max_det,
            "classes": self.config.classes,
            "verbose": False
        }
        if self.device == "cuda" and self.config.half_precision:
            kwargs["half"] = True
        return kwargs

    def _predict_pytorch(self, frame: np.ndarray) -> List[DetectionResult]:
        """Inference pipeline for Ultralytics YOLO PyTorch model (no tracking)."""
        kwargs = self._build_predict_kwargs(frame)
        outputs = self.model.predict(**kwargs)
        return self._parse_results(outputs, with_tracking=False)

    def _track_pytorch(self, frame: np.ndarray) -> List[DetectionResult]:
        """Inference + BoT-SORT/ByteTrack multi-object tracking pipeline."""
        kwargs = self._build_predict_kwargs(frame)
        kwargs["tracker"] = f"{self.config.tracker_type}.yaml"
        kwargs["persist"] = True  # Persist tracks across frames
        outputs = self.model.track(**kwargs)
        return self._parse_results(outputs, with_tracking=True)

    def _parse_results(self, outputs, with_tracking: bool) -> List[DetectionResult]:
        """Parses Ultralytics output into DetectionResult list."""
        detections: List[DetectionResult] = []
        if not outputs or len(outputs) == 0:
            return detections

        result = outputs[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)

        # Extract track IDs if tracking is enabled and IDs are available
        track_ids = None
        if with_tracking and boxes.id is not None:
            track_ids = boxes.id.cpu().numpy().astype(int)

        for i, (bbox, conf, cid) in enumerate(zip(xyxy, confs, cls_ids)):
            cname = self.class_names.get(cid, str(cid))
            tid = int(track_ids[i]) if track_ids is not None else -1
            detections.append(DetectionResult(
                bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                confidence=conf,
                class_id=cid,
                class_name=cname,
                track_id=tid
            ))

        return detections

    def _predict_onnx(self, frame: np.ndarray) -> List[DetectionResult]:
        """Lightweight inference pipeline for ONNX Runtime (no tracking)."""
        h_orig, w_orig = frame.shape[:2]
        img_size = self.config.img_size

        img = cv2.resize(frame, (img_size, img_size))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)

        inputs = {self.model.get_inputs()[0].name: img}
        preds = self.model.run(None, inputs)[0]

        detections: List[DetectionResult] = []
        preds = np.squeeze(preds)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes_raw = preds[:, :4]
        scores = preds[:, 4:]

        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)

        mask = confidences > self.config.conf_threshold
        boxes_raw = boxes_raw[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        scale_x = w_orig / img_size
        scale_y = h_orig / img_size

        for box, conf, cid in zip(boxes_raw, confidences, class_ids):
            cx, cy, w, h = box
            x1 = (cx - w / 2) * scale_x
            y1 = (cy - h / 2) * scale_y
            x2 = (cx + w / 2) * scale_x
            y2 = (cy + h / 2) * scale_y

            cname = self.class_names.get(int(cid), str(cid))
            detections.append(DetectionResult(
                bbox=(x1, y1, x2, y2),
                confidence=conf,
                class_id=int(cid),
                class_name=cname,
                track_id=-1
            ))

        return detections
