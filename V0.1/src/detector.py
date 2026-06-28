"""YOLO object detection with TensorRT engine preference on Jetson."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from ultralytics import YOLO

V0_1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_1_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.detection_types import Detection


def resolve_model_path(engine_path: str | Path, fallback_path: str | Path) -> str:
    """Prefer TensorRT engine; fall back to PyTorch weights."""
    engine = Path(engine_path)
    if engine.is_file():
        return str(engine.resolve())
    return str(fallback_path)


def load_yolo_model(model_path: str) -> YOLO:
    if model_path.endswith(".engine"):
        return YOLO(model_path, task="detect")
    return YOLO(model_path)


def parse_yolo_results(result: Any, names: dict[int, str] | list[str]) -> list[Detection]:
    detections: list[Detection] = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    xyxy = boxes.xyxy.tolist()
    classes = boxes.cls.tolist()
    scores = boxes.conf.tolist()

    for (x1, y1, x2, y2), class_id, score in zip(xyxy, classes, scores):
        class_index = int(class_id)
        if isinstance(names, dict):
            label = names.get(class_index, str(class_index))
        elif 0 <= class_index < len(names):
            label = str(names[class_index])
        else:
            label = str(class_index)

        detections.append(
            Detection(
                label=label,
                confidence=float(score),
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
            )
        )
    return detections


class YoloDetector:
    """Run YOLO inference and return structured detections."""

    def __init__(
        self,
        engine_path: str | Path,
        fallback_path: str | Path,
        image_size: int = 640,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        device: str = "cuda",
    ) -> None:
        self.image_size = image_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.model_path = resolve_model_path(engine_path, fallback_path)
        self.model = load_yolo_model(self.model_path)
        self._lock = Lock()

    def detect(self, frame: np.ndarray) -> dict[str, Any]:
        started = time.perf_counter()
        with self._lock:
            results = self.model.predict(
                source=frame,
                imgsz=self.image_size,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False,
            )
        elapsed_ms = (time.perf_counter() - started) * 1000

        result = results[0]
        detections = parse_yolo_results(result, result.names)

        return {
            "detections": detections,
            "inference_ms": round(elapsed_ms, 1),
            "model": self.model_path,
            "device": self.device,
        }