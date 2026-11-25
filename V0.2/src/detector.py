# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

# harness-round-12 / yolo-world-nav
"""Detection: TensorRT COCO YOLO or open-vocab YOLO-World (doors/stairs/nav)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from threading import Lock
from typing import Any, Sequence

import numpy as np

V0_2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_2_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.detection_types import Detection

# Default open-vocab list for indoor/campus navigation (blind-aid focus).
DEFAULT_NAV_CLASSES: list[str] = [
    "person",
    "door",
    "open door",
    "closed door",
    "stairs",
    "staircase",
    "step",
    "elevator",
    "escalator",
    "handrail",
    "railing",
    "hallway",
    "corridor",
    "chair",
    "bench",
    "couch",
    "sofa",
    "table",
    "desk",
    "bed",
    "toilet",
    "sink",
    "counter",
    "cabinet",
    "refrigerator",
    "microwave",
    "trash can",
    "bin",
    "backpack",
    "suitcase",
    "bag",
    "bicycle",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "crosswalk",
    "traffic light",
    "stop sign",
    "pole",
    "fire hydrant",
    "tree",
    "plant",
    "wall",
    "pillar",
    "column",
    "glass door",
    "push bar door",
    "wheelchair",
    "stroller",
    "dog",
    "cat",
    "laptop",
    "tv",
    "monitor",
    "phone",
    "bottle",
    "cup",
    "bowl",
]


def resolve_model_path(engine_path: str | Path, fallback_path: str | Path) -> str:
    engine = Path(engine_path)
    if engine.is_file():
        return str(engine.resolve())
    return str(fallback_path)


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
                label=str(label),
                confidence=float(score),
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
            )
        )
    return detections


def load_detector_model(
    model_path: str,
    backend: str = "auto",
    classes: Sequence[str] | None = None,
):
    """Load YOLO (COCO/engine) or YOLOWorld open-vocab."""
    path_l = model_path.lower()
    want_world = backend == "world" or (
        backend == "auto" and ("world" in path_l or path_l.endswith("-worldv2.pt"))
    )
    if want_world or backend == "world":
        from ultralytics import YOLOWorld

        model = YOLOWorld(model_path)
        class_list = list(classes) if classes else list(DEFAULT_NAV_CLASSES)
        model.set_classes(class_list)
        return model, "world", class_list

    from ultralytics import YOLO

    if model_path.endswith(".engine"):
        model = YOLO(model_path, task="detect")
    else:
        model = YOLO(model_path)
    return model, "yolo", None


class YoloDetector:
    def __init__(
        self,
        engine_path: str | Path,
        fallback_path: str | Path,
        image_size: int = 640,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        device: str = "cuda",
        backend: str = "auto",
        classes: Sequence[str] | None = None,
        model_path_override: str | None = None,
    ) -> None:
        self.image_size = image_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.backend_requested = backend
        if model_path_override:
            self.model_path = str(model_path_override)
        else:
            # Prefer explicit world weights in fallback when backend is world
            if backend == "world":
                self.model_path = str(fallback_path)
            else:
                self.model_path = resolve_model_path(engine_path, fallback_path)
        self.model, self.backend, self.classes = load_detector_model(
            self.model_path, backend=backend, classes=classes
        )
        self._lock = Lock()

    def set_classes(self, classes: Sequence[str]) -> None:
        if self.backend != "world":
            raise RuntimeError("set_classes only supported for YOLO-World backend")
        class_list = list(classes)
        with self._lock:
            self.model.set_classes(class_list)
            self.classes = class_list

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
            "backend": self.backend,
        }
