#!/usr/bin/env python3

from __future__ import annotations

import io
import os
import time
from threading import Lock
from typing import Any

import numpy as np
import torch
import torch.nn.functional as torch_functional
from flask import Flask, jsonify, render_template, request
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO


def resolve_runtime_device(requested_device: str) -> str:
    normalized = requested_device.lower()
    mps_backend = getattr(torch.backends, "mps", None)
    mps_available = bool(mps_backend and mps_backend.is_available())

    if normalized == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"

    if normalized.startswith("cuda"):
        return requested_device if torch.cuda.is_available() else "cpu"

    if normalized == "mps":
        return "mps" if mps_available else "cpu"

    return "cpu"


DEFAULT_MODEL = os.environ.get("YOLO_MODEL", "yolov8n.pt")
DEFAULT_DEPTH_MODEL = os.environ.get("DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
DEFAULT_IMAGE_SIZE = int(os.environ.get("YOLO_IMAGE_SIZE", "640"))
DEFAULT_CONFIDENCE = float(os.environ.get("YOLO_CONFIDENCE", "0.35"))
DEFAULT_CAPTURE_MAX_WIDTH = int(os.environ.get("CAPTURE_MAX_WIDTH", "640"))
DEFAULT_CAPTURE_JPEG_QUALITY = float(os.environ.get("CAPTURE_JPEG_QUALITY", "0.72"))
DEFAULT_TARGET_FPS = int(os.environ.get("TARGET_FPS", "15"))
DEFAULT_DEPTH_IMAGE_SIZE = int(os.environ.get("DEPTH_IMAGE_SIZE", "384"))
DEFAULT_DEVICE = resolve_runtime_device(os.environ.get("YOLO_DEVICE", "auto"))
DEFAULT_DEPTH_DEVICE = resolve_runtime_device(os.environ.get("DEPTH_DEVICE", DEFAULT_DEVICE))
BOX_DEPTH_PERCENTILE = float(os.environ.get("DEPTH_BOX_PERCENTILE", "15.0"))
FRAME_DEPTH_PERCENTILE = float(os.environ.get("DEPTH_FRAME_PERCENTILE", "5.0"))
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "5000"))


class YoloDetector:
    def __init__(self, model_name: str, image_size: int, device: str) -> None:
        self.model_name = model_name
        self.image_size = image_size
        self.device = device
        self.model = YOLO(model_name)
        self.lock = Lock()

    def detect(self, frame: np.ndarray, confidence: float) -> dict[str, Any]:
        started = time.perf_counter()
        with self.lock:
            results = self.model.predict(
                source=frame,
                imgsz=self.image_size,
                conf=confidence,
                device=self.device,
                verbose=False,
            )
        elapsed_ms = (time.perf_counter() - started) * 1000

        result = results[0]
        detections: list[dict[str, Any]] = []
        boxes = result.boxes
        names = result.names

        if boxes is not None and len(boxes) > 0:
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
                    {
                        "label": label,
                        "class_id": class_index,
                        "confidence": round(float(score), 3),
                        "x1": round(float(x1), 1),
                        "y1": round(float(y1), 1),
                        "x2": round(float(x2), 1),
                        "y2": round(float(y2), 1),
                    }
                )

        return {
            "detections": detections,
            "yolo_inference_ms": round(elapsed_ms, 1),
            "model": self.model_name,
            "device": self.device,
        }


class DepthEstimator:
    def __init__(
        self,
        model_name: str,
        device: str,
        image_size: int,
        box_percentile: float,
        frame_percentile: float,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.image_size = image_size
        self.box_percentile = box_percentile
        self.frame_percentile = frame_percentile
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        self.lock = Lock()

    def estimate(self, image: Image.Image, detections: list[dict[str, Any]]) -> dict[str, Any]:
        with self.lock:
            resized_image = self._resize_image_for_model(image)
            inputs = self.processor(images=resized_image, return_tensors="pt")
            inputs = {
                key: value.to(self.device) if hasattr(value, "to") else value
                for key, value in inputs.items()
            }

            started = time.perf_counter()
            with torch.inference_mode():
                outputs = self.model(**inputs)
                predicted_depth = torch_functional.interpolate(
                    outputs.predicted_depth.unsqueeze(1),
                    size=image.size[::-1],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
            elapsed_ms = (time.perf_counter() - started) * 1000

            depth_map = predicted_depth.detach().cpu().numpy()
            return {
                "depth_inference_ms": round(elapsed_ms, 1),
                "depth_model": self.model_name,
                "depth_device": self.device,
                "distance_estimate": self._find_nearest_distance(depth_map, detections),
            }

    def _resize_image_for_model(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        longest_side = max(width, height)
        if longest_side <= self.image_size:
            return image

        scale = self.image_size / longest_side
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        return image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)

    def _find_nearest_distance(
        self,
        depth_map: np.ndarray,
        detections: list[dict[str, Any]],
    ) -> dict[str, Any]:
        nearest_object = self._nearest_detected_object(depth_map, detections)
        if nearest_object is not None:
            return nearest_object

        valid_depth = depth_map[np.isfinite(depth_map) & (depth_map > 0)]
        if valid_depth.size == 0:
            return {
                "label": None,
                "meters": None,
                "feet": None,
                "source": "unavailable",
            }

        nearest_meters = float(np.percentile(valid_depth, self.frame_percentile))
        return {
            "label": "visible surface",
            "meters": round(nearest_meters, 2),
            "feet": round(nearest_meters * 3.28084, 2),
            "source": "scene",
        }

    def _nearest_detected_object(
        self,
        depth_map: np.ndarray,
        detections: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        best_match: dict[str, Any] | None = None
        height, width = depth_map.shape

        for detection in detections:
            x1 = max(0, min(width - 1, int(detection["x1"])))
            y1 = max(0, min(height - 1, int(detection["y1"])))
            x2 = max(x1 + 1, min(width, int(detection["x2"])))
            y2 = max(y1 + 1, min(height, int(detection["y2"])))

            box_width = x2 - x1
            box_height = y2 - y1
            if box_width < 8 or box_height < 8:
                continue

            inset_x = max(1, int(box_width * 0.18))
            inset_y = max(1, int(box_height * 0.18))
            inner_x1 = x1 + inset_x if box_width > inset_x * 2 else x1
            inner_y1 = y1 + inset_y if box_height > inset_y * 2 else y1
            inner_x2 = x2 - inset_x if box_width > inset_x * 2 else x2
            inner_y2 = y2 - inset_y if box_height > inset_y * 2 else y2

            region = depth_map[inner_y1:inner_y2, inner_x1:inner_x2]
            valid_depth = region[np.isfinite(region) & (region > 0)]
            if valid_depth.size < 12:
                continue

            nearest_meters = float(np.percentile(valid_depth, self.box_percentile))
            candidate = {
                "label": detection["label"],
                "meters": round(nearest_meters, 2),
                "feet": round(nearest_meters * 3.28084, 2),
                "source": "detected-object",
            }

            if best_match is None or candidate["meters"] < best_match["meters"]:
                best_match = candidate

        return best_match


app = Flask(__name__)
detector = YoloDetector(DEFAULT_MODEL, DEFAULT_IMAGE_SIZE, DEFAULT_DEVICE)
depth_estimator = DepthEstimator(
    DEFAULT_DEPTH_MODEL,
    DEFAULT_DEPTH_DEVICE,
    DEFAULT_DEPTH_IMAGE_SIZE,
    BOX_DEPTH_PERCENTILE,
    FRAME_DEPTH_PERCENTILE,
)


@app.get("/")
def index() -> str:
    return render_template(
        "index.html",
        default_confidence=DEFAULT_CONFIDENCE,
        default_model=DEFAULT_MODEL,
        default_device=DEFAULT_DEVICE,
        default_depth_model=DEFAULT_DEPTH_MODEL,
        default_depth_device=DEFAULT_DEPTH_DEVICE,
        capture_max_width=DEFAULT_CAPTURE_MAX_WIDTH,
        capture_jpeg_quality=DEFAULT_CAPTURE_JPEG_QUALITY,
        target_fps=DEFAULT_TARGET_FPS,
    )


@app.get("/health")
def health() -> Any:
    return jsonify(
        {
            "status": "ok",
            "model": DEFAULT_MODEL,
            "device": DEFAULT_DEVICE,
            "depth_model": DEFAULT_DEPTH_MODEL,
            "depth_device": DEFAULT_DEPTH_DEVICE,
            "image_size": DEFAULT_IMAGE_SIZE,
            "capture_max_width": DEFAULT_CAPTURE_MAX_WIDTH,
            "target_fps": DEFAULT_TARGET_FPS,
        }
    )


@app.post("/api/detect")
def detect() -> Any:
    if "frame" not in request.files:
        return jsonify({"error": "Missing frame upload."}), 400

    frame = request.files["frame"]
    confidence = request.form.get("confidence", type=float) or DEFAULT_CONFIDENCE
    confidence = max(0.05, min(confidence, 0.95))

    try:
        image = Image.open(io.BytesIO(frame.read())).convert("RGB")
        frame_array = np.array(image)

        started = time.perf_counter()
        detection_payload = detector.detect(frame_array, confidence)
        depth_payload = depth_estimator.estimate(image, detection_payload["detections"])
        payload = detection_payload | depth_payload
        payload["inference_ms"] = round((time.perf_counter() - started) * 1000, 1)
        payload["image_width"] = image.width
        payload["image_height"] = image.height
    except Exception as exc:  # pragma: no cover - surfaced to browser for debugging
        return jsonify({"error": str(exc)}), 500

    payload["confidence"] = confidence
    return jsonify(payload)


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False)
