# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Build spatial Frame objects from CSI BGR + metric depth + YOLO boxes."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from shared.detection_types import Detection as YoloDetection
from src.spatial.types import Detection as SpatialDetection
from src.spatial.types import Frame

DYNAMIC_LABELS = {
    "person",
    "wheelchair",
    "dog",
    "cat",
    "bicycle",
    "car",
    "bus",
    "truck",
    "motorcycle",
}


def default_intrinsics(width: int, height: int) -> np.ndarray:
    """Approximate IMX219 pinhole at the given capture size (replace after calibration)."""
    fx = 0.80 * float(width)
    fy = 0.80 * float(width)
    return np.array(
        [[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def yolo_to_spatial(detections: Sequence[YoloDetection]) -> list[SpatialDetection]:
    converted: list[SpatialDetection] = []
    for det in detections:
        converted.append(
            SpatialDetection(
                label=det.label,
                confidence=float(det.confidence),
                bbox=(int(det.x1), int(det.y1), int(det.x2), int(det.y2)),
                dynamic=det.label.lower() in DYNAMIC_LABELS,
            )
        )
    return converted


def build_frame(
    timestamp: float,
    frame_bgr: np.ndarray,
    depth_map: np.ndarray,
    detections: Sequence[YoloDetection],
    K: np.ndarray,
    source: str = "csi",
) -> Frame:
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    depth = np.asarray(depth_map, dtype=np.float32)
    if depth.shape != rgb.shape[:2]:
        raise ValueError("Depth must be registered to the RGB image")
    frame = Frame(
        timestamp=float(timestamp),
        rgb=rgb,
        depth=depth,
        K=np.asarray(K, dtype=np.float64),
        detections=yolo_to_spatial(detections),
        source=source,
        metric=True,
    )
    frame.validate()
    return frame
