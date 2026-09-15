# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Pluggable metric depth backends for V0.3 (Depth Anything V2 + test stub)."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

import numpy as np

from shared.depth_estimate import DepthEstimator, DistanceEstimate
from shared.detection_types import Detection


class DepthBackend(Protocol):
    model_name: str
    backend_id: str

    def estimate(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[Detection],
    ) -> dict[str, Any]:
        ...


class StubDepthEstimator:
    """Constant-depth map for Mac/CI smoke tests (no Hugging Face weights)."""

    def __init__(self, meters: float = 2.5) -> None:
        self.model_name = "stub-constant-depth"
        self.backend_id = "stub"
        self.meters = float(meters)

    def estimate(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[Detection],
    ) -> dict[str, Any]:
        h, w = frame_bgr.shape[:2]
        depth_map = np.full((h, w), self.meters, dtype=np.float32)
        per = [round(self.meters, 2) for _ in detections]
        nearest = DistanceEstimate(
            label=detections[0].label if detections else "surface",
            meters=round(self.meters, 2),
            feet=round(self.meters * 3.28084, 2),
            source="detected-object" if detections else "scene",
        )
        return {
            "depth_inference_ms": 0.0,
            "depth_model": self.model_name,
            "distance_estimate": nearest,
            "per_detection_meters": per,
            "depth_map": depth_map,
        }


class DepthAnythingBackend:
    """Wraps the shared Depth Anything V2 estimator."""

    def __init__(
        self,
        model_name: str,
        device: str,
        image_size: int = 384,
        box_percentile: float = 18.0,
        frame_percentile: float = 5.0,
    ) -> None:
        self.backend_id = "depth_anything_v2"
        self._inner = DepthEstimator(
            model_name=model_name,
            device=device,
            image_size=image_size,
            box_percentile=box_percentile,
            frame_percentile=frame_percentile,
        )
        self.model_name = self._inner.model_name

    def estimate(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[Detection],
    ) -> dict[str, Any]:
        return self._inner.estimate(frame_bgr, detections)


def create_depth_backend(
    depth_cfg: dict[str, Any],
    device: str,
) -> DepthBackend:
    backend = str(depth_cfg.get("backend", "depth_anything_v2")).strip().lower()
    if backend == "stub":
        return StubDepthEstimator(meters=float(depth_cfg.get("stub_meters", 2.5)))
    if backend in {"depth_anything_v2", "da_v2", "default"}:
        return DepthAnythingBackend(
            model_name=str(
                depth_cfg.get(
                    "model",
                    "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
                )
            ),
            device=device,
            image_size=int(depth_cfg.get("image_size", 384)),
            box_percentile=float(depth_cfg.get("box_percentile", 18)),
            frame_percentile=float(depth_cfg.get("frame_percentile", 5)),
        )
    raise ValueError(
        f"Unknown depth backend {backend!r} "
        "(expected 'depth_anything_v2' or 'stub')"
    )
