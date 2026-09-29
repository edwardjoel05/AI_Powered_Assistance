# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Monocular metric depth → nearest-object distance (Depth Anything V2)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from threading import Lock
from typing import Any, Sequence

import numpy as np

from shared.detection_types import Detection


@dataclass(frozen=True)
class DistanceEstimate:
    label: str | None
    meters: float | None
    feet: float | None
    source: str  # detected-object | scene | unavailable

    def hud_text(self) -> str:
        if self.meters is None:
            return "Nearest: --"
        label = self.label or "surface"
        return f"Nearest: {label}  {self.meters:.1f} m / {self.feet:.1f} ft"


def format_distance_short(meters: float | None) -> str:
    if meters is None:
        return ""
    feet = meters * 3.28084
    return f"{meters:.1f}m/{feet:.1f}ft"


class DepthEstimator:
    """Metric indoor depth via transformers Depth-Anything-V2-Small."""

    def __init__(
        self,
        model_name: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        device: str = "cuda",
        image_size: int = 384,
        box_percentile: float = 18.0,
        frame_percentile: float = 5.0,
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.model_name = model_name
        self.device = device
        self.image_size = image_size
        self.box_percentile = box_percentile
        self.frame_percentile = frame_percentile
        self.local_files_only = local_files_only
        self._torch = torch
        self.processor = AutoImageProcessor.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = AutoModelForDepthEstimation.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model.to(device)
        self.model.eval()
        self._lock = Lock()

    def estimate(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[Detection],
    ) -> dict[str, Any]:
        from PIL import Image
        import torch.nn.functional as torch_functional

        rgb = frame_bgr[:, :, ::-1]
        image = Image.fromarray(rgb)
        orig_w, orig_h = image.size

        with self._lock:
            resized = self._resize(image)
            inputs = self.processor(images=resized, return_tensors="pt")
            inputs = {
                k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()
            }
            started = time.perf_counter()
            with self._torch.inference_mode():
                outputs = self.model(**inputs)
                predicted = torch_functional.interpolate(
                    outputs.predicted_depth.unsqueeze(1),
                    size=(orig_h, orig_w),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
            elapsed_ms = (time.perf_counter() - started) * 1000
            depth_map = predicted.detach().float().cpu().numpy()

        distance = self._nearest_distance(depth_map, detections)
        return {
            "depth_inference_ms": round(elapsed_ms, 1),
            "depth_model": self.model_name,
            "distance_estimate": distance,
            "per_detection_meters": self._per_detection_meters(depth_map, detections),
        }

    def _resize(self, image):
        from PIL import Image as PILImage

        w, h = image.size
        longest = max(w, h)
        if longest <= self.image_size:
            return image
        scale = self.image_size / longest
        return image.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))),
            PILImage.Resampling.BILINEAR,
        )

    def _region_meters(
        self,
        depth_map: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        percentile: float,
    ) -> float | None:
        h, w = depth_map.shape
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            return None
        ix, iy = max(1, int(bw * 0.18)), max(1, int(bh * 0.18))
        region = depth_map[y1 + iy : y2 - iy, x1 + ix : x2 - ix]
        valid = region[np.isfinite(region) & (region > 0)]
        if valid.size < 12:
            return None
        return float(np.percentile(valid, percentile))

    def _per_detection_meters(
        self,
        depth_map: np.ndarray,
        detections: Sequence[Detection],
    ) -> list[float | None]:
        out: list[float | None] = []
        for det in detections:
            m = self._region_meters(
                depth_map,
                int(det.x1),
                int(det.y1),
                int(det.x2),
                int(det.y2),
                self.box_percentile,
            )
            out.append(None if m is None else round(m, 2))
        return out

    def _nearest_distance(
        self,
        depth_map: np.ndarray,
        detections: Sequence[Detection],
    ) -> DistanceEstimate:
        best: DistanceEstimate | None = None
        for det in detections:
            m = self._region_meters(
                depth_map,
                int(det.x1),
                int(det.y1),
                int(det.x2),
                int(det.y2),
                self.box_percentile,
            )
            if m is None:
                continue
            cand = DistanceEstimate(
                label=det.label,
                meters=round(m, 2),
                feet=round(m * 3.28084, 2),
                source="detected-object",
            )
            if best is None or (cand.meters is not None and best.meters is not None and cand.meters < best.meters):
                best = cand
        if best is not None:
            return best

        valid = depth_map[np.isfinite(depth_map) & (depth_map > 0)]
        if valid.size == 0:
            return DistanceEstimate(None, None, None, "unavailable")
        m = float(np.percentile(valid, self.frame_percentile))
        return DistanceEstimate(
            label="surface",
            meters=round(m, 2),
            feet=round(m * 3.28084, 2),
            source="scene",
        )
