# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Normalized detection-region helpers for a forward-path camera crop."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from shared.detection_types import Detection

NormalizedRoi = tuple[float, float, float, float]
PixelRoi = tuple[int, int, int, int]
FULL_FRAME_ROI: NormalizedRoi = (0.0, 0.0, 1.0, 1.0)


def parse_normalized_roi(value: str | Sequence[float] | None) -> NormalizedRoi:
    """Parse x1,y1,x2,y2 fractions and reject empty or inverted regions."""
    if value is None:
        return FULL_FRAME_ROI
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
    else:
        parts = list(value)
    if len(parts) != 4:
        raise ValueError("detection ROI must contain x1,y1,x2,y2")
    x1, y1, x2, y2 = (float(part) for part in parts)
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(
            "detection ROI values must satisfy 0 <= x1 < x2 <= 1 and "
            "0 <= y1 < y2 <= 1"
        )
    return x1, y1, x2, y2


def roi_pixel_bounds(frame: np.ndarray, roi: NormalizedRoi) -> PixelRoi:
    """Convert a normalized ROI into non-empty pixel bounds."""
    height, width = frame.shape[:2]
    x1 = min(width - 1, max(0, round(roi[0] * width)))
    y1 = min(height - 1, max(0, round(roi[1] * height)))
    x2 = min(width, max(x1 + 1, round(roi[2] * width)))
    y2 = min(height, max(y1 + 1, round(roi[3] * height)))
    return x1, y1, x2, y2


def crop_for_detection(
    frame: np.ndarray,
    roi: NormalizedRoi,
) -> tuple[np.ndarray, PixelRoi]:
    """Return a contiguous detector input crop and its full-frame bounds."""
    bounds = roi_pixel_bounds(frame, roi)
    x1, y1, x2, y2 = bounds
    return np.ascontiguousarray(frame[y1:y2, x1:x2]), bounds


def translate_detections(
    detections: Sequence[Detection],
    bounds: PixelRoi,
) -> list[Detection]:
    """Move crop-relative boxes back into full-camera coordinates."""
    offset_x, offset_y, _, _ = bounds
    return [
        Detection(
            label=detection.label,
            confidence=detection.confidence,
            x1=detection.x1 + offset_x,
            y1=detection.y1 + offset_y,
            x2=detection.x2 + offset_x,
            y2=detection.y2 + offset_y,
        )
        for detection in detections
    ]
