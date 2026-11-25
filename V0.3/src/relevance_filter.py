# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Navigation relevance filtering for live detections."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from shared.detection_types import Detection


@dataclass
class NavigationRelevanceConfig:
    enabled: bool = False
    dynamic_labels: set[str] = field(
        default_factory=lambda: {
            "person",
            "bicycle",
            "car",
            "motorcycle",
            "bus",
            "truck",
            "dog",
            "cat",
        }
    )
    min_static_area_ratio: float = 0.06
    min_static_bottom_ratio: float = 0.55
    forward_center_x: tuple[float, float] = (0.20, 0.80)

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any] | None
    ) -> NavigationRelevanceConfig:
        if not data:
            return cls()
        bounds = data.get("forward_center_x") or [0.20, 0.80]
        if len(bounds) != 2:
            raise ValueError("forward_center_x must contain exactly two values")
        return cls(
            enabled=bool(data.get("enabled", False)),
            dynamic_labels={
                str(label).lower() for label in data.get("dynamic_labels", [])
            }
            or cls().dynamic_labels,
            min_static_area_ratio=float(data.get("min_static_area_ratio", 0.06)),
            min_static_bottom_ratio=float(
                data.get("min_static_bottom_ratio", 0.55)
            ),
            forward_center_x=(float(bounds[0]), float(bounds[1])),
        )


def is_navigation_relevant(
    detection: Detection,
    frame_width: int | float,
    frame_height: int | float,
    config: NavigationRelevanceConfig,
) -> bool:
    """Keep moving-capable hazards or large static objects in the forward path."""
    if not config.enabled:
        return True
    if detection.label.lower() in config.dynamic_labels:
        return True

    width = max(1.0, float(frame_width))
    height = max(1.0, float(frame_height))
    box_width = max(0.0, detection.x2 - detection.x1)
    box_height = max(0.0, detection.y2 - detection.y1)
    area_ratio = (box_width * box_height) / (width * height)
    center_x = ((detection.x1 + detection.x2) / 2.0) / width
    bottom_ratio = detection.y2 / height
    forward_min, forward_max = config.forward_center_x
    return (
        area_ratio >= config.min_static_area_ratio
        and forward_min <= center_x <= forward_max
        and bottom_ratio >= config.min_static_bottom_ratio
    )


def filter_navigation_relevant(
    detections: Sequence[Detection],
    frame_width: int | float,
    frame_height: int | float,
    config: NavigationRelevanceConfig,
) -> list[Detection]:
    return [
        detection
        for detection in detections
        if is_navigation_relevant(detection, frame_width, frame_height, config)
    ]
