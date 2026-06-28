"""Draw bounding boxes and percent-confidence labels under each detection."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

V0_1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_1_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.detection_types import Detection, format_label

BOX_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (0, 255, 0),
}
DEFAULT_BOX_COLOR = (0, 128, 255)
LABEL_BG_COLOR = (0, 0, 0)
LABEL_TEXT_COLOR = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
FONT_THICKNESS = 1
LABEL_PADDING = 4


def box_color_for_label(label: str) -> tuple[int, int, int]:
    return BOX_COLORS.get(label, DEFAULT_BOX_COLOR)


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    line_width: int = 2,
) -> np.ndarray:
    """Annotate frame with boxes and percent labels positioned under each box."""
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    for detection in detections:
        x1 = int(detection.x1)
        y1 = int(detection.y1)
        x2 = int(detection.x2)
        y2 = int(detection.y2)
        color = box_color_for_label(detection.label)
        caption = format_label(detection.label, detection.confidence)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_width)

        (text_width, text_height), baseline = cv2.getTextSize(
            caption, FONT, FONT_SCALE, FONT_THICKNESS
        )
        label_top = min(height - 1, y2 + LABEL_PADDING)
        label_bottom = min(height - 1, label_top + text_height + baseline + LABEL_PADDING * 2)
        label_left = max(0, x1)
        label_right = min(width - 1, label_left + text_width + LABEL_PADDING * 2)

        cv2.rectangle(
            annotated,
            (label_left, label_top),
            (label_right, label_bottom),
            LABEL_BG_COLOR,
            thickness=-1,
        )
        text_x = label_left + LABEL_PADDING
        text_y = label_bottom - baseline - LABEL_PADDING
        cv2.putText(
            annotated,
            caption,
            (text_x, text_y),
            FONT,
            FONT_SCALE,
            LABEL_TEXT_COLOR,
            FONT_THICKNESS,
            lineType=cv2.LINE_AA,
        )

    return annotated


def collect_overlay_labels(detections: list[Detection]) -> list[str]:
    """Return formatted label strings for verification."""
    return [format_label(detection.label, detection.confidence) for detection in detections]