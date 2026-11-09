# harness-round-12
"""Tests for overlay rendering with percent labels under boxes."""

from __future__ import annotations

import numpy as np

from shared.detection_types import Detection
from src.display import draw_speaker_indicator
from src.overlay import collect_overlay_labels, draw_detections


def test_draw_detections_returns_annotated_frame_with_label_text() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = [
        Detection(label="chair", confidence=0.82, x1=50.0, y1=60.0, x2=200.0, y2=180.0),
    ]

    annotated = draw_detections(frame, detections, line_width=2)

    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)
    labels = collect_overlay_labels(detections)
    assert labels == ["chair 82%"]


def test_label_positioned_under_box_not_identical_to_input() -> None:
    frame = np.full((200, 200, 3), 128, dtype=np.uint8)
    detections = [
        Detection(label="person", confidence=0.87, x1=20.0, y1=20.0, x2=120.0, y2=80.0),
    ]
    annotated = draw_detections(frame, detections)

    # Region below the box should differ after label background is drawn.
    below_box = annotated[85:110, 20:140]
    original_below = frame[85:110, 20:140]
    assert not np.array_equal(below_box, original_below)


def test_speaker_indicator_draws_ready_and_active_states() -> None:
    ready = np.zeros((240, 640, 3), dtype=np.uint8)
    active = ready.copy()

    draw_speaker_indicator(ready, "USB SPEAKER READY", active=False, phase_s=0.0)
    draw_speaker_indicator(active, "SPEAKER CHECK", active=True, phase_s=0.25)

    assert np.count_nonzero(ready) > 0
    assert np.count_nonzero(active) > 0
    assert not np.array_equal(ready, active)
