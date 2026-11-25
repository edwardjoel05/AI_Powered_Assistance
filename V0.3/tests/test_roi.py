"""Tests for configurable forward-path detector cropping."""

from __future__ import annotations

import numpy as np
import pytest

from shared.detection_types import Detection
from src.roi import crop_for_detection, parse_normalized_roi, translate_detections


def test_parse_normalized_roi_accepts_string_and_sequence() -> None:
    assert parse_normalized_roi("0.2,0.1,0.8,1") == (0.2, 0.1, 0.8, 1.0)
    assert parse_normalized_roi([0, 0, 1, 1]) == (0.0, 0.0, 1.0, 1.0)


@pytest.mark.parametrize(
    "value",
    ["0,0,1", "0.8,0,0.2,1", "-0.1,0,1,1", "0,0,1.1,1"],
)
def test_parse_normalized_roi_rejects_invalid_regions(value: str) -> None:
    with pytest.raises(ValueError):
        parse_normalized_roi(value)


def test_crop_and_translate_detection_to_full_frame() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    crop, bounds = crop_for_detection(frame, (0.25, 0.1, 0.75, 0.9))
    assert crop.shape == (80, 100, 3)
    assert bounds == (50, 10, 150, 90)

    translated = translate_detections(
        [Detection("person", 0.9, 5, 6, 25, 46)], bounds
    )
    assert translated == [Detection("person", 0.9, 55, 16, 75, 56)]
