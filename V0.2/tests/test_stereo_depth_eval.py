"""Tests for stereo calibration and depth-evaluation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.calibrate_stereo_camera import split_stereo_frame
from scripts.evaluate_stereo_depth import build_matcher, summarize_depth


def test_split_stereo_frame_returns_equal_eyes() -> None:
    frame = np.zeros((720, 2560, 3), dtype=np.uint8)
    left, right = split_stereo_frame(frame)
    assert left.shape == (720, 1280, 3)
    assert right.shape == (720, 1280, 3)


def test_split_stereo_frame_rejects_odd_width() -> None:
    with pytest.raises(ValueError, match="must be even"):
        split_stereo_frame(np.zeros((10, 11, 3), dtype=np.uint8))


def test_matcher_validates_parameters() -> None:
    assert build_matcher(128, 5) is not None
    with pytest.raises(ValueError, match="multiple of 16"):
        build_matcher(100, 5)
    with pytest.raises(ValueError, match="odd integer"):
        build_matcher(128, 4)


def test_summarize_depth_uses_valid_roi_values() -> None:
    depth = np.full((100, 100), 2.0, dtype=np.float32)
    valid = np.ones((100, 100), dtype=bool)
    median, valid_fraction = summarize_depth(depth, valid, (25, 25, 75, 75))
    assert median == pytest.approx(2.0)
    assert valid_fraction == pytest.approx(1.0)
