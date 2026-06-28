"""Tests for FrameSource camera capture."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.camera import FrameSource

FIXTURES = Path(__file__).resolve().parent / "fixtures"
BUS_MP4 = FIXTURES / "bus.mp4"


def test_synthetic_frame_source_returns_pattern_frame() -> None:
    source = FrameSource(source="synthetic", width=640, height=480)
    source.open()

    ok, frame = source.read()

    assert ok is True
    assert frame is not None
    assert frame.shape == (480, 640, 3)
    assert frame.dtype == np.uint8
    assert not np.all(frame == 0)

    props = source.properties()
    assert props["source"] == "synthetic"
    assert props["width"] == 640
    source.release()


def test_video_file_source_reads_bus_fixture() -> None:
    assert BUS_MP4.exists(), f"missing fixture video: {BUS_MP4}"

    source = FrameSource(source=str(BUS_MP4))
    source.open()

    ok, frame = source.read()

    assert ok is True
    assert frame is not None
    assert frame.shape[0] > 0 and frame.shape[1] > 0

    props = source.properties()
    assert props["opened"] is True
    source.release()