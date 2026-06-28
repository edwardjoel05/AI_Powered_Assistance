"""Tests for FrameSource camera capture."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.camera import FrameSource, is_image_path

FIXTURES = Path(__file__).resolve().parent / "fixtures"
BUS_JPG = FIXTURES / "bus.jpg"


def test_is_image_path_detects_jpg() -> None:
    assert is_image_path(str(BUS_JPG)) is True
    assert is_image_path("synthetic") is False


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


def test_image_file_source_reads_committed_bus_fixture() -> None:
    assert BUS_JPG.exists(), f"missing committed fixture: {BUS_JPG}"

    source = FrameSource(source=str(BUS_JPG))
    source.open()

    ok, frame = source.read()

    assert ok is True
    assert frame is not None
    assert frame.shape[0] > 0 and frame.shape[1] > 0

    props = source.properties()
    assert props["mode"] == "image"
    assert props["opened"] is True

    ok2, frame2 = source.read()
    assert ok2 is True
    assert frame2 is not None
    assert frame2.shape == frame.shape

    source.release()