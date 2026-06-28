"""Tests for FrameSource camera capture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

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
    assert ok is True and frame is not None
    assert frame.shape == (480, 640, 3)
    source.release()


def test_image_file_source_reads_committed_bus_fixture() -> None:
    assert BUS_JPG.exists(), f"missing committed fixture: {BUS_JPG}"
    source = FrameSource(source=str(BUS_JPG))
    source.open()
    ok, frame = source.read()
    assert ok is True and frame is not None
    assert source.properties()["mode"] == "image"
    source.release()


def test_video_file_source_reads_generated_bus_video(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    from scripts.make_bus_video import FRAME_LABEL_PREFIX, make_video

    assert BUS_JPG.exists()
    assert FRAME_LABEL_PREFIX == "video_frame_"
    video_path = tmp_path / "bus_test.mp4"
    make_video(video_path, frame_count=10)

    source = FrameSource(source=str(video_path))
    source.open()
    frames = []
    for _ in range(3):
        ok, frame = source.read()
        assert ok is True and frame is not None
        frames.append(frame)
    assert source.properties()["mode"] == "video"
    source.release()
    assert not np.array_equal(frames[0], frames[1])