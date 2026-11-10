"""Tests for the Waveshare-only V0.3 frame source."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.camera import (
    FrameSource,
    build_waveshare_pipeline,
    is_image_path,
    is_supported_v03_source,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
BUS_JPG = FIXTURES / "bus.jpg"


def test_is_image_path_detects_jpg() -> None:
    assert is_image_path(str(BUS_JPG)) is True
    assert is_image_path("synthetic") is False


def test_v03_accepts_waveshare_and_rejects_usb_live_sources() -> None:
    assert is_supported_v03_source("csi0") is True
    assert is_supported_v03_source("waveshare") is True
    assert is_supported_v03_source("/dev/video2") is False
    assert is_supported_v03_source(
        "/dev/v4l/by-id/usb-3D_USB_Camera_3D_USB_Camera-video-index0"
    ) is False


def test_waveshare_pipeline_targets_sensor_zero() -> None:
    pipeline = build_waveshare_pipeline(flip_method=2)
    assert "nvarguscamerasrc sensor-id=0" in pipeline
    assert "nvvidconv flip-method=2" in pipeline
    assert "max-buffers=1" in pipeline
    assert "drop=true" in pipeline
    assert "sync=false" in pipeline


def test_waveshare_pipeline_rejects_invalid_flip_method() -> None:
    with pytest.raises(ValueError, match="between 0 and 7"):
        build_waveshare_pipeline(flip_method=8)


def test_frame_source_rejects_elp_device() -> None:
    with pytest.raises(ValueError, match="Waveshare live camera only"):
        FrameSource("/dev/video2")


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
