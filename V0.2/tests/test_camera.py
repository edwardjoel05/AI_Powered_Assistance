"""Tests for FrameSource camera capture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.camera import (
    FrameSource,
    build_nvargus_pipeline,
    is_image_path,
    is_v4l2_device_path,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
BUS_JPG = FIXTURES / "bus.jpg"


def test_is_image_path_detects_jpg() -> None:
    assert is_image_path(str(BUS_JPG)) is True
    assert is_image_path("synthetic") is False


def test_v4l2_device_path_detects_numeric_and_stable_device_paths() -> None:
    assert is_v4l2_device_path("/dev/video0") is True
    assert is_v4l2_device_path(
        "/dev/v4l/by-id/usb-3D_USB_Camera_3D_USB_Camera-video-index0"
    ) is True
    assert is_v4l2_device_path("sample.mp4") is False


def test_nvargus_pipeline_supports_mount_rotation() -> None:
    pipeline = build_nvargus_pipeline(sensor_id=0, flip_method=2)
    assert "nvvidconv flip-method=2" in pipeline


def test_nvargus_pipeline_rejects_invalid_flip_method() -> None:
    with pytest.raises(ValueError, match="between 0 and 7"):
        build_nvargus_pipeline(flip_method=8)


def test_synthetic_frame_source_returns_pattern_frame() -> None:
    source = FrameSource(source="synthetic", width=640, height=480)
    source.open()
    ok, frame = source.read()
    assert ok is True and frame is not None
    assert frame.shape == (480, 640, 3)
    source.release()


def test_stereo_side_by_side_source_selects_each_eye() -> None:
    left_source = FrameSource(
        source="synthetic",
        width=1280,
        height=480,
        layout="stereo-sbs",
        eye="left",
    )
    right_source = FrameSource(
        source="synthetic",
        width=1280,
        height=480,
        layout="stereo-sbs",
        eye="right",
    )
    left_source.open()
    right_source.open()
    left_ok, left_frame = left_source.read()
    right_ok, right_frame = right_source.read()
    assert left_ok and right_ok
    assert left_frame is not None and left_frame.shape == (480, 640, 3)
    assert right_frame is not None and right_frame.shape == (480, 640, 3)
    assert left_source.properties()["width"] == 640
    left_source.release()
    right_source.release()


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
