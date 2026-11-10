# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Waveshare CSI capture plus recorded-media and synthetic test sources."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".webm"}
WAVESHARE_ALIASES = {"csi", "csi0", "cam0", "waveshare"}


def is_image_path(source: str | int) -> bool:
    return isinstance(source, str) and Path(source).suffix.lower() in IMAGE_EXTENSIONS


def is_recorded_video_path(source: str | int) -> bool:
    return isinstance(source, str) and Path(source).suffix.lower() in VIDEO_EXTENSIONS


def is_gstreamer_source(source: str | int) -> bool:
    return isinstance(source, str) and source.strip().lower() in WAVESHARE_ALIASES


def is_supported_v03_source(source: str | int) -> bool:
    """Allow Waveshare live capture and file/synthetic development fixtures only."""
    if source == "synthetic":
        return True
    return is_gstreamer_source(source) or is_image_path(source) or is_recorded_video_path(source)


def build_waveshare_pipeline(
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    flip_method: int | None = None,
) -> str:
    """Build the Jetson Argus pipeline for the Waveshare on CSI sensor 0."""
    nvvidconv = "nvvidconv"
    if flip_method is not None:
        if flip_method < 0 or flip_method > 7:
            raise ValueError("camera flip_method must be between 0 and 7")
        nvvidconv += f" flip-method={flip_method}"
    return (
        "nvarguscamerasrc sensor-id=0 ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, "
        f"framerate={fps}/1 ! "
        f"{nvvidconv} ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink max-buffers=1 drop=true sync=false"
    )


class FrameSource:
    """Capture from the Waveshare or deterministic development media."""

    def __init__(
        self,
        source: str | int,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        flip_method: int | None = None,
    ) -> None:
        if not is_supported_v03_source(source):
            raise ValueError(
                "V0.3 supports the Waveshare live camera only; use csi0 or waveshare. "
                "Recorded image/video files and synthetic are allowed for testing."
            )
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.flip_method = flip_method
        self._capture: cv2.VideoCapture | None = None
        self._image_frame: np.ndarray | None = None
        self._synthetic = source == "synthetic"
        self._image_mode = is_image_path(source)
        self._waveshare = is_gstreamer_source(source)

    def open(self) -> None:
        if self._synthetic:
            return
        if self._image_mode:
            frame = cv2.imread(str(self.source))
            if frame is None:
                raise RuntimeError(f"Failed to load image source: {self.source}")
            self._image_frame = frame
            return
        if self._waveshare:
            pipeline = build_waveshare_pipeline(
                self.width, self.height, self.fps, self.flip_method
            )
            self._capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if self._capture is None or not self._capture.isOpened():
                raise RuntimeError(
                    f"Failed to open Waveshare CSI camera: {self.source!r}\n"
                    f"pipeline: {pipeline}"
                )
            return
        self._capture = cv2.VideoCapture(str(self.source))
        if self._capture is None or not self._capture.isOpened():
            raise RuntimeError(f"Failed to open recorded video: {self.source}")

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._image_mode:
            if self._image_frame is None:
                raise RuntimeError("FrameSource is not open. Call open() first.")
            return True, self._image_frame.copy()
        if self._synthetic:
            frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            cv2.rectangle(frame, (100, 100), (400, 400), (0, 255, 0), -1)
            cv2.putText(
                frame,
                "synthetic",
                (120, 260),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
            )
            return True, frame
        if self._capture is None:
            raise RuntimeError("FrameSource is not open. Call open() first.")
        ok, frame = self._capture.read()
        return ok, frame if ok else None

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def properties(self) -> dict[str, Any]:
        if self._image_mode and self._image_frame is not None:
            height, width = self._image_frame.shape[:2]
            return {
                "source": self.source,
                "mode": "image",
                "opened": True,
                "width": width,
                "height": height,
            }
        if self._synthetic:
            return {
                "source": "synthetic",
                "width": self.width,
                "height": self.height,
                "fps": self.fps,
            }
        if self._capture is None:
            return {"source": self.source, "opened": False}
        return {
            "source": self.source,
            "mode": "waveshare" if self._waveshare else "video",
            "opened": self._capture.isOpened(),
            "width": int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": int(self._capture.get(cv2.CAP_PROP_FPS)),
        }
