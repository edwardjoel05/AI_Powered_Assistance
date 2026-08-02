# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

# harness-round-12 / csi-nvargus-2026-08-01
"""Camera capture via OpenCV: USB/V4L2, CSI (nvargus GStreamer), file, image, synthetic."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSI_ALIASES = {"csi", "csi0", "cam0", "csi1", "cam1"}


def is_image_path(source: str | int) -> bool:
    return isinstance(source, str) and Path(source).suffix.lower() in IMAGE_EXTENSIONS


def is_gstreamer_source(source: str | int) -> bool:
    if not isinstance(source, str):
        return False
    s = source.strip()
    if s in CSI_ALIASES:
        return True
    if s.startswith("nvargus") or "nvarguscamerasrc" in s:
        return True
    # Full GStreamer pipeline strings use "!" element separators
    if "!" in s and ("appsink" in s or "nvvidconv" in s or "videoconvert" in s):
        return True
    return False


def build_nvargus_pipeline(
    sensor_id: int = 0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
) -> str:
    """Jetson CSI camera pipeline → BGR frames for OpenCV."""
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, "
        f"framerate={fps}/1 ! "
        f"nvvidconv ! video/x-raw, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! "
        f"appsink drop=1"
    )


def resolve_gstreamer_pipeline(
    source: str,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
) -> str:
    s = source.strip().lower()
    if s in {"csi", "csi0", "cam0"}:
        return build_nvargus_pipeline(0, width, height, fps)
    if s in {"csi1", "cam1"}:
        return build_nvargus_pipeline(1, width, height, fps)
    return source  # already a pipeline string


V0_1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_1_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class FrameSource:
    """Capture frames from USB, CSI (nvargus), video file, still image, or synthetic pattern."""

    def __init__(
        self,
        source: str | int,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        fourcc: str = "MJPG",
        use_v4l2: bool = True,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        self.use_v4l2 = use_v4l2
        self._capture: cv2.VideoCapture | None = None
        self._image_frame: np.ndarray | None = None
        self._synthetic = source == "synthetic"
        self._image_mode = is_image_path(source)
        self._gstreamer = is_gstreamer_source(source)

    def open(self) -> None:
        if self._synthetic:
            return

        if self._image_mode:
            frame = cv2.imread(str(self.source))
            if frame is None:
                raise RuntimeError(f"Failed to load image source: {self.source}")
            self._image_frame = frame
            return

        if self._gstreamer:
            pipeline = resolve_gstreamer_pipeline(
                str(self.source), self.width, self.height, self.fps
            )
            self._capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if self._capture is None or not self._capture.isOpened():
                raise RuntimeError(
                    f"Failed to open CSI/GStreamer source: {self.source!r}\n"
                    f"pipeline: {pipeline}"
                )
            return

        if isinstance(self.source, str) and not self.source.isdigit():
            self._capture = cv2.VideoCapture(self.source)
        elif self.use_v4l2:
            index = int(self.source) if isinstance(self.source, str) else int(self.source)
            self._capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
        else:
            index = int(self.source) if isinstance(self.source, str) else int(self.source)
            self._capture = cv2.VideoCapture(index)

        if self._capture is None or not self._capture.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")

        if not (isinstance(self.source, str) and not self.source.isdigit()):
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._capture.set(cv2.CAP_PROP_FPS, self.fps)
            if self.fourcc:
                fourcc_code = cv2.VideoWriter_fourcc(*self.fourcc[:4].ljust(4, " "))
                self._capture.set(cv2.CAP_PROP_FOURCC, fourcc_code)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._image_mode:
            if self._image_frame is None:
                raise RuntimeError("FrameSource is not open. Call open() first.")
            return True, self._image_frame.copy()

        if self._synthetic:
            frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            cv2.rectangle(frame, (100, 100), (400, 400), (0, 255, 0), -1)
            cv2.putText(frame, "synthetic", (120, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            return True, frame

        if self._capture is None:
            raise RuntimeError("FrameSource is not open. Call open() first.")

        ok, frame = self._capture.read()
        if not ok:
            return False, None
        return True, frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def properties(self) -> dict[str, Any]:
        if self._image_mode and self._image_frame is not None:
            height, width = self._image_frame.shape[:2]
            return {"source": self.source, "mode": "image", "opened": True, "width": width, "height": height}
        if self._synthetic:
            return {"source": "synthetic", "width": self.width, "height": self.height, "fps": self.fps}
        if self._capture is None:
            return {"source": self.source, "opened": False}
        return {
            "source": self.source,
            "mode": "video",
            "opened": self._capture.isOpened(),
            "width": int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": int(self._capture.get(cv2.CAP_PROP_FPS)),
        }