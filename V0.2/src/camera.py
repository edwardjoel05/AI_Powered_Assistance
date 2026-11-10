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


def is_v4l2_device_path(source: str | int) -> bool:
    """Return whether source names a Linux V4L2 device or stable device symlink."""
    if not isinstance(source, str):
        return False
    return source.startswith("/dev/video") or source.startswith("/dev/v4l/")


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
    flip_method: int | None = None,
) -> str:
    """Jetson CSI camera pipeline → BGR frames for OpenCV."""
    nvvidconv = "nvvidconv"
    if flip_method is not None:
        if flip_method < 0 or flip_method > 7:
            raise ValueError("camera flip_method must be between 0 and 7")
        nvvidconv += f" flip-method={flip_method}"
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, "
        f"framerate={fps}/1 ! "
        f"{nvvidconv} ! video/x-raw, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! "
        f"appsink drop=1"
    )


def resolve_gstreamer_pipeline(
    source: str,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    flip_method: int | None = None,
) -> str:
    s = source.strip().lower()
    if s in {"csi", "csi0", "cam0"}:
        return build_nvargus_pipeline(0, width, height, fps, flip_method)
    if s in {"csi1", "cam1"}:
        return build_nvargus_pipeline(1, width, height, fps, flip_method)
    return source  # already a pipeline string


V0_2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_2_ROOT.parent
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
        layout: str = "mono",
        eye: str = "left",
        flip_method: int | None = None,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        self.use_v4l2 = use_v4l2
        self.layout = layout.strip().lower()
        self.eye = eye.strip().lower()
        self.flip_method = flip_method
        if self.layout not in {"mono", "stereo-sbs"}:
            raise ValueError("camera layout must be 'mono' or 'stereo-sbs'")
        if self.eye not in {"left", "right", "both"}:
            raise ValueError("camera eye must be 'left', 'right', or 'both'")
        self._capture: cv2.VideoCapture | None = None
        self._image_frame: np.ndarray | None = None
        self._last_output_size: tuple[int, int] | None = None
        self._synthetic = source == "synthetic"
        self._image_mode = is_image_path(source)
        self._gstreamer = is_gstreamer_source(source)
        self._v4l2_device_path = is_v4l2_device_path(source)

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
                str(self.source), self.width, self.height, self.fps, self.flip_method
            )
            self._capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if self._capture is None or not self._capture.isOpened():
                raise RuntimeError(
                    f"Failed to open CSI/GStreamer source: {self.source!r}\n"
                    f"pipeline: {pipeline}"
                )
            return

        if self._v4l2_device_path:
            self._capture = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
        elif isinstance(self.source, str) and not self.source.isdigit():
            self._capture = cv2.VideoCapture(self.source)
        elif self.use_v4l2:
            index = int(self.source) if isinstance(self.source, str) else int(self.source)
            self._capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
        else:
            index = int(self.source) if isinstance(self.source, str) else int(self.source)
            self._capture = cv2.VideoCapture(index)

        if self._capture is None or not self._capture.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")

        if self._v4l2_device_path or not (
            isinstance(self.source, str) and not self.source.isdigit()
        ):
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
            return True, self._select_output(self._image_frame.copy())

        if self._synthetic:
            frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            cv2.rectangle(frame, (100, 100), (400, 400), (0, 255, 0), -1)
            cv2.putText(frame, "synthetic", (120, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            return True, self._select_output(frame)

        if self._capture is None:
            raise RuntimeError("FrameSource is not open. Call open() first.")

        ok, frame = self._capture.read()
        if not ok:
            return False, None
        return True, self._select_output(frame)

    def _select_output(self, frame: np.ndarray) -> np.ndarray:
        """Select one eye from a side-by-side stereo frame when configured."""
        output = frame
        if self.layout == "stereo-sbs" and self.eye != "both":
            width = frame.shape[1]
            if width < 2 or width % 2 != 0:
                raise RuntimeError(
                    f"stereo-sbs frame width must be even, received {width}"
                )
            midpoint = width // 2
            output = frame[:, :midpoint] if self.eye == "left" else frame[:, midpoint:]
            output = np.ascontiguousarray(output)
        height, width = output.shape[:2]
        self._last_output_size = (width, height)
        return output

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def properties(self) -> dict[str, Any]:
        if self._image_mode and self._image_frame is not None:
            height, width = self._image_frame.shape[:2]
            if self.layout == "stereo-sbs" and self.eye != "both":
                width //= 2
            return {
                "source": self.source,
                "mode": "image",
                "opened": True,
                "width": width,
                "height": height,
                "layout": self.layout,
                "eye": self.eye,
            }
        if self._synthetic:
            width = self.width // 2 if self.layout == "stereo-sbs" and self.eye != "both" else self.width
            return {
                "source": "synthetic",
                "width": width,
                "height": self.height,
                "fps": self.fps,
                "layout": self.layout,
                "eye": self.eye,
            }
        if self._capture is None:
            return {"source": self.source, "opened": False}
        capture_width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        capture_height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_width, output_height = self._last_output_size or (
            capture_width // 2
            if self.layout == "stereo-sbs" and self.eye != "both"
            else capture_width,
            capture_height,
        )
        return {
            "source": self.source,
            "mode": "video",
            "opened": self._capture.isOpened(),
            "width": output_width,
            "height": output_height,
            "fps": int(self._capture.get(cv2.CAP_PROP_FPS)),
            "capture_width": capture_width,
            "capture_height": capture_height,
            "layout": self.layout,
            "eye": self.eye,
        }
