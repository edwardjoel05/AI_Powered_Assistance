"""Grabs one camera frame for a question, downscaled without stretching.

The midterm demo image looked stretched. Here the frame keeps its native aspect
ratio and is shrunk with INTER_AREA, which averages blocks of pixels (like binning)
instead of skipping rows or columns, so detail is kept as well as possible.
"""

from __future__ import annotations

import base64
import logging
import threading

log = logging.getLogger(__name__)


# Sharper photos for reading questions are capped by pixel count too, so a tall photo (a
# receipt held up) doesn't turn into ~2,000 image tokens and a 5 s wait.
READ_MAX_PIXELS = 1_000_000


def scaled_size(width: int, height: int, max_width: int,
                max_pixels: int | None = None) -> tuple[int, int]:
    """Same aspect ratio, at most max_width wide (and max_pixels in total), never
    upscaled. Even dimensions."""
    if width <= 0 or height <= 0:
        raise ValueError("bad frame size")
    scale = max_width / width
    if max_pixels:
        scale = min(scale, (max_pixels / (width * height)) ** 0.5)
    if scale >= 1:
        return width, height
    if not max_pixels:  # keep the exact width the tests and logs expect
        return max_width - (max_width % 2), max(2, int(round(height * scale / 2)) * 2)
    return max(2, int(width * scale / 2) * 2), max(2, int(height * scale / 2) * 2)


def encode_frame(frame, max_width: int, jpeg_quality: int, max_pixels: int | None = None) -> str:
    import cv2

    h, w = frame.shape[:2]
    new_w, new_h = scaled_size(w, h, max_width, max_pixels)
    if (new_w, new_h) != (w, h):
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return base64.b64encode(jpg.tobytes()).decode()


class Camera:
    """Keeps the camera open and reading in the background so a frame is ready instantly.

    `source` is an OpenCV index (USB/Mac webcam) or a GStreamer pipeline string
    (the Jetson CSI camera; see README).
    """

    def __init__(self, source: int | str = 0, max_width: int = 640, jpeg_quality: int = 75) -> None:
        import cv2

        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self._cap = (cv2.VideoCapture(source, cv2.CAP_GSTREAMER) if isinstance(source, str)
                     else cv2.VideoCapture(source))
        if not self._cap.isOpened():
            raise RuntimeError(f"camera {source!r} not available")
        self._frame = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = frame

    def frame(self):
        """A copy of the newest full-size frame (for the object detector), or None."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def jpeg_b64(self, max_width: int | None = None, max_pixels: int | None = None) -> str | None:
        """The newest frame; max_width/max_pixels override the size (sharper photo for reading)."""
        frame = self.frame()
        if frame is None:
            return None
        return encode_frame(frame, max_width or self.max_width, self.jpeg_quality, max_pixels)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._cap.release()


class SharedFrameCamera:
    """Reads the latest frame another process saved to a file.

    On the Jetson the CSI camera can only be opened by one process, and the detection
    loop (V0.2) already owns it. If that loop saves its latest frame to e.g.
    /dev/shm/apa_latest.jpg (RAM, not the SD card), the assistant reads it from here.
    Frames older than max_age_s are treated as missing so the LLM never describes a
    scene from minutes ago.
    """

    def __init__(self, path: str, max_width: int = 640, jpeg_quality: int = 75,
                 max_age_s: float = 2.0) -> None:
        from pathlib import Path

        self.path = Path(path)
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self.max_age_s = max_age_s

    def frame(self):
        """The newest shared frame, decoded, or None if missing or stale."""
        import time

        try:
            age = time.time() - self.path.stat().st_mtime
            if age > self.max_age_s:
                log.warning("shared frame is %.1f s old; ignoring it", age)
                return None
            data = self.path.read_bytes()
        except OSError:
            return None
        import cv2
        import numpy as np

        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    def jpeg_b64(self, max_width: int | None = None, max_pixels: int | None = None) -> str | None:
        frame = self.frame()
        if frame is None:
            return None
        return encode_frame(frame, max_width or self.max_width, self.jpeg_quality, max_pixels)

    def close(self) -> None:
        return None


def parse_source(source: str) -> int | str:
    s = str(source).strip()
    return int(s) if s.isdigit() else s


def open_camera(enabled: bool, source: str, max_width: int, jpeg_quality: int):
    """source: "0" (webcam index), "file:/dev/shm/apa_latest.jpg" (frame shared by the
    detection loop), or a GStreamer pipeline string."""
    if not enabled:
        return None
    try:
        if str(source).startswith("file:"):
            return SharedFrameCamera(str(source)[5:], max_width, jpeg_quality)
        return Camera(parse_source(source), max_width, jpeg_quality)
    except Exception as e:
        log.warning("no camera, answering from voice only: %s", e)
        return None
