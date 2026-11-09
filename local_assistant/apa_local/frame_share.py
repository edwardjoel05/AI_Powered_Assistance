"""Lets the detection loop share its camera frames with the assistant.

Only one process can open the Jetson's CSI camera, and V0.2 owns it. V0.2 calls
FrameSharer.offer(frame) on every frame; at most a few times a second the frame is
written to RAM (/dev/shm), and the assistant reads it with
camera.source = "file:/dev/shm/apa_latest.jpg".

Integration in V0.2/src/main.py (3 lines):

    from apa_local.frame_share import FrameSharer      # top of file (add local_assistant to sys.path)
    sharer = FrameSharer()                             # before the `while True:` loop
    sharer.offer(frame)                                # right after `ok, frame = frame_source.read()`

Cost: one JPEG encode about every 0.25 s, so detection speed is barely affected.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

DEFAULT_PATH = "/dev/shm/apa_latest.jpg"


class FrameSharer:
    def __init__(self, path: str = DEFAULT_PATH, interval_s: float = 0.25, jpeg_quality: int = 85) -> None:
        self.path = Path(path)
        self.tmp = self.path.with_name(self.path.stem + ".tmp" + self.path.suffix)
        self.interval_s = interval_s
        self.jpeg_quality = jpeg_quality
        self._last = 0.0

    def offer(self, frame, *, captured_at: float | None = None) -> bool:
        """Call with every frame; writes one only when interval_s has passed.
        Never raises: a failed write must not break obstacle detection."""
        now = time.monotonic()
        if frame is None or now - self._last < self.interval_s:
            return False
        self._last = now
        try:
            import cv2

            if not cv2.imwrite(str(self.tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]):
                return False
            if captured_at is not None:
                os.utime(self.tmp, (captured_at, captured_at))
            os.replace(self.tmp, self.path)  # atomic: the reader never sees half a file
            return True
        except Exception:
            return False
