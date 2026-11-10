"""Bounded background publication for the offline assistant; never owns a camera."""
from __future__ import annotations

import threading
import time


class ScenePublisher:
    def __init__(self, frame_sharer, detection_sharer, interval_s=0.25):
        self.frame_sharer = frame_sharer
        self.detection_sharer = detection_sharer
        self.interval = interval_s
        self._next = 0.0
        self._pending = None
        self._snapshot = None
        self._condition = threading.Condition()
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="local-scene", daemon=True)
        self._thread.start()

    def offer(self, frame, detections):
        now = time.monotonic()
        if now < self._next or self._stop:
            return
        self._next = now + self.interval
        with self._condition:
            self._pending = (frame.copy(), list(detections)[:32], time.time())
            self._condition.notify()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stop or self._pending is not None)
                if self._stop:
                    return
                frame, detections, captured_at = self._pending
                self._pending = None
            try:
                observations = {"time": captured_at, "source": "yolo26n",
                                "frame_id": str(time.time_ns()), "coverage": "central ROI",
                                "width": frame.shape[1], "height": frame.shape[0],
                                "detections": [d.as_dict() if hasattr(d, "as_dict") else dict(d)
                                               for d in detections]}
                # One assignment pairs this photograph with its own boxes. The
                # controller never reads two independently replaced files.
                with self._condition:
                    self._snapshot = (frame, observations)
                if self.frame_sharer.offer(frame, captured_at=captured_at):
                    self.detection_sharer.offer(detections, frame.shape[1], frame.shape[0], captured_at=captured_at)
            except Exception:
                # Sharing is optional; a failed assistant must never stop detection.
                pass

    def snapshot(self):
        """Return a matched, recent image and detections without camera/model IO.

        The frame is owned by this publisher and read-only to callers.
        """
        with self._condition:
            snapshot = self._snapshot
        if snapshot is None or not 0 <= time.time() - snapshot[1]["time"] <= 1.0:
            return None
        return snapshot

    def close(self):
        with self._condition:
            self._stop = True
            self._condition.notify()
        self._thread.join(timeout=1.0)
