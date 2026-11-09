"""Lets V0.2 share what its detector found with the assistant, like frame_share.py does
for camera frames. The assistant reads it with detection.source = "file:/dev/shm/apa_detections.json".

Integration in V0.2/src/main.py (3 lines, next to the FrameSharer ones):

    from apa_local.detection_share import DetectionSharer     # top of file
    det_sharer = DetectionSharer()                             # before the `while True:` loop
    det_sharer.offer(detections, frame.shape[1], frame.shape[0], distances)  # after detection

`detections` is V0.2's list of shared.detection_types.Detection; `distances` is an optional
list of metres from the depth model, one per detection (None where unknown).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

DEFAULT_PATH = "/dev/shm/apa_detections.json"


class DetectionSharer:
    def __init__(self, path: str = DEFAULT_PATH, interval_s: float = 0.25) -> None:
        self.path = Path(path)
        self.tmp = self.path.with_name(self.path.stem + ".tmp" + self.path.suffix)
        self.interval_s = interval_s
        self._last = 0.0

    def offer(self, detections, width: int, height: int, distances=None, *, captured_at: float | None = None) -> bool:
        """Call after each detection pass; writes at most every interval_s. Never raises: a
        failed write must not break obstacle detection."""
        now = time.monotonic()
        if now - self._last < self.interval_s:
            return False
        self._last = now
        try:
            items = []
            for i, d in enumerate(detections or []):
                item = d.as_dict() if hasattr(d, "as_dict") else dict(d)
                if distances is not None and i < len(distances) and distances[i] is not None:
                    item["distance_m"] = round(float(distances[i]), 2)
                items.append(item)
            payload = {"time": time.time() if captured_at is None else captured_at,
                       "width": width, "height": height, "detections": items}
            self.tmp.write_text(json.dumps(payload))
            os.replace(self.tmp, self.path)  # atomic: the reader never sees half a file
            return True
        except Exception:
            return False
