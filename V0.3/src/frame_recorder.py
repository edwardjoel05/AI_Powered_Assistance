"""Save a camera frame every few seconds while the vest runs, for offline tests.

Each run gets its own numbered folder (the board's clock is not reliable):
  <dir>/run0001/000001.jpg   full camera frame
  <dir>/run0001/000001.json  every detection, the ones kept as relevant, times
  <dir>/run0001/cues.jsonl   every spoken safety cue, with its time

Writing happens on a background thread with a tiny queue, so a slow SD card
drops a frame instead of slowing the camera/detection loop.
"""
from __future__ import annotations

import json
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence


def _encode_jpeg(frame: Any, quality: int) -> bytes:
    import cv2

    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encode failed")
    return data.tobytes()


def _as_dicts(detections: Sequence[Any] | None) -> list[dict]:
    out = []
    for d in detections or []:
        out.append(d.as_dict() if hasattr(d, "as_dict") else dict(d))
    return out


class FrameRecorder:
    def __init__(
        self,
        directory: str | Path,
        interval_seconds: float = 2.0,
        jpeg_quality: int = 90,
        min_free_gb: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        encode: Callable[[Any, int], bytes] = _encode_jpeg,
    ) -> None:
        root = Path(directory).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        numbers = [int(p.name[3:]) for p in root.glob("run*") if p.name[3:].isdigit()]
        self.folder = root / f"run{max(numbers, default=0) + 1:04d}"
        self.folder.mkdir()
        self.interval = float(interval_seconds)
        self.quality = int(jpeg_quality)
        self.min_free_bytes = float(min_free_gb) * 1e9
        self._clock = clock
        self._encode = encode
        self._start = clock()
        self._last_offer: float | None = None
        self._count = 0
        self.saved = 0
        self.dropped = 0
        self.stopped_reason: str | None = None
        self._queue: queue.Queue = queue.Queue(maxsize=2)
        self._cue_lock = threading.Lock()
        self._thread = threading.Thread(target=self._worker, name="frame-recorder", daemon=True)
        self._thread.start()

    def _stamp(self) -> dict:
        now = self._clock()
        return {"run_seconds": round(now - self._start, 3), "board_time": time.strftime("%Y-%m-%d %H:%M:%S")}

    def offer(self, frame: Any, detections: Sequence[Any], relevant: Sequence[Any] | None = None,
              frame_index: int | None = None) -> bool:
        """Queue this frame if the interval has passed. Never blocks."""
        if self.stopped_reason is not None:
            return False
        now = self._clock()
        if self._last_offer is not None and now - self._last_offer < self.interval:
            return False
        self._last_offer = now
        self._count += 1
        record = {
            "n": self._count,
            "frame_index": frame_index,
            **self._stamp(),
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "detections": _as_dicts(detections),
            "relevant": _as_dicts(relevant),
        }
        try:
            self._queue.put_nowait((frame.copy(), record))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def note_cue(self, phrase: str) -> None:
        """Log a spoken safety cue (used to count warnings per minute later)."""
        line = json.dumps({**self._stamp(), "after_frame": self._count, "phrase": phrase})
        try:
            with self._cue_lock, open(self.folder / "cues.jsonl", "a") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            frame, record = item
            try:
                if self.saved % 50 == 0 and shutil.disk_usage(self.folder).free < self.min_free_bytes:
                    self.stopped_reason = "disk nearly full"
                    print(f"Frame recording stopped: {self.stopped_reason}", flush=True)
                    continue
                name = f"{record['n']:06d}"
                (self.folder / f"{name}.jpg").write_bytes(self._encode(frame, self.quality))
                (self.folder / f"{name}.json").write_text(json.dumps(record))
                self.saved += 1
            except Exception as exc:  # never take the vest down for a test recording
                self.dropped += 1
                print(f"Frame recording error: {exc}", flush=True)

    def close(self, timeout: float = 3.0) -> None:
        try:
            self._queue.put(None, timeout=timeout)
        except queue.Full:
            return
        self._thread.join(timeout=timeout)
