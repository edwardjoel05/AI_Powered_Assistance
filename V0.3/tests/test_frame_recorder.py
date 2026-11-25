import json

import numpy as np

from shared.detection_types import Detection
from src.frame_recorder import FrameRecorder


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _recorder(tmp_path, clock, **kw):
    return FrameRecorder(tmp_path / "rec", clock=clock, encode=lambda f, q: b"jpeg", **kw)


def test_saves_one_frame_per_interval_with_its_detections(tmp_path):
    clock = Clock()
    rec = _recorder(tmp_path, clock, interval_seconds=2.0)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pole = Detection("pole", 0.4, 600, 200, 650, 700)
    assert rec.offer(frame, [pole], [pole], frame_index=1)
    clock.t += 1.0
    assert not rec.offer(frame, [], [], frame_index=30)  # too soon
    clock.t += 1.5
    assert rec.offer(frame, [], [], frame_index=70)
    rec.close()
    assert rec.saved == 2
    first = json.loads((rec.folder / "000001.json").read_text())
    assert first["detections"][0]["label"] == "pole"
    assert first["relevant"][0]["label"] == "pole"
    assert (first["width"], first["height"]) == (1280, 720)
    assert (rec.folder / "000002.jpg").read_bytes() == b"jpeg"


def test_each_run_gets_a_new_folder(tmp_path):
    a = _recorder(tmp_path, Clock())
    b = _recorder(tmp_path, Clock())
    a.close()
    b.close()
    assert (a.folder.name, b.folder.name) == ("run0001", "run0002")


def test_cues_are_logged_with_time(tmp_path):
    clock = Clock()
    rec = _recorder(tmp_path, clock)
    clock.t += 3.5
    rec.note_cue("stairs ahead")
    rec.close()
    cue = json.loads((rec.folder / "cues.jsonl").read_text().splitlines()[0])
    assert cue["phrase"] == "stairs ahead"
    assert cue["run_seconds"] == 3.5


def test_stops_when_the_disk_is_nearly_full(tmp_path):
    rec = _recorder(tmp_path, Clock(), min_free_gb=1e9)  # more than any disk has
    rec.offer(np.zeros((4, 4, 3), dtype=np.uint8), [])
    rec.close()
    assert rec.saved == 0
    assert rec.stopped_reason == "disk nearly full"


def test_a_failing_write_never_raises_into_the_camera_loop(tmp_path):
    def broken(_f, _q):
        raise OSError("SD card gone")
    rec = FrameRecorder(tmp_path / "rec", clock=Clock(), encode=broken)
    assert rec.offer(np.zeros((4, 4, 3), dtype=np.uint8), [])
    rec.close()
    assert rec.saved == 0 and rec.dropped == 1
