import importlib.util
import json
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "campus_capture", Path(__file__).resolve().parents[1] / "scripts" / "campus_capture.py")
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)


class Clock:
    def __init__(self):
        self.t = 50.0

    def __call__(self):
        return self.t


def _session(tmp_path, clock, **kw):
    folder = cc.next_session_folder(tmp_path / "photos")
    return cc.CaptureSession(folder, clock=clock, encode=lambda f, q: b"jpeg",
                             score=lambda f: 123.4, battery=lambda: 80.0, **kw)


def frame():
    return np.zeros((1232, 1640, 3), dtype=np.uint8)


def test_one_photo_per_second_and_keepers_jump_the_queue(tmp_path):
    clock = Clock()
    s = _session(tmp_path, clock, interval=1.0)
    assert s.offer(frame())
    clock.t += 0.3
    assert not s.offer(frame())             # too soon
    assert s.offer(frame(), keeper=True)    # button press: saved at once
    clock.t += 1.0
    assert s.offer(frame())
    s.close()
    assert (s.saved, s.keepers) == (3, 1)
    second = json.loads((s.folder / "000002.json").read_text())
    assert second["keeper"] is True
    assert second["sharpness"] == 123.4
    assert second["battery_percent"] == 80.0
    assert (second["width"], second["height"]) == (1640, 1232)


def test_sessions_are_numbered(tmp_path):
    a = cc.next_session_folder(tmp_path)
    b = cc.next_session_folder(tmp_path)
    assert (a.name, b.name) == ("session0001", "session0002")


def test_stops_saving_when_disk_nearly_full(tmp_path):
    s = _session(tmp_path, Clock(), min_free_gb=1e9)
    s.offer(frame())
    s.close()
    assert s.saved == 0 and s.stopped_reason == "disk nearly full"


def test_write_error_is_counted_not_raised(tmp_path):
    folder = cc.next_session_folder(tmp_path)

    def broken(_f, _q):
        raise OSError("card removed")
    s = cc.CaptureSession(folder, clock=Clock(), encode=broken, score=lambda f: 1.0)
    assert s.offer(frame())
    s.close()
    assert s.saved == 0 and s.dropped == 1


def test_short_press_keeps_long_hold_stops_once():
    clock = Clock()
    g = cc.ButtonGestures(clock=clock, hold_seconds=3.0)
    assert g.update(["ptt_start"], pressed=True) == []
    clock.t += 0.2
    assert g.update(["ptt_stop"], pressed=False) == ["keep"]
    assert g.update(["ptt_start"], pressed=True) == []
    clock.t += 3.1
    assert g.update([], pressed=True) == ["stop"]
    clock.t += 1.0
    assert g.update([], pressed=True) == []           # still held: only one stop
    assert g.update(["ptt_stop"], pressed=False) == []  # release after a stop is not a keep


def test_beeper_without_speaker_is_silent():
    b = cc.Beeper.__new__(cc.Beeper)
    b.sink = None
    b.kept()  # no exception, no sound
    tone = b._tone([(1000, 0.1)])
    assert len(tone) == int(cc.Beeper.RATE * 0.1) * 2
