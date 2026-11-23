"""Walk around campus with the vest and save camera photos for LFM3 LoRA training.

Runs instead of the vest program (the camera can't be shared). Saves the full sensor
(1640x1232) once a second, so any later camera mode can be cropped out of it:

  ~/campus-photos/session0001/000001.jpg
  ~/campus-photos/session0001/000001.json   time, sharpness, keeper flag, battery
  ~/campus-photos/session0001/capture.log

The button (BOARD pin 29) works without a screen or laptop:
  short press     saves the current view at once, marked as a keeper   (one high beep)
  hold 3 seconds  pauses saving, e.g. indoors somewhere private          (one long low beep)
  press again     resumes                                               (two rising beeps)
Beeps: two rising beeps = saving; three low beeps = problem (camera lost, battery low,
disk nearly full). It never exits on its own except for those problems; switching the
board off is fine (the last second may be lost). Blurry frames are filtered on the Mac.

  .venv/bin/python scripts/campus_capture.py                 # until stopped
  .venv/bin/python scripts/campus_capture.py --minutes 0.5   # short test
"""
from __future__ import annotations

import argparse
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

V03 = Path(__file__).resolve().parents[1]
# The venv's OpenCV has no GStreamer, so it can't open the CSI camera; JetPack's system
# OpenCV can. run_live.sh puts it first on PYTHONPATH for the vest; do the same here.
SYSTEM_DIST = "/usr/lib/python3.10/dist-packages"
for p in (str(V03.parent), str(V03), SYSTEM_DIST):  # SYSTEM_DIST ends up first
    while p in sys.path:  # it may already be there, but after the venv's packages
        sys.path.remove(p)
    sys.path.insert(0, p)

STOP_HOLD_SECONDS = 3.0
LOW_BATTERY_PERCENT = 12.0
STATUS_EVERY_SECONDS = 60.0


def sharpness(frame: Any) -> float:
    """Variance of the Laplacian on a 320-wide grey copy; low = blurry."""
    import cv2

    h, w = frame.shape[:2]
    small = cv2.resize(frame, (320, max(1, round(h * 320 / w))))
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def encode_jpeg(frame: Any, quality: int) -> bytes:
    import cv2

    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encode failed")
    return data.tobytes()


def next_session_folder(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name[7:]) for p in root.glob("session*") if p.name[7:].isdigit()]
    folder = root / f"session{max(numbers, default=0) + 1:04d}"
    folder.mkdir()
    return folder


class CaptureSession:
    """Decides which frames to save and writes them on a background thread."""

    def __init__(self, folder: Path, interval: float = 1.0, quality: int = 92,
                 min_free_gb: float = 3.0, clock: Callable[[], float] = time.monotonic,
                 encode: Callable[[Any, int], bytes] = encode_jpeg,
                 score: Callable[[Any], float] = sharpness,
                 battery: Callable[[], float | None] = lambda: None) -> None:
        self.folder = folder
        self.interval = float(interval)
        self.quality = int(quality)
        self.min_free_bytes = float(min_free_gb) * 1e9
        self._clock = clock
        self._encode = encode
        self._score = score
        self._battery = battery
        self._start = clock()
        self._last_save: float | None = None
        self.count = 0
        self.saved = 0
        self.keepers = 0
        self.dropped = 0
        self.stopped_reason: str | None = None
        self._queue: queue.Queue = queue.Queue(maxsize=4)
        self._thread = threading.Thread(target=self._worker, name="campus-writer", daemon=True)
        self._thread.start()

    def offer(self, frame: Any, keeper: bool = False) -> bool:
        """Queue the frame if a second has passed, or at once for a keeper. Never blocks."""
        if self.stopped_reason is not None:
            return False
        now = self._clock()
        if not keeper and self._last_save is not None and now - self._last_save < self.interval:
            return False
        self._last_save = now
        self.count += 1
        record = {
            "n": self.count,
            "run_seconds": round(now - self._start, 3),
            "board_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "keeper": bool(keeper),
            "battery_percent": self._battery(),
        }
        try:
            self._queue.put_nowait((frame.copy(), record))
        except queue.Full:
            self.dropped += 1
            return False
        if keeper:
            self.keepers += 1
        return True

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            frame, record = item
            try:
                if self.saved % 30 == 0 and shutil.disk_usage(self.folder).free < self.min_free_bytes:
                    self.stopped_reason = "disk nearly full"
                    continue
                record["sharpness"] = round(self._score(frame), 1)
                name = f"{record['n']:06d}"
                (self.folder / f"{name}.jpg").write_bytes(self._encode(frame, self.quality))
                (self.folder / f"{name}.json").write_text(json.dumps(record))
                self.saved += 1
            except Exception as exc:  # one bad write must not end the walk
                self.dropped += 1
                print(f"write error: {exc}", flush=True)

    def close(self, timeout: float = 5.0) -> None:
        try:
            self._queue.put(None, timeout=timeout)
        except queue.Full:
            return
        self._thread.join(timeout=timeout)


class ButtonGestures:
    """Turns the button's press/release events into 'keep' (short) and 'stop' (held)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic,
                 hold_seconds: float = STOP_HOLD_SECONDS) -> None:
        self._clock = clock
        self.hold_seconds = hold_seconds
        self._down_at: float | None = None
        self._stop_sent = False

    def update(self, events: list[str], pressed: bool) -> list[str]:
        out: list[str] = []
        now = self._clock()
        for event in events:
            if event == "ptt_start":
                self._down_at, self._stop_sent = now, False
            elif event == "ptt_stop" and self._down_at is not None:
                if not self._stop_sent:
                    out.append("keep")
                self._down_at = None
        if (pressed and self._down_at is not None and not self._stop_sent
                and now - self._down_at >= self.hold_seconds):
            self._stop_sent = True
            out.append("stop")
        return out


class Beeper:
    """Short tones on the USB speaker through PulseAudio; silent if there is none."""

    RATE = 22050

    def __init__(self) -> None:
        self.sink = None
        try:
            sinks = subprocess.run(["pactl", "list", "short", "sinks"], capture_output=True,
                                   text=True, timeout=3).stdout.splitlines()
            usb = [line.split()[1] for line in sinks if "usb" in line.lower()]
            self.sink = usb[0] if usb else (sinks[0].split()[1] if sinks else None)
        except Exception:
            self.sink = None

    def _tone(self, notes: list[tuple[float, float]]) -> bytes:
        import numpy as np

        parts = []
        for freq, seconds in notes:
            t = np.arange(int(self.RATE * seconds)) / self.RATE
            wave = np.sin(2 * np.pi * freq * t) if freq else np.zeros_like(t)
            fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01) if len(t) else t
            parts.append((wave * fade * 0.5 * 32767).astype(np.int16))
        return np.concatenate(parts).tobytes()

    def play(self, notes: list[tuple[float, float]]) -> None:
        if not self.sink:
            return
        data = self._tone(notes)

        def run() -> None:
            try:
                subprocess.run(["pacat", "--playback", f"--device={self.sink}", "--format=s16le",
                                f"--rate={self.RATE}", "--channels=1", "--latency-msec=50"],
                               input=data, timeout=5, capture_output=True)
            except Exception:
                pass

        threading.Thread(target=run, daemon=True).start()

    def started(self) -> None:
        self.play([(660, 0.12), (0, 0.06), (990, 0.18)])

    def kept(self) -> None:
        self.play([(1320, 0.12)])

    def stopped(self) -> None:
        self.play([(330, 0.6)])

    def problem(self) -> None:
        self.play([(300, 0.15), (0, 0.1), (300, 0.15), (0, 0.1), (300, 0.15)])


def load_config() -> dict:
    import yaml

    with open(V03 / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="~/campus-photos")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between photos")
    parser.add_argument("--minutes", type=float, default=0.0, help="stop after this long (0 = never)")
    parser.add_argument("--width", type=int, default=1640)
    parser.add_argument("--height", type=int, default=1232)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--quality", type=int, default=92)
    parser.add_argument("--min-free-gb", type=float, default=3.0)
    parser.add_argument("--no-button", action="store_true")
    args = parser.parse_args()

    from shared.battery_monitor import BatteryMonitor
    from src.camera import FrameSource
    from src.physical_button import PhysicalButton

    config = load_config()
    cam_cfg = config.get("camera") or {}
    batt_cfg = config.get("battery") or {}
    battery = BatteryMonitor(
        min_interval_s=5.0, i2c_bus=int(batt_cfg.get("i2c_bus", 7)),
        i2c_addr=int(str(batt_cfg.get("i2c_addr", "0x41")), 0),
        empty_v=float(batt_cfg.get("empty_v", 9.6)), full_v=float(batt_cfg.get("full_v", 12.6)),
        enabled=bool(batt_cfg.get("enabled", True)))

    def battery_percent() -> float | None:
        try:
            p = battery.sample().percent
            return None if p is None else round(float(p), 1)
        except Exception:
            return None

    folder = next_session_folder(Path(args.out).expanduser())
    log_file = open(folder / "capture.log", "a", buffering=1)

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")

    beeper = Beeper()
    camera = FrameSource("csi0", width=args.width, height=args.height, fps=args.fps,
                         flip_method=cam_cfg.get("flip_method"))
    try:
        camera.open()
    except Exception as exc:
        log(f"camera failed to open: {exc}")
        beeper.problem()
        time.sleep(1.5)
        return 1

    button = PhysicalButton({**(config.get("physical_button") or {}),
                             "enabled": not args.no_button})
    button_ok = button.start()
    gestures = ButtonGestures()
    session = CaptureSession(folder, interval=args.interval, quality=args.quality,
                             min_free_gb=args.min_free_gb, battery=battery_percent)
    log(f"capture started in {folder} at {args.width}x{args.height}, every {args.interval}s; "
        f"button {'ready on pin ' + str(button.input_pin) if button_ok else 'unavailable: ' + str(button.error)}; "
        f"speaker {beeper.sink or 'none'}; battery {battery_percent()}%")
    beeper.started()

    started = time.monotonic()
    last_status = started
    last_good_frame = started
    low_battery_warned = 0.0
    reason = "stopped"
    exit_code = 0
    paused = False
    try:
        while True:
            now = time.monotonic()
            ok, frame = camera.read()
            if ok and frame is not None:
                last_good_frame = now
                actions = gestures.update(button.actions() if button_ok else [], button.pressed)
                if paused and actions:
                    paused = False
                    beeper.started()
                    log("resumed")
                elif "stop" in actions:
                    paused = True
                    beeper.stopped()
                    log("paused (button held)")
                elif not paused:
                    keep = "keep" in actions
                    if session.offer(frame, keeper=keep) and keep:
                        beeper.kept()
                        log(f"keeper saved as #{session.count}")
            elif now - last_good_frame > 5.0:
                reason, exit_code = "camera stopped sending frames", 1
                beeper.problem()
                break
            if session.stopped_reason:
                reason = session.stopped_reason
                beeper.problem()
                break
            if args.minutes and now - started >= args.minutes * 60:
                reason = "time limit"
                break
            if now - last_status >= STATUS_EVERY_SECONDS:
                last_status = now
                pct = battery_percent()
                log(f"{'PAUSED, ' if paused else ''}{session.saved} saved, {session.keepers} keepers, {session.dropped} dropped, "
                    f"battery {pct}%, free {shutil.disk_usage(folder).free / 1e9:.1f} GB")
                if pct is not None and pct < LOW_BATTERY_PERCENT and now - low_battery_warned > 120:
                    low_battery_warned = now
                    beeper.problem()
    except KeyboardInterrupt:
        reason = "Ctrl-C"
    finally:
        session.close()
        camera.release()
        button.close()
        log(f"capture ended ({reason}): {session.saved} saved, {session.keepers} keepers, "
            f"{session.dropped} dropped, {(time.monotonic() - started) / 60:.1f} min")
        if exit_code == 0:
            beeper.stopped()
        time.sleep(1.0)  # let the last beep play
        log_file.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
