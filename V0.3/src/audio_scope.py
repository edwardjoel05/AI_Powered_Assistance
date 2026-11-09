# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Non-blocking PulseAudio waveform capture for the DisplayPort dashboard."""

from __future__ import annotations

import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


class SampleRingBuffer:
    """Thread-safe fixed-size int16 sample buffer."""

    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, int(capacity))
        self._data = np.zeros(self.capacity, dtype=np.int16)
        self._write_index = 0
        self._sample_count = 0
        self._lock = threading.Lock()

    def append(self, samples: np.ndarray) -> None:
        values = np.asarray(samples, dtype=np.int16).reshape(-1)
        if values.size == 0:
            return
        if values.size >= self.capacity:
            values = values[-self.capacity :]
        count = int(values.size)
        with self._lock:
            first = min(count, self.capacity - self._write_index)
            self._data[self._write_index : self._write_index + first] = values[:first]
            remaining = count - first
            if remaining:
                self._data[:remaining] = values[first:]
            self._write_index = (self._write_index + count) % self.capacity
            self._sample_count = min(self.capacity, self._sample_count + count)

    def snapshot(self) -> np.ndarray:
        with self._lock:
            count = self._sample_count
            if count == 0:
                return np.zeros(0, dtype=np.int16)
            start = (self._write_index - count) % self.capacity
            if start + count <= self.capacity:
                return self._data[start : start + count].copy()
            first = self._data[start:].copy()
            second_count = count - first.size
            return np.concatenate((first, self._data[:second_count].copy()))


def select_pulse_source(
    source_listing: str,
    name_contains: str,
    *,
    require_monitor: bool,
) -> str | None:
    """Select a stable PulseAudio source name from ``pactl list short`` output."""
    needle = str(name_contains or "").casefold()
    for line in source_listing.splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        name = fields[1]
        is_monitor = name.casefold().endswith(".monitor")
        if is_monitor != require_monitor:
            continue
        if needle and needle not in name.casefold():
            continue
        return name
    return None


@dataclass(frozen=True)
class AudioScopeSnapshot:
    mic_samples: np.ndarray
    speaker_samples: np.ndarray
    mic_status: str
    speaker_status: str


class _PulseCapture:
    def __init__(self, source: str, sample_rate: int, window_seconds: float) -> None:
        self.source = source
        self.sample_rate = max(8000, int(sample_rate))
        capacity = max(256, int(self.sample_rate * max(0.05, window_seconds)))
        self._samples = SampleRingBuffer(capacity)
        self._process: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.status = "STARTING"

    def start(self) -> None:
        self._process = subprocess.Popen(
            [
                "parec",
                f"--device={self.source}",
                "--raw",
                "--format=s16le",
                f"--rate={self.sample_rate}",
                "--channels=1",
                "--latency-msec=50",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._thread = threading.Thread(
            target=self._read_loop,
            name=f"audio-scope-{self.source[-24:]}",
            daemon=True,
        )
        self._thread.start()

    def _read_loop(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            self.status = "UNAVAILABLE"
            return
        self.status = "LIVE"
        try:
            while not self._stop.is_set():
                raw = process.stdout.read(2048)
                if not raw:
                    break
                self._samples.append(np.frombuffer(raw, dtype="<i2"))
        except Exception as exc:  # noqa: BLE001 - visualization must not stop safety loop
            self.status = f"ERROR: {type(exc).__name__}"
        finally:
            if self.status == "LIVE" and not self._stop.is_set():
                self.status = "CAPTURE STOPPED"

    def snapshot(self) -> np.ndarray:
        return self._samples.snapshot()

    def close(self) -> None:
        self._stop.set()
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.kill()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


class AudioScopeMonitor:
    """Capture mic input and the selected speaker sink monitor independently."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        cfg = config or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.sample_rate = int(cfg.get("sample_rate", 16000))
        self.window_seconds = float(cfg.get("window_seconds", 0.30))
        self.mic_source_match = str(
            cfg.get("mic_source_match", "USB_Lavalier_Microphone")
        )
        self.speaker_monitor_match = str(
            cfg.get("speaker_monitor_match", "USB_PnP_Audio_Device")
        )
        self._mic: _PulseCapture | None = None
        self._speaker: _PulseCapture | None = None
        self._mic_status = "DISABLED"
        self._speaker_status = "DISABLED"

    @staticmethod
    def _source_listing() -> str:
        result = subprocess.run(
            ["pactl", "list", "short", "sources"],
            check=False,
            capture_output=True,
            text=True,
            timeout=4,
        )
        return result.stdout or ""

    def start(self) -> None:
        if not self.enabled:
            return
        if shutil.which("parec") is None or shutil.which("pactl") is None:
            self._mic_status = "PULSEAUDIO TOOLS MISSING"
            self._speaker_status = "PULSEAUDIO TOOLS MISSING"
            return
        try:
            listing = self._source_listing()
        except Exception as exc:  # noqa: BLE001
            status = f"SOURCE LOOKUP ERROR: {type(exc).__name__}"
            self._mic_status = status
            self._speaker_status = status
            return

        mic_source = select_pulse_source(
            listing, self.mic_source_match, require_monitor=False
        )
        speaker_source = select_pulse_source(
            listing, self.speaker_monitor_match, require_monitor=True
        )
        self._mic, self._mic_status = self._start_capture(mic_source, "MIC NOT FOUND")
        self._speaker, self._speaker_status = self._start_capture(
            speaker_source, "SPEAKER MONITOR NOT FOUND"
        )

    def _start_capture(
        self, source: str | None, missing_status: str
    ) -> tuple[_PulseCapture | None, str]:
        if not source:
            return None, missing_status
        capture = _PulseCapture(source, self.sample_rate, self.window_seconds)
        try:
            capture.start()
        except Exception as exc:  # noqa: BLE001
            return None, f"START ERROR: {type(exc).__name__}"
        return capture, "LIVE"

    def snapshot(self) -> AudioScopeSnapshot:
        mic = self._mic.snapshot() if self._mic is not None else np.zeros(0, dtype=np.int16)
        speaker = (
            self._speaker.snapshot()
            if self._speaker is not None
            else np.zeros(0, dtype=np.int16)
        )
        mic_status = self._mic.status if self._mic is not None else self._mic_status
        speaker_status = (
            self._speaker.status if self._speaker is not None else self._speaker_status
        )
        return AudioScopeSnapshot(mic, speaker, mic_status, speaker_status)

    def close(self) -> None:
        if self._mic is not None:
            self._mic.close()
        if self._speaker is not None:
            self._speaker.close()
