# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Non-blocking TTS engine with pluggable backends.

Backends:
  - log: print phrases to stdout (CI / Mac headless)
  - pyttsx3: offline system TTS (macOS NSSpeech, Linux espeak-ng)

Uses a worker thread and a maxsize-1 queue so stale phrases are dropped
and the camera/detect loop never blocks on speech.
"""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Protocol


class TtsBackend(Protocol):
    def speak(self, phrase: str) -> None: ...

    def close(self) -> None: ...


class LogBackend:
    """Write phrases to stdout; no audio device required."""

    def __init__(self, prefix: str = "CUE:") -> None:
        self.prefix = prefix

    def speak(self, phrase: str) -> None:
        print(f"{self.prefix} {phrase}", flush=True)

    def close(self) -> None:
        return None


class Pyttsx3Backend:
    """Offline TTS via pyttsx3 (espeak-ng on Linux, NSSpeech on macOS)."""

    def __init__(self, rate: int = 175, volume: float = 1.0) -> None:
        import pyttsx3

        self._engine = pyttsx3.init()
        try:
            self._engine.setProperty("rate", int(rate))
        except Exception:
            pass
        try:
            self._engine.setProperty("volume", float(volume))
        except Exception:
            pass
        self._lock = threading.Lock()

    def speak(self, phrase: str) -> None:
        with self._lock:
            self._engine.say(phrase)
            self._engine.runAndWait()

    def close(self) -> None:
        with self._lock:
            try:
                self._engine.stop()
            except Exception:
                pass


class PiperBackend:
    """Natural offline neural speech using Piper and the stable USB speaker sink."""

    def __init__(
        self,
        model_path: str,
        *,
        speaker_sink_match: str = "USB_PnP_Audio_Device",
        length_scale: float = 0.90,
        volume: float = 1.0,
    ) -> None:
        model = Path(model_path).expanduser()
        if not model.is_file():
            raise FileNotFoundError(f"Piper voice model not found: {model}")
        from piper import PiperVoice, SynthesisConfig

        self._voice = PiperVoice.load(model)
        self._synthesis_config = SynthesisConfig(
            length_scale=float(length_scale),
            volume=float(volume),
        )
        self._sink = self._find_sink(speaker_sink_match)
        self._active: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _find_sink(name_contains: str) -> str | None:
        try:
            result = subprocess.run(
                ["pactl", "list", "short", "sinks"],
                check=False,
                capture_output=True,
                text=True,
                timeout=4,
            )
        except Exception:
            return None
        needle = str(name_contains or "").casefold()
        for line in (result.stdout or "").splitlines():
            fields = line.split()
            if len(fields) >= 2 and (not needle or needle in fields[1].casefold()):
                return fields[1]
        return None

    def speak(self, phrase: str) -> None:
        command = [
            "pacat",
            "--playback",
            "--raw",
            "--format=s16le",
            f"--rate={self._voice.config.sample_rate}",
            "--channels=1",
            "--latency-msec=50",
        ]
        if self._sink:
            command.append(f"--device={self._sink}")
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with self._lock:
            self._active = process
        try:
            if process.stdin is None:
                raise RuntimeError("Piper playback pipe did not open")
            for chunk in self._voice.synthesize(phrase, self._synthesis_config):
                process.stdin.write(chunk.audio_int16_bytes)
            process.stdin.close()
            if process.wait(timeout=15) != 0:
                raise RuntimeError("Piper playback failed")
        finally:
            with self._lock:
                self._active = None
            if process.poll() is None:
                process.terminate()

    def close(self) -> None:
        with self._lock:
            process = self._active
        if process is not None and process.poll() is None:
            process.terminate()


def create_backend(
    name: str,
    *,
    rate: int = 175,
    volume: float = 1.0,
    model_path: str | None = None,
    speaker_sink_match: str = "USB_PnP_Audio_Device",
    length_scale: float = 0.90,
) -> TtsBackend:
    normalized = (name or "log").strip().lower()
    if normalized == "log":
        return LogBackend()
    if normalized == "pyttsx3":
        return Pyttsx3Backend(rate=rate, volume=volume)
    if normalized == "piper":
        if not model_path:
            raise ValueError("Piper backend requires tts.model_path")
        return PiperBackend(
            model_path,
            speaker_sink_match=speaker_sink_match,
            length_scale=length_scale,
            volume=volume,
        )
    raise ValueError(
        f"Unknown TTS backend: {name!r} (expected 'log', 'pyttsx3', or 'piper')"
    )


class TtsEngine:
    """Background speech worker. Queue holds at most one pending phrase."""

    def __init__(
        self,
        backend: str | TtsBackend = "log",
        *,
        rate: int = 175,
        volume: float = 1.0,
        enabled: bool = True,
        queue_maxsize: int = 1,
        model_path: str | None = None,
        speaker_sink_match: str = "USB_PnP_Audio_Device",
        length_scale: float = 0.90,
    ) -> None:
        self.enabled = enabled
        if isinstance(backend, str):
            self._backend: TtsBackend = create_backend(
                backend,
                rate=rate,
                volume=volume,
                model_path=model_path,
                speaker_sink_match=speaker_sink_match,
                length_scale=length_scale,
            )
            self.backend_name = backend.strip().lower()
        else:
            self._backend = backend
            self.backend_name = type(backend).__name__

        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=max(1, queue_maxsize))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._spoken_count = 0
        self._dropped_count = 0
        self._is_speaking = False
        self._last_error: str | None = None
        self._lock = threading.Lock()

        if self.enabled:
            self._thread = threading.Thread(
                target=self._worker,
                name="tts-worker",
                daemon=True,
            )
            self._thread.start()

    @property
    def spoken_count(self) -> int:
        with self._lock:
            return self._spoken_count

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_count

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._is_speaking

    @property
    def is_busy(self) -> bool:
        with self._lock:
            speaking = self._is_speaking
        return speaking or not self._queue.empty()

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                self._queue.task_done()
                break
            try:
                with self._lock:
                    self._is_speaking = True
                    self._last_error = None
                self._backend.speak(item)
                with self._lock:
                    self._spoken_count += 1
            except Exception as exc:  # noqa: BLE001 — keep loop alive
                with self._lock:
                    self._last_error = str(exc)
                print(f"TTS error: {exc}", flush=True)
            finally:
                with self._lock:
                    self._is_speaking = False
                self._queue.task_done()

    def speak(self, phrase: str) -> bool:
        """Enqueue a phrase non-blocking. Returns True if queued, False if dropped/disabled."""
        if not self.enabled:
            return False
        text = (phrase or "").strip()
        if not text:
            return False

        # maxsize 1: drop stale pending phrase, keep newest
        try:
            self._queue.put_nowait(text)
            return True
        except queue.Full:
            try:
                _ = self._queue.get_nowait()
                self._queue.task_done()
                with self._lock:
                    self._dropped_count += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(text)
                return True
            except queue.Full:
                with self._lock:
                    self._dropped_count += 1
                return False

    def close(self, timeout: float = 2.0) -> None:
        if not self.enabled:
            try:
                self._backend.close()
            except Exception:
                pass
            return

        self._stop.set()
        # Unblock worker if waiting
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            try:
                _ = self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        try:
            self._backend.close()
        except Exception:
            pass

    def __enter__(self) -> TtsEngine:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
