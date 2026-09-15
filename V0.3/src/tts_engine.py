# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Non-blocking TTS with interrupt support for hazard cues.

Backends:
  - log: print phrases to stdout (CI / Mac headless)
  - pyttsx3: offline system TTS (macOS NSSpeech, Linux espeak-ng)
  - system: interruptible espeak-ng / say subprocess (preferred on Jetson USB speaker)
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
import time
from typing import Any, Protocol


class TtsBackend(Protocol):
    def speak(self, phrase: str) -> None: ...

    def interrupt(self) -> None: ...

    def close(self) -> None: ...


class LogBackend:
    """Write phrases to stdout; no audio device required."""

    def __init__(self, prefix: str = "CUE:") -> None:
        self.prefix = prefix

    def speak(self, phrase: str) -> None:
        print(f"{self.prefix} {phrase}", flush=True)

    def interrupt(self) -> None:
        return None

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

    def interrupt(self) -> None:
        with self._lock:
            try:
                self._engine.stop()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            try:
                self._engine.stop()
            except Exception:
                pass


class SystemBackend:
    """Interruptible espeak-ng / say via stdin (USB speaker via ALSA/Pulse)."""

    def __init__(self, speaker_device: str | None = None) -> None:
        self.executable = (
            shutil.which("espeak-ng") or shutil.which("espeak") or shutil.which("say")
        )
        if not self.executable:
            raise RuntimeError(
                "Install espeak-ng for system TTS, or use --tts-backend log"
            )
        if speaker_device:
            os.environ.setdefault("AUDIODEV", speaker_device)
            os.environ.setdefault("PULSE_SINK", speaker_device)
        self._process: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

    def speak(self, phrase: str) -> None:
        with self._lock:
            self._cancel_locked()
            self._process = subprocess.Popen(
                [self.executable],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            process = self._process
        try:
            process.communicate(phrase.encode(), timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()

    def interrupt(self) -> None:
        with self._lock:
            self._cancel_locked()

    def _cancel_locked(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
        self._process = None

    def close(self) -> None:
        with self._lock:
            self._cancel_locked()


def create_backend(
    name: str,
    *,
    rate: int = 175,
    volume: float = 1.0,
    speaker_device: str | None = None,
) -> TtsBackend:
    normalized = (name or "log").strip().lower()
    if speaker_device:
        os.environ.setdefault("AUDIODEV", speaker_device)
        os.environ.setdefault("PULSE_SINK", speaker_device)
    if normalized == "log":
        return LogBackend()
    if normalized == "pyttsx3":
        return Pyttsx3Backend(rate=rate, volume=volume)
    if normalized == "system":
        return SystemBackend(speaker_device=speaker_device)
    raise ValueError(
        f"Unknown TTS backend: {name!r} (expected 'log', 'pyttsx3', or 'system')"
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
        speaker_device: str | None = None,
    ) -> None:
        self.enabled = enabled
        if isinstance(backend, str):
            self._backend: TtsBackend = create_backend(
                backend,
                rate=rate,
                volume=volume,
                speaker_device=speaker_device,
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
        self._lock = threading.Lock()
        self._generation = 0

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
                self._backend.speak(item)
                with self._lock:
                    self._spoken_count += 1
            except Exception as exc:  # noqa: BLE001 — keep loop alive
                print(f"TTS error: {exc}", flush=True)
            finally:
                self._queue.task_done()

    def speak(self, phrase: str, interrupt: bool = False) -> bool:
        """Enqueue a phrase non-blocking. Returns True if queued."""
        if not self.enabled:
            return False
        text = (phrase or "").strip()
        if not text:
            return False
        if interrupt:
            self.interrupt()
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

    def interrupt(self) -> None:
        with self._lock:
            self._generation += 1
        try:
            while True:
                self._queue.get_nowait()
                self._queue.task_done()
                with self._lock:
                    self._dropped_count += 1
        except queue.Empty:
            pass
        try:
            self._backend.interrupt()
        except Exception:
            pass

    def close(self, timeout: float = 2.0) -> None:
        if not self.enabled:
            try:
                self._backend.close()
            except Exception:
                pass
            return

        self._stop.set()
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
