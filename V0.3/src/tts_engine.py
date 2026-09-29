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
import threading
import time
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


def create_backend(
    name: str,
    *,
    rate: int = 175,
    volume: float = 1.0,
) -> TtsBackend:
    normalized = (name or "log").strip().lower()
    if normalized == "log":
        return LogBackend()
    if normalized == "pyttsx3":
        return Pyttsx3Backend(rate=rate, volume=volume)
    raise ValueError(f"Unknown TTS backend: {name!r} (expected 'log' or 'pyttsx3')")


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
    ) -> None:
        self.enabled = enabled
        if isinstance(backend, str):
            self._backend: TtsBackend = create_backend(backend, rate=rate, volume=volume)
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
