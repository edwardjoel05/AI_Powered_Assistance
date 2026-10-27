"""Speech output: one background worker, sentences play in order, interruptible.

Backends: macOS `say`, Linux `espeak-ng` (already used by V0.2 on the Jetson), or
`log` (print only). Each sentence is a separate process so `stop()` can cut speech
off immediately, e.g. when the user says "stop" or presses the button again.
"""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import sys
import threading
from typing import Callable

log = logging.getLogger(__name__)


def pick_backend(name: str) -> str:
    if name != "auto":
        return name
    if sys.platform == "darwin" and shutil.which("say"):
        return "say"
    if shutil.which("espeak-ng"):
        return "espeak"
    return "log"


def speech_command(backend: str, text: str, rate_wpm: int) -> list[str] | None:
    if backend == "say":
        return ["say", "-r", str(rate_wpm), text]
    if backend == "espeak":
        return ["espeak-ng", "-s", str(rate_wpm), text]
    return None


class Speaker:
    def __init__(self, backend: str = "auto", rate_wpm: int = 200,
                 printer: Callable[[str], None] = print) -> None:
        self.backend = pick_backend(backend)
        self.rate_wpm = rate_wpm
        self._print = printer
        self._q: queue.Queue[str | None] = queue.Queue()
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._generation = 0  # bumped by stop(); stale queued sentences are skipped
        self._thread = threading.Thread(target=self._worker, name="tts", daemon=True)
        self._thread.start()

    def say(self, text: str) -> None:
        if text:
            # Printed now, not when it starts playing: otherwise the 2nd sentence of an answer
            # showed up after the next "Press Enter" prompt and looked like a second answer.
            self._print(f"Device: {text}")
            self._q.put(f"{self._generation}\x00{text}")

    def stop(self) -> None:
        """Drop everything queued and cut off the sentence being spoken."""
        with self._lock:
            self._generation += 1
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()

    def wait(self) -> None:
        self._q.join()

    def close(self) -> None:
        self.stop()
        self._q.put(None)

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                gen, text = item.split("\x00", 1)
                if int(gen) != self._generation:
                    continue
                cmd = speech_command(self.backend, text, self.rate_wpm)
                if cmd is None:
                    continue
                try:
                    with self._lock:
                        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                                      stderr=subprocess.DEVNULL)
                    self._proc.wait()
                except OSError as e:
                    log.error("speech failed (%s); falling back to text only", e)
                    self.backend = "log"
            finally:
                self._q.task_done()
