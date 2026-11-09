"""Microphone recording and the push-to-talk trigger.

Trigger kinds:
  keyboard  Enter to start, Enter to stop (Mac / development)
  gpio      hold a button wired to the Jetson 40-pin header (needs Jetson.GPIO)
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class Recorder:
    """Records 16 kHz mono int16 audio between start() and stop()."""

    def __init__(self, sample_rate: int = 16000, max_seconds: float = 15.0) -> None:
        import sounddevice as sd  # needs PortAudio (brew install portaudio / apt install libportaudio2)

        self._sd = sd
        self.sample_rate = sample_rate
        self.max_frames = int(max_seconds * sample_rate)
        self._chunks: list[np.ndarray] = []
        self._frames = 0
        self._stream = None
        self.full = threading.Event()  # set when max_seconds is reached

    def start(self) -> None:
        self._chunks, self._frames = [], 0
        self.full.clear()

        def callback(indata, n_frames, t, status):  # runs on the audio thread
            if self._frames >= self.max_frames:
                self.full.set()
                return
            self._chunks.append(indata.copy())
            self._frames += n_frames

        self._stream = self._sd.InputStream(samplerate=self.sample_rate, channels=1,
                                            dtype="int16", callback=callback)
        self._stream.start()

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if not self._chunks:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(self._chunks)[:, 0]


class Trigger(Protocol):
    def wait_press(self) -> bool: ...  # False = quit
    def wait_release(self, max_seconds: float, cancel: threading.Event) -> None: ...
    def close(self) -> None: ...


class KeyboardTrigger:
    def wait_press(self) -> bool:
        try:
            cmd = input("\nPress Enter and speak (q + Enter to quit): ").strip().lower()
        except EOFError:
            return False
        return cmd not in ("q", "quit", "exit")

    def wait_release(self, max_seconds: float, cancel: threading.Event) -> None:
        try:
            input("  Listening... press Enter when done.")
        except EOFError:
            pass

    def close(self) -> None:
        return None


class GpioTrigger:
    """Hold-to-talk button between a header pin and GND (active low, internal pull-up)
    or 3.3 V (active high). Debounced in software."""

    def __init__(self, pin: int, active_low: bool = True, debounce_s: float = 0.03) -> None:
        import Jetson.GPIO as GPIO  # type: ignore[import-not-found]

        self.GPIO = GPIO
        self.pin = pin
        self.pressed_level = GPIO.LOW if active_low else GPIO.HIGH
        self.debounce_s = debounce_s
        GPIO.setmode(GPIO.BOARD)
        # Jetson.GPIO ignores pull_up_down on most pins; use an external 10k pull-up if needed.
        GPIO.setup(pin, GPIO.IN)

    def _pressed(self) -> bool:
        return self.GPIO.input(self.pin) == self.pressed_level

    def _wait_level(self, pressed: bool, timeout: float | None, cancel: threading.Event | None) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        stable_since = None
        while True:
            if cancel is not None and cancel.is_set():
                return
            if deadline is not None and time.monotonic() > deadline:
                return
            if self._pressed() == pressed:
                stable_since = stable_since or time.monotonic()
                if time.monotonic() - stable_since >= self.debounce_s:
                    return
            else:
                stable_since = None
            time.sleep(0.005)

    def wait_press(self) -> bool:
        print("\nHold the button and speak.")
        self._wait_level(True, None, None)
        return True

    def wait_release(self, max_seconds: float, cancel: threading.Event) -> None:
        self._wait_level(False, max_seconds, cancel)

    def close(self) -> None:
        self.GPIO.cleanup(self.pin)


def create_trigger(kind: str, pin: int, active_low: bool) -> Trigger:
    if kind == "keyboard":
        return KeyboardTrigger()
    if kind == "gpio":
        return GpioTrigger(pin, active_low)
    raise ValueError(f"Unknown trigger {kind!r}")
