# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Jetson.GPIO push-to-talk. BOARD pin 18, active-low with pull-up.

When Jetson.GPIO is missing (Mac/dev), this becomes a no-op stub so the
headless loop still runs. Override the pin in config when the button is wired.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ButtonEvent:
    pressed: bool
    released: bool
    held: bool


class GpioButton:
    """Pollable PTT with debounce. BOARD numbering, default pin 18."""

    def __init__(
        self,
        board_pin: int = 18,
        active_low: bool = True,
        debounce_ms: int = 50,
        enabled: bool = True,
    ) -> None:
        self.board_pin = int(board_pin)
        self.active_low = bool(active_low)
        self.debounce_s = max(0.0, float(debounce_ms) / 1000.0)
        self.enabled = bool(enabled)
        self.available = False
        self._gpio: Any = None
        self._held = False
        self._stable = False
        self._last_change = 0.0
        self._last_raw = False
        if not self.enabled:
            return
        try:
            import Jetson.GPIO as gpio  # type: ignore[import-not-found]

            gpio.setwarnings(False)
            gpio.setmode(gpio.BOARD)
            pull = gpio.PUD_UP if self.active_low else gpio.PUD_DOWN
            gpio.setup(self.board_pin, gpio.IN, pull_up_down=pull)
            self._gpio = gpio
            self.available = True
            self._held = self._read_raw()
            self._stable = self._held
            self._last_raw = self._held
        except Exception as exc:  # noqa: BLE001
            print(f"GPIO stub (pin {self.board_pin} unavailable): {exc}", flush=True)
            self._gpio = None
            self.available = False

    def _read_raw(self) -> bool:
        if self._gpio is None:
            return False
        value = int(self._gpio.input(self.board_pin))
        if self.active_low:
            return value == 0
        return value == 1

    def poll(self, now: float | None = None) -> ButtonEvent:
        """Return edge events since the last poll. Safe on the stub."""
        t = time.monotonic() if now is None else now
        if not self.available or self._gpio is None:
            return ButtonEvent(pressed=False, released=False, held=False)
        raw = self._read_raw()
        if raw != self._last_raw:
            self._last_raw = raw
            self._last_change = t
        if (t - self._last_change) >= self.debounce_s and raw != self._stable:
            self._stable = raw
        pressed = self._stable and not self._held
        released = (not self._stable) and self._held
        self._held = self._stable
        return ButtonEvent(pressed=pressed, released=released, held=self._held)

    def close(self) -> None:
        if self._gpio is None:
            return
        try:
            self._gpio.cleanup(self.board_pin)
        except Exception:
            pass
        self._gpio = None
        self.available = False
