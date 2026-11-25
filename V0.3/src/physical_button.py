"""Debounced hold-to-talk input for the Jetson 40-pin header."""

from __future__ import annotations

import queue
import threading
import time
from typing import Any


class PhysicalButton:
    """Turn a physical momentary button into PTT start/stop actions.

    Production wiring (2026-11-16): the switch goes from BOARD pin 29 to GND
    (pin 30), with an external 1.5 kOhm pull-up from pin 29 to 3.3 V (pin 17).
    Pin 29 reads 1 when released and 0 when pressed.  Set drive_board_pin to
    null for this single-pin mode.

    Legacy mode (drive_board_pin set, e.g. 15/16): the drive pin is toggled and
    the input is pressed only when it follows both levels.
    """

    def __init__(self, config: dict[str, Any], gpio: Any | None = None) -> None:
        self.enabled = bool(config.get("enabled", True))
        self.input_pin = int(config.get("input_board_pin", 29))
        drive = config.get("drive_board_pin")
        self.drive_pin = int(drive) if drive else None
        self.debounce_s = max(0.005, float(config.get("debounce_ms", 40)) / 1000)
        self.poll_s = max(0.005, float(config.get("poll_ms", 10)) / 1000)
        self._gpio = gpio
        self._actions: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pressed = False
        self.error: str | None = None
        self.last_levels: tuple[int, int] | None = None

    @property
    def pressed(self) -> bool:
        """Return the current debounced physical-button state."""
        return self._pressed

    def start(self) -> bool:
        if not self.enabled:
            return False
        try:
            if self._gpio is None:
                import Jetson.GPIO as gpio

                self._gpio = gpio
            gpio = self._gpio
            gpio.setwarnings(False)
            gpio.setmode(gpio.BOARD)
            if self.drive_pin is not None:
                gpio.setup(self.drive_pin, gpio.OUT, initial=gpio.LOW)
            # External pull-up does the work; Jetson.GPIO pulls are ignored on Orin.
            gpio.setup(self.input_pin, gpio.IN)
            # Establish a known released state before accepting transitions.
            self._read_pressed()
        except Exception as exc:  # hardware must never stop the safety loop
            self.error = str(exc)
            self._safe_cleanup()
            return False

        self._thread = threading.Thread(
            target=self._run,
            name="physical-ptt-button",
            daemon=True,
        )
        self._thread.start()
        return True

    def _read_pressed(self) -> bool:
        high, low = self.read_levels()
        self.last_levels = (high, low)
        if self.drive_pin is None:
            return high == 0  # active low
        return high == 1 and low == 0

    def read_levels(self) -> tuple[int, int]:
        """Return input level while the drive pin is HIGH and then LOW."""
        gpio = self._gpio
        if self.drive_pin is None:
            level = int(gpio.input(self.input_pin))
            return level, level
        gpio.output(self.drive_pin, gpio.HIGH)
        time.sleep(0.0005)
        high = int(gpio.input(self.input_pin))
        gpio.output(self.drive_pin, gpio.LOW)
        time.sleep(0.0005)
        low = int(gpio.input(self.input_pin))
        return high, low

    def _run(self) -> None:
        stable = False
        candidate = stable
        candidate_since = time.monotonic()
        while not self._stop.is_set():
            try:
                reading = self._read_pressed()
            except Exception as exc:
                self.error = str(exc)
                self._pressed = False
                return
            now = time.monotonic()
            if reading != candidate:
                candidate = reading
                candidate_since = now
            elif candidate != stable and now - candidate_since >= self.debounce_s:
                stable = candidate
                self._pressed = stable
                self._actions.put("ptt_start" if stable else "ptt_stop")
            self._stop.wait(self.poll_s)

    def actions(self) -> list[str]:
        pending: list[str] = []
        while True:
            try:
                pending.append(self._actions.get_nowait())
            except queue.Empty:
                return pending

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._pressed = False
        self._safe_cleanup()

    def _safe_cleanup(self) -> None:
        if self._gpio is None:
            return
        pins = (self.input_pin,)
        if self.drive_pin is not None:
            pins = (self.input_pin, self.drive_pin)
            try:
                self._gpio.output(self.drive_pin, self._gpio.LOW)
            except Exception:
                pass
        try:
            self._gpio.cleanup(pins)
        except Exception:
            try:
                self._gpio.cleanup()
            except Exception:
                pass


def _monitor_main() -> int:
    """Short standalone hardware check used during Jetson setup."""
    button = PhysicalButton({"enabled": True})
    if not button.start():
        print(f"PHYSICAL BUTTON ERROR: {button.error}", flush=True)
        return 1
    print("WATCHING PHYSICAL BUTTON NOW", flush=True)
    try:
        deadline = time.monotonic() + 60
        last_levels: tuple[int, int] | None = None
        while time.monotonic() < deadline:
            levels = button.last_levels
            if levels != last_levels:
                print(f"RAW LEVELS high-drive/low-drive={levels}", flush=True)
                last_levels = levels
            for action in button.actions():
                print(
                    "PHYSICAL BUTTON PRESSED"
                    if action == "ptt_start"
                    else "PHYSICAL BUTTON RELEASED",
                    flush=True,
                )
            time.sleep(0.01)
    finally:
        button.close()
    print("WATCH ENDED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_monitor_main())
