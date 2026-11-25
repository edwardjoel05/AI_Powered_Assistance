"""Physical push-to-talk button behavior."""

from __future__ import annotations

import time

from src.physical_button import PhysicalButton


class FakeGpio:
    BOARD = "BOARD"
    OUT = "OUT"
    IN = "IN"
    HIGH = 1
    LOW = 0

    def __init__(self) -> None:
        self.pressed = False
        self.drive = 0
        self.cleaned = False

    def setwarnings(self, _enabled: bool) -> None:
        pass

    def setmode(self, _mode: str) -> None:
        pass

    def setup(self, pin: int, _mode: str, initial: int | None = None) -> None:
        if initial is not None:
            self.drive = initial

    def output(self, _pin: int, value: int) -> None:
        self.drive = value

    def input(self, _pin: int) -> int:
        return self.drive if self.pressed else 1

    def cleanup(self, _pins=None) -> None:
        self.cleaned = True


def _wait_for(button: PhysicalButton, action: str) -> None:
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        if action in button.actions():
            return
        time.sleep(0.005)
    raise AssertionError(f"button did not emit {action}")


def test_hold_button_emits_start_then_stop() -> None:
    gpio = FakeGpio()
    button = PhysicalButton(
        {"input_board_pin": 15, "drive_board_pin": 16, "debounce_ms": 10},
        gpio=gpio,
    )
    assert button.start()
    try:
        gpio.pressed = True
        _wait_for(button, "ptt_start")
        gpio.pressed = False
        _wait_for(button, "ptt_stop")
    finally:
        button.close()
    assert gpio.cleaned


def test_disabled_button_does_not_touch_gpio() -> None:
    gpio = FakeGpio()
    button = PhysicalButton({"enabled": False}, gpio=gpio)
    assert not button.start()
    assert button.actions() == []
    assert not gpio.cleaned
