"""Hardware the user can control by voice: volume, battery, power.

Linux/Jetson: ALSA `amixer` for volume, shared/battery_monitor.py (INA219 or sysfs)
for battery, systemctl for power. macOS: osascript and pmset, for development.
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Protocol

from .config import REPO_DIR

log = logging.getLogger(__name__)


class Hardware(Protocol):
    def get_volume(self) -> int | None: ...
    def set_volume(self, percent: int) -> int | None: ...
    def set_muted(self, muted: bool) -> None: ...
    def battery_percent(self) -> float | None: ...
    def power(self, action: str) -> str: ...  # "shutdown" | "reboot"


def _run(cmd: list[str], timeout: float = 3.0) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              check=True).stdout
    except (OSError, subprocess.SubprocessError) as e:
        log.debug("command failed %s: %s", cmd, e)
        return None


def parse_amixer_percent(output: str) -> int | None:
    m = re.search(r"\[(\d{1,3})%\]", output or "")
    return int(m.group(1)) if m else None


def parse_pmset_percent(output: str) -> float | None:
    m = re.search(r"(\d{1,3})%", output or "")
    return float(m.group(1)) if m else None


@dataclass
class SystemHardware:
    allow_power_commands: bool = False
    alsa_control: str = "Master"
    platform: str = sys.platform

    def __post_init__(self) -> None:
        self._battery = None
        if self.platform.startswith("linux"):
            try:
                if str(REPO_DIR) not in sys.path:
                    sys.path.insert(0, str(REPO_DIR))
                from shared.battery_monitor import BatteryMonitor  # team's INA219 reader

                self._battery = BatteryMonitor(min_interval_s=0.0)
            except Exception as e:  # pragma: no cover - depends on the device
                log.warning("battery monitor unavailable: %s", e)

    # ---- volume ----
    def get_volume(self) -> int | None:
        if self.platform == "darwin":
            out = _run(["osascript", "-e", "output volume of (get volume settings)"])
            return int(out.strip()) if out and out.strip().isdigit() else None
        return parse_amixer_percent(_run(["amixer", "sget", self.alsa_control]) or "")

    def set_volume(self, percent: int) -> int | None:
        percent = max(0, min(100, int(percent)))
        if self.platform == "darwin":
            _run(["osascript", "-e", f"set volume output volume {percent}"])
        else:
            _run(["amixer", "-q", "sset", self.alsa_control, f"{percent}%", "unmute"])
        return self.get_volume()

    def set_muted(self, muted: bool) -> None:
        if self.platform == "darwin":
            _run(["osascript", "-e", f"set volume output muted {'true' if muted else 'false'}"])
        else:
            _run(["amixer", "-q", "sset", self.alsa_control, "mute" if muted else "unmute"])

    # ---- battery ----
    def battery_percent(self) -> float | None:
        if self.platform == "darwin":
            return parse_pmset_percent(_run(["pmset", "-g", "batt"]) or "")
        if self._battery is None:
            return None
        return self._battery.sample(force=True).percent

    # ---- power ----
    def power(self, action: str) -> str:
        if action not in ("shutdown", "reboot"):
            raise ValueError(action)
        if not self.allow_power_commands:
            log.warning("power command %s ignored (hardware.allow_power_commands is false)", action)
            return "disabled"
        if self.platform == "darwin":
            log.warning("power command %s not run on a Mac", action)
            return "disabled"
        cmd = ["sudo", "-n", "systemctl", "poweroff" if action == "shutdown" else "reboot"]
        try:
            subprocess.Popen(cmd)  # don't wait: the process is about to die
            return "ok"
        except OSError as e:
            log.error("power command failed: %s", e)
            return "failed"


@dataclass
class FakeHardware:
    """In-memory hardware for tests and the `text` mode on machines without audio."""

    volume: int = 60
    muted: bool = False
    battery: float | None = 82.0
    power_calls: list[str] | None = None
    allow_power_commands: bool = False

    def get_volume(self) -> int | None:
        return self.volume

    def set_volume(self, percent: int) -> int | None:
        self.volume = max(0, min(100, int(percent)))
        self.muted = False
        return self.volume

    def set_muted(self, muted: bool) -> None:
        self.muted = muted

    def battery_percent(self) -> float | None:
        return self.battery

    def power(self, action: str) -> str:
        if self.power_calls is None:
            self.power_calls = []
        self.power_calls.append(action)
        return "ok" if self.allow_power_commands else "disabled"
