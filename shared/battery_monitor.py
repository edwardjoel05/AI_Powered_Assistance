# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Battery status: sysfs power_supply, or INA219 pack voltage → estimated %."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BatteryStatus:
    percent: float | None
    voltage_v: float | None
    source: str  # power_supply | ina219 | none
    present: bool

    def hud_line(self) -> str | None:
        if not self.present and self.percent is None and self.voltage_v is None:
            return "Batt: n/a"
        if self.percent is not None and self.voltage_v is not None:
            return f"Batt: {self.percent:.0f}%  ({self.voltage_v:.2f} V)"
        if self.percent is not None:
            return f"Batt: {self.percent:.0f}%"
        if self.voltage_v is not None:
            return f"Batt: {self.voltage_v:.2f} V"
        return "Batt: n/a"


def voltage_to_percent(
    voltage_v: float,
    empty_v: float = 9.6,
    full_v: float = 12.6,
) -> float:
    """Rough pack SOC from open/loaded bus voltage (3S LiPo defaults)."""
    if full_v <= empty_v:
        return 0.0
    pct = (voltage_v - empty_v) / (full_v - empty_v) * 100.0
    return max(0.0, min(100.0, pct))


class BatteryMonitor:
    """
    Discovery order:
      1) /sys/class/power_supply/*/capacity
      2) INA219 on I2C (default bus 7 addr 0x41) pack bus voltage → %
    Pure GPIO cannot report % without an ADC/fuel-gauge.
    """

    def __init__(
        self,
        min_interval_s: float = 1.0,
        i2c_bus: int = 7,
        i2c_addr: int = 0x41,
        empty_v: float = 9.6,
        full_v: float = 12.6,
        enabled: bool = True,
    ) -> None:
        self.min_interval_s = min_interval_s
        self.i2c_bus = i2c_bus
        self.i2c_addr = i2c_addr
        self.empty_v = empty_v
        self.full_v = full_v
        self.enabled = enabled
        self._last_t = 0.0
        self._last = BatteryStatus(None, None, "none", False)

    def sample(self, force: bool = False) -> BatteryStatus:
        if not self.enabled:
            return BatteryStatus(None, None, "none", False)
        now = time.perf_counter()
        if not force and (now - self._last_t) < self.min_interval_s:
            return self._last

        status = self._from_power_supply()
        if status is None:
            status = self._from_ina219()
        if status is None:
            status = BatteryStatus(None, None, "none", False)

        self._last = status
        self._last_t = now
        return status

    def _from_power_supply(self) -> BatteryStatus | None:
        base = Path("/sys/class/power_supply")
        if not base.is_dir():
            return None
        for entry in sorted(base.iterdir()):
            type_path = entry / "type"
            try:
                ptype = type_path.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if ptype not in ("Battery", "UPS"):
                continue
            percent = None
            voltage = None
            present = True
            try:
                if (entry / "present").is_file():
                    present = (entry / "present").read_text(encoding="utf-8").strip() == "1"
                if (entry / "capacity").is_file():
                    percent = float((entry / "capacity").read_text(encoding="utf-8").strip())
                if (entry / "voltage_now").is_file():
                    # microvolts
                    voltage = float((entry / "voltage_now").read_text(encoding="utf-8").strip()) / 1e6
            except (OSError, ValueError):
                continue
            if percent is None and voltage is None:
                continue
            return BatteryStatus(percent, voltage, "power_supply", present)
        return None

    def _from_ina219(self) -> BatteryStatus | None:
        """Read INA219 bus voltage register (reg 2), big-endian, LSB 4 mV."""
        try:
            out = subprocess.check_output(
                [
                    "i2cget",
                    "-y",
                    str(self.i2c_bus),
                    hex(self.i2c_addr),
                    "0x02",
                    "w",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            ).strip()
            le = int(out, 16)
            be = ((le & 0xFF) << 8) | ((le >> 8) & 0xFF)
            bus_mv = (be >> 3) * 4
            if bus_mv < 1000:  # <1V = nothing useful
                return None
            voltage = bus_mv / 1000.0
            percent = voltage_to_percent(voltage, self.empty_v, self.full_v)
            return BatteryStatus(percent, voltage, "ina219", True)
        except (subprocess.SubprocessError, ValueError, FileNotFoundError, OSError):
            return None
