# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Lightweight Jetson thermal + power telemetry via sysfs (no tegrastats spawn)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TelemetrySample:
    cpu_c: float | None = None
    gpu_c: float | None = None
    tj_c: float | None = None
    power_w: float | None = None  # VDD_IN board input
    cpu_gpu_w: float | None = None
    soc_w: float | None = None

    def hud_lines(self) -> list[str]:
        lines: list[str] = []
        temps = []
        if self.cpu_c is not None:
            temps.append(f"CPU {self.cpu_c:.0f}C")
        if self.gpu_c is not None:
            temps.append(f"GPU {self.gpu_c:.0f}C")
        if self.tj_c is not None:
            temps.append(f"Tj {self.tj_c:.0f}C")
        if temps:
            lines.append("Temp: " + "  ".join(temps))
        if self.power_w is not None:
            extras = []
            if self.cpu_gpu_w is not None:
                extras.append(f"CV {self.cpu_gpu_w:.1f}W")
            if self.soc_w is not None:
                extras.append(f"SOC {self.soc_w:.1f}W")
            tail = f"  ({', '.join(extras)})" if extras else ""
            lines.append(f"Power: {self.power_w:.1f} W{tail}")
        return lines


class JetsonTelemetry:
    """Cached reader for thermal zones + INA3221 rails."""

    def __init__(self, min_interval_s: float = 0.5) -> None:
        self.min_interval_s = min_interval_s
        self._last_t = 0.0
        self._last = TelemetrySample()
        self._thermal = self._map_thermals()
        self._hwmon = self._find_ina3221()

    @staticmethod
    def _map_thermals() -> dict[str, Path]:
        out: dict[str, Path] = {}
        base = Path("/sys/class/thermal")
        if not base.is_dir():
            return out
        for zone in sorted(base.glob("thermal_zone*")):
            try:
                ztype = (zone / "type").read_text(encoding="utf-8").strip()
            except OSError:
                continue
            out[ztype] = zone / "temp"
        return out

    @staticmethod
    def _find_ina3221() -> Path | None:
        hw = Path("/sys/class/hwmon")
        if not hw.is_dir():
            return None
        for mon in sorted(hw.glob("hwmon*")):
            try:
                name = (mon / "name").read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if name == "ina3221":
                return mon
        return None

    @staticmethod
    def _read_temp_c(path: Path | None) -> float | None:
        if path is None:
            return None
        try:
            raw = int(path.read_text(encoding="utf-8").strip())
            # values are millidegrees C
            return raw / 1000.0
        except (OSError, ValueError):
            return None

    def _rail_watts(self, mon: Path, channel: int) -> float | None:
        try:
            mv = int((mon / f"in{channel}_input").read_text(encoding="utf-8").strip())
            ma = int((mon / f"curr{channel}_input").read_text(encoding="utf-8").strip())
            return (mv * ma) / 1_000_000.0
        except (OSError, ValueError):
            return None

    def sample(self, force: bool = False) -> TelemetrySample:
        now = time.perf_counter()
        if not force and (now - self._last_t) < self.min_interval_s:
            return self._last

        cpu = self._read_temp_c(self._thermal.get("cpu-thermal"))
        gpu = self._read_temp_c(self._thermal.get("gpu-thermal"))
        tj = self._read_temp_c(self._thermal.get("tj-thermal"))

        power_w = cpu_gpu_w = soc_w = None
        if self._hwmon is not None:
            # ch1 VDD_IN, ch2 VDD_CPU_GPU_CV, ch3 VDD_SOC on Orin Nano
            power_w = self._rail_watts(self._hwmon, 1)
            cpu_gpu_w = self._rail_watts(self._hwmon, 2)
            soc_w = self._rail_watts(self._hwmon, 3)

        self._last = TelemetrySample(
            cpu_c=cpu,
            gpu_c=gpu,
            tj_c=tj,
            power_w=power_w,
            cpu_gpu_w=cpu_gpu_w,
            soc_w=soc_w,
        )
        self._last_t = now
        return self._last
