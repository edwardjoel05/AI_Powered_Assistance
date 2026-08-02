# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

# harness-round-12 / pause-quit-shutdown-power-hud
"""Fullscreen display with HUD + pause / power / desktop / shutdown controls."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class UiAction:
    quit: bool = False  # exit app → desktop
    shutdown: bool = False  # power off the machine
    toggle_pause: bool = False
    toggle_power: bool = False


class DisplayWindow:
    def __init__(
        self,
        window_name: str = "AI Powered Assistance",
        fullscreen: bool = True,
        show_fps: bool = True,
        power_mode: str = "full",  # full | low
    ) -> None:
        self.window_name = window_name
        self.fullscreen = fullscreen
        self.show_fps = show_fps
        self._opened = False
        self._paused = False
        self._power_mode = "low" if str(power_mode).lower() == "low" else "full"
        self._pending = UiAction()
        self._btn_pause = (0, 0, 0, 0)
        self._btn_power = (0, 0, 0, 0)
        self._btn_quit = (0, 0, 0, 0)
        self._btn_shutdown = (0, 0, 0, 0)
        self._frame_h = 720
        self._frame_w = 1280
        self._shutdown_armed_until = 0.0

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def power_mode(self) -> str:
        return self._power_mode

    def set_paused(self, value: bool) -> None:
        self._paused = value

    def toggle_pause(self) -> None:
        self._paused = not self._paused

    def set_power_mode(self, mode: str) -> None:
        self._power_mode = "low" if str(mode).lower() == "low" else "full"

    def toggle_power(self) -> None:
        self._power_mode = "low" if self._power_mode == "full" else "full"

    def open(self) -> None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        if self.fullscreen:
            cv2.setWindowProperty(
                self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
            )
        cv2.setMouseCallback(self.window_name, self._on_mouse)
        self._opened = True

    def _on_mouse(self, event: int, x: int, y: int, flags: int, userdata) -> None:
        if event != cv2.EVENT_LBUTTONUP:
            return
        if self._hit(self._btn_pause, x, y):
            self._pending.toggle_pause = True
        elif self._hit(self._btn_power, x, y):
            self._pending.toggle_power = True
        elif self._hit(self._btn_quit, x, y):
            self._pending.quit = True
        elif self._hit(self._btn_shutdown, x, y):
            self._pending.shutdown = True

    @staticmethod
    def _hit(box: tuple[int, int, int, int], x: int, y: int) -> bool:
        x1, y1, x2, y2 = box
        return x1 <= x <= x2 and y1 <= y <= y2

    def show(
        self,
        frame: np.ndarray,
        fps: float | None = None,
        inference_ms: float | None = None,
        detection_count: int = 0,
        nearest_text: str | None = None,
        depth_ms: float | None = None,
        status_text: str | None = None,
        telemetry_lines: list[str] | None = None,
        battery_line: str | None = None,
    ) -> UiAction:
        if not self._opened:
            raise RuntimeError("DisplayWindow is not open. Call open() first.")

        import time

        display_frame = frame.copy()
        h, w = display_frame.shape[:2]
        self._frame_h, self._frame_w = h, w

        mode_label = "FULL" if self._power_mode == "full" else "LOW"
        hud_lines: list[str] = []
        if self.show_fps and fps is not None:
            hud_lines.append(f"FPS: {fps:.1f}")
        if inference_ms is not None:
            hud_lines.append(f"YOLO: {inference_ms:.0f} ms")
        if depth_ms is not None:
            hud_lines.append(f"Depth: {depth_ms:.0f} ms")
        hud_lines.append(f"Detections: {detection_count}")
        hud_lines.append(f"Mode: {mode_label}")
        if battery_line:
            hud_lines.append(battery_line)
        if telemetry_lines:
            hud_lines.extend(telemetry_lines)
        if nearest_text:
            hud_lines.append(nearest_text)
        if status_text:
            hud_lines.append(status_text)
        elif self._paused:
            hud_lines.append("PAUSED")

        y = 28
        for line in hud_lines:
            color = (255, 255, 255)
            if line.startswith("Temp:"):
                color = (80, 220, 255)
            elif line.startswith("Power:") and "W" in line:
                color = (80, 255, 160)
            elif line.startswith("Batt:"):
                color = (80, 200, 255)
                # red-ish when low
                if "%" in line:
                    try:
                        pct = float(line.split("%")[0].split()[-1])
                        if pct <= 20:
                            color = (60, 60, 255)
                        elif pct <= 40:
                            color = (60, 180, 255)
                    except ValueError:
                        pass
            cv2.putText(
                display_frame, line, (14, y), FONT, 0.62, (0, 0, 0), 4, lineType=cv2.LINE_AA
            )
            cv2.putText(
                display_frame, line, (14, y), FONT, 0.62, color, 2, lineType=cv2.LINE_AA
            )
            y += 24

        # Bottom bar — 4 buttons
        bar_h = 58
        cv2.rectangle(display_frame, (0, h - bar_h), (w, h), (20, 20, 20), -1)
        help_txt = "SPACE pause  L mode  Q desktop  S shutdown(2x)  or tap"
        cv2.putText(
            display_frame,
            help_txt,
            (12, h - bar_h + 18),
            FONT,
            0.45,
            (200, 200, 200),
            1,
            lineType=cv2.LINE_AA,
        )

        btn_h, gap = 34, 8
        by1 = h - bar_h + 20
        by2 = by1 + btn_h
        # Fit 4 buttons on the right
        btn_w = min(128, max(96, (w - 40) // 4 - gap))
        x = w - 12
        boxes = []
        for _ in range(4):
            x2 = x
            x1 = x2 - btn_w
            boxes.append((x1, by1, x2, by2))
            x = x1 - gap
        # order right→left: SHUTDOWN, DESKTOP, POWER, PAUSE
        self._btn_shutdown, self._btn_quit, self._btn_power, self._btn_pause = boxes

        now = time.time()
        armed = now < self._shutdown_armed_until
        pause_label = "RESUME" if self._paused else "PAUSE"
        power_btn = "→ FULL" if self._power_mode == "low" else "→ LOW"
        power_color = (40, 160, 80) if self._power_mode == "full" else (30, 140, 200)
        shut_label = "CONFIRM" if armed else "SHUTDOWN"
        shut_color = (0, 0, 220) if armed else (40, 40, 180)

        self._draw_button(display_frame, self._btn_pause, pause_label, (40, 120, 220))
        self._draw_button(display_frame, self._btn_power, power_btn, power_color)
        self._draw_button(display_frame, self._btn_quit, "DESKTOP", (90, 90, 90))
        self._draw_button(display_frame, self._btn_shutdown, shut_label, shut_color)

        if self._paused:
            cv2.putText(
                display_frame,
                "PAUSED",
                (w // 2 - 80, h // 2),
                FONT,
                1.4,
                (0, 200, 255),
                3,
                lineType=cv2.LINE_AA,
            )
        if armed:
            cv2.putText(
                display_frame,
                "Tap SHUTDOWN again to power off",
                (w // 2 - 220, h // 2 + 40),
                FONT,
                0.7,
                (60, 60, 255),
                2,
                lineType=cv2.LINE_AA,
            )

        cv2.imshow(self.window_name, display_frame)
        key = cv2.waitKey(1) & 0xFF

        action = UiAction(
            quit=self._pending.quit,
            shutdown=self._pending.shutdown,
            toggle_pause=self._pending.toggle_pause,
            toggle_power=self._pending.toggle_power,
        )
        self._pending = UiAction()

        if key in (ord("q"), ord("Q"), 27):
            action.quit = True
        if key in (ord(" "), ord("p"), ord("P")):
            action.toggle_pause = True
        if key in (ord("l"), ord("L"), ord("m"), ord("M")):
            action.toggle_power = True
        if key in (ord("s"), ord("S")):
            action.shutdown = True

        if action.toggle_pause:
            self.toggle_pause()
        if action.toggle_power:
            self.toggle_power()

        # Two-tap shutdown arming (3s window)
        if action.shutdown:
            if now < self._shutdown_armed_until:
                # confirmed
                pass
            else:
                self._shutdown_armed_until = now + 3.0
                action.shutdown = False  # first tap only arms
        return action

    @staticmethod
    def _draw_button(
        frame: np.ndarray,
        box: tuple[int, int, int, int],
        label: str,
        color: tuple[int, int, int],
    ) -> None:
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
        scale = 0.5 if len(label) > 7 else 0.55
        (tw, th), _ = cv2.getTextSize(label, FONT, scale, 2)
        tx = x1 + max(0, (x2 - x1 - tw) // 2)
        ty = y1 + (y2 - y1 + th) // 2
        cv2.putText(frame, label, (tx, ty), FONT, scale, (255, 255, 255), 2, lineType=cv2.LINE_AA)

    def close(self) -> None:
        if self._opened:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass
            self._opened = False
