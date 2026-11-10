# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

# harness-round-12 / pause-quit-shutdown-power-hud
"""Fullscreen display with HUD + pause / power / desktop / shutdown controls."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def render_waveform_scope(
    samples: np.ndarray,
    width: int,
    height: int,
    *,
    title: str,
    status: str,
    color: tuple[int, int, int],
) -> np.ndarray:
    """Render one oscilloscope panel from signed 16-bit PCM samples."""
    width = max(240, int(width))
    height = max(180, int(height))
    panel = np.full((height, width, 3), (12, 18, 24), dtype=np.uint8)
    header_h = 72
    footer_h = 38
    plot_x1, plot_x2 = 16, width - 16
    plot_y1, plot_y2 = header_h, height - footer_h
    plot_h = max(1, plot_y2 - plot_y1)

    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (55, 70, 82), 1)
    cv2.putText(panel, title, (16, 28), FONT, 0.62, (235, 240, 245), 2, cv2.LINE_AA)
    status_color = (90, 240, 150) if status == "LIVE" else (80, 180, 255)
    cv2.putText(panel, status, (16, 54), FONT, 0.46, status_color, 1, cv2.LINE_AA)

    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = int(plot_x1 + fraction * (plot_x2 - plot_x1))
        y = int(plot_y1 + fraction * plot_h)
        cv2.line(panel, (x, plot_y1), (x, plot_y2), (32, 48, 58), 1)
        cv2.line(panel, (plot_x1, y), (plot_x2, y), (32, 48, 58), 1)
    center_y = (plot_y1 + plot_y2) // 2
    cv2.line(panel, (plot_x1, center_y), (plot_x2, center_y), (65, 88, 100), 1)

    values = np.asarray(samples, dtype=np.int16).reshape(-1)
    peak = 0.0
    rms = 0.0
    gain = 1.0
    if values.size:
        normalized = values.astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(normalized)))
        rms = float(np.sqrt(np.mean(normalized * normalized)))
        # Adaptive visual gain makes normal speech readable while retaining the
        # numeric level so quiet and loud signals remain distinguishable.
        gain = min(20.0, max(1.0, 0.85 / max(peak, 0.02)))
        point_count = max(2, plot_x2 - plot_x1)
        indices = np.linspace(0, normalized.size - 1, point_count).astype(np.int32)
        trace = np.clip(normalized[indices] * gain, -1.0, 1.0)
        points = np.column_stack(
            (
                np.arange(plot_x1, plot_x1 + point_count, dtype=np.int32),
                (center_y - trace * (plot_h * 0.45)).astype(np.int32),
            )
        )
        cv2.polylines(panel, [points], False, color, 2, cv2.LINE_AA)
    else:
        cv2.line(panel, (plot_x1, center_y), (plot_x2, center_y), color, 1)

    footer = f"PEAK {peak * 100:5.1f}%   RMS {rms * 100:5.1f}%   GAIN {gain:4.1f}x"
    cv2.putText(
        panel,
        footer,
        (16, height - 13),
        FONT,
        0.42,
        (175, 190, 200),
        1,
        cv2.LINE_AA,
    )
    return panel


def draw_physical_button_indicator(
    frame: np.ndarray,
    cloud_state: str,
) -> None:
    """Draw a prominent banner while the physical PTT button is held."""
    h, w = frame.shape[:2]
    banner_w = min(max(320, w // 2), max(320, w - 24))
    x1 = max(12, (w - banner_w) // 2)
    x2 = min(w - 12, x1 + banner_w)
    y1, y2 = 12, min(h - 12, 82)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (25, 25, 210), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

    title = "PHYSICAL BUTTON PRESSED"
    detail = (
        "RECORDING - RELEASE TO SEND"
        if cloud_state == "RECORDING"
        else f"ASSISTANT {cloud_state}"
    )
    for text, y, scale, thickness in (
        (title, y1 + 28, 0.68, 2),
        (detail, y1 + 55, 0.52, 1),
    ):
        (text_w, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
        text_x = x1 + max(8, (x2 - x1 - text_w) // 2)
        cv2.putText(
            frame,
            text,
            (text_x, y),
            FONT,
            scale,
            (255, 255, 255),
            thickness,
            lineType=cv2.LINE_AA,
        )


@dataclass
class UiAction:
    quit: bool = False  # exit app → desktop
    shutdown: bool = False  # power off the machine
    toggle_pause: bool = False
    toggle_power: bool = False
    ptt_start: bool = False
    ptt_stop: bool = False


class DisplayWindow:
    def __init__(
        self,
        window_name: str = "AI Powered Assistance",
        fullscreen: bool = True,
        show_fps: bool = True,
        power_mode: str = "full",  # full | low
        dashboard_enabled: bool = False,
        dashboard_width: int = 1920,
        dashboard_height: int = 1080,
        audio_panel_width: int = 480,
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
        self._btn_ptt = (0, 0, 0, 0)
        self._ptt_pressed = False
        self._frame_h = 720
        self._frame_w = 1280
        self._output_h = 720
        self._output_w = 1280
        self._window_image_h = 720
        self._window_image_w = 1280
        self.latest_frame: np.ndarray | None = None
        self._shutdown_armed_until = 0.0
        self.dashboard_enabled = dashboard_enabled
        self.dashboard_width = max(960, int(dashboard_width))
        self.dashboard_height = max(540, int(dashboard_height))
        self.audio_panel_width = max(320, int(audio_panel_width))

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
        # WINDOW_FULLSCREEN/WINDOW_NORMAL can scale the dashboard to the monitor.
        # OpenCV reports callback coordinates in displayed-window pixels, while
        # button boxes are expressed in dashboard-image pixels.
        if self._window_image_w > 0 and self._window_image_h > 0:
            x = int(round(x * self._output_w / self._window_image_w))
            y = int(round(y * self._output_h / self._window_image_h))
        if event == cv2.EVENT_LBUTTONDOWN and self._hit(self._btn_ptt, x, y):
            self._ptt_pressed = True
            self._pending.ptt_start = True
            return
        if event != cv2.EVENT_LBUTTONUP:
            return
        if self._ptt_pressed:
            self._ptt_pressed = False
            self._pending.ptt_stop = True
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
        mic_waveform: np.ndarray | None = None,
        speaker_waveform: np.ndarray | None = None,
        mic_status: str = "DISABLED",
        speaker_status: str = "DISABLED",
        cloud_state: str = "DISABLED",
        cloud_detail: str = "",
        physical_button_pressed: bool = False,
    ) -> UiAction:
        if not self._opened:
            raise RuntimeError("DisplayWindow is not open. Call open() first.")

        dashboard_active = self.dashboard_enabled
        camera_offset_x = 0
        camera_offset_y = 0
        camera_area_w = self.dashboard_width - self.audio_panel_width
        if dashboard_active:
            source_h, source_w = frame.shape[:2]
            scale = min(
                camera_area_w / max(1, source_w),
                self.dashboard_height / max(1, source_h),
            )
            camera_w = max(1, int(round(source_w * scale)))
            camera_h = max(1, int(round(source_h * scale)))
            display_frame = cv2.resize(frame, (camera_w, camera_h))
            camera_offset_x = (camera_area_w - camera_w) // 2
            camera_offset_y = (self.dashboard_height - camera_h) // 2
        else:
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
        hud_lines.append(f"Assistant: {cloud_state}")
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

        # Bottom bar — push-to-talk plus the existing controls.
        bar_h = 58
        cv2.rectangle(display_frame, (0, h - bar_h), (w, h), (20, 20, 20), -1)
        help_txt = "T talk  SPACE pause  L mode  Q desktop  S shutdown(2x)"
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
        # Fit five buttons on the bar.
        btn_w = min(128, max(82, (w - 52) // 5 - gap))
        x = w - 12
        boxes = []
        for _ in range(5):
            x2 = x
            x1 = x2 - btn_w
            boxes.append((x1, by1, x2, by2))
            x = x1 - gap
        # order right→left: SHUTDOWN, DESKTOP, POWER, PAUSE, PUSH-TO-TALK
        (
            self._btn_shutdown,
            self._btn_quit,
            self._btn_power,
            self._btn_pause,
            self._btn_ptt,
        ) = boxes

        now = time.time()
        armed = now < self._shutdown_armed_until
        pause_label = "RESUME" if self._paused else "PAUSE"
        power_btn = "→ FULL" if self._power_mode == "low" else "→ LOW"
        power_color = (40, 160, 80) if self._power_mode == "full" else (30, 140, 200)
        shut_label = "CONFIRM" if armed else "SHUTDOWN"
        shut_color = (0, 0, 220) if armed else (40, 40, 180)
        if cloud_state == "RECORDING":
            ptt_label, ptt_color = "RELEASE", (35, 35, 220)
        elif cloud_state == "READY":
            ptt_label, ptt_color = "HOLD TO ASK", (180, 100, 25)
        elif cloud_state in ("WAITING", "SPEAKING", "CONNECTING"):
            ptt_label, ptt_color = cloud_state, (120, 85, 30)
        else:
            ptt_label, ptt_color = "ASSISTANT OFF", (75, 75, 75)

        self._draw_button(display_frame, self._btn_ptt, ptt_label, ptt_color)
        self._draw_button(display_frame, self._btn_pause, pause_label, (40, 120, 220))
        self._draw_button(display_frame, self._btn_power, power_btn, power_color)
        self._draw_button(display_frame, self._btn_quit, "DESKTOP", (90, 90, 90))
        self._draw_button(display_frame, self._btn_shutdown, shut_label, shut_color)

        if physical_button_pressed:
            draw_physical_button_indicator(display_frame, cloud_state)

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

        output_frame = display_frame
        if dashboard_active:
            output_frame = np.full(
                (self.dashboard_height, self.dashboard_width, 3),
                (5, 8, 12),
                dtype=np.uint8,
            )
            output_frame[
                camera_offset_y : camera_offset_y + h,
                camera_offset_x : camera_offset_x + w,
            ] = display_frame
            panel_x = camera_area_w
            half_h = self.dashboard_height // 2
            mic_panel = render_waveform_scope(
                np.zeros(0, dtype=np.int16) if mic_waveform is None else mic_waveform,
                self.audio_panel_width,
                half_h,
                title="MICROPHONE INPUT",
                status=mic_status,
                color=(80, 240, 130),
            )
            speaker_panel = render_waveform_scope(
                np.zeros(0, dtype=np.int16)
                if speaker_waveform is None
                else speaker_waveform,
                self.audio_panel_width,
                self.dashboard_height - half_h,
                title="SPEAKER OUTPUT",
                status=speaker_status,
                color=(255, 190, 65),
            )
            output_frame[:half_h, panel_x:] = mic_panel
            output_frame[half_h:, panel_x:] = speaker_panel

            def _offset_box(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
                x1, y1, x2, y2 = box
                return (
                    x1 + camera_offset_x,
                    y1 + camera_offset_y,
                    x2 + camera_offset_x,
                    y2 + camera_offset_y,
                )

            self._btn_pause = _offset_box(self._btn_pause)
            self._btn_power = _offset_box(self._btn_power)
            self._btn_quit = _offset_box(self._btn_quit)
            self._btn_shutdown = _offset_box(self._btn_shutdown)
            self._btn_ptt = _offset_box(self._btn_ptt)

        self._output_h, self._output_w = output_frame.shape[:2]
        self.latest_frame = output_frame
        cv2.imshow(self.window_name, output_frame)
        try:
            _, _, window_w, window_h = cv2.getWindowImageRect(self.window_name)
            if window_w > 0 and window_h > 0:
                self._window_image_w = window_w
                self._window_image_h = window_h
        except cv2.error:
            self._window_image_w = self._output_w
            self._window_image_h = self._output_h
        key = cv2.waitKey(1) & 0xFF

        action = UiAction(
            quit=self._pending.quit,
            shutdown=self._pending.shutdown,
            toggle_pause=self._pending.toggle_pause,
            toggle_power=self._pending.toggle_power,
            ptt_start=self._pending.ptt_start,
            ptt_stop=self._pending.ptt_stop,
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
        if key in (ord("t"), ord("T")):
            if cloud_state == "RECORDING":
                action.ptt_stop = True
            else:
                action.ptt_start = True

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
