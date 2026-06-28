"""Fullscreen display output for DisplayPort-connected monitor."""

from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


class DisplayWindow:
    """Manage an OpenCV display window for live annotated frames."""

    def __init__(
        self,
        window_name: str = "AI Powered Assistance V0.1",
        fullscreen: bool = True,
        show_fps: bool = True,
    ) -> None:
        self.window_name = window_name
        self.fullscreen = fullscreen
        self.show_fps = show_fps
        self._opened = False

    def open(self) -> None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        if self.fullscreen:
            cv2.setWindowProperty(
                self.window_name,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN,
            )
        self._opened = True

    def show(
        self,
        frame: np.ndarray,
        fps: float | None = None,
        inference_ms: float | None = None,
        detection_count: int = 0,
    ) -> int:
        if not self._opened:
            raise RuntimeError("DisplayWindow is not open. Call open() first.")

        display_frame = frame
        if self.show_fps:
            display_frame = frame.copy()
            hud_lines = []
            if fps is not None:
                hud_lines.append(f"FPS: {fps:.1f}")
            if inference_ms is not None:
                hud_lines.append(f"Inference: {inference_ms:.1f} ms")
            hud_lines.append(f"Detections: {detection_count}")

            y = 24
            for line in hud_lines:
                cv2.putText(
                    display_frame,
                    line,
                    (12, y),
                    FONT,
                    0.6,
                    (255, 255, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )
                y += 24

        cv2.imshow(self.window_name, display_frame)
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        if self._opened:
            cv2.destroyWindow(self.window_name)
            self._opened = False