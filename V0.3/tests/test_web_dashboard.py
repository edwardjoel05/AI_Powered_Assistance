"""Tests for the Ethernet live dashboard and PTT actions."""

from __future__ import annotations

import json
import urllib.request

import numpy as np

from src.web_dashboard import WebDashboard


def test_web_dashboard_serves_frame_status_and_ptt() -> None:
    dashboard = WebDashboard(host="127.0.0.1", port=0, max_fps=30)
    dashboard.start()
    try:
        dashboard.update_status("READY", "gemini-test")
        with urllib.request.urlopen(dashboard.url + "status.json", timeout=2) as response:
            status = json.loads(response.read())
        assert status == {"state": "READY", "detail": "gemini-test"}

        dashboard.publish(np.zeros((48, 64, 3), dtype=np.uint8))
        with urllib.request.urlopen(dashboard.url + "stream.mjpg", timeout=3) as response:
            assert b"Content-Type: image/jpeg" in response.read(256)

        request = urllib.request.Request(
            dashboard.url + "ptt/start",
            method="POST",
            headers={"X-APA-Control": "1"},
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            assert response.status == 202
        assert dashboard.actions() == ["ptt_start"]
    finally:
        dashboard.stop()
