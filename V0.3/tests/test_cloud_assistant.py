"""Tests for cloud push-to-talk failure isolation and helpers."""

from __future__ import annotations

from src.cloud_assistant import CloudAssistant, _select_pulse_sink


def test_disabled_cloud_assistant_is_inert() -> None:
    assistant = CloudAssistant({"enabled": False})
    assistant.start()
    assert assistant.status().state == "DISABLED"


def test_missing_api_key_does_not_raise(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assistant = CloudAssistant({"enabled": True, "api_key_env": "GEMINI_API_KEY"})
    assistant.start()
    status = assistant.status()
    assert status.state == "NO API KEY"
    assert "cloud.env" in status.detail


def test_selects_stable_usb_speaker_sink() -> None:
    listing = """\
0 alsa_output.platform-sound.analog-stereo module-alsa-card.c s16le 2ch 44100Hz SUSPENDED
1 alsa_output.usb-Solid_State_USB_PnP_Audio_Device_123-00.analog-stereo module-alsa-card.c s16le 2ch 44100Hz SUSPENDED
"""
    selected = _select_pulse_sink(listing, "USB_PnP_Audio_Device")
    assert selected is not None
    assert selected.startswith("alsa_output.usb-")
