"""Tests for non-blocking PulseAudio waveform capture helpers."""

from __future__ import annotations

import numpy as np

from src.audio_scope import SampleRingBuffer, select_pulse_source
from src.display import render_waveform_scope


SOURCE_LISTING = """\
0 alsa_output.platform-sound.analog-stereo.monitor module-alsa-card.c s16le 2ch 44100Hz SUSPENDED
2 alsa_input.usb-DCMT_Technology_USB_Lavalier_Microphone_123-00.mono-fallback module-alsa-card.c s16le 1ch 44100Hz SUSPENDED
3 alsa_output.usb-Solid_State_USB_PnP_Audio_Device_456-00.analog-stereo.monitor module-alsa-card.c s16le 2ch 44100Hz SUSPENDED
4 alsa_input.usb-Solid_State_USB_PnP_Audio_Device_456-00.analog-stereo module-alsa-card.c s16le 2ch 44100Hz SUSPENDED
"""


def test_selects_stable_usb_microphone_source() -> None:
    source = select_pulse_source(
        SOURCE_LISTING, "USB_Lavalier_Microphone", require_monitor=False
    )
    assert source is not None
    assert "DCMT_Technology" in source
    assert not source.endswith(".monitor")


def test_selects_speaker_monitor_not_speaker_input() -> None:
    source = select_pulse_source(
        SOURCE_LISTING, "USB_PnP_Audio_Device", require_monitor=True
    )
    assert source is not None
    assert source.endswith(".monitor")


def test_missing_source_returns_none() -> None:
    assert (
        select_pulse_source(SOURCE_LISTING, "not-present", require_monitor=False)
        is None
    )


def test_ring_buffer_returns_samples_in_time_order_after_wrap() -> None:
    ring = SampleRingBuffer(5)
    ring.append(np.array([1, 2, 3], dtype=np.int16))
    ring.append(np.array([4, 5, 6, 7], dtype=np.int16))
    assert ring.snapshot().tolist() == [3, 4, 5, 6, 7]


def test_ring_buffer_keeps_only_latest_large_append() -> None:
    ring = SampleRingBuffer(4)
    ring.append(np.arange(10, dtype=np.int16))
    assert ring.snapshot().tolist() == [6, 7, 8, 9]


def test_waveform_scope_renders_signal_and_status() -> None:
    samples = (np.sin(np.linspace(0, 8 * np.pi, 800)) * 12000).astype(np.int16)
    panel = render_waveform_scope(
        samples,
        480,
        540,
        title="MICROPHONE INPUT",
        status="LIVE",
        color=(80, 240, 130),
    )
    assert panel.shape == (540, 480, 3)
    assert np.count_nonzero(panel[:, :, 1] > panel[:, :, 2]) > 0
