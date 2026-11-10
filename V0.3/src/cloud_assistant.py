# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Optional Gemini Live push-to-talk adapter for the V0.3 safety runtime.

The detector owns the CSI camera. This adapter accepts a copy of the current raw
frame only when a push-to-talk turn starts, records the stable USB microphone,
and runs all provider/network work on a background thread.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from src.audio_scope import select_pulse_source


@dataclass(frozen=True)
class CloudAssistantStatus:
    state: str
    detail: str
    recording_seconds: float = 0.0


@dataclass(frozen=True)
class _Turn:
    audio_pcm: bytes
    frame_jpeg: bytes


class _PcmRecorder:
    def __init__(self, source: str, sample_rate: int, max_seconds: float) -> None:
        self.source = source
        self.sample_rate = sample_rate
        self.max_bytes = int(sample_rate * 2 * max_seconds)
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._process: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._process = subprocess.Popen(
            [
                "parec",
                f"--device={self.source}",
                "--raw",
                "--format=s16le",
                f"--rate={self.sample_rate}",
                "--channels=1",
                "--latency-msec=50",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._thread = threading.Thread(target=self._read, daemon=True, name="cloud-mic")
        self._thread.start()

    def _read(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        while not self._stop.is_set():
            chunk = process.stdout.read(3200)
            if not chunk:
                break
            with self._lock:
                remaining = self.max_bytes - len(self._buffer)
                if remaining > 0:
                    self._buffer.extend(chunk[:remaining])

    def stop(self) -> bytes:
        self._stop.set()
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.kill()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._lock:
            return bytes(self._buffer)


class _PulsePlayer:
    def __init__(self, sink: str | None, sample_rate: int = 24000) -> None:
        command = [
            "pacat",
            "--playback",
            "--raw",
            "--format=s16le",
            f"--rate={sample_rate}",
            "--channels=1",
            "--latency-msec=50",
        ]
        if sink:
            command.append(f"--device={sink}")
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def write(self, audio: bytes) -> None:
        if self.process.stdin is not None and self.process.poll() is None:
            self.process.stdin.write(audio)
            self.process.stdin.flush()

    def close(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.stop()

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()


def _select_pulse_sink(sink_listing: str, name_contains: str) -> str | None:
    needle = str(name_contains or "").casefold()
    for line in sink_listing.splitlines():
        fields = line.split()
        if len(fields) >= 2 and (not needle or needle in fields[1].casefold()):
            return fields[1]
    return None


class CloudAssistant:
    """Stateful, non-blocking push-to-talk controller with reconnect behavior."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        cfg = config or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.model = str(cfg.get("model", "gemini-3.8-live"))
        self.api_key_env = str(cfg.get("api_key_env", "GEMINI_API_KEY"))
        self.sample_rate = int(cfg.get("input_sample_rate", 16000))
        self.frame_width = int(cfg.get("frame_width", 640))
        self.jpeg_quality = int(cfg.get("jpeg_quality", 70))
        self.max_record_seconds = float(cfg.get("max_record_seconds", 15.0))
        self.answer_timeout_seconds = float(cfg.get("answer_timeout_seconds", 30.0))
        self.session_max_seconds = float(cfg.get("session_max_seconds", 90.0))
        self.reconnect_min_seconds = float(cfg.get("reconnect_min_seconds", 3.0))
        self.reconnect_max_seconds = float(cfg.get("reconnect_max_seconds", 30.0))
        self.safety_resume_timeout_seconds = float(
            cfg.get("safety_resume_timeout_seconds", 12.0)
        )
        self.mic_source_match = str(
            cfg.get("mic_source_match", "USB_Lavalier_Microphone")
        )
        self.speaker_sink_match = str(
            cfg.get("speaker_sink_match", "USB_PnP_Audio_Device")
        )
        self.system_prompt = str(
            cfg.get(
                "system_prompt",
                "You are the voice of a wearable assistive device for a visually "
                "impaired user. Answer in one or two short sentences. Put the most "
                "important information first. Describe positions as left, center, "
                "or right. Never guess; say plainly when the image is unclear.",
            )
        )
        self._state = "DISABLED" if not self.enabled else "STARTING"
        self._detail = "cloud disabled" if not self.enabled else "initializing"
        self._state_lock = threading.Lock()
        self._turns: queue.Queue[_Turn | object] = queue.Queue(maxsize=1)
        self._sentinel = object()
        self._stop = threading.Event()
        self._interrupt = threading.Event()
        self._resume_after_safety = threading.Event()
        self._resume_after_safety.set()
        self._thread: threading.Thread | None = None
        self._recorder: _PcmRecorder | None = None
        self._recording_started = 0.0
        self._frame_jpeg = b""
        self._mic_source: str | None = None
        self._speaker_sink: str | None = None
        self._player: _PulsePlayer | None = None
        self._player_lock = threading.Lock()

    def _set_status(self, state: str, detail: str) -> None:
        with self._state_lock:
            changed = state != self._state or detail != self._detail
            self._state = state
            self._detail = detail
        if changed:
            print(f"Cloud assistant status: {state} ({detail})", flush=True)

    def status(self) -> CloudAssistantStatus:
        with self._state_lock:
            state, detail = self._state, self._detail
        elapsed = (
            max(0.0, time.monotonic() - self._recording_started)
            if state == "RECORDING"
            else 0.0
        )
        return CloudAssistantStatus(state, detail, elapsed)

    @staticmethod
    def _pactl_listing(kind: str) -> str:
        result = subprocess.run(
            ["pactl", "list", "short", kind],
            check=False,
            capture_output=True,
            text=True,
            timeout=4,
        )
        return result.stdout or ""

    def start(self) -> None:
        if not self.enabled:
            return
        if not os.environ.get(self.api_key_env):
            self._set_status("NO API KEY", f"set {self.api_key_env} in /etc/apa/cloud.env")
            return
        try:
            genai_spec = importlib.util.find_spec("google.genai")
        except (ImportError, ModuleNotFoundError):
            genai_spec = None
        if genai_spec is None:
            self._set_status("DEPENDENCY MISSING", "install requirements-cloud.txt")
            return
        try:
            source_listing = self._pactl_listing("sources")
            sink_listing = self._pactl_listing("sinks")
        except Exception as exc:  # noqa: BLE001
            self._set_status("AUDIO ERROR", type(exc).__name__)
            return
        self._mic_source = select_pulse_source(
            source_listing, self.mic_source_match, require_monitor=False
        )
        self._speaker_sink = _select_pulse_sink(
            sink_listing, self.speaker_sink_match
        )
        if self._mic_source is None:
            self._set_status("MIC MISSING", self.mic_source_match)
            return
        if self._speaker_sink is None:
            self._set_status("SPEAKER MISSING", self.speaker_sink_match)
            return
        self._thread = threading.Thread(
            target=self._thread_main,
            daemon=True,
            name="gemini-live-assistant",
        )
        self._thread.start()

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._async_worker())
        except Exception as exc:  # noqa: BLE001
            self._set_status("CLOUD ERROR", type(exc).__name__)

    async def _async_worker(self) -> None:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.environ[self.api_key_env])
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=self.system_prompt,
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=True
                )
            ),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )
        context = None
        session = None
        opened_at = 0.0
        backoff = self.reconnect_min_seconds

        async def close_session() -> None:
            nonlocal context, session
            if context is not None:
                try:
                    await context.__aexit__(None, None, None)
                except Exception:
                    pass
            context, session = None, None

        try:
            while not self._stop.is_set():
                if session is None:
                    self._set_status("CONNECTING", "Gemini Live")
                    try:
                        context = client.aio.live.connect(model=self.model, config=config)
                        session = await asyncio.wait_for(
                            context.__aenter__(), timeout=10.0
                        )
                        opened_at = time.monotonic()
                        backoff = self.reconnect_min_seconds
                        self._set_status("READY", self.model)
                    except Exception as exc:  # noqa: BLE001
                        await close_session()
                        self._set_status("OFFLINE", type(exc).__name__)
                        await asyncio.sleep(backoff)
                        backoff = min(self.reconnect_max_seconds, backoff * 2.0)
                        continue

                if time.monotonic() - opened_at >= self.session_max_seconds:
                    await close_session()
                    continue

                try:
                    item = await asyncio.to_thread(self._turns.get, True, 1.0)
                except queue.Empty:
                    continue
                if item is self._sentinel:
                    self._turns.task_done()
                    break
                assert isinstance(item, _Turn)
                try:
                    await asyncio.wait_for(
                        self._process_turn(session, types, item),
                        timeout=self.answer_timeout_seconds,
                    )
                    if not self._stop.is_set():
                        self._set_status("READY", self.model)
                except Exception as exc:  # noqa: BLE001
                    self._set_status("OFFLINE", type(exc).__name__)
                    await close_session()
                finally:
                    self._turns.task_done()
        finally:
            await close_session()

    async def _process_turn(self, session: Any, types: Any, turn: _Turn) -> None:
        await session.send_realtime_input(activity_start=types.ActivityStart())
        await session.send_realtime_input(
            video=types.Blob(data=turn.frame_jpeg, mime_type="image/jpeg")
        )
        for offset in range(0, len(turn.audio_pcm), 3200):
            await session.send_realtime_input(
                audio=types.Blob(
                    data=turn.audio_pcm[offset : offset + 3200],
                    mime_type=f"audio/pcm;rate={self.sample_rate}",
                )
            )
        await session.send_realtime_input(activity_end=types.ActivityEnd())

        player: _PulsePlayer | None = None
        response_audio = bytearray()
        was_interrupted = False
        try:
            async for response in session.receive():
                content = response.server_content
                if content is None:
                    continue
                if content.model_turn:
                    for part in content.model_turn.parts or []:
                        inline = part.inline_data
                        if inline and isinstance(inline.data, bytes):
                            response_audio.extend(inline.data)
                            if self._interrupt.is_set():
                                was_interrupted = True
                                if player is not None:
                                    player.stop()
                                continue
                            if player is None:
                                player = _PulsePlayer(
                                    self._speaker_sink, sample_rate=24000
                                )
                                with self._player_lock:
                                    self._player = player
                                self._set_status("SPEAKING", self.model)
                            try:
                                player.write(inline.data)
                            except (BrokenPipeError, OSError):
                                if not self._interrupt.is_set():
                                    raise
                if content.turn_complete:
                    break
        finally:
            was_interrupted = was_interrupted or self._interrupt.is_set()
            if player is not None:
                if self._interrupt.is_set():
                    player.stop()
                else:
                    player.close()
            with self._player_lock:
                self._player = None

        if was_interrupted and response_audio and not self._stop.is_set():
            self._set_status("PAUSED", "waiting for local safety cue")
            resumed = await asyncio.to_thread(
                self._resume_after_safety.wait,
                self.safety_resume_timeout_seconds,
            )
            if resumed and not self._stop.is_set():
                self._interrupt.clear()
                replay = _PulsePlayer(self._speaker_sink, sample_rate=24000)
                with self._player_lock:
                    self._player = replay
                self._set_status("SPEAKING", "resumed after safety cue")
                try:
                    for offset in range(0, len(response_audio), 4800):
                        try:
                            replay.write(response_audio[offset : offset + 4800])
                        except (BrokenPipeError, OSError):
                            if self._interrupt.is_set():
                                break
                            raise
                    if not self._interrupt.is_set():
                        replay.close()
                    else:
                        replay.stop()
                finally:
                    with self._player_lock:
                        self._player = None

    def begin(self, raw_frame: np.ndarray) -> bool:
        status = self.status()
        if status.state != "READY" or self._mic_source is None:
            return False
        import cv2

        frame = raw_frame
        height, width = frame.shape[:2]
        if width > self.frame_width:
            target_h = max(1, int(height * self.frame_width / width))
            frame = cv2.resize(
                frame, (self.frame_width, target_h), interpolation=cv2.INTER_AREA
            )
        ok, encoded = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        )
        if not ok:
            self._set_status("FRAME ERROR", "JPEG encode failed")
            return False
        recorder = _PcmRecorder(
            self._mic_source, self.sample_rate, self.max_record_seconds
        )
        try:
            recorder.start()
        except Exception as exc:  # noqa: BLE001
            self._set_status("MIC ERROR", type(exc).__name__)
            return False
        self._recorder = recorder
        self._interrupt.clear()
        self._resume_after_safety.set()
        self._frame_jpeg = encoded.tobytes()
        self._recording_started = time.monotonic()
        self._set_status("RECORDING", "release to ask")
        return True

    def end(self) -> bool:
        if self.status().state != "RECORDING" or self._recorder is None:
            return False
        audio = self._recorder.stop()
        self._recorder = None
        if not audio:
            self._set_status("READY", "no microphone audio")
            return False
        turn = _Turn(audio_pcm=audio, frame_jpeg=self._frame_jpeg)
        try:
            self._turns.put_nowait(turn)
        except queue.Full:
            self._set_status("BUSY", "previous cloud turn still active")
            return False
        self._set_status("WAITING", self.model)
        return True

    def enforce_recording_timeout(self) -> None:
        status = self.status()
        if status.state == "RECORDING" and status.recording_seconds >= self.max_record_seconds:
            self.end()

    def interrupt_for_safety(self) -> None:
        self._interrupt.set()
        self._resume_after_safety.clear()
        with self._player_lock:
            player = self._player
        if player is not None:
            player.stop()
            self._set_status("INTERRUPTED", "local safety cue")
        elif self.status().state in {"WAITING", "SPEAKING", "PAUSED"}:
            self._set_status("INTERRUPTED", "local safety cue")

    def resume_after_safety(self) -> None:
        if self._interrupt.is_set() and self.status().state in {
            "INTERRUPTED",
            "PAUSED",
        }:
            self._resume_after_safety.set()

    def close(self) -> None:
        if self._recorder is not None:
            self._recorder.stop()
            self._recorder = None
        self.interrupt_for_safety()
        self._resume_after_safety.set()
        self._stop.set()
        try:
            self._turns.put_nowait(self._sentinel)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
