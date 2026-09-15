# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Local faster-whisper STT with USB-mic capture (push-to-talk, not always-listen)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np


class SttEngine:
    def __init__(
        self,
        model_dir: str | None = None,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        sample_rate: int = 16000,
        mic_device: str | int | None = None,
        max_seconds: float = 8.0,
        enabled: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.sample_rate = int(sample_rate)
        self.mic_device = mic_device
        self.max_seconds = float(max_seconds)
        self.backend_name = "none"
        self._model: Any = None
        self._recording: np.ndarray | None = None
        self._started: float | None = None
        self._stream: Any = None
        if not self.enabled:
            return
        if not model_dir or not Path(model_dir).is_dir():
            print(
                "STT disabled: supply a local faster-whisper model directory",
                flush=True,
            )
            self.enabled = False
            return
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            model_dir,
            device=device,
            compute_type=compute_type,
            local_files_only=True,
        )
        self.backend_name = "faster-whisper"

    def start(self) -> bool:
        if not self.enabled or self._model is None:
            return False
        if self._stream is not None:
            return False
        import sounddevice as sd

        chunks: list[np.ndarray] = []
        self._recording = None
        self._started = time.monotonic()

        def _callback(indata: np.ndarray, frames: int, _time: Any, status: Any) -> None:
            del frames, _time
            if status:
                print(f"STT capture status: {status}", flush=True)
            if self.max_seconds > 0 and self._started is not None:
                if time.monotonic() - self._started >= self.max_seconds:
                    return
            chunks.append(np.asarray(indata[:, 0], dtype=np.float32).copy())

        self._chunks = chunks
        kwargs: dict[str, Any] = {
            "samplerate": self.sample_rate,
            "channels": 1,
            "dtype": "float32",
            "callback": _callback,
        }
        if self.mic_device is not None:
            kwargs["device"] = self.mic_device
        self._stream = sd.InputStream(**kwargs)
        self._stream.start()
        return True

    def stop_and_transcribe(self) -> str:
        if self._stream is None:
            return ""
        try:
            self._stream.stop()
            self._stream.close()
        finally:
            self._stream = None
        chunks = getattr(self, "_chunks", [])
        if not chunks:
            return ""
        samples = np.concatenate(chunks)
        if self.max_seconds > 0:
            cap = int(self.max_seconds * self.sample_rate)
            if samples.size > cap:
                samples = samples[-cap:]
        return self.transcribe(samples)

    def transcribe(self, samples: np.ndarray) -> str:
        if self._model is None or samples.size == 0:
            return ""
        segments, _ = self._model.transcribe(
            np.asarray(samples, dtype=np.float32),
            beam_size=1,
            vad_filter=True,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
