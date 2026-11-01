"""Offline speech-to-text.

Uses Whisper exported to ONNX and run by sherpa-onnx. It runs on CPU on both the Mac
and the Jetson (aarch64 wheels exist), so the GPU stays free for detection and the LLM.
Models come from the sherpa-onnx GitHub releases (see scripts/download_models.sh).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

import numpy as np

SAMPLE_RATE = 16000
# Whisper sees at most 30 s per pass; cut a bit earlier at the quietest point.
CHUNK_S = 25.0
SEARCH_S = 5.0


class SpeechToText(Protocol):
    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str: ...


def to_float_mono(audio: np.ndarray) -> np.ndarray:
    """int16 or float, mono or (n, 1) -> float32 mono in [-1, 1]."""
    a = np.asarray(audio)
    scale = 1.0 / 32768.0 if a.dtype == np.int16 else 1.0  # check before mean() changes dtype
    if a.ndim == 2:
        a = a.mean(axis=1)
    return (a.astype(np.float32) * scale).astype(np.float32)


def resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int = SAMPLE_RATE) -> np.ndarray:
    if src_rate == dst_rate or len(audio) == 0:
        return audio
    n = int(round(len(audio) * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def split_points(audio: np.ndarray, rate: int = SAMPLE_RATE,
                 chunk_s: float = CHUNK_S, search_s: float = SEARCH_S) -> list[tuple[int, int]]:
    """Chunks of at most chunk_s seconds, each cut at the quietest 0.1 s near its end
    so words aren't split in half."""
    out: list[tuple[int, int]] = []
    n, chunk, search, win = len(audio), int(chunk_s * rate), int(search_s * rate), int(0.1 * rate)
    start = 0
    while start < n:
        end = min(n, start + chunk)
        if end < n:
            region = np.abs(audio[end - search:end])
            energies = [region[k:k + win].mean() for k in range(0, len(region) - win, win // 2)]
            if energies:
                end = end - search + int(np.argmin(energies)) * (win // 2) + win // 2
        out.append((start, end))
        start = end
    return out


def is_silent(audio: np.ndarray, threshold: float = 0.004) -> bool:
    return len(audio) == 0 or float(np.sqrt(np.mean(audio ** 2))) < threshold


class SherpaWhisperStt:
    def __init__(self, model_dir: str | Path, num_threads: int = 2) -> None:
        import sherpa_onnx

        d = Path(model_dir)
        if not d.is_dir():
            raise FileNotFoundError(
                f"Speech model not found at {d}. Run scripts/download_models.sh first.")
        name = d.name.replace("sherpa-onnx-whisper-", "")  # e.g. tiny.en

        def pick(kind: str) -> str:
            for cand in (f"{name}-{kind}.int8.onnx", f"{name}-{kind}.onnx"):
                if (d / cand).is_file():
                    return str(d / cand)
            raise FileNotFoundError(f"No {kind} model in {d}")

        self._rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=pick("encoder"), decoder=pick("decoder"),
            tokens=str(d / f"{name}-tokens.txt"),
            language="en", task="transcribe", num_threads=num_threads)

    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        a = resample_linear(to_float_mono(audio), sample_rate)
        if is_silent(a):
            return ""
        texts = []
        for s, e in split_points(a):
            stream = self._rec.create_stream()
            stream.accept_waveform(SAMPLE_RATE, a[s:e])
            self._rec.decode_stream(stream)
            texts.append(stream.result.text.strip())
        return clean_transcript(" ".join(t for t in texts if t))


# Whisper hallucinates these on silence or noise.
_HALLUCINATIONS = {"you", "thank you.", "thanks for watching!", "[blank_audio]", "(silence)", "."}


# Tags Whisper emits for non-speech: "[MUSIC PLAYING]", "(laughs)", "*coughs*", and
# truncated ones like "[M" at the end of a short clip.
_TAGS = re.compile(r"\[[^\]]*\]?|\([^)]*\)|\*[^*]*\*|\u266a+")


def clean_transcript(text: str) -> str:
    t = " ".join(_TAGS.sub(" ", text).split()).strip(" -")
    if not re.search(r"[A-Za-z0-9]", t):
        return ""
    return "" if t.lower() in _HALLUCINATIONS else t


def create_stt(backend: str, model_dir: Path, num_threads: int = 2) -> SpeechToText | None:
    if backend == "none":
        return None
    if backend == "sherpa_whisper":
        return SherpaWhisperStt(model_dir, num_threads)
    raise ValueError(f"Unknown STT backend {backend!r}")
