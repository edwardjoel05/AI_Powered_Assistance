"""Speech output: sentences play in order, interruptible, and we know when sound starts.

Backends turn a sentence into audio; one player plays it:
  sherpa  a neural Piper voice through sherpa-onnx, loaded once (tts.voice in config.yaml)
  espeak  `espeak-ng -w` (Jetson, and the Mac once `brew install espeak-ng`), ~0.03 s a sentence
  say     macOS `say -o`, ~1.2 s to load its voice for every sentence (Oct 31)
  log     print only

Two worker threads: one synthesizes, one plays, so sentence 2 is ready while sentence 1
plays. `mark()` at button release + `first_sound_after_mark()` give the real wait the user
hears ("wait for first sound"); before Oct 31 the log stopped the clock when the text was
ready, which hid `say`'s 1-3 s startup.
"""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)


def voice_files(voice_dir: str | Path | None) -> dict[str, str] | None:
    """A Piper voice folder from sherpa-onnx (one .onnx, tokens.txt, espeak-ng-data/), or None."""
    if not voice_dir:
        return None
    d = Path(voice_dir)
    models = sorted(d.glob("*.onnx")) if d.is_dir() else []
    if len(models) != 1 or not (d / "tokens.txt").is_file() or not (d / "espeak-ng-data").is_dir():
        return None
    return {"model": str(models[0]), "tokens": str(d / "tokens.txt"), "data_dir": str(d / "espeak-ng-data")}


def pick_backend(name: str, voice_dir: str | Path | None = None) -> str:
    if name != "auto":
        return name
    # A neural voice when it's downloaded (espeak-ng turns the text into its phonemes).
    if voice_files(voice_dir) and shutil.which("espeak-ng"):
        return "sherpa"
    # espeak-ng before `say` even on a Mac: `say` reloads its voice for every sentence (~1.2 s each).
    if shutil.which("espeak-ng"):
        return "espeak"
    if sys.platform == "darwin" and shutil.which("say"):
        return "say"
    return "log"


def ipa_clauses(text: str) -> list[str]:
    """espeak-ng's IPA for one sentence, one string per clause (espeak-ng puts each clause on
    its own line), each ending in its punctuation so the voice pauses there. sherpa-onnx
    2.0's pip wheel has no phonemizer of its own ("no lexicon, and no frontend available").
    Clauses go to the voice separately: a 45-word sentence given in one piece came out as
    gibberish ("the middle of the middle of the middle...", Mac, Oct 31)."""
    out = subprocess.run(["espeak-ng", "-q", "--ipa", "-v", "en-us", text],
                         capture_output=True, text=True, check=True).stdout
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    end = text.rstrip()[-1:] if text.strip() else ""
    end = end if end in ".!?" else "."
    return [line + ("," if i < len(lines) - 1 else end) for i, line in enumerate(lines)]


class NeuralVoice:
    """A Piper voice through sherpa-onnx, loaded once (1.8 s on the Jetson). ~0.26-0.47 s per
    sentence on the Jetson's CPU with 4 threads, ~0.15 s on a Mac (Oct 31 2026)."""

    def __init__(self, voice_dir: str | Path, threads: int = 4) -> None:
        import sherpa_onnx as so
        files = voice_files(voice_dir)
        if files is None:
            raise FileNotFoundError(f"no Piper voice in {voice_dir}")
        self._so = so
        self.tts = so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(
            vits=so.OfflineTtsVitsModelConfig(**files), num_threads=threads, provider="cpu")))

    def synthesize(self, text: str, speed: float) -> tuple[np.ndarray, int] | None:
        g = self._so.GenerationConfig()
        g.sid, g.speed = 0, speed
        g.phoneme_codepoints = [[ord(c) for c in clause] for clause in ipa_clauses(text)]
        audio = self.tts.generate(text, g)
        if audio.sample_rate <= 0 or len(audio.samples) == 0:
            return None
        # The voice stops while the last sound is still fading; without a little silence after
        # it the end got clipped ("...right in front of" for "...in front of you").
        tail = np.zeros(int(0.15 * audio.sample_rate), dtype=np.float32)
        return np.concatenate([np.asarray(audio.samples, dtype=np.float32), tail]), audio.sample_rate


def speech_command(backend: str, text: str, rate_wpm: int, out: str) -> list[str] | None:
    """The command that writes `text` as a WAV file to `out`, or None (log)."""
    if backend == "say":
        return ["say", "-r", str(rate_wpm), "--file-format=WAVE", "--data-format=LEI16@22050", "-o", out, text]
    if backend == "espeak":
        return ["espeak-ng", "-s", str(rate_wpm), "-w", out, text]
    return None


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """16-bit WAV -> mono float32 samples in -1..1, sample rate."""
    with wave.open(str(path), "rb") as w:
        rate, channels = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data.astype(np.float32) / 32768.0, rate


class Speaker:
    def __init__(self, backend: str = "auto", rate_wpm: int = 200,
                 printer: Callable[[str], None] = print, player=None,
                 voice: str | Path | None = None, threads: int = 4) -> None:
        """`player`: something with play(samples, rate) (blocks until done or stopped) and
        stop(); default is the sound card through sounddevice. Tests pass a fake.
        `voice`: a Piper voice folder for the "sherpa" backend (see scripts/download_models.sh)."""
        self.backend = pick_backend(backend, voice)
        self.rate_wpm = rate_wpm
        self._voice: NeuralVoice | None = None
        if self.backend == "sherpa":
            try:
                self._voice = NeuralVoice(voice, threads)
            except Exception as e:  # missing files, sherpa-onnx too old...
                log.error("neural voice unavailable (%s); using espeak-ng or say instead", e)
                self.backend = pick_backend("auto")
        self._print = printer
        self._player = player
        self._texts: queue.Queue[tuple[int, str] | None] = queue.Queue()
        self._clips: queue.Queue[tuple[int, np.ndarray, int] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._generation = 0  # bumped by stop(); stale sentences and clips are skipped
        self._pending = 0  # sentences said but not yet played (or dropped)
        self._idle = threading.Condition(self._lock)
        self._mark_t: float | None = None
        self._first_sound: float | None = None
        self._sound_started = threading.Event()
        self._tmp = Path(tempfile.mkdtemp(prefix="apa_tts_"))
        self._synth_thread = threading.Thread(target=self._synth_worker, name="tts-synth", daemon=True)
        self._play_thread = threading.Thread(target=self._play_worker, name="tts-play", daemon=True)
        self._synth_thread.start()
        self._play_thread.start()

    # ------------------------------------------------------------------ public
    def say(self, text: str) -> None:
        if text:
            # Printed now, not when it starts playing: otherwise the 2nd sentence of an answer
            # showed up after the next "Press Enter" prompt and looked like a second answer.
            self._print(f"Device: {text}")
            with self._lock:
                self._pending += 1
                gen = self._generation
            self._texts.put((gen, text))

    def stop(self) -> None:
        """Drop everything queued and cut off the sentence being spoken."""
        with self._lock:
            self._generation += 1
        player = self._player
        if player is not None:
            try:
                player.stop()
            except Exception:  # a failed stop must never break the button
                pass

    def wait(self, timeout: float | None = None) -> None:
        """Until everything said so far has been played (or dropped by stop())."""
        end = None if timeout is None else time.monotonic() + timeout
        with self._idle:
            while self._pending > 0:
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return
                self._idle.wait(left)

    def mark(self) -> None:
        """Start the "wait for first sound" clock (call at button release)."""
        with self._lock:
            self._mark_t = time.perf_counter()
            self._first_sound = None
            self._sound_started.clear()

    def first_sound_after_mark(self, timeout: float = 15.0) -> float | None:
        """perf_counter time when the first clip after mark() started playing, or None (also
        right away when nothing is left to play, e.g. the log backend)."""
        if self._mark_t is None:
            return None
        end = time.monotonic() + timeout
        while not self._sound_started.wait(0.02):
            if self._pending == 0 or time.monotonic() > end:
                return None
        return self._first_sound

    def close(self) -> None:
        self.stop()
        self._texts.put(None)

    # ----------------------------------------------------------------- workers
    def _done_one(self) -> None:
        with self._idle:
            self._pending = max(0, self._pending - 1)
            if self._pending == 0:
                self._idle.notify_all()

    def synthesize(self, text: str) -> tuple[np.ndarray, int] | None:
        if self.backend == "sherpa" and self._voice is not None:
            # Piper speaks ~170 words a minute at speed 1.0.
            return self._voice.synthesize(text, speed=min(2.0, max(0.5, self.rate_wpm / 170)))
        out = str(self._tmp / "sentence.wav")
        cmd = speech_command(self.backend, text, self.rate_wpm, out)
        if cmd is None:
            return None
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return read_wav(out)

    def _synth_worker(self) -> None:
        while True:
            item = self._texts.get()
            if item is None:
                self._clips.put(None)
                return
            gen, text = item
            clip = None
            if gen == self._generation:
                try:
                    clip = self.synthesize(text)
                except Exception as e:  # engine missing, bad WAV, sherpa-onnx error...
                    fallback = pick_backend("auto") if self.backend == "sherpa" else "log"
                    log.error("speech failed with %s (%s); using %s", self.backend, e, fallback)
                    self.backend = fallback
            if clip is None or gen != self._generation:
                self._done_one()
                continue
            self._clips.put((gen, clip[0], clip[1]))

    def _play_worker(self) -> None:
        while True:
            item = self._clips.get()
            if item is None:
                return
            gen, samples, rate = item
            try:
                if gen != self._generation or len(samples) == 0:
                    continue
                if self._player is None:
                    self._player = _SoundCard()
                with self._lock:
                    if self._mark_t is not None and not self._sound_started.is_set():
                        self._first_sound = time.perf_counter()
                        self._sound_started.set()
                self._player.play(samples, rate)
            except Exception as e:  # no sound card, PortAudio missing, device busy...
                log.error("audio output failed (%s); falling back to text only", e)
                self.backend = "log"
            finally:
                self._done_one()


class _SoundCard:
    """Plays through the default output device with sounddevice (already used for the mic)."""

    def __init__(self) -> None:
        import sounddevice as sd  # needs PortAudio (brew install portaudio / apt install libportaudio2)
        self._sd = sd

    def play(self, samples: np.ndarray, rate: int) -> None:
        self._sd.play(samples, rate)
        self._sd.wait()

    def stop(self) -> None:
        self._sd.stop()
