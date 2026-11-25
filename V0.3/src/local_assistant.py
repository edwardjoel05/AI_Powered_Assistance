"""Use main's offline assistant through the existing PTT and safety controls."""
from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import threading
import time
import urllib.request
from urllib.parse import urlsplit

from src.audio_scope import select_pulse_source
from src.cloud_assistant import CloudAssistant, _PulsePlayer, _select_pulse_sink

# After a safety cue ends, wait this long before the answer goes on.
SAFETY_SETTLE_SECONDS = 0.3
# A sentence cut off by cues this many times in a row is skipped.
MAX_SENTENCE_ATTEMPTS = 3


@dataclass(frozen=True)
class TextTurn:
    text: str
    frame: object
    observations: dict | None = None


class LocalAssistant(CloudAssistant):
    def __init__(self, config, voice_config=None, safety_busy=lambda: False):
        super().__init__(config)
        self.service_url = str(config.get("service_url", "http://127.0.0.1:8082")).rstrip("/")
        parsed = urlsplit(self.service_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("The offline assistant must use a loopback HTTP address")
        self.model = "LFM3-VL-2B (local)"
        self.voice_config = voice_config or {}
        self.last_answer = ""
        self.last_question = ""
        self._voice = None
        self._available = False
        self._llm_ready = False
        self._observations = None
        self.scene_provider = lambda: None
        self._safety_busy = safety_busy
        self._answer_dropped = False

    def start(self):
        if self.enabled:
            self._thread = threading.Thread(target=self._worker, name="local-assistant", daemon=True)
            self._thread.start()

    def _connect(self):
        try:
            with urllib.request.urlopen(self.service_url + "/health", timeout=1.0) as response:
                health = json.load(response)
            # The command router remains available even while the LLM is down.
            self._available = True
            self._llm_ready = bool(health.get("ready"))
            self._mic_source = select_pulse_source(self._pactl_listing("sources"),
                                                  self.mic_source_match, require_monitor=False)
            self._speaker_sink = _select_pulse_sink(self._pactl_listing("sinks"), self.speaker_sink_match)
            if self._available:
                detail = self.model if health.get("ready") else "local model offline; voice commands remain available"
                if self._mic_source is None:
                    detail += "; microphone unavailable, type a question"
                self._set_status("READY", detail)
            else:
                self._set_status("CONNECTING", "local model loading; detection remains active")
        except Exception:
            self._available = False
            self._set_status("OFFLINE", "local assistant unavailable; detection remains active")

    def _snapshot_observations(self):
        try:
            p = Path("/dev/shm/apa_detections.json")
            if p.stat().st_size > 65536:
                return None
            data = json.loads(p.read_text())
            if 0 <= time.time() - float(data.get("time", 0)) <= 1.0:
                return data
        except (OSError, ValueError):
            pass
        return None

    def begin(self, frame):
        if self._available and self._mic_source is None:
            self._set_status("MIC MISSING", "type a question or connect the USB microphone")
            return False
        self._observations = self._snapshot_observations()
        self.last_answer = ""
        return super().begin(frame)

    def end(self):
        # A long button hold must not submit the stale photo from the initial press.
        fresh = False
        try:
            snapshot = self.scene_provider()
            if snapshot is not None:
                import cv2
                frame, observations = snapshot
                ok, jpeg = cv2.imencode(".jpg", frame)
                if ok:
                    self._frame_jpeg = jpeg.tobytes()
                    self._observations = observations
                    fresh = True
        except Exception:
            pass
        if not fresh:
            self._observations = None
        if not fresh and time.monotonic() - self._recording_started > 1.0:
            self._frame_jpeg = b""
            self._observations = None
        return super().end()

    def ask_text(self, question, frame):
        question = str(question).strip()
        if not question or len(question) > 512 or not self._available:
            return False
        if self.status().state not in {"READY", "MIC MISSING"}:
            return False
        try:
            snapshot = self.scene_provider()
            paired_frame, observations = snapshot if snapshot is not None else (frame, None)
            self._turns.put_nowait(TextTurn(question, paired_frame.copy(), observations))
        except queue.Full:
            return False
        self.last_answer = ""
        self._interrupt.clear()
        self._set_status("WAITING", self.model)
        return True

    def _load_voice(self):
        """Load the answer voice once; returns its sample rate."""
        from piper import PiperVoice
        if self._voice is None:
            self._voice = PiperVoice.load(str(self.voice_config["model_path"]))
        return self._voice.config.sample_rate

    def _audio_chunks(self, text):
        from piper import SynthesisConfig
        options = SynthesisConfig(length_scale=float(self.voice_config.get("length_scale", 0.90)))
        for chunk in self._voice.synthesize(text, options):
            yield chunk.audio_int16_bytes

    def _wait_for_safety_cue(self):
        """Wait until no warning is playing or queued, plus a short pause so the
        answer doesn't run straight into it. False if warnings never stop."""
        if not self._interrupt.is_set() and not self._safety_busy():
            return True
        self._set_status("PAUSED", "waiting for local safety cue")
        deadline = time.monotonic() + self.safety_resume_timeout_seconds
        quiet_since = None
        while not self._stop.is_set():
            now = time.monotonic()
            if self._safety_busy():
                quiet_since = None
            elif quiet_since is None:
                quiet_since = now
            elif now - quiet_since >= SAFETY_SETTLE_SECONDS:
                self._interrupt.clear()
                return True
            if now >= deadline:
                return False
            time.sleep(0.02)
        return False

    def _say_sentence(self, text):
        """Speak one answer sentence. A safety cue always goes first: the answer
        waits for it, and a sentence cut off by one is said again from the start."""
        if self._answer_dropped or not self._speaker_sink or self._stop.is_set():
            return
        if not self.voice_config.get("model_path") or not self.voice_config.get("enabled", True):
            return
        for _attempt in range(MAX_SENTENCE_ATTEMPTS):
            if not self._wait_for_safety_cue():
                if not self._stop.is_set():
                    self._answer_dropped = True
                    print("Answer dropped: safety cues did not stop", flush=True)
                return
            if self._speak_once(text):
                return
            print("Answer sentence cut off by a safety cue; repeating it", flush=True)

    def _speak_once(self, text):
        """True if the sentence played to the end, False if a safety cue cut in."""
        player = _PulsePlayer(self._speaker_sink, self._load_voice())
        with self._player_lock:
            self._player = player
        try:
            if self._interrupt.is_set():
                return False
            self._set_status("SPEAKING", self.model)
            for audio in self._audio_chunks(text):
                if self._stop.is_set():
                    return True
                if self._interrupt.is_set():
                    return False
                try:
                    player.write(audio)
                except (BrokenPipeError, OSError):
                    # interrupt_for_safety() stopped the player under us
                    if self._interrupt.is_set():
                        return False
                    raise
            player.close()
            return not self._interrupt.is_set()
        finally:
            player.stop()
            with self._player_lock:
                self._player = None

    def _process(self, turn):
        self._answer_dropped = False
        payload = {"observations": self._observations}
        if isinstance(turn, TextTurn):
            payload["observations"] = turn.observations
            import cv2
            frame = turn.frame
            h, w = frame.shape[:2]
            if w > self.frame_width:
                frame = cv2.resize(frame, (self.frame_width, max(1, round(h * self.frame_width / w))))
            ok, jpeg = cv2.imencode(".jpg", frame)
            if not ok:
                raise ValueError("Could not encode the current camera frame")
            payload.update(text=turn.text, image_b64=base64.b64encode(jpeg).decode())
        else:
            payload.update(audio_b64=base64.b64encode(turn.audio_pcm).decode(),
                           image_b64=base64.b64encode(turn.frame_jpeg).decode())
        request = urllib.request.Request(self.service_url + "/ask", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.answer_timeout_seconds) as response:
            for line in response:
                if self._stop.is_set():
                    break
                event = json.loads(line)
                if event["type"] == "question":
                    self.last_question = str(event["text"])
                elif event["type"] == "sentence":
                    text = str(event["text"])
                    self.last_answer = (self.last_answer + " " + text).strip()
                    self._say_sentence(text)
                elif event["type"] == "done":
                    self.last_answer = str(event["answer"])
                    if event.get("source") == "llm":
                        self._llm_ready = True
                    elif event.get("source") == "fallback":
                        self._llm_ready = False
                    print("Local assistant result:", json.dumps(event), flush=True)
                elif event["type"] == "error":
                    raise RuntimeError(event["message"])

    def _worker(self):
        last_probe = 0.0
        while not self._stop.is_set():
            if (time.monotonic() - last_probe > 5.0 and
                    self.status().state not in {"RECORDING", "WAITING", "SPEAKING", "INTERRUPTED"}):
                self._connect()
                last_probe = time.monotonic()
            try:
                turn = self._turns.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if turn is self._sentinel:
                    return
                self._process(turn)
                if not self._stop.is_set():
                    self._set_status("READY", self.model if self._llm_ready else "local model offline; commands remain available")
            except Exception as exc:
                self._set_status("OFFLINE", f"local answer failed: {type(exc).__name__}")
                last_probe = 0.0
            finally:
                self._turns.task_done()
