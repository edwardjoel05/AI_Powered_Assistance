"""Loopback-only bridge from the vest controls to main's offline assistant.

The detection process owns camera/GPIO/audio playback. This process owns speech
recognition, the assistant's profile and the HTTP client for llama-server.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

import numpy as np

from .assistant import Assistant
from .camera import SharedFrameCamera, encode_frame
from .config import Config, load_config
from .detections import add_hazards, parse_shared, prompt_text
from .hardware import SystemHardware
from .llm import LocalLlm
from .profile import UserProfile
from .prompt import PromptBudget, is_reading_question
from .stt import create_stt

log = logging.getLogger(__name__)
MAX_BODY = 2 * 1024 * 1024
# The vest's boxes cover only the middle of a wide-angle frame, so the model gets them as
# fallible proposals (detections.prompt_text), not as the assistant's own detector's summary.
HINT_STYLE = "proposals"


class Runtime:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        c = cfg.llm
        endpoint = urlsplit(c.base_url)
        if endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("The Jetson assistant requires a loopback model server")
        self.llm = LocalLlm(c.base_url, c.model, c.max_tokens, c.temperature,
                            c.request_timeout_s, c.max_sentences, c.presence_penalty)
        self.assistant = Assistant(
            llm=self.llm,
            hardware=SystemHardware(cfg.hardware.allow_power_commands, cfg.hardware.alsa_control),
            profile=UserProfile.load(cfg.resolve(cfg.memory.profile_path)),
            profile_path=cfg.resolve(cfg.memory.profile_path),
            budget=PromptBudget(c.context_tokens, c.max_tokens, c.image_tokens),
            volume_step=cfg.hardware.volume_step,
            max_notes=cfg.memory.max_notes,
            history_turns=cfg.memory.history_turns,
            history_answers=cfg.memory.history_answers,
        )
        self.assistant.hint_style = HINT_STYLE
        # Optional: stairs, doors, railings and poles. The vest's YOLO26n only knows everyday
        # objects, so without this the assistant can never warn about stairs or poles there.
        # Off unless detection.hazard_models is set in config.jetson.yaml; the model then runs
        # once per question on the question's photo (JETSON.md, "Stairs and poles").
        self.hazards = []
        if cfg.detection.hazard_models or cfg.detection.hazard_model:
            from .__main__ import make_hazard_detectors
            self.hazards = make_hazard_detectors(cfg, need_onnxruntime=True)
            log.info("Hazard models loaded: %d of %d", len(self.hazards),
                     len(cfg.detection.hazard_models) + bool(cfg.detection.hazard_model))
        self.dropped = ""
        self.lock = threading.Lock()
        self.stt = None
        try:
            self.stt = create_stt(cfg.stt.backend, cfg.resolve(cfg.stt.model_dir), cfg.stt.num_threads)
        except Exception:
            log.exception("Offline speech recognition unavailable; typed questions still work")

    def observe(self, payload: dict):
        image = payload.get("image_b64")
        explicit_image = bool(image)
        frame_stamp = None
        frame = None
        if image:
            import cv2
            frame = cv2.imdecode(np.frombuffer(base64.b64decode(image, validate=True), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Invalid camera image")
            image = encode_frame(frame, self.cfg.camera.max_width, self.cfg.camera.jpeg_quality)
        elif self.cfg.camera.source.startswith("file:"):
            frame_path = Path(self.cfg.camera.source[5:])
            before = frame_path.stat().st_mtime if frame_path.exists() else None
            camera = SharedFrameCamera(str(frame_path), self.cfg.camera.max_width,
                                       self.cfg.camera.jpeg_quality, max_age_s=1.0)
            image = camera.jpeg_b64()
            if image and before == frame_path.stat().st_mtime:
                frame_stamp = before
        observations = payload.get("observations")
        self.dropped = ""
        if observations is not None:
            age = time.time() - float(observations.get("time", 0))
            seen = parse_shared(observations) if 0 <= age <= 1.0 else None
            if seen is None:
                # Otherwise invisible: the answer simply comes without detector support.
                self.dropped = f"observations {age:.2f} s old"
                log.warning("Detections not used: %s", self.dropped)
        elif not explicit_image and self.cfg.detection.source.startswith("file:"):
            seen = None
            try:
                path = Path(self.cfg.detection.source[5:])
                if frame_stamp is not None and path.stat().st_size <= 65536:
                    shared = json.loads(path.read_text())
                    stamp = float(shared.get("time", 0))
                    if abs(stamp - frame_stamp) < 0.000001 and 0 <= time.time() - stamp <= 1.0:
                        seen = parse_shared(shared)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        else:
            seen = None
        # The vest detects only the central ROI. No boxes is not evidence that
        # the whole photo contains no people or obstacles.
        if seen == []:
            seen = None
        if image and getattr(self, "hazards", None):
            try:
                # The frame as the vest sent it, as `test --with-hazards` does: the cut-offs were
                # tuned on full-size photos, not on the smaller JPEG made for the language model.
                if frame is None:  # the shared-file camera only hands over that smaller JPEG
                    import cv2
                    frame = cv2.imdecode(np.frombuffer(base64.b64decode(image), np.uint8), cv2.IMREAD_COLOR)
                seen = add_hazards(seen, frame, self.hazards) or None
            except Exception:
                log.exception("Hazard models failed; answering without them")
        self.frame = frame  # for reading_image, once the question is known
        return image, seen

    def reading_image(self, question: str):
        """A sharper photo for questions about text, as the assistant makes on its own
        (reading_photo): at 640 px small signs are misread. Only when the vest sent a bigger
        frame, as it does for spoken questions; the dashboard's typed ones arrive at 640."""
        frame = getattr(self, "frame", None)
        if frame is None or frame.shape[1] <= self.cfg.camera.max_width:
            return None
        from .__main__ import reading_photo
        return reading_photo(self.cfg, question, frame=frame)

    def ask(self, payload: dict, emit) -> dict:
        started = time.perf_counter()
        question = str(payload.get("text") or "").strip()
        if len(question) > 512:
            raise ValueError("Question is too long")
        # Validate and snapshot the scene when submitted, before ASR takes time.
        image, seen = self.observe(payload)
        stt_s = 0.0
        if not question:
            if self.stt is None:
                raise ValueError("Offline speech recognition is not available")
            pcm = base64.b64decode(payload.get("audio_b64", ""), validate=True)
            if len(pcm) % 2 or len(pcm) > 16000 * 2 * 15:
                raise ValueError("Invalid or oversized microphone recording")
            t = time.perf_counter()
            question = self.stt.transcribe(np.frombuffer(pcm, dtype=np.int16), 16000)
            stt_s = time.perf_counter() - t
        if len(question) > 512:
            raise ValueError("Question is too long")
        emit({"type": "question", "text": question, "speech_to_text_s": stt_s})
        if image:
            image = self.reading_image(question) or image
        first = []

        def say(text):
            if not first:
                first.append(time.perf_counter() - started)
            emit({"type": "sentence", "text": text})

        self.assistant.speak = say
        self.assistant.hint_style = HINT_STYLE
        try:
            reply = self.assistant.handle(question, image, seen)
        finally:
            self.assistant.speak = lambda _: None
        result = {"type": "done", "question": question, "answer": reply.text,
                  "source": reply.source, "first_sentence_s": first[0] if first else None,
                  "total_s": time.perf_counter() - started, "speech_to_text_s": stt_s,
                  "image_sent": image is not None, "detections": len(seen) if seen is not None else None}
        if getattr(self, "dropped", ""):
            result["detections_dropped"] = self.dropped
        observations = payload.get("observations") or {}
        context = prompt_text(seen, HINT_STYLE) if image and not is_reading_question(question) else ""
        result["grounding"] = {"used": bool(context and reply.source == "llm"),
                               "source": observations.get("source", "shared detector"),
                               "frame_id": observations.get("frame_id"), "context": context}
        if reply.llm is not None:
            result["llm"] = asdict(reply.llm)
        self.save_turn(image, result)
        return result

    def save_turn(self, image, result):
        """Keep the photo the model saw next to its question and answer, for review
        (data/vest_turns/NNNNN.jpg + .json). Numbered, not timed: this board's clock
        restarts at the same time on every boot. Never fails a turn."""
        try:
            folder = self.cfg.resolve("data/vest_turns")
            folder.mkdir(parents=True, exist_ok=True)
            numbers = [int(f.stem) for f in folder.glob("*.json") if f.stem.isdigit()]
            name = f"{max(numbers, default=0) + 1:05d}"
            if image:
                (folder / f"{name}.jpg").write_bytes(base64.b64decode(image))
            record = {k: result.get(k) for k in ("question", "answer", "source", "speech_to_text_s",
                                                  "first_sentence_s", "total_s", "detections")}
            record.update(board_time=time.strftime("%Y-%m-%d %H:%M:%S"),
                          photo=f"{name}.jpg" if image else None,
                          grounding=result.get("grounding", {}).get("context"))
            (folder / f"{name}.json").write_text(json.dumps(record, indent=1))
        except Exception:
            log.exception("Could not save the turn for review")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        return

    def json(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/health":
            self.json(404, {"error": "Not found"})
            return
        r = self.server.runtime
        self.json(200, {"ready": r.llm.health(timeout_s=0.5), "stt_ready": r.stt is not None,
                        "busy": r.lock.locked(), "model": r.cfg.llm.model})

    def do_POST(self):
        if self.path != "/ask":
            self.json(404, {"error": "Not found"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                self.json(413, {"error": "Request is too large or empty"})
                self.close_connection = True
                return
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
        except (ValueError, json.JSONDecodeError):
            self.json(400, {"error": "Invalid request"})
            return
        runtime = self.server.runtime
        if not runtime.lock.acquire(blocking=False):
            self.json(409, {"error": "The previous question is still running"})
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(event):
                self.wfile.write(json.dumps(event).encode() + b"\n")
                self.wfile.flush()

            try:
                result = runtime.ask(payload, emit)
                emit(result)
                log.info("Turn complete: source=%s first_sentence_s=%s total_s=%.3f",
                         result["source"], result["first_sentence_s"], result["total_s"])
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                log.exception("Local assistant turn failed")
                emit({"type": "error", "message": str(exc)[:200]})
        finally:
            runtime.lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.jetson.yaml")
    parser.add_argument("--port", type=int, default=8082)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    runtime = Runtime(load_config(args.config))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    server.runtime = runtime
    log.info("Offline assistant bridge listening on 127.0.0.1:%d", args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
