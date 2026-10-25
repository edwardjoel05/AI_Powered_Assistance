"""Command line entry point.

    python -m apa_local check                 # what works on this machine
    python -m apa_local text                  # type questions (no mic needed)
    python -m apa_local run                   # push-to-talk with mic, camera, speaker
    python -m apa_local transcribe file.wav   # test offline speech-to-text
    python -m apa_local bench --image x.jpg   # LLM speed/memory numbers for the report
"""

from __future__ import annotations

import argparse
import csv
import logging
import platform
import statistics
import subprocess
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from .assistant import Assistant
from .camera import encode_frame, open_camera
from .config import Config, load_config
from .hardware import FakeHardware, SystemHardware
from .llm import LocalLlm
from .profile import UserProfile, profile_needs_redo
from .prompt import PromptBudget, build_messages
from .stt import create_stt
from .tts import Speaker

log = logging.getLogger("apa_local")


# --------------------------------------------------------------------------- setup
def make_llm(cfg: Config) -> LocalLlm:
    c = cfg.llm
    return LocalLlm(c.base_url, c.model, c.max_tokens, c.temperature, c.request_timeout_s,
                    c.max_sentences)


def make_assistant(cfg: Config, speaker: Speaker | None, fake_hw: bool) -> Assistant:
    profile_path = cfg.resolve(cfg.memory.profile_path)
    hw = FakeHardware() if fake_hw else SystemHardware(cfg.hardware.allow_power_commands,
                                                       cfg.hardware.alsa_control)
    return Assistant(
        llm=make_llm(cfg),
        hardware=hw,
        profile=UserProfile.load(profile_path),
        profile_path=profile_path,
        speak=speaker.say if speaker else (lambda s: print(f"Device: {s}")),
        stop_speaking=speaker.stop if speaker else (lambda: None),
        wait_speech=speaker.wait if speaker else (lambda: None),
        budget=PromptBudget(cfg.llm.context_tokens, cfg.llm.max_tokens, cfg.llm.image_tokens),
        volume_step=cfg.hardware.volume_step,
        max_notes=cfg.memory.max_notes,
        history_turns=cfg.memory.history_turns,
    )


def greet(assistant: Assistant) -> None:
    if not assistant.llm or not assistant.llm.health():
        print("! LLM server not reachable; voice commands still work. See README to start llama-server.")
    profile = assistant.profile
    if profile_needs_redo(profile):
        # Saved by an older version that kept greetings or noise ("Hello, Can", "[MUSIC PLAYING]").
        print("! Saved profile looks wrong; running setup again.")
        profile.clear()
    if not profile.onboarded:
        assistant.start_onboarding()
    else:
        name = assistant.profile.name
        assistant.speak(f"Ready{', ' + name if name else ''}.")


def append_csv(path: Path, row: dict) -> None:
    """Append a row; if the file has older columns, move it aside instead of mixing formats."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(newline="") as f:
            header = next(csv.reader(f), [])
        if header != list(row):
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            path.rename(path.with_name(f"{path.stem}.old-{stamp}{path.suffix}"))
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def log_row(cfg: Config, row: dict) -> None:
    append_csv(cfg.resolve("data/latency_log.csv"), row)


def timing_line(r) -> str:
    """Where the time went: reading the prompt (mostly the image) vs writing the answer."""
    parts = [f"first sentence {r.first_sentence_s or 0:.2f}s", f"total {r.total_s:.2f}s"]
    if r.prompt_ms is not None:
        parts.append(f"reading prompt {r.prompt_ms / 1000:.2f}s ({r.prompt_tokens or '?'} tokens)")
    if r.tokens_per_s:
        parts.append(f"writing {r.tokens_per_s:.1f} tok/s")
    return ", ".join(parts)


# Shorter than this is a key bounce or an accidental double press, not speech.
MIN_RECORDING_S = 0.4


def load_frame(path: str):
    import cv2

    frame = cv2.imread(path)
    if frame is None:
        sys.exit(f"Can't read image {path}")
    return frame


def load_image(path: str, cfg: Config) -> str:
    """Image file -> base64 JPEG, downscaled exactly like live camera frames."""
    return encode_frame(load_frame(path), cfg.camera.max_width, cfg.camera.jpeg_quality)


def fresh_copy(frame, n: int, cfg: Config) -> str:
    """The same photo with a small corner patch changed, so it is a different image each
    run. A single changed pixel was erased by JPEG compression and the server reused the
    cached image (0.07 s instead of ~2.5 s on the Mac). bench also sends cache_prompt=false."""
    f = frame.copy()
    f[:16, :16] = [(n * 37) % 256, (n * 91) % 256, (n * 53) % 256]
    return encode_frame(f, cfg.camera.max_width, cfg.camera.jpeg_quality)


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """WAV directly; anything else through ffmpeg if installed."""
    if path.suffix.lower() == ".wav":
        with wave.open(str(path)) as w:
            if w.getsampwidth() != 2:
                raise ValueError("only 16-bit WAV supported; convert with ffmpeg")
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            if w.getnchannels() > 1:
                data = data.reshape(-1, w.getnchannels()).mean(axis=1).astype(np.int16)
            return data, w.getframerate()
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1",
                          "-ar", "16000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.int16), 16000


# ------------------------------------------------------------------------ commands
def cmd_text(cfg: Config, args: argparse.Namespace) -> None:
    speaker = Speaker(cfg.tts.backend if args.speak else "log", cfg.tts.rate_wpm,
                      printer=lambda s: print(s))
    assistant = make_assistant(cfg, speaker, args.fake_hw)
    camera = open_camera(cfg.camera.enabled and not args.no_camera and not args.image,
                         cfg.camera.source, cfg.camera.max_width, cfg.camera.jpeg_quality)
    fixed_image = load_image(args.image, cfg) if args.image else None
    greet(assistant)
    speaker.wait()
    try:
        while True:
            try:
                text = input("\nYou: ").strip()
            except EOFError:
                break
            if text.lower() in ("q", "quit", "exit"):
                break
            image = fixed_image or (camera.jpeg_b64() if camera and cfg.llm.send_image else None)
            reply = assistant.handle(text, image if cfg.llm.send_image else None)
            speaker.wait()
            if reply.llm:
                print(f"  [{reply.source}] {timing_line(reply.llm)}")
    finally:
        if camera:
            camera.close()
        speaker.close()


def cmd_run(cfg: Config, args: argparse.Namespace) -> None:
    from .audio import Recorder, create_trigger

    stt = create_stt(cfg.stt.backend, cfg.resolve(cfg.stt.model_dir), cfg.stt.num_threads)
    if stt is None:
        sys.exit("run needs speech-to-text; set stt.backend in config.yaml")
    speaker = Speaker(cfg.tts.backend, cfg.tts.rate_wpm)
    assistant = make_assistant(cfg, speaker, args.fake_hw)
    camera = open_camera(cfg.camera.enabled, cfg.camera.source, cfg.camera.max_width,
                         cfg.camera.jpeg_quality)
    recorder = Recorder(cfg.audio.sample_rate, cfg.audio.max_record_s)
    trigger = create_trigger(cfg.trigger.kind, cfg.trigger.gpio_pin, cfg.trigger.active_low)
    pool = ThreadPoolExecutor(max_workers=1)
    greet(assistant)
    try:
        while trigger.wait_press():
            speaker.stop()  # pressing the button interrupts whatever it was saying
            recorder.start()
            trigger.wait_release(cfg.audio.max_record_s, recorder.full)
            audio = recorder.stop()
            t_release = time.perf_counter()
            if len(audio) < MIN_RECORDING_S * cfg.audio.sample_rate:
                print("  (too short, ignored; hold to talk, or press Enter, speak, then Enter)")
                continue
            # Grab the frame at release time, in parallel with speech-to-text.
            frame = pool.submit(lambda: camera.jpeg_b64() if camera and cfg.llm.send_image else None)
            text = stt.transcribe(audio, cfg.audio.sample_rate)
            image = frame.result()
            image_sent = image is not None
            t_stt = time.perf_counter()
            print(f"You: {text or '(nothing heard)'}")
            reply = assistant.handle(text, image)
            t_done = time.perf_counter()
            r = reply.llm
            if r:
                print(f"  [{timing_line(r)}; speech-to-text {t_stt - t_release:.2f}s]")
            log_row(cfg, {
                "time": datetime.now().isoformat(timespec="seconds"),
                "question": text, "source": reply.source,
                "command": reply.command.value if reply.command else "",
                "audio_s": round(len(audio) / cfg.audio.sample_rate, 2),
                "stt_s": round(t_stt - t_release, 2),
                "llm_first_sentence_s": round(r.first_sentence_s, 2) if r and r.first_sentence_s else "",
                "llm_total_s": round(r.total_s, 2) if r else "",
                "tokens_per_s": round(r.tokens_per_s, 1) if r and r.tokens_per_s else "",
                "prompt_tokens": r.prompt_tokens if r and r.prompt_tokens else "",
                "prompt_s": round(r.prompt_ms / 1000, 2) if r and r.prompt_ms is not None else "",
                "release_to_reply_s": round(t_done - t_release, 2),
                "image": image_sent if r else "",
                "answer": reply.text,
            })
    except KeyboardInterrupt:
        pass
    finally:
        trigger.close()
        if camera:
            camera.close()
        speaker.close()
        pool.shutdown(wait=False)


def cmd_transcribe(cfg: Config, args: argparse.Namespace) -> None:
    stt = create_stt("sherpa_whisper", cfg.resolve(args.model_dir or cfg.stt.model_dir),
                     cfg.stt.num_threads)
    audio, rate = read_audio(Path(args.file))
    t0 = time.perf_counter()
    text = stt.transcribe(audio, rate)
    dt = time.perf_counter() - t0
    print(text)
    print(f"\n[{len(audio) / rate:.1f}s of audio in {dt:.2f}s = {len(audio) / rate / max(dt, 1e-6):.1f}x real time]",
          file=sys.stderr)


def memory_snapshot() -> dict:
    """Available system memory. On the Jetson this is shared with the GPU."""
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                info[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return {"mem_total_mb": info.get("MemTotal", ""), "mem_available_mb": info.get("MemAvailable", "")}


DEFAULT_BENCH_QUESTIONS = [
    "What's in front of me?",
    "Is there a door, and which side is it on?",
    "Is the path ahead clear?",
    "Can you read any signs?",
    "Is there an empty chair nearby?",
]


def cmd_bench(cfg: Config, args: argparse.Namespace) -> None:
    llm = make_llm(cfg)
    if not llm.health():
        sys.exit(f"LLM server not reachable at {cfg.llm.base_url}. Start llama-server first.")
    frame = load_frame(args.image) if args.image else None
    budget = PromptBudget(cfg.llm.context_tokens, cfg.llm.max_tokens, cfg.llm.image_tokens)
    profile = UserProfile.load(cfg.resolve(cfg.memory.profile_path))
    llm.chat([{"role": "user", "content": "Reply with OK."}], max_tokens=5)  # warm-up
    # --compare-image runs every question with and without the image, to show how much
    # of the wait is the model reading the picture.
    has_image = frame is not None
    modes = ["image", "text only"] if (has_image and args.compare_image) else \
        ["image" if has_image else "text only"]
    out = cfg.resolve("data/bench.csv")
    rows = []
    for i in range(args.runs):
        q = DEFAULT_BENCH_QUESTIONS[i % len(DEFAULT_BENCH_QUESTIONS)]
        for mode in modes:
            img = fresh_copy(frame, i + 1, cfg) if mode == "image" else None
            messages, est = build_messages(q, img, profile, [], budget)
            r = llm.chat(messages, cache_prompt=False)
            row = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "host": platform.node(), "label": args.label, "mode": mode, "question": q,
                "first_sentence_s": round(r.first_sentence_s or 0, 2), "total_s": round(r.total_s, 2),
                "prompt_s": round(r.prompt_ms / 1000, 2) if r.prompt_ms is not None else "",
                "prompt_tokens": r.prompt_tokens or est, "completion_tokens": r.completion_tokens or "",
                "tokens_per_s": round(r.tokens_per_s, 1) if r.tokens_per_s else "",
                **memory_snapshot(), "answer": r.text,
            }
            rows.append(row)
            append_csv(out, row)
            print(f"{i + 1}/{args.runs} [{mode:9}] {timing_line(r)} | {r.text}")
    print()
    for mode in modes:
        firsts = [r["first_sentence_s"] for r in rows if r["mode"] == mode]
        prompts = [r["prompt_s"] for r in rows if r["mode"] == mode and r["prompt_s"] != ""]
        extra = f", reading prompt median {statistics.median(prompts):.2f}s" if prompts else ""
        print(f"{mode:9}: first sentence median {statistics.median(firsts):.2f}s, "
              f"worst {max(firsts):.2f}s{extra}")
    print(f"Rows appended to {out}")


def cmd_check(cfg: Config, args: argparse.Namespace) -> None:
    def line(ok: bool | None, what: str, detail: str = "") -> None:
        mark = {True: "ok ", False: "NO ", None: " - "}[ok]
        print(f"[{mark}] {what}{': ' + detail if detail else ''}")

    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    llm = make_llm(cfg)
    line(llm.health(), "LLM server", cfg.llm.base_url)
    model_dir = cfg.resolve(cfg.stt.model_dir)
    line(model_dir.is_dir(), "speech-to-text model", str(model_dir))
    import importlib.util
    has_sherpa = importlib.util.find_spec("sherpa_onnx") is not None
    line(has_sherpa, "sherpa-onnx installed", "" if has_sherpa else "pip install sherpa-onnx")
    try:
        import sounddevice as sd
        dev = sd.query_devices(kind="input")
        line(True, "microphone", dev.get("name", "?"))
    except Exception as e:
        line(False, "microphone", str(e))
    cam = open_camera(cfg.camera.enabled, cfg.camera.source, cfg.camera.max_width, cfg.camera.jpeg_quality)
    if cam:
        time.sleep(0.8)
        line(cam.jpeg_b64() is not None, "camera", str(cfg.camera.source))
        cam.close()
    else:
        line(None if not cfg.camera.enabled else False, "camera", str(cfg.camera.source))
    from .tts import pick_backend
    backend = pick_backend(cfg.tts.backend)
    line(backend != "log", "speech output", backend)
    hw = SystemHardware(cfg.hardware.allow_power_commands, cfg.hardware.alsa_control)
    v = hw.get_volume()
    line(v is not None, "volume control", f"{v}%" if v is not None else "amixer/osascript failed")
    b = hw.battery_percent()
    line(b is not None, "battery reading", f"{b:.0f}%" if b is not None else "not available")
    line(None, "power commands", "enabled" if cfg.hardware.allow_power_commands else "disabled (safe default)")
    print(memory_snapshot())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="apa_local", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="path to config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("text", help="type questions instead of speaking")
    p.add_argument("--image", help="use this image instead of the camera")
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--speak", action="store_true", help="also speak replies aloud")
    p.add_argument("--fake-hw", action="store_true", help="simulate volume/battery")

    p = sub.add_parser("run", help="push-to-talk with mic, camera and speaker")
    p.add_argument("--fake-hw", action="store_true")

    p = sub.add_parser("transcribe", help="transcribe an audio file offline")
    p.add_argument("file")
    p.add_argument("--model-dir")

    p = sub.add_parser("bench", help="measure LLM latency and memory")
    p.add_argument("--image", help="test image (recommended: a frame from the vest camera)")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--label", default="", help="e.g. model name, for the results table")
    p.add_argument("--compare-image", action="store_true",
                   help="run each question with and without the image")

    sub.add_parser("check", help="check what works on this machine")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    {"text": cmd_text, "run": cmd_run, "transcribe": cmd_transcribe,
     "bench": cmd_bench, "check": cmd_check}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
