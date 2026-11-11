"""Command line entry point.

    python -m apa_local check                 # what works on this machine
    python -m apa_local text                  # type questions (no mic needed)
    python -m apa_local run                   # push-to-talk with mic, camera, speaker
    python -m apa_local transcribe file.wav   # test offline speech-to-text
    python -m apa_local bench --image x.jpg   # LLM speed/memory numbers for the report
    python -m apa_local replay --log other/latency_log.csv   # same photos, asked again
    python -m apa_local report                # plain summary of all the data
"""

from __future__ import annotations

import argparse
import base64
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

from .assistant import Assistant, finish_answer
from .camera import READ_MAX_PIXELS, encode_frame, open_camera
from .config import PROJECT_DIR, Config, load_config
from .detections import CombinedDetector, SharedHazards, add_hazards, create_detector, load_detections_file
from .detections import prompt_text as detection_prompt
from .detections import summary as detection_summary
from .hardware import FakeHardware, SystemHardware
from .llm import LocalLlm
from .profile import UserProfile, profile_needs_redo
from .prompt import PromptBudget, build_messages, is_reading_question
from .report import BENCH_COLUMNS, LATENCY_COLUMNS, REPLAY_COLUMNS, normalize, summarize
from .stt import create_stt
from .tts import Speaker

log = logging.getLogger("apa_local")


# --------------------------------------------------------------------------- setup
def make_llm(cfg: Config) -> LocalLlm:
    c = cfg.llm
    return LocalLlm(c.base_url, c.model, c.max_tokens, c.temperature, c.request_timeout_s,
                    c.max_sentences, c.presence_penalty)


def make_detector(cfg: Config):
    d = cfg.detection
    source = d.source
    if source == "auto":
        # Same config on every machine: PyTorch YOLO where it's installed (Mac), the ONNX
        # export through OpenCV where that file exists (Jetson), otherwise no detector.
        import importlib.util
        if importlib.util.find_spec("ultralytics") is not None:
            source = "yolo"
        elif cfg.resolve(d.model).with_suffix(".onnx").is_file():
            source = "onnx"
        else:
            log.info("no object detector here (see docs/REFERENCE.md)")
            return None
    model = d.model
    if source in ("yolo", "onnx"):
        path = cfg.resolve(d.model)
        if source == "onnx":
            path = path.with_suffix(".onnx")  # models/yolo11s.pt -> models/yolo11s.onnx
        path.parent.mkdir(parents=True, exist_ok=True)
        model = str(path)
    base = create_detector(source, model, d.min_confidence, d.max_age_s, d.backend)
    if base is None:
        return base
    extras = make_hazard_detectors(cfg)
    return CombinedDetector(base, extras) if extras else base


def make_hazard_detectors(cfg: Config, need_onnxruntime: bool = False) -> list:
    """The detection.hazard_models that could be loaded (stairs, doors, railings, poles), to
    run next to another detector's boxes: make_detector here, the vest bridge in
    jetson_service. [] when none are set."""
    d = cfg.detection
    paths = list(d.hazard_models) + ([d.hazard_model] if d.hazard_model else [])
    return [e for e in (_hazard_source(cfg, m, need_onnxruntime) for m in paths) if e is not None]


def _hazard_source(cfg: Config, entry: str, need_onnxruntime: bool = False):
    """One hazard_models entry: an ONNX model run here, or "file:..." = V0.2's shared boxes."""
    d = cfg.detection
    if entry.startswith("file:"):
        try:
            return SharedHazards(entry[5:], cfg.resolve(d.hazard_vocab), d.max_age_s)
        except Exception as e:
            log.warning("hazard boxes from V0.2 unavailable: %s", e)
            return None
    # Always onnxruntime when installed, whatever detection.backend says: the Jetson's OpenCV 4.8
    # scores YOLO-World wrongly (RESULTS section 25), which would mean false stairs warnings.
    # need_onnxruntime (the vest bridge): without onnxruntime the model is left out instead.
    return create_detector("onnx", str(cfg.resolve(entry)), d.hazard_min_confidence, d.max_age_s,
                           "onnxruntime" if need_onnxruntime else "auto")


def detect(detector, frame):
    """Detector output for one frame, or None (no detector / it failed). Never raises."""
    if detector is None:
        return None
    try:
        return detector.detect(frame)
    except Exception as e:
        log.warning("object detector failed: %s", e)
        return None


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
        history_answers=cfg.memory.history_answers,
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
    """Append a row; if the file has older columns, move it to old/ instead of mixing formats."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(newline="") as f:
            header = next(csv.reader(f), [])
        if header != list(row):
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            old = path.parent / "old"  # out of the way, still read by `report`
            old.mkdir(exist_ok=True)
            path.rename(old / f"{path.stem}.old-{stamp}{path.suffix}")
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def log_row(cfg: Config, row: dict) -> None:
    append_csv(cfg.resolve("data/latency_log.csv"), row)


def save_frame(cfg: Config, image_b64: str | None) -> str:
    """Save the exact JPEG the model gets, so answers can be checked against it.
    Returns the file name for the log ("" if nothing was saved)."""
    if not image_b64 or not cfg.debug.save_frames:
        return ""
    folder = cfg.resolve("data/frames")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        # Names must sort in save order, because pruning deletes the first ones. A timestamp
        # alone isn't enough: the wall clock can step backwards (time sync), which made the
        # newest frame sort first and get deleted. So never sort before the newest file.
        existing = sorted(folder.glob("*.jpg"))
        name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3] + "-001.jpg"
        if existing and name <= existing[-1].name:
            base, _, num = existing[-1].stem.rpartition("-")
            if len(num) == 3 and num.isdigit() and int(num) < 999:
                name = f"{base}-{int(num) + 1:03d}.jpg"
            else:  # older naming ("...-338.jpg") or counter full; "z" sorts after "."
                name = existing[-1].stem + "z-001.jpg"
        (folder / name).write_bytes(base64.b64decode(image_b64))
        old = sorted(folder.glob("*.jpg"))  # save order, see above
        for f in old[:max(0, len(old) - cfg.debug.max_saved_frames)]:
            f.unlink(missing_ok=True)
        return name
    except OSError as e:
        log.warning("couldn't save frame: %s", e)
        return ""


def result_row(question: str, reply, frame_file: str, image_sent: bool, *, audio_s="",
               stt_s=None, release_to_first_word=None, release_to_end=None,
               release_to_first_sound=None, prewarmed: bool = False) -> dict:
    """One latency_log.csv row; columns and meanings are in report.LATENCY_COLUMNS."""
    r = reply.llm

    def rnd(v, n=2):
        return round(v, n) if v is not None else ""

    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "answer": reply.text,
        "handled_by": reply.source,
        "command": reply.command.value if reply.command else "",
        "wait_for_first_sound_s": rnd(release_to_first_sound),
        "wait_for_first_word_s": rnd(release_to_first_word),
        "wait_for_full_answer_s": rnd(release_to_end),
        "question_length_s": audio_s,
        "speech_to_text_s": rnd(stt_s),
        "image_reading_s": rnd(r.prompt_ms / 1000) if r and r.prompt_ms is not None else "",
        "tokens_read": r.prompt_tokens if r and r.prompt_tokens else "",
        "writing_speed_tok_per_s": rnd(r.tokens_per_s, 1) if r and r.tokens_per_s else "",
        "model_first_sentence_s": rnd(r.first_sentence_s) if r and r.first_sentence_s else "",
        "model_total_s": rnd(r.total_s) if r else "",
        "image_read_early": prewarmed if r else "",
        "image_sent": image_sent if r else "",
        "photo_file": frame_file if r else "",
    }
    assert list(row) == [c for c, _ in LATENCY_COLUMNS]
    return row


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


def reading_photo(cfg: Config, question: str, camera=None, frame=None) -> str | None:
    """A sharper photo for questions about text, or None to keep the normal one.

    At 640 px the model read the "Hop Inn" pub sign as "Pep Inn" and called small signs
    unreadable. The photo is retaken after the question, so the early read is lost and the
    answer comes ~1 s later; only text questions pay that."""
    width = cfg.camera.read_width
    if not width or width <= cfg.camera.max_width or not is_reading_question(question):
        return None
    if frame is not None:
        return encode_frame(frame, width, cfg.camera.jpeg_quality, READ_MAX_PIXELS)
    if camera is not None:
        return camera.jpeg_b64(width, READ_MAX_PIXELS)
    return None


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
                      printer=lambda s: print(s), voice=cfg.resolve(cfg.tts.voice),
                      threads=cfg.tts.threads)
    assistant = make_assistant(cfg, speaker, args.fake_hw)
    camera = open_camera(cfg.camera.enabled and not args.no_camera and not args.image,
                         cfg.camera.source, cfg.camera.max_width, cfg.camera.jpeg_quality)
    fixed_frame = load_frame(args.image) if args.image else None
    fixed_image = load_image(args.image, cfg) if args.image else None
    detector = make_detector(cfg)
    pool = ThreadPoolExecutor(max_workers=1)
    greet(assistant)
    speaker.wait()
    try:
        while True:
            # Take the picture before typing starts and let the model read it meanwhile.
            image = frame = None
            if cfg.llm.send_image:
                frame = fixed_frame if fixed_frame is not None else (camera.frame() if camera else None)
                image = fixed_image or (encode_frame(frame, cfg.camera.max_width, cfg.camera.jpeg_quality)
                                        if frame is not None else None)
            found = pool.submit(detect, detector, frame) if image is not None else None
            warm = (pool.submit(lambda: assistant.prewarm(image, found.result()))
                    if (image and cfg.llm.prewarm) else None)
            try:
                text = input("\nYou: ").strip()
            except EOFError:
                break
            if text.lower() in ("q", "quit", "exit"):
                break
            t0 = time.perf_counter()
            speaker.mark()
            if image and cfg.llm.send_image:
                image = reading_photo(cfg, text, camera, fixed_frame) or image
            frame_file = save_frame(cfg, image) if not fixed_image else ""
            seen = found.result() if found else None
            reply = assistant.handle(text, image, seen)
            t_end = time.perf_counter()
            t_sound = speaker.first_sound_after_mark()
            speaker.wait()
            r = reply.llm
            if r:
                print(f"  [{reply.source}] {timing_line(r)}"
                      + (f"; first sound {t_sound - t0:.2f}s" if t_sound else "")
                      + (f"; image saved as data/frames/{frame_file}" if frame_file else ""))
            log_row(cfg, result_row(
                text, reply, frame_file, image is not None,
                release_to_first_word=(r.first_sentence_s if r and r.first_sentence_s else None),
                release_to_end=t_end - t0, release_to_first_sound=(t_sound - t0 if t_sound else None),
                prewarmed=bool(warm and warm.done() and warm.result())))
    finally:
        pool.shutdown(wait=False)
        if camera:
            camera.close()
        speaker.close()


def cmd_run(cfg: Config, args: argparse.Namespace) -> None:
    from .audio import Recorder, create_trigger

    stt = create_stt(cfg.stt.backend, cfg.resolve(cfg.stt.model_dir), cfg.stt.num_threads)
    if stt is None:
        sys.exit("run needs speech-to-text; set stt.backend in config.yaml")
    speaker = Speaker(cfg.tts.backend, cfg.tts.rate_wpm, voice=cfg.resolve(cfg.tts.voice), threads=cfg.tts.threads)
    assistant = make_assistant(cfg, speaker, args.fake_hw)
    camera = open_camera(cfg.camera.enabled, cfg.camera.source, cfg.camera.max_width,
                         cfg.camera.jpeg_quality)
    recorder = Recorder(cfg.audio.sample_rate, cfg.audio.max_record_s)
    trigger = create_trigger(cfg.trigger.kind, cfg.trigger.gpio_pin, cfg.trigger.active_low)
    detector = make_detector(cfg)
    pool = ThreadPoolExecutor(max_workers=1)
    greet(assistant)
    try:
        while trigger.wait_press():
            speaker.stop()  # pressing the button interrupts whatever it was saying
            # Picture at press time; the model starts reading it while the user talks.
            frame = camera.frame() if camera and cfg.llm.send_image else None
            image = (encode_frame(frame, cfg.camera.max_width, cfg.camera.jpeg_quality)
                     if frame is not None else None)
            # Detector first (its result is part of the prompt), then the early photo read.
            found = pool.submit(detect, detector, frame) if image is not None else None
            warm = (pool.submit(lambda: assistant.prewarm(image, found.result()))
                    if (image and cfg.llm.prewarm) else None)
            recorder.start()
            trigger.wait_release(cfg.audio.max_record_s, recorder.full)
            audio = recorder.stop()
            t_release = time.perf_counter()
            speaker.mark()  # "wait for first sound" starts here
            if len(audio) < MIN_RECORDING_S * cfg.audio.sample_rate:
                print("  (too short, ignored; hold to talk, or press Enter, speak, then Enter)")
                continue
            text = stt.transcribe(audio, cfg.audio.sample_rate)
            t_stt = time.perf_counter()
            print(f"You: {text or '(nothing heard)'}")
            if image:
                image = reading_photo(cfg, text, camera) or image
            frame_file = save_frame(cfg, image)
            prewarm_done = bool(warm and warm.done())
            seen = found.result() if found else None
            reply = assistant.handle(text, image, seen)
            t_done = time.perf_counter()
            r = reply.llm
            first_word = (t_stt - t_release + r.first_sentence_s) if r and r.first_sentence_s else None
            t_sound = speaker.first_sound_after_mark()
            first_sound = t_sound - t_release if t_sound else None
            if r:
                print(f"  [{timing_line(r)}; speech-to-text {t_stt - t_release:.2f}s"
                      + (f"; release -> text ready {first_word:.2f}s" if first_word else "")
                      + (f"; release -> first sound {first_sound:.2f}s" if first_sound else "")
                      + (f"; image saved as data/frames/{frame_file}" if frame_file else "") + "]")
            log_row(cfg, result_row(
                text, reply, frame_file, image is not None,
                audio_s=round(len(audio) / cfg.audio.sample_rate, 2), stt_s=t_stt - t_release,
                release_to_first_word=first_word, release_to_end=t_done - t_release,
                release_to_first_sound=first_sound,
                prewarmed=prewarm_done and bool(warm.result())))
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
    return {"memory_total_mb": info.get("MemTotal", ""), "memory_free_mb": info.get("MemAvailable", "")}


DEFAULT_BENCH_QUESTIONS = [
    "What's in front of me?",
    "Is there a door, and which side is it on?",
    "Is the path ahead clear?",
    "Can you read any signs?",
    "Is there an empty chair nearby?",
]


def cmd_bench(cfg: Config, args: argparse.Namespace) -> None:
    import dataclasses
    import threading

    if args.width:
        cfg = dataclasses.replace(cfg, camera=dataclasses.replace(cfg.camera, max_width=args.width))
    llm = make_llm(cfg)
    if not llm.health():
        sys.exit(f"LLM server not reachable at {cfg.llm.base_url}. Start llama-server first.")
    frame = load_frame(args.image) if args.image else None
    budget = PromptBudget(cfg.llm.context_tokens, cfg.llm.max_tokens, cfg.llm.image_tokens)
    profile = UserProfile.load(cfg.resolve(cfg.memory.profile_path))
    llm.chat([{"role": "user", "content": "Reply with OK."}], max_tokens=5)  # warm-up
    has_image = frame is not None
    # image          : new image each run, nothing cached (cost of a fresh camera frame)
    # text only      : --compare-image; how much of the wait is the picture
    # image+prewarm  : --prewarm; image sent at "button press", question --speak-s later,
    #                  like `run` does. Its first-sentence time is what the user waits
    #                  after letting go of the button (plus speech-to-text).
    modes = ["new image" if has_image else "no image"]
    if has_image and args.compare_image:
        modes.append("no image")
    if has_image and args.prewarm:
        modes.append("image read early")
    out = cfg.resolve("data/bench.csv")
    rows = []
    run_no = 0
    for i in range(args.runs):
        q = DEFAULT_BENCH_QUESTIONS[i % len(DEFAULT_BENCH_QUESTIONS)]
        for mode in modes:
            run_no += 1
            img = fresh_copy(frame, run_no, cfg) if mode != "no image" else None
            now = datetime.now()  # same clock text in both requests so the prefix matches
            messages, _ = build_messages(q, img, profile, [], budget, now)
            if mode == "image read early":
                warm_msgs, _ = build_messages("", img, profile, [], budget, now)
                t = threading.Thread(target=lambda m=warm_msgs: _quiet_chat(llm, m), daemon=True)
                t.start()
                time.sleep(args.speak_s)  # the user talking
                r = llm.chat(messages, cache_prompt=True)
                t.join(timeout=30)
            else:
                r = llm.chat(messages, cache_prompt=False)
            r.text = finish_answer(r.text, profile.name, q)  # as `run` does
            row = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "machine": platform.node(), "label": args.label, "test_type": mode,
                "image_width_px": cfg.camera.max_width if img else "",
                "question": q, "answer": r.text,
                "first_sentence_s": round(r.first_sentence_s or 0, 2),
                "full_answer_s": round(r.total_s, 2),
                "image_reading_s": round(r.prompt_ms / 1000, 2) if r.prompt_ms is not None else "",
                "tokens_read": r.prompt_tokens or "", "tokens_written": r.completion_tokens or "",
                "writing_speed_tok_per_s": round(r.tokens_per_s, 1) if r.tokens_per_s else "",
                **memory_snapshot(),
            }
            assert list(row) == [c for c, _ in BENCH_COLUMNS]
            rows.append(row)
            append_csv(out, row)
            print(f"{i + 1}/{args.runs} [{mode:16}] {timing_line(r)} | {r.text}")
    print()
    for mode in modes:
        firsts = [r["first_sentence_s"] for r in rows if r["test_type"] == mode]
        prompts = [r["image_reading_s"] for r in rows if r["test_type"] == mode and r["image_reading_s"] != ""]
        extra = f", reading prompt typical {statistics.median(prompts):.2f}s" if prompts else ""
        print(f"{mode:16}: first sentence typical {statistics.median(firsts):.2f}s, "
              f"worst {max(firsts):.2f}s{extra}")
    if args.width:
        print(f"(images {args.width} px wide)")
    print(f"Rows appended to {out}")


def _quiet_chat(llm: LocalLlm, messages: list[dict]) -> None:
    try:
        llm.chat(messages, max_tokens=1)
    except Exception as e:  # a failed prewarm only makes that run slower
        log.debug("prewarm failed: %s", e)


def cmd_replay(cfg: Config, args: argparse.Namespace) -> None:
    """Ask the same questions about the same saved frames again, e.g. on the Jetson with
    frames recorded on a Mac, and put the old and new answers side by side."""
    if args.read_width is not None:
        import dataclasses
        cfg = dataclasses.replace(cfg, camera=dataclasses.replace(cfg.camera, read_width=args.read_width))
    log_path = Path(args.log).expanduser()
    frames = Path(args.frames).expanduser() if args.frames else log_path.parent / "frames"
    if not log_path.is_file():
        sys.exit(f"No log at {log_path}")
    llm = make_llm(cfg)
    if not llm.health():
        sys.exit(f"LLM server not reachable at {cfg.llm.base_url}. Start llama-server first.")
    budget = PromptBudget(cfg.llm.context_tokens, cfg.llm.max_tokens, cfg.llm.image_tokens)
    profile = UserProfile.load(cfg.resolve(cfg.memory.profile_path)) if args.with_profile else None
    # --detections DIR: saved boxes per photo (DIR/<photo name>.json, e.g. V0.2's) instead of
    # running the assistant's own detector.
    det_dir = Path(args.detections).expanduser() if getattr(args, "detections", None) else None
    detector = None if (getattr(args, "no_detect", False) or det_dir) else make_detector(cfg)
    # --with-hazards: with --detections, also run the configured hazard models on each photo, as
    # the vest bridge does when detection.hazard_models is set (jetson_service).
    extras = make_hazard_detectors(cfg) if det_dir and getattr(args, "with_hazards", False) else []
    # --clock: the prompt includes the time, and a different minute rewords some answers
    # (section 17 of RESULTS.md). A fixed clock makes two runs differ only by what changed.
    clock = datetime.fromisoformat(args.clock) if getattr(args, "clock", None) else None
    if getattr(args, "min_confidence", None) is not None:
        # Test-only: the thresholds were tuned for the assistant's own YOLO; YOLO-World
        # (V0.2) scores lower (median 0.36 on the test photos), so most of its boxes are dropped.
        from . import detections as det_mod
        det_mod.DEFAULT_MIN_CONFIDENCE = args.min_confidence
        det_mod.MIN_CONFIDENCE = {"person": args.min_confidence}
    # --split dev|test: only that half of a test set with a "split" column (detector/hazards).
    split = getattr(args, "split", None)
    rows = [normalize(r) for r in csv.DictReader(log_path.open()) if not split or r.get("split") == split]
    # A test set (test_sets/<group>/<set>/questions.csv) has no handled_by column and gives the
    # right answer in "expected" instead of an earlier answer.
    rows = [r for r in rows if r.get("photo_file") and r.get("question")
            and r.get("handled_by", "llm") == "llm"]
    for r in rows:
        if r.get("expected") and not r.get("answer"):
            r["answer"] = r["expected"]
    graded = any(r.get("expected") for r in rows)
    todo = [r for r in rows if (frames / r["photo_file"]).is_file()]
    if not todo:
        sys.exit(f"No logged questions with saved frames found (log {log_path}, frames {frames}).")
    if len(todo) < len(rows):
        print(f"({len(rows) - len(todo)} logged frames missing from {frames}, skipped)")
    llm.chat([{"role": "user", "content": "Reply with OK."}], max_tokens=5)  # warm-up
    out = cfg.resolve("data/replay.csv")
    firsts = []
    for i, r in enumerate(todo, 1):
        # Same sizing as the device: normal photo, or a sharper one for text questions.
        frame = load_frame(str(frames / r["photo_file"]))
        sharp = reading_photo(cfg, r["question"], frame=frame)
        image = sharp or encode_frame(frame, cfg.camera.max_width, cfg.camera.jpeg_quality)
        if det_dir:
            seen = load_detections_file(det_dir / (Path(r["photo_file"]).stem + ".json"))
            if seen is None:
                print(f"  (no saved detections for {r['photo_file']} in {det_dir})")
            seen = add_hazards(seen, frame, extras)
        else:
            seen = detect(detector, frame)
        # Each question stands alone (no earlier questions), so follow-ups like
        # "how far is it now?" lose their context; the frame is what's being compared.
        messages, _ = build_messages(r["question"], image, profile, [], budget, now=clock,
                                     detections="" if is_reading_question(r["question"])
                                     else detection_prompt(seen, getattr(args, "hint_style", None) or "summary"))
        res = llm.chat(messages, cache_prompt=False)
        res.text = finish_answer(res.text, profile.name if profile else "", r["question"], seen)  # as `run` does
        firsts.append(res.first_sentence_s or 0)
        row = {
            "time": datetime.now().isoformat(timespec="seconds"), "machine": platform.node(),
            "label": args.label, "photo_file": r["photo_file"], "question": r["question"],
            "answer_before": r.get("answer", ""), "answer_now": res.text,
            "first_sentence_s": round(res.first_sentence_s or 0, 2),
            "full_answer_s": round(res.total_s, 2),
            "image_reading_s": round(res.prompt_ms / 1000, 2) if res.prompt_ms is not None else "",
            "writing_speed_tok_per_s": round(res.tokens_per_s, 1) if res.tokens_per_s else "",
        }
        assert list(row) == [c for c, _ in REPLAY_COLUMNS]
        append_csv(out, row)
        print(f"\n{i}/{len(todo)} {r['photo_file']}  Q: {r['question']}"
              + ("  (sharper photo for reading)" if sharp else ""))
        if seen is not None:
            print(f"  detector: {detection_summary(seen) or 'nothing relevant'}")
        print(f"  {'should say' if graded else 'before'}: {r.get('answer', '')}")
        print(f"  now:    {res.text}")
        free = memory_snapshot().get("memory_free_mb")  # Linux/Jetson only
        print(f"  [{timing_line(res)}" + (f"; memory free {free} MB" if free else "") + "]")
        if free and int(free) < 800:
            print("  WARNING: memory is nearly full; stop and restart llama-server before it freezes")
    print(f"\nfirst sentence typical {statistics.median(firsts):.2f}s, worst {max(firsts):.2f}s "
          f"(new image each time). Rows appended to {out}")


TEST_SETS = PROJECT_DIR / "test_sets"


def cmd_test(cfg: Config, args: argparse.Namespace) -> None:
    """Ask a test set's questions about its photos; each answer is printed next to what is
    really in the photo. Shortcut for `replay` on test_sets/<group>/<set>/questions.csv."""
    from .test_sets import all_sets, set_name
    name = set_name(args.set, TEST_SETS)
    folder = TEST_SETS / name
    if not (folder / "questions.csv").is_file():
        sys.exit(f"No test set {args.set!r}. Choose from: {', '.join(all_sets(TEST_SETS))}")
    if not any(folder.glob("*.jpg")):
        sys.exit(f"No photos in {folder}. Get them with: python scripts/get_test_sets.py {name}")
    label = args.label or f"{name.rsplit('/', 1)[-1]}-{datetime.now():%m%d-%H%M}"
    cmd_replay(cfg, argparse.Namespace(log=str(folder / "questions.csv"), frames=str(folder),
                                       label=label, with_profile=False, read_width=args.read_width,
                                       no_detect=args.no_detect, detections=args.detections,
                                       clock=args.clock, min_confidence=args.min_confidence,
                                       split=args.split, hint_style=args.hint_style,
                                       with_hazards=args.with_hazards))
    print(f"Label: {label}  (open data/replay.csv and filter the label column)")


def cmd_report(cfg: Config, args: argparse.Namespace) -> None:
    data_dir = Path(args.data).expanduser() if args.data else cfg.resolve("data")
    text = summarize(data_dir)
    print(text)
    out = data_dir / "summary.md"
    try:
        out.write_text(text, encoding="utf-8")
        print(f"(also saved to {out})")
    except OSError as e:
        print(f"(couldn't save {out}: {e})")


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
    if cfg.detection.source == "none":
        line(None, "object detector", "off (detection.source: none)")
    else:
        det = make_detector(cfg)
        kind = type(det).__name__ if det is not None else ""
        line(det is not None, "object detector",
             {"YoloDetector": "YOLO (PyTorch)", "OnnxDetector": "YOLO (ONNX through OpenCV)",
              "SharedDetections": "V0.2's shared detections"}.get(kind, "")
             or "none: Mac: pip install -r requirements-detector.txt; Jetson: copy models/yolo11s.onnx")
    from .tts import pick_backend
    backend = pick_backend(cfg.tts.backend, cfg.resolve(cfg.tts.voice))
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
    p.add_argument("--prewarm", action="store_true",
                   help="also time sending the image early, as `run` does on button press")
    p.add_argument("--speak-s", type=float, default=2.0,
                   help="with --prewarm: seconds the user spends asking (default 2)")
    p.add_argument("--width", type=int, help="image width in pixels (default camera.max_width)")

    p = sub.add_parser("replay", help="re-ask logged questions on their saved frames")
    p.add_argument("--log", default=str(PROJECT_DIR / "data" / "latency_log.csv"),
                   help="latency_log.csv from any machine (default: this one's)")
    p.add_argument("--frames", help="folder with the saved frames (default: next to the log)")
    p.add_argument("--label", default="", help="e.g. jetson-25w")
    p.add_argument("--with-profile", action="store_true", help="include this machine's profile")
    p.add_argument("--no-detect", action="store_true", help="don't use the object detector")
    p.add_argument("--detections", help="folder of saved boxes per photo instead of the detector")
    p.add_argument("--hint-style", choices=["summary", "proposals"],
                   help="how boxes are worded for the model (default summary; proposals = the vest)")
    p.add_argument("--with-hazards", action="store_true",
                   help="with --detections: add the configured hazard models' boxes")
    p.add_argument("--clock", help='fixed time for the prompt, e.g. "2026-10-31 15:00"')
    p.add_argument("--min-confidence", type=float, help="test only: one threshold for all boxes")
    p.add_argument("--read-width", type=int,
                   help="sharper-photo width for text questions (default from config; 0 = off)")

    p = sub.add_parser("test", help="run a test set: questions about photos with known answers")
    p.add_argument("set", help="test set, e.g. dev/general_1 or just general_1 (folders in "
                   "test_sets/; old names like set1 still work)")
    p.add_argument("--no-detect", action="store_true", help="don't use the object detector")
    p.add_argument("--detections", help="folder of saved boxes per photo (<photo>.json, e.g. from "
                   "scripts/export_v02_detections.py) instead of the assistant's own detector")
    p.add_argument("--hint-style", choices=["summary", "proposals"],
                   help="how boxes are worded for the model: summary (default, the assistant's own "
                   "detector) or proposals (as the vest bridge does with V0.3's boxes)")
    p.add_argument("--with-hazards", action="store_true",
                   help="with --detections: also run the configured hazard models on each photo "
                   "(stairs, poles), as the vest bridge does when hazard_models is set")
    p.add_argument("--clock", help='fixed time for the prompt, e.g. "2026-10-31 15:00", so two '
                   "runs differ only by what you changed")
    p.add_argument("--min-confidence", type=float,
                   help="test only: one confidence threshold for all detected boxes (default: "
                   "0.35 people, 0.5 others)")
    p.add_argument("--label", default="", help="name for this run (default: set + date)")
    p.add_argument("--read-width", type=int,
                   help="sharper-photo width for text questions (default from config; 0 = off)")
    p.add_argument("--split", choices=["dev", "test"],
                   help="only this half of a set that has a split column (hazards)")

    p = sub.add_parser("report", help="plain summary of everything in data/")
    p.add_argument("--data", help="data folder (default: this machine's data/)")

    sub.add_parser("check", help="check what works on this machine")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    {"text": cmd_text, "run": cmd_run, "transcribe": cmd_transcribe,
     "bench": cmd_bench, "replay": cmd_replay, "test": cmd_test, "report": cmd_report,
     "check": cmd_check}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
