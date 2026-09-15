#!/usr/bin/env python3
# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""V0.3 headless entry: CSI → YOLO → metric depth → SLAM → cues + GPIO PTT voice."""

from __future__ import annotations

import argparse
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

V0_3_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_3_ROOT.parent
V0_1_ROOT = REPO_ROOT / "V0.1"

for path in (str(REPO_ROOT), str(V0_3_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.camera import FrameSource, is_gstreamer_source, is_image_path  # noqa: E402
from src.cue_policy import CuePolicy  # noqa: E402
from src.depth_backend import create_depth_backend  # noqa: E402
from src.detector import YoloDetector  # noqa: E402
from src.frame_builder import build_frame, default_intrinsics  # noqa: E402
from src.gpio_button import GpioButton  # noqa: E402
from src.run_logger import RunLogger  # noqa: E402
from src.speech_adapter import CueSpeechAdapter  # noqa: E402
from src.stt_engine import SttEngine  # noqa: E402
from src.tts_engine import TtsEngine  # noqa: E402
from src.vlm_client import Conversation, LocalVLM  # noqa: E402
from src.spatial.cues import Arbiter, Cue, CuePolicy as SpatialCuePolicy  # noqa: E402
from src.spatial.slam import RGBDSLAM  # noqa: E402
from src.spatial.types import Tracking  # noqa: E402
from src.spatial.world import WorldMap  # noqa: E402
from shared.depth_estimate import DistanceEstimate  # noqa: E402
from shared.jetson_telemetry import JetsonTelemetry  # noqa: E402
from shared.battery_monitor import BatteryMonitor  # noqa: E402


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def parse_source(source: str) -> str | int:
    if source == "synthetic":
        return "synthetic"
    if source.isdigit():
        return int(source)
    return source


def resolve_device(requested: str) -> str:
    normalized = requested.lower()
    if normalized == "auto":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend and mps_backend.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"
    return requested


def resolve_model_paths(
    model_cfg: dict[str, Any],
    model_override: str | None,
) -> tuple[str, str]:
    if model_override:
        override = Path(model_override)
        if not override.is_absolute() and not override.exists():
            for base in (V0_3_ROOT, V0_1_ROOT, REPO_ROOT):
                candidate = base / model_override
                if candidate.exists():
                    return str(candidate.resolve()), str(candidate.resolve())
        return str(override), str(override)

    engine_path = str(model_cfg.get("engine_path", "../V0.1/models/yolo11n.engine"))
    fallback_path = str(model_cfg.get("fallback_path", "../V0.1/yolo11n.pt"))

    def _resolve(path_str: str) -> str:
        p = Path(path_str)
        if p.is_absolute():
            return str(p)
        for base in (V0_3_ROOT, V0_1_ROOT, REPO_ROOT):
            candidate = (base / path_str).resolve()
            if candidate.exists():
                return str(candidate)
        cleaned = path_str
        for prefix in ("../V0.1/", "V0.1/"):
            if cleaned.startswith(prefix):
                candidate = (V0_1_ROOT / cleaned[len(prefix) :]).resolve()
                if candidate.exists():
                    return str(candidate)
        return str((V0_3_ROOT / path_str).resolve())

    engine = _resolve(engine_path)
    fallback = _resolve(fallback_path)
    if not Path(fallback).exists():
        prototype = (
            REPO_ROOT / "local-model-prototype-1" / "webcam-yolo-app" / "yolov8n.pt"
        )
        if prototype.exists():
            fallback = str(prototype)
    return engine, fallback


def camera_intrinsics(camera_cfg: dict[str, Any], width: int, height: int) -> np.ndarray:
    if all(k in camera_cfg for k in ("fx", "fy", "cx", "cy")):
        return np.array(
            [
                [float(camera_cfg["fx"]), 0.0, float(camera_cfg["cx"])],
                [0.0, float(camera_cfg["fy"]), float(camera_cfg["cy"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    return default_intrinsics(width, height)


def apply_nvpmodel(mode: int, apply_it: bool, logger: RunLogger) -> None:
    if not apply_it:
        logger.line(f"nvpmodel skip (apply disabled); target={mode}")
        return
    if shutil.which("nvpmodel") is None:
        logger.line("nvpmodel not on PATH; skip (not a Jetson host)")
        return
    try:
        proc = subprocess.run(
            ["sudo", "nvpmodel", "-m", str(mode)],
            input="no\n",
            text=True,
            check=False,
            capture_output=True,
            timeout=8,
        )
        out = ((proc.stdout or "") + (proc.stderr or "")).strip()
        if "Reboot required" in out or proc.returncode != 0:
            logger.line(f"nvpmodel -m {mode} not applied live")
            if out:
                for line in out.splitlines()[:4]:
                    logger.line(f"  nvpmodel: {line}")
            return
        query = subprocess.run(
            ["sudo", "nvpmodel", "-q"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        logger.line(f"nvpmodel now: {(query.stdout or '').strip()}")
    except Exception as exc:  # noqa: BLE001
        logger.line(f"nvpmodel skip: {exc}")


def rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI Powered Assistance V0.3: headless spatial + local voice"
    )
    parser.add_argument("--config", default=str(V0_3_ROOT / "config.yaml"))
    parser.add_argument("--source", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--no-slam", action="store_true")
    parser.add_argument("--no-stt", action="store_true")
    parser.add_argument("--no-vlm", action="store_true")
    parser.add_argument("--no-gpio", action="store_true")
    parser.add_argument(
        "--tts-backend", default=None, choices=["log", "pyttsx3", "system"]
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--backend", default=None, help="world | coco | auto")
    parser.add_argument("--log-every", type=float, default=None)
    parser.add_argument("--out", default=None, help="Run artifact directory")
    parser.add_argument("--depth-backend", default=None, help="depth_anything_v2 | stub")
    return parser


def run_loop(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    camera_cfg = config["camera"]
    model_cfg = config["model"]
    tts_cfg = config.get("tts") or {}
    depth_cfg = dict(config.get("depth") or {})
    runtime_cfg = config.get("runtime") or {}
    power_cfg = config.get("power") or {}
    gpio_cfg = config.get("gpio") or {}
    audio_cfg = config.get("audio") or {}
    stt_cfg = config.get("stt") or {}
    vlm_cfg = config.get("vlm") or {}
    slam_cfg = config.get("slam") or {}
    log_cfg = config.get("logging") or {}

    if args.depth_backend:
        depth_cfg["backend"] = args.depth_backend

    log_dir = Path(args.out) if args.out else (
        V0_3_ROOT / str(log_cfg.get("dir", "runs")) / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    tee = Path.home() / "apa-v03.log" if bool(log_cfg.get("tee_home_log", True)) else None
    logger = RunLogger(
        log_dir,
        tee_path=tee,
        frame_every_n=int(log_cfg.get("frame_every_n", 5)),
        save_debug_frames=bool(log_cfg.get("save_debug_frames", False)),
    )
    git = logger.git_snapshot(REPO_ROOT)
    logger.set_run_meta(git=git, config_path=str(Path(args.config).resolve()))
    logger.line("======== APA V0.3 headless start ========")

    stop = {"flag": False}

    def _handle_stop(_signum: int, _frame: Any) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    nvp_mode = int(power_cfg.get("nvpmodel_mode", 2))
    apply_nvpmodel(nvp_mode, bool(power_cfg.get("apply_nvpmodel", True)), logger)

    if args.source is not None:
        source = parse_source(args.source)
    elif camera_cfg.get("source") is not None:
        raw = camera_cfg["source"]
        source = parse_source(str(raw)) if not isinstance(raw, int) else raw
    else:
        source = camera_cfg["device_index"]
    device = resolve_device(args.device or model_cfg.get("device", "auto"))
    engine_path, fallback_path = resolve_model_paths(model_cfg, args.model)

    tts_enabled = bool(tts_cfg.get("enabled", True)) and not args.no_tts
    tts_backend = args.tts_backend or str(tts_cfg.get("backend", "log"))
    depth_enabled = bool(depth_cfg.get("enabled", True)) and not args.no_depth
    slam_enabled = bool(slam_cfg.get("enabled", True)) and not args.no_slam and depth_enabled
    stt_enabled = bool(stt_cfg.get("enabled", True)) and not args.no_stt
    vlm_enabled = bool(vlm_cfg.get("enabled", True)) and not args.no_vlm
    gpio_enabled = bool(gpio_cfg.get("enabled", True)) and not args.no_gpio

    logger.line(f"Opening source: {source}")
    logger.line(f"Using device: {device}")
    logger.line(f"TTS: enabled={tts_enabled} backend={tts_backend}")
    logger.line(f"Depth: enabled={depth_enabled} backend={depth_cfg.get('backend')}")
    logger.line(f"SLAM: enabled={slam_enabled}")

    use_v4l2 = (
        source != "synthetic"
        and not is_gstreamer_source(source)
        and (
            isinstance(source, int)
            or (isinstance(source, str) and source.isdigit())
        )
        and not (isinstance(source, str) and is_image_path(source))
    )
    frame_source = FrameSource(
        source=source,
        width=int(camera_cfg["width"]),
        height=int(camera_cfg["height"]),
        fps=int(camera_cfg["fps"]),
        fourcc=str(camera_cfg.get("fourcc", "MJPG")),
        use_v4l2=use_v4l2,
    )
    K = camera_intrinsics(
        camera_cfg, int(camera_cfg["width"]), int(camera_cfg["height"])
    )

    backend = str(args.backend or model_cfg.get("backend", "auto"))
    classes = model_cfg.get("classes")
    world_cfg = model_cfg.get("world_model") or model_cfg.get("fallback_path")
    world_resolved = None
    if world_cfg:
        wp = Path(str(world_cfg))
        if wp.is_file():
            world_resolved = str(wp.resolve())
        else:
            for base in (V0_3_ROOT, V0_1_ROOT, REPO_ROOT, V0_1_ROOT / "models"):
                cand = (base / str(world_cfg)).resolve()
                if cand.is_file():
                    world_resolved = str(cand)
                    break
                cand2 = (base / Path(str(world_cfg)).name).resolve()
                if cand2.is_file():
                    world_resolved = str(cand2)
                    break
    if backend == "world" and not world_resolved:
        logger.line("YOLO-World weights missing; falling back to COCO detector")
        backend = "auto"

    detector = YoloDetector(
        engine_path=engine_path,
        fallback_path=fallback_path if backend != "world" else (world_resolved or fallback_path),
        image_size=int(model_cfg["image_size"]),
        conf_threshold=float(model_cfg["conf_threshold"]),
        iou_threshold=float(model_cfg["iou_threshold"]),
        device=device,
        backend=backend,
        classes=classes,
        model_path_override=world_resolved if backend == "world" else None,
    )
    logger.line(f"Detector backend={detector.backend} path={detector.model_path}")

    depth = None
    if depth_enabled:
        depth_device = resolve_device(str(depth_cfg.get("device", device)))
        logger.line(f"Loading depth backend on {depth_device}…")
        depth = create_depth_backend(depth_cfg, depth_device)
        logger.line(f"Depth ready: {depth.backend_id} {depth.model_name}")

    logger.set_run_meta(
        depth_model=getattr(depth, "model_name", None),
        depth_backend=getattr(depth, "backend_id", None),
        detector=getattr(detector, "model_path", None),
        device=device,
        nvpmodel_mode=nvp_mode,
    )

    tts: TtsEngine | None = None
    if tts_enabled:
        try:
            tts = TtsEngine(
                backend=tts_backend,
                rate=int(tts_cfg.get("rate", 175)),
                volume=float(tts_cfg.get("volume", 1.0)),
                enabled=True,
                queue_maxsize=1,
                speaker_device=audio_cfg.get("speaker_device"),
            )
        except Exception as exc:  # noqa: BLE001
            logger.line(f"TTS {tts_backend} failed ({exc}); falling back to log")
            tts = TtsEngine(backend="log", enabled=True, queue_maxsize=1)
    speech = CueSpeechAdapter(tts, logger)
    arbiter = Arbiter(speech, cooldown=float(tts_cfg.get("cooldown_seconds", 2.5)))
    nav_policy = CuePolicy(tts_cfg)
    spatial_cues = SpatialCuePolicy(
        camera_height=float(slam_cfg.get("camera_height_m", 1.4)),
        camera_pitch=float(slam_cfg.get("camera_pitch_rad", 0.0)),
        body_half_width=float(slam_cfg.get("body_half_width_m", 0.45)),
    )

    slam = RGBDSLAM(
        max_keyframes=int(slam_cfg.get("max_keyframes", 180)),
        min_inliers=int(slam_cfg.get("min_inliers", 18)),
    ) if slam_enabled else None
    world = (
        WorldMap(
            slam.graph,
            voxel_size=float(slam_cfg.get("voxel_size", 0.10)),
            min_confidence=float(slam_cfg.get("map_min_confidence", 0.25)),
        )
        if slam
        else None
    )

    vlm = None
    if vlm_enabled:
        try:
            vlm = LocalVLM(
                backend=str(vlm_cfg.get("backend", "ollama")),
                endpoint=str(vlm_cfg.get("endpoint", "http://127.0.0.1:11434")),
                model=str(vlm_cfg.get("model", "smolvlm")),
                timeout=int(vlm_cfg.get("timeout", 20)),
                min_available_gb=float(vlm_cfg.get("min_available_gb", 1.5)),
            )
            logger.line(f"VLM: {vlm.backend} {vlm.endpoint} {vlm.model}")
        except Exception as exc:  # noqa: BLE001
            logger.line(f"VLM disabled: {exc}")
            vlm = None
    conversation = Conversation(vlm)

    gpio = GpioButton(
        board_pin=int(gpio_cfg.get("board_pin", 18)),
        active_low=bool(gpio_cfg.get("active_low", True)),
        debounce_ms=int(gpio_cfg.get("debounce_ms", 50)),
        enabled=gpio_enabled,
    )
    logger.line(
        f"GPIO PTT: pin={gpio.board_pin} available={gpio.available} enabled={gpio.enabled}"
    )

    stt = SttEngine(
        model_dir=str(stt_cfg.get("model_dir") or "") or None,
        device=str(stt_cfg.get("device", "cpu")),
        compute_type=str(stt_cfg.get("compute_type", "int8")),
        sample_rate=int(audio_cfg.get("sample_rate", 16000)),
        mic_device=audio_cfg.get("mic_device"),
        max_seconds=float(stt_cfg.get("max_seconds", 8)),
        enabled=stt_enabled,
    )
    logger.line(f"STT: enabled={stt.enabled} backend={stt.backend_name}")

    detect_every = max(1, int(power_cfg.get("detect_every_n", 1)))
    depth_every = max(1, int(power_cfg.get("depth_every_n", 2)))
    telemetry = JetsonTelemetry(min_interval_s=0.5)
    batt_cfg = config.get("battery") or {}
    battery = BatteryMonitor(
        min_interval_s=float(batt_cfg.get("min_interval_s", 1.0)),
        i2c_bus=int(batt_cfg.get("i2c_bus", 7)),
        i2c_addr=int(str(batt_cfg.get("i2c_addr", "0x41")), 0),
        empty_v=float(batt_cfg.get("empty_v", 9.6)),
        full_v=float(batt_cfg.get("full_v", 12.6)),
        enabled=bool(batt_cfg.get("enabled", True)),
    )

    processed_count = 0
    cue_count = 0
    last_log = time.perf_counter()
    log_every = (
        float(args.log_every)
        if args.log_every is not None
        else float(runtime_cfg.get("log_every_seconds", log_cfg.get("metrics_every_s", 2.0)))
    )
    save_map_every = float(log_cfg.get("save_map_every_s", 30.0))
    last_map = time.perf_counter()
    loop_started = time.perf_counter()
    fps_window_start = loop_started
    fps_window_frames = 0
    instant_fps = 0.0
    last_result_ms = 0.0
    last_depth_ms: float | None = None
    last_slam_ms: float | None = None
    last_nearest = DistanceEstimate(None, None, None, "unavailable")
    last_det_count = 0
    last_detections: list = []
    last_distances_m: list | None = None
    last_depth_map: np.ndarray | None = None
    last_tracking = Tracking("lost", None)
    stream_t0 = time.monotonic()
    exit_code = 0
    pending_answer: dict | None = None

    try:
        frame_source.open()
        while not stop["flag"]:
            ok, frame = frame_source.read()
            if not ok or frame is None:
                logger.line("Frame capture ended.")
                if args.max_frames <= 0 or processed_count < args.max_frames:
                    exit_code = 1
                break

            run_detect = processed_count % detect_every == 0 or not last_detections
            if run_detect:
                result = detector.detect(frame)
                last_detections = result["detections"]
                last_result_ms = float(result["inference_ms"])
                last_det_count = len(last_detections)

            detections = last_detections
            distances_m = last_distances_m
            run_depth = depth is not None and (
                last_depth_map is None or processed_count % depth_every == 0
            )
            # Stale per-detection metres must not outlive a new detection set.
            if (
                distances_m is not None
                and len(distances_m) != len(detections)
            ):
                distances_m = None
                last_distances_m = None
            if run_depth and depth is not None:
                depth_out = depth.estimate(frame, detections)
                last_depth_ms = float(depth_out["depth_inference_ms"])
                last_nearest = depth_out["distance_estimate"]
                last_distances_m = depth_out["per_detection_meters"]
                last_depth_map = depth_out["depth_map"]
                distances_m = last_distances_m

            now_mono = time.monotonic()
            if slam is not None and world is not None and last_depth_map is not None:
                stamp = now_mono - stream_t0 + processed_count * 1e-6
                spatial_frame = build_frame(
                    stamp, frame, last_depth_map, detections, K, source=str(source)
                )
                slam_started = time.perf_counter()
                last_tracking = slam.process(spatial_frame)
                last_slam_ms = round((time.perf_counter() - slam_started) * 1000, 1)
                world.observe(spatial_frame, last_tracking)
                geom = spatial_cues.evaluate(spatial_frame, last_tracking)
                if geom is not None:
                    geom = Cue(
                        geom.text,
                        geom.priority,
                        geom.direction,
                        geom.reason,
                        now_mono,
                        ttl=geom.ttl,
                        distance_m=geom.distance_m,
                        intensity=geom.intensity,
                        pattern=geom.pattern,
                    )
                    if arbiter.submit(geom, now_mono):
                        cue_count += 1

            frame_w = frame.shape[1]
            candidate = nav_policy.evaluate(
                detections, frame_w, distances_m=distances_m
            )
            if candidate is not None and arbiter.conversation_allowed(now_mono):
                nav_cue = Cue(
                    candidate.phrase,
                    20,
                    candidate.direction,
                    "nav_object",
                    now_mono,
                    distance_m=None,
                )
                if arbiter.submit(nav_cue, now_mono):
                    nav_policy.mark_spoken(candidate)
                    cue_count += 1

            button = gpio.poll()
            if button.pressed:
                logger.event("ptt_press", pin=gpio.board_pin)
                if stt.enabled:
                    stt.start()
                    logger.event("stt_start")
            if button.released:
                logger.event("ptt_release", pin=gpio.board_pin)
                transcript = ""
                stt_ms = None
                if stt.enabled:
                    started = time.perf_counter()
                    transcript = stt.stop_and_transcribe()
                    stt_ms = round((time.perf_counter() - started) * 1000, 1)
                    logger.event("stt_stop", transcript=transcript, stt_ms=stt_ms)
                if transcript and world is not None:
                    summary = world.summary(
                        last_tracking.pose,
                        time.monotonic() - stream_t0,
                        last_tracking.status,
                    )
                    rgb = np.ascontiguousarray(frame[:, :, ::-1])
                    if conversation.ask(transcript, summary, rgb=rgb):
                        logger.event("question_queued", question=transcript)
                    else:
                        logger.event("question_busy", question=transcript)
                elif transcript:
                    logger.event("question_no_map", question=transcript)

            fresh = conversation.poll()
            if fresh is not None:
                pending_answer = fresh
            answer = pending_answer
            if answer is not None:
                now = time.monotonic()
                allowed = arbiter.conversation_allowed(now)
                spoken = False
                if allowed and tts is not None:
                    spoken = tts.speak(str(answer.get("text", "")), interrupt=False)
                elif allowed:
                    # No TTS backend: treat as delivered so we do not hold forever.
                    spoken = True
                if fresh is not None or spoken:
                    logger.conversation(
                        {
                            "question": answer.get("question"),
                            "text": answer.get("text"),
                            "backend": answer.get("backend"),
                            "model_generated": answer.get("model_generated"),
                            "spoken": spoken,
                            "blocked": not allowed,
                            "error": answer.get("error"),
                        }
                    )
                if spoken:
                    logger.line(f"ANSWER {answer.get('backend')}: {answer.get('text')}")
                    pending_answer = None

            processed_count += 1
            fps_window_frames += 1
            now = time.perf_counter()
            win_elapsed = now - fps_window_start
            if win_elapsed >= 0.5 and fps_window_frames > 0:
                instant_fps = fps_window_frames / win_elapsed
                if win_elapsed >= 2.0:
                    fps_window_start = now
                    fps_window_frames = 0

            logger.frame(
                processed_count,
                {
                    "det": last_det_count,
                    "labels": [d.label for d in detections[:8]],
                    "nearest_m": last_nearest.meters,
                    "tracking": last_tracking.status,
                    "yolo_ms": last_result_ms,
                    "depth_ms": last_depth_ms,
                },
            )

            if now - last_log >= log_every:
                tel = telemetry.sample()
                batt = battery.sample()
                row = {
                    "frame": processed_count,
                    "fps": round(instant_fps, 2),
                    "detect_ms": last_result_ms,
                    "depth_ms": last_depth_ms,
                    "slam_ms": last_slam_ms,
                    "tracking": last_tracking.status,
                    "nearest_m": last_nearest.meters,
                    "det": last_det_count,
                    "cues": cue_count,
                    "temp_c": tel.gpu_c or tel.cpu_c,
                    "board_w": tel.power_w,
                    "batt_pct": getattr(batt, "percent", None),
                    "rss_mb": rss_mb(),
                }
                logger.metrics(row)
                logger.line(
                    f"frame={processed_count} fps={instant_fps:.1f} "
                    f"yolo_ms={last_result_ms} depth_ms={last_depth_ms} "
                    f"slam_ms={last_slam_ms} det={last_det_count} cues={cue_count} "
                    f"track={last_tracking.status} nearest={last_nearest.hud_text()}"
                )
                last_log = now

            if (
                slam_enabled
                and world is not None
                and save_map_every > 0
                and now - last_map >= save_map_every
            ):
                map_dir = logger.directory / "map"
                try:
                    world.export(
                        map_dir,
                        last_tracking.pose,
                        time.monotonic() - stream_t0,
                        last_tracking.status,
                    )
                    logger.event("map_export", path=str(map_dir))
                except Exception as exc:  # noqa: BLE001
                    logger.event("map_export_failed", error=str(exc))
                last_map = now

            if args.max_frames > 0 and processed_count >= args.max_frames:
                break

    except KeyboardInterrupt:
        logger.line("Interrupted — shutting down cleanly.")
        exit_code = 130
    finally:
        if world is not None:
            try:
                world.export(
                    logger.directory / "map",
                    last_tracking.pose,
                    time.monotonic() - stream_t0,
                    last_tracking.status,
                )
            except Exception:
                pass
        conversation.close()
        if tts is not None:
            tts.close()
        stt.close()
        gpio.close()
        frame_source.release()
        logger.finish(
            processed=processed_count,
            cues=cue_count,
            tracking=last_tracking.status,
            nearest_m=last_nearest.meters,
        )
        logger.line(
            f"Done. processed={processed_count} cues={cue_count} "
            f"last_nearest={last_nearest.hud_text()} log={logger.directory}"
        )
    return exit_code


def main() -> int:
    return run_loop(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
