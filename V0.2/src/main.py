#!/usr/bin/env python3
# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""V0.2 entry: camera → YOLO → depth distance HUD → TTS cues → pause/quit UI."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import yaml

V0_2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_2_ROOT.parent

for path in (str(REPO_ROOT), str(V0_2_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.camera import FrameSource, is_image_path  # noqa: E402
from src.cue_policy import CuePolicy  # noqa: E402
from src.detector import YoloDetector  # noqa: E402
from src.display import DisplayWindow  # noqa: E402
from src.overlay import draw_detections  # noqa: E402
from src.roi import (  # noqa: E402
    crop_for_detection,
    parse_normalized_roi,
    translate_detections,
)
from src.tts_engine import TtsEngine  # noqa: E402
from shared.depth_estimate import DepthEstimator, DistanceEstimate  # noqa: E402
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
            for base in (V0_2_ROOT, REPO_ROOT):
                candidate = base / model_override
                if candidate.exists():
                    return str(candidate.resolve()), str(candidate.resolve())
        return str(override), str(override)

    engine_path = str(model_cfg.get("engine_path", "models/yolo11n.engine"))
    fallback_path = str(model_cfg.get("fallback_path", "models/yolov8s-worldv2.pt"))

    def _resolve(path_str: str) -> str:
        p = Path(path_str)
        if p.is_absolute():
            return str(p)
        for base in (V0_2_ROOT, REPO_ROOT):
            candidate = (base / path_str).resolve()
            if candidate.exists():
                return str(candidate)
        return str((V0_2_ROOT / path_str).resolve())

    engine = _resolve(engine_path)
    fallback = _resolve(fallback_path)
    return engine, fallback


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI Powered Assistance V0.2: detection + depth distance + TTS"
    )
    parser.add_argument("--config", default=str(V0_2_ROOT / "config.waveshare.yaml"))
    parser.add_argument("--source", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--roi",
        default=None,
        help="Detector ROI as normalized x1,y1,x2,y2 fractions",
    )
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--tts-backend", default=None, choices=["log", "pyttsx3"])
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--log-every", type=float, default=None)
    parser.add_argument("--save-frame", default=None)
    return parser


def run_loop(args: argparse.Namespace) -> int:
    import cv2

    config = load_config(Path(args.config))
    camera_cfg = config["camera"]
    model_cfg = config["model"]
    display_cfg = config.get("display") or {}
    tts_cfg = config.get("tts") or {}
    depth_cfg = config.get("depth") or {}
    runtime_cfg = config.get("runtime") or {}

    if args.source is not None:
        source = parse_source(args.source)
    elif camera_cfg.get("source") is not None:
        raw = camera_cfg["source"]
        source = parse_source(str(raw)) if not isinstance(raw, int) else raw
    else:
        source = camera_cfg["device_index"]
    device = resolve_device(args.device or model_cfg.get("device", "auto"))
    engine_path, fallback_path = resolve_model_paths(model_cfg, args.model)
    detection_roi = parse_normalized_roi(
        args.roi if args.roi is not None else model_cfg.get("detection_roi")
    )

    tts_enabled = bool(tts_cfg.get("enabled", True)) and not args.no_tts
    tts_backend = args.tts_backend or str(tts_cfg.get("backend", "log"))
    depth_enabled = bool(depth_cfg.get("enabled", True)) and not args.no_depth

    print(f"Opening source: {source}")
    print(
        "Camera layout: "
        f"{camera_cfg.get('layout', 'mono')} "
        f"eye={camera_cfg.get('eye', 'left')}"
    )
    print(f"Using device: {device}")
    print(f"TTS: enabled={tts_enabled} backend={tts_backend}")
    print(f"Depth: enabled={depth_enabled}")
    print(f"Detection ROI: {','.join(f'{value:g}' for value in detection_roi)}")

    from src.camera import is_gstreamer_source  # type: ignore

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
        layout=str(camera_cfg.get("layout", "mono")),
        eye=str(camera_cfg.get("eye", "left")),
        flip_method=(
            int(camera_cfg["flip_method"])
            if camera_cfg.get("flip_method") is not None
            else None
        ),
    )
    frame_source.open()

    # Resolve detector weights (world open-vocab preferred)
    backend = str(model_cfg.get("backend", "auto"))
    classes = model_cfg.get("classes")
    world_cfg = model_cfg.get("world_model") or model_cfg.get("fallback_path")
    world_resolved = None
    if world_cfg:
        wp = Path(str(world_cfg))
        if wp.is_file():
            world_resolved = str(wp.resolve())
        else:
            for base in (V0_2_ROOT, REPO_ROOT, V0_2_ROOT / "models"):
                cand = (base / str(world_cfg)).resolve()
                if cand.is_file():
                    world_resolved = str(cand)
                    break
                cand2 = (base / Path(str(world_cfg)).name).resolve()
                if cand2.is_file():
                    world_resolved = str(cand2)
                    break

    det_kwargs = dict(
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
    detector = YoloDetector(**det_kwargs)
    print(f"Detector backend={detector.backend} path={detector.model_path}")

    depth: DepthEstimator | None = None
    if depth_enabled:
        depth_device = resolve_device(str(depth_cfg.get("device", device)))
        print(f"Loading depth model on {depth_device}…")
        depth = DepthEstimator(
            model_name=str(
                depth_cfg.get(
                    "model",
                    "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
                )
            ),
            device=depth_device,
            image_size=int(depth_cfg.get("image_size", 384)),
            box_percentile=float(depth_cfg.get("box_percentile", 18)),
            frame_percentile=float(depth_cfg.get("frame_percentile", 5)),
            local_files_only=bool(depth_cfg.get("local_files_only", False)),
        )
        print(f"Depth model ready: {depth.model_name}")

    cue_policy = CuePolicy(tts_cfg)
    tts: TtsEngine | None = None
    if tts_enabled:
        tts = TtsEngine(
            backend=tts_backend,
            rate=int(tts_cfg.get("rate", 175)),
            volume=float(tts_cfg.get("volume", 1.0)),
            enabled=True,
            queue_maxsize=1,
        )

    display: DisplayWindow | None = None
    power_cfg = config.get("power") or {}
    power_mode = str(power_cfg.get("default_mode", "full")).lower()
    if power_mode not in ("full", "low"):
        power_mode = "full"
    want_display = not args.no_display and bool(display_cfg.get("enabled", True))
    if want_display:
        display = DisplayWindow(
            window_name=str(display_cfg.get("window_name", "AI Powered Assistance V0.2")),
            fullscreen=bool(display_cfg.get("fullscreen", True)),
            show_fps=bool(display_cfg.get("show_fps", True)),
            power_mode=power_mode,
        )
        try:
            display.open()
            print(
                "Display opened. SPACE=pause  L=mode  Q=desktop  S=shutdown(2x)  "
                "(or on-screen buttons)"
            )
        except cv2.error as exc:
            print(f"Display open failed; headless. ({exc})")
            display = None

    print(f"Model loaded: {detector.model_path}")

    def apply_power_mode(mode: str) -> tuple[int, int, float]:
        """Return detect_every, depth_every, min_frame_interval_s for mode."""
        if mode == "low":
            det_n = max(1, int(power_cfg.get("low_detect_every_n", 1)))
            dep_n = max(1, int(power_cfg.get("low_depth_every_n", 1)))
            if power_cfg.get("low_frame_interval_s") is not None:
                interval = max(0.05, float(power_cfg.get("low_frame_interval_s", 3.0)))
            else:
                fps_cap = float(power_cfg.get("low_fps_cap", 1.0 / 3.0))
                interval = 1.0 / max(0.05, fps_cap)
            nvp = int(power_cfg.get("nvpmodel_low", 1))
        else:
            det_n = max(1, int(power_cfg.get("full_detect_every_n", 1)))
            dep_n = max(1, int(power_cfg.get("full_depth_every_n", 2)))
            interval = 0.0
            nvp = int(power_cfg.get("nvpmodel_full", 2))
        if bool(power_cfg.get("apply_nvpmodel_on_toggle", True)):
            try:
                import subprocess

                # Never --force / never auto-reboot. Decline reboot prompts.
                proc = subprocess.run(
                    ["sudo", "nvpmodel", "-m", str(nvp)],
                    input="no\n",
                    text=True,
                    check=False,
                    capture_output=True,
                    timeout=8,
                )
                out = ((proc.stdout or "") + (proc.stderr or "")).strip()
                if "Reboot required" in out or proc.returncode != 0:
                    print(
                        f"nvpmodel -m {nvp} not applied live "
                        f"(reboot-only or error) — software throttle still active"
                    )
                    if out:
                        for line in out.splitlines()[:4]:
                            print(f"  nvpmodel: {line}")
                else:
                    q = subprocess.run(
                        ["sudo", "nvpmodel", "-q"],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    print(f"nvpmodel now: {(q.stdout or '').strip()}")
            except Exception as exc:  # noqa: BLE001
                print(f"nvpmodel skip: {exc}")
        print(
            f"Power mode={mode} detect_every={det_n} depth_every={dep_n} "
            f"min_interval_s={interval:.3f} nvpmodel={nvp}"
        )
        return det_n, dep_n, interval

    detect_every, depth_every, min_frame_interval = apply_power_mode(power_mode)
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

    frame_count = 0
    processed_count = 0
    cue_count = 0
    last_log = time.perf_counter()
    log_every = (
        float(args.log_every)
        if args.log_every is not None
        else float(runtime_cfg.get("log_every_seconds", 2.0))
    )
    loop_started = time.perf_counter()
    # Rolling FPS window (resets on power toggle so FULL looks different from LOW)
    fps_window_start = loop_started
    fps_window_frames = 0
    instant_fps = 0.0
    last_annotated = None
    last_result_ms = 0.0
    last_depth_ms: float | None = None
    last_nearest = DistanceEstimate(None, None, None, "unavailable")
    last_det_count = 0
    last_detections: list = []
    last_distances_m: list | None = None
    last_heavy_t = 0.0  # last YOLO/depth wall time (LOW mode interval gate)
    exit_code = 0

    def reset_fps_window() -> None:
        nonlocal fps_window_start, fps_window_frames, instant_fps
        fps_window_start = time.perf_counter()
        fps_window_frames = 0
        instant_fps = 0.0

    try:
        while True:
            iter_started = time.perf_counter()
            paused = display.paused if display is not None else False
            if display is not None:
                power_mode = display.power_mode

            # Always keep CSI alive (never block 3s without reading — that kills nvargus)
            ok, frame = frame_source.read()
            if not ok or frame is None:
                print("Frame capture ended.")
                break

            if paused:
                if last_annotated is None:
                    last_annotated = frame
                annotated = last_annotated
            else:
                now_gate = time.perf_counter()
                if power_mode == "low" and min_frame_interval > 0:
                    # Time-based heavy work: one detect/depth every N seconds
                    run_heavy = (now_gate - last_heavy_t) >= min_frame_interval or last_heavy_t <= 0
                else:
                    # FULL: run detect on schedule (usually every frame)
                    run_heavy = (
                        processed_count % detect_every == 0 or not last_detections
                    )

                run_detect = run_heavy
                if run_detect:
                    detector_frame, roi_bounds = crop_for_detection(
                        frame, detection_roi
                    )
                    result = detector.detect(detector_frame)
                    last_detections = translate_detections(
                        result["detections"], roi_bounds
                    )
                    last_result_ms = float(result["inference_ms"])
                    last_det_count = len(last_detections)
                    last_heavy_t = now_gate

                detections = last_detections
                distances_m: list[float | None] | None = last_distances_m

                run_depth = depth is not None and (
                    last_distances_m is None
                    or (
                        run_heavy
                        and (
                            power_mode == "low"
                            or processed_count % depth_every == 0
                        )
                    )
                )
                if run_depth and depth is not None:
                    depth_out = depth.estimate(frame, detections)
                    last_depth_ms = float(depth_out["depth_inference_ms"])
                    last_nearest = depth_out["distance_estimate"]
                    last_distances_m = depth_out["per_detection_meters"]
                    distances_m = last_distances_m

                annotated = draw_detections(
                    frame,
                    detections,
                    line_width=int(display_cfg.get("line_width", 2)),
                    distances_m=distances_m,
                )
                last_annotated = annotated

                if run_detect:
                    frame_w = frame.shape[1]
                    candidate = cue_policy.evaluate(detections, frame_w)
                    if candidate is not None and tts is not None:
                        if tts.speak(candidate.phrase):
                            cue_policy.mark_spoken(candidate)
                            cue_count += 1

                processed_count += 1
                frame_count += 1
                # Count heavy frames for meaningful FPS in LOW; all frames in FULL
                if power_mode == "full" or run_detect:
                    fps_window_frames += 1

            now = time.perf_counter()
            win_elapsed = now - fps_window_start
            if win_elapsed >= 0.5 and fps_window_frames > 0:
                instant_fps = fps_window_frames / win_elapsed
                if win_elapsed >= 2.0:
                    fps_window_start = now
                    fps_window_frames = 0

            if now - last_log >= log_every and not paused:
                tel = telemetry.sample()
                batt = battery.sample()
                tel_bits = " | ".join(tel.hud_lines()) if tel.hud_lines() else ""
                batt_bits = batt.hud_line() or ""
                print(
                    f"frame={processed_count} fps={instant_fps:.1f} mode={power_mode} "
                    f"yolo_ms={last_result_ms} depth_ms={last_depth_ms} "
                    f"det={last_det_count} cues={cue_count} "
                    f"cap={min_frame_interval:.3f}s "
                    f"nearest={last_nearest.hud_text()}"
                    + (f" || {batt_bits}" if batt_bits else "")
                    + (f" || {tel_bits}" if tel_bits else "")
                )
                last_log = now

            if display is not None and last_annotated is not None:
                if paused:
                    status = "PAUSED"
                elif power_mode == "low":
                    interval_s = float(
                        power_cfg.get("low_frame_interval_s")
                        or (
                            1.0
                            / max(0.05, float(power_cfg.get("low_fps_cap", 1.0 / 3.0)))
                        )
                    )
                    status = f"LOW POWER (infer every {interval_s:g}s, 25W)"
                else:
                    status = "FULL POWER (uncapped)"
                tel_lines = telemetry.sample().hud_lines()
                batt_line = battery.sample().hud_line()
                action = display.show(
                    last_annotated if paused else annotated,
                    fps=instant_fps,
                    inference_ms=last_result_ms,
                    detection_count=last_det_count,
                    nearest_text=last_nearest.hud_text(),
                    depth_ms=last_depth_ms,
                    status_text=status,
                    telemetry_lines=tel_lines,
                    battery_line=batt_line,
                )
                if action.toggle_power:
                    power_mode = display.power_mode
                    detect_every, depth_every, min_frame_interval = apply_power_mode(
                        power_mode
                    )
                    last_heavy_t = 0.0  # run heavy immediately on mode switch
                    reset_fps_window()
                    print(
                        f"UI power → {power_mode} "
                        f"(detect/{detect_every} depth/{depth_every} "
                        f"interval={min_frame_interval:.3f}s)"
                    )
                if action.quit:
                    print("Desktop requested — exiting app cleanly.")
                    break
                if action.shutdown:
                    print("Shutdown confirmed — powering off system.")
                    if tts is not None:
                        try:
                            tts.close()
                        except Exception:
                            pass
                    try:
                        frame_source.release()
                    except Exception:
                        pass
                    try:
                        display.close()
                    except Exception:
                        pass
                    try:
                        import cv2 as _cv

                        _cv.destroyAllWindows()
                    except Exception:
                        pass
                    import subprocess

                    subprocess.Popen(
                        ["sudo", "shutdown", "-h", "now"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return 0

            # No long sleep in LOW — CSI stays fed; heavy work is time-gated above.
            if paused:
                time.sleep(0.03)

            if args.max_frames > 0 and processed_count >= args.max_frames:
                break

    except KeyboardInterrupt:
        print("Interrupted — shutting down cleanly.")
        exit_code = 130
    finally:
        if args.save_frame and last_annotated is not None:
            save_path = Path(args.save_frame)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), last_annotated)
            print(f"Saved frame: {save_path}")
        if tts is not None:
            tts.close()
        frame_source.release()
        if display is not None:
            display.close()
        # Ensure all OpenCV windows die
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except Exception:
            pass

    print(
        f"Done. processed={processed_count} cues={cue_count} "
        f"last_nearest={last_nearest.hud_text()}"
    )
    return exit_code


def main() -> int:
    return run_loop(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
