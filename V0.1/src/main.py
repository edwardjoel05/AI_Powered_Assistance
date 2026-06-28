#!/usr/bin/env python3
"""V0.1 entry point: USB camera -> YOLO -> DisplayPort overlay."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import yaml

V0_1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_1_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(V0_1_ROOT) not in sys.path:
    sys.path.insert(0, str(V0_1_ROOT))

from src.camera import FrameSource
from src.detector import YoloDetector
from src.display import DisplayWindow
from src.overlay import draw_detections


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def parse_source(source: str) -> str | int:
    if source == "synthetic":
        return "synthetic"
    if source.isdigit():
        return int(source)
    return source


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Jetson Orin Nano object detection with DisplayPort overlay (V0.1)"
    )
    parser.add_argument(
        "--config",
        default=str(V0_1_ROOT / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Camera index, video path, or 'synthetic' for test frames",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override model path (.engine or .pt)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run detection loop without opening a display window",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 = run until quit)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device override (cuda, cpu, mps)",
    )
    parser.add_argument(
        "--log-every",
        type=float,
        default=None,
        help="Seconds between console detection summaries (overrides config)",
    )
    return parser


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


def run_loop(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    camera_cfg = config["camera"]
    model_cfg = config["model"]
    display_cfg = config["display"]
    runtime_cfg = config.get("runtime", {})

    source = parse_source(args.source) if args.source is not None else camera_cfg["device_index"]
    device = resolve_device(args.device or model_cfg.get("device", "auto"))

    fallback_path = args.model or model_cfg["fallback_path"]
    engine_path = model_cfg["engine_path"] if args.model is None else args.model

    if not Path(fallback_path).is_absolute() and not Path(fallback_path).exists():
        prototype_weights = (
            REPO_ROOT / "local-model-prototype-1" / "webcam-yolo-app" / "yolov8n.pt"
        )
        if prototype_weights.exists():
            fallback_path = str(prototype_weights)

    if not Path(engine_path).is_absolute():
        engine_path = str(V0_1_ROOT / engine_path)

    print(f"Opening source: {source}")
    print(f"Using device: {device}")

    frame_source = FrameSource(
        source=source,
        width=int(camera_cfg["width"]),
        height=int(camera_cfg["height"]),
        fps=int(camera_cfg["fps"]),
        fourcc=str(camera_cfg.get("fourcc", "MJPG")),
        use_v4l2=source != "synthetic" and not (isinstance(source, str) and not str(source).isdigit()),
    )
    frame_source.open()

    detector = YoloDetector(
        engine_path=engine_path,
        fallback_path=fallback_path,
        image_size=int(model_cfg["image_size"]),
        conf_threshold=float(model_cfg["conf_threshold"]),
        iou_threshold=float(model_cfg["iou_threshold"]),
        device=device,
    )

    display: DisplayWindow | None = None
    if not args.no_display:
        display = DisplayWindow(
            window_name=str(display_cfg["window_name"]),
            fullscreen=bool(display_cfg["fullscreen"]),
            show_fps=bool(display_cfg["show_fps"]),
        )
        try:
            display.open()
            print("Display window opened (DisplayPort/monitor output path active).")
        except cv2.error as exc:
            print(
                "Display window could not be opened in this environment; "
                f"TensorRT/DisplayPort verification requires Jetson desktop session. ({exc})"
            )
            display = None

    print(f"Model loaded: {detector.model_path}")
    print("Starting detection loop. Press 'q' to quit.")

    frame_count = 0
    last_log = time.perf_counter()
    log_every = (
        float(args.log_every)
        if args.log_every is not None
        else float(runtime_cfg.get("log_every_seconds", 2.0))
    )
    fps_value = 0.0
    fps_started = time.perf_counter()
    fps_frames = 0

    try:
        while True:
            ok, frame = frame_source.read()
            if not ok or frame is None:
                print("Frame capture ended.")
                break

            result = detector.detect(frame)
            detections = result["detections"]
            annotated = draw_detections(frame, detections, line_width=int(display_cfg["line_width"]))

            fps_frames += 1
            elapsed = time.perf_counter() - fps_started
            if elapsed >= 1.0:
                fps_value = fps_frames / elapsed
                fps_frames = 0
                fps_started = time.perf_counter()

            frame_count += 1
            now = time.perf_counter()
            if now - last_log >= log_every:
                labels = [f"{d.label} {round(d.confidence * 100)}%" for d in detections]
                print(
                    f"frame={frame_count} fps={fps_value:.1f} "
                    f"inference_ms={result['inference_ms']} detections={len(detections)} "
                    f"labels={labels}"
                )
                last_log = now

            if display is not None:
                key = display.show(
                    annotated,
                    fps=fps_value,
                    inference_ms=result["inference_ms"],
                    detection_count=len(detections),
                )
                if key == ord("q"):
                    print("Quit requested.")
                    break

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break

    finally:
        frame_source.release()
        if display is not None:
            display.close()

    print(f"Processed {frame_count} frames.")
    return 0


def main() -> int:
    return run_loop(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())