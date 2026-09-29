#!/usr/bin/env python3
# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Compare Jetson CSI and USB camera capture rates and save sample frames."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

V0_2_ROOT = Path(__file__).resolve().parents[1]
if str(V0_2_ROOT) not in sys.path:
    sys.path.insert(0, str(V0_2_ROOT))

from src.camera import FrameSource  # noqa: E402


def parse_source_spec(value: str) -> tuple[str | int, str, str]:
    if value.startswith("stereo:"):
        _, raw_source, eye = value.split(":", 2)
        source = int(raw_source) if raw_source.isdigit() else raw_source
        return source, "stereo-sbs", eye
    source = int(value) if value.isdigit() else value
    return source, "mono", "left"


def safe_name(value: str | int) -> str:
    return str(value).replace("/", "_").replace("\\", "_")


def benchmark_source(
    source: str | int,
    layout: str,
    eye: str,
    width: int,
    height: int,
    requested_fps: int,
    fourcc: str,
    warmup_frames: int,
    sample_frames: int,
    output_dir: Path,
) -> dict[str, object]:
    camera = FrameSource(
        source=source,
        width=width,
        height=height,
        fps=requested_fps,
        fourcc=fourcc,
        layout=layout,
        eye=eye,
    )
    try:
        camera.open()
        for _ in range(warmup_frames):
            ok, _ = camera.read()
            if not ok:
                raise RuntimeError("capture ended during warmup")

        started = time.perf_counter()
        last_frame = None
        captured = 0
        for _ in range(sample_frames):
            ok, frame = camera.read()
            if not ok or frame is None:
                break
            last_frame = frame
            captured += 1
        elapsed = time.perf_counter() - started
        if last_frame is None:
            raise RuntimeError("camera returned no frames")

        output_dir.mkdir(parents=True, exist_ok=True)
        snapshot = output_dir / f"camera-{safe_name(source)}-{eye}.jpg"
        cv2.imwrite(str(snapshot), last_frame)
        actual_height, actual_width = last_frame.shape[:2]
        return {
            "source": source,
            "layout": layout,
            "eye": eye,
            "status": "ok",
            "width": actual_width,
            "height": actual_height,
            "requested_fps": requested_fps,
            "capture_fps": round(captured / elapsed, 2) if elapsed else 0.0,
            "frames": captured,
            "snapshot": str(snapshot),
            "properties": camera.properties(),
        }
    except Exception as exc:  # noqa: BLE001
        return {"source": source, "status": "error", "error": str(exc)}
    finally:
        camera.release()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="Repeat for each source, for example: --source csi0 --source 1",
    )
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--warmup-frames", type=int, default=15)
    parser.add_argument("--sample-frames", type=int, default=120)
    parser.add_argument("--output-dir", type=Path, default=V0_2_ROOT / "camera-bench")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    sources = args.source or ["csi0", "stereo:1:left", "stereo:1:right"]
    for value in sources:
        source, layout, eye = parse_source_spec(value)
        if layout == "stereo-sbs":
            width = args.width or 2560
            height = args.height or 720
            requested_fps = args.fps or 60
        else:
            width = args.width or 1280
            height = args.height or 720
            requested_fps = args.fps or 30
        result = benchmark_source(
            source=source,
            layout=layout,
            eye=eye,
            width=width,
            height=height,
            requested_fps=requested_fps,
            fourcc=args.fourcc,
            warmup_frames=args.warmup_frames,
            sample_frames=args.sample_frames,
            output_dir=args.output_dir,
        )
        print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
