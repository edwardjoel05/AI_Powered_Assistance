#!/usr/bin/env python3
"""Evaluate calibrated ELP stereo depth against an optional known distance."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

V0_2_ROOT = Path(__file__).resolve().parents[1]
if str(V0_2_ROOT) not in sys.path:
    sys.path.insert(0, str(V0_2_ROOT))

from scripts.calibrate_stereo_camera import DEFAULT_SOURCE, split_stereo_frame  # noqa: E402
from src.camera import FrameSource  # noqa: E402


def central_roi(shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    height, width = shape[:2]
    return (
        int(width * 0.35),
        int(height * 0.30),
        int(width * 0.65),
        int(height * 0.80),
    )


def summarize_depth(
    depth_m: np.ndarray,
    valid: np.ndarray,
    roi: tuple[int, int, int, int],
) -> tuple[float | None, float]:
    x1, y1, x2, y2 = roi
    region_depth = depth_m[y1:y2, x1:x2]
    region_valid = valid[y1:y2, x1:x2]
    valid_values = region_depth[region_valid]
    valid_fraction = float(region_valid.mean()) if region_valid.size else 0.0
    if valid_values.size < 20:
        return None, valid_fraction
    return float(np.median(valid_values)), valid_fraction


def build_matcher(num_disparities: int, block_size: int):
    if num_disparities <= 0 or num_disparities % 16:
        raise ValueError("num_disparities must be a positive multiple of 16")
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd integer of at least 3")
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--width", type=int, default=2560)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--num-disparities", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--max-distance-m", type=float, default=10.0)
    parser.add_argument("--target-distance-m", type=float, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=V0_2_ROOT / "stereo-depth-eval",
    )
    parser.add_argument("--display", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    calibration = np.load(args.calibration)
    image_size = tuple(int(v) for v in calibration["image_size"])
    expected_eye_size = (args.width // 2, args.height)
    if image_size != expected_eye_size:
        raise SystemExit(
            f"Calibration image size {image_size} does not match capture {expected_eye_size}"
        )

    map1_x, map1_y = cv2.initUndistortRectifyMap(
        calibration["K1"],
        calibration["D1"],
        calibration["R1"],
        calibration["P1"],
        image_size,
        cv2.CV_32FC1,
    )
    map2_x, map2_y = cv2.initUndistortRectifyMap(
        calibration["K2"],
        calibration["D2"],
        calibration["R2"],
        calibration["P2"],
        image_size,
        cv2.CV_32FC1,
    )
    matcher = build_matcher(args.num_disparities, args.block_size)
    camera = FrameSource(
        source=args.source,
        width=args.width,
        height=args.height,
        fps=args.fps,
        fourcc="MJPG",
        layout="stereo-sbs",
        eye="both",
    )
    distances: list[float] = []
    valid_fractions: list[float] = []
    processing_times_ms: list[float] = []
    last_preview: np.ndarray | None = None
    roi: tuple[int, int, int, int] | None = None

    camera.open()
    started = time.perf_counter()
    try:
        for _ in range(args.frames):
            ok, frame = camera.read()
            if not ok or frame is None:
                break
            frame_started = time.perf_counter()
            left, right = split_stereo_frame(frame)
            left_rect = cv2.remap(left, map1_x, map1_y, cv2.INTER_LINEAR)
            right_rect = cv2.remap(right, map2_x, map2_y, cv2.INTER_LINEAR)
            left_gray = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)
            disparity = matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
            points = cv2.reprojectImageTo3D(disparity, calibration["Q"])
            depth_m = points[:, :, 2]
            valid = (
                (disparity > 0.5)
                & np.isfinite(depth_m)
                & (depth_m > 0.0)
                & (depth_m <= args.max_distance_m)
            )
            roi = roi or central_roi(left_rect.shape)
            median_m, valid_fraction = summarize_depth(depth_m, valid, roi)
            if median_m is not None:
                distances.append(median_m)
            valid_fractions.append(valid_fraction)
            processing_times_ms.append((time.perf_counter() - frame_started) * 1000.0)

            x1, y1, x2, y2 = roi
            last_preview = left_rect.copy()
            cv2.rectangle(last_preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = "depth unavailable" if median_m is None else f"median {median_m:.2f} m"
            cv2.putText(
                last_preview,
                label,
                (x1, max(30, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            if args.display:
                cv2.imshow("ELP calibrated stereo depth", last_preview)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        camera.release()
        if args.display:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    if not processing_times_ms:
        raise SystemExit("No stereo frames were processed")

    distance_median = float(np.median(distances)) if distances else None
    summary: dict[str, object] = {
        "calibration": str(args.calibration),
        "frames": len(processing_times_ms),
        "pipeline_fps": round(len(processing_times_ms) / elapsed, 2),
        "processing_ms_median": round(float(np.median(processing_times_ms)), 2),
        "processing_ms_p95": round(float(np.percentile(processing_times_ms, 95)), 2),
        "valid_depth_fraction_median": round(float(np.median(valid_fractions)), 4),
        "distance_median_m": None if distance_median is None else round(distance_median, 3),
        "distance_samples": len(distances),
    }
    if args.target_distance_m is not None and distance_median is not None:
        absolute_error = abs(distance_median - args.target_distance_m)
        summary.update(
            {
                "target_distance_m": args.target_distance_m,
                "absolute_error_m": round(absolute_error, 3),
                "relative_error_percent": round(
                    100.0 * absolute_error / args.target_distance_m, 2
                )
                if args.target_distance_m > 0
                else math.nan,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.output_dir / "stereo-depth-summary.json"
    output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if last_preview is not None:
        cv2.imwrite(str(args.output_dir / "stereo-depth-preview.jpg"), last_preview)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
