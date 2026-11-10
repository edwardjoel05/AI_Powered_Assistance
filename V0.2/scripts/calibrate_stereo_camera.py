#!/usr/bin/env python3
"""Capture ELP checkerboard pairs and produce metric stereo calibration."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

V0_2_ROOT = Path(__file__).resolve().parents[1]
if str(V0_2_ROOT) not in sys.path:
    sys.path.insert(0, str(V0_2_ROOT))

from src.camera import FrameSource  # noqa: E402

DEFAULT_SOURCE = "/dev/v4l/by-id/usb-3D_USB_Camera_3D_USB_Camera-video-index0"


def split_stereo_frame(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    width = frame.shape[1]
    if width < 2 or width % 2:
        raise ValueError(f"side-by-side frame width must be even, received {width}")
    midpoint = width // 2
    return frame[:, :midpoint], frame[:, midpoint:]


def find_corners(gray: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(
            gray,
            pattern,
            flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE,
        )
        return corners if found else None
    found, corners = cv2.findChessboardCorners(
        gray,
        pattern,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found:
        return None
    return cv2.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
    )


def calibrate(
    object_points: list[np.ndarray],
    left_points: list[np.ndarray],
    right_points: list[np.ndarray],
    image_size: tuple[int, int],
) -> dict[str, np.ndarray | float]:
    rms_left, k1, d1, _, _ = cv2.calibrateCamera(
        object_points, left_points, image_size, None, None
    )
    rms_right, k2, d2, _, _ = cv2.calibrateCamera(
        object_points, right_points, image_size, None, None
    )
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-6,
    )
    rms_stereo, k1, d1, k2, d2, r, t, e, f = cv2.stereoCalibrate(
        object_points,
        left_points,
        right_points,
        k1,
        d1,
        k2,
        d2,
        image_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    r1, r2, p1, p2, q, roi1, roi2 = cv2.stereoRectify(
        k1,
        d1,
        k2,
        d2,
        image_size,
        r,
        t,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    return {
        "K1": k1,
        "D1": d1,
        "K2": k2,
        "D2": d2,
        "R": r,
        "T": t,
        "E": e,
        "F": f,
        "R1": r1,
        "R2": r2,
        "P1": p1,
        "P2": p2,
        "Q": q,
        "roi1": np.asarray(roi1),
        "roi2": np.asarray(roi2),
        "image_size": np.asarray(image_size),
        "rms_left": float(rms_left),
        "rms_right": float(rms_right),
        "rms_stereo": float(rms_stereo),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--width", type=int, default=2560)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--columns", type=int, default=9, help="Inner corners")
    parser.add_argument("--rows", type=int, default=6, help="Inner corners")
    parser.add_argument("--square-mm", type=float, required=True)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--sample-interval", type=float, default=0.75)
    parser.add_argument("--max-seconds", type=float, default=180.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=V0_2_ROOT / "stereo-calibration" / "elp-stereo.npz",
    )
    parser.add_argument("--no-display", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.square_mm <= 0:
        raise SystemExit("--square-mm must be positive")
    if args.samples < 8:
        raise SystemExit("Use at least 8 calibration samples")

    pattern = (args.columns, args.rows)
    square_m = args.square_mm / 1000.0
    object_template = np.zeros((args.rows * args.columns, 3), np.float32)
    object_template[:, :2] = np.mgrid[0 : args.columns, 0 : args.rows].T.reshape(-1, 2)
    object_template *= square_m

    camera = FrameSource(
        source=args.source,
        width=args.width,
        height=args.height,
        fps=args.fps,
        fourcc="MJPG",
        layout="stereo-sbs",
        eye="both",
    )
    object_points: list[np.ndarray] = []
    left_points: list[np.ndarray] = []
    right_points: list[np.ndarray] = []
    started = time.monotonic()
    last_sample = 0.0
    image_size: tuple[int, int] | None = None

    camera.open()
    try:
        while len(object_points) < args.samples:
            if time.monotonic() - started > args.max_seconds:
                break
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("stereo capture ended")
            left, right = split_stereo_frame(frame)
            image_size = (left.shape[1], left.shape[0])
            left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
            left_corners = find_corners(left_gray, pattern)
            right_corners = find_corners(right_gray, pattern)
            both_found = left_corners is not None and right_corners is not None
            now = time.monotonic()
            if both_found and now - last_sample >= args.sample_interval:
                object_points.append(object_template.copy())
                left_points.append(left_corners)
                right_points.append(right_corners)
                last_sample = now
                print(f"accepted calibration pair {len(object_points)}/{args.samples}")

            if not args.no_display:
                preview_left = left.copy()
                preview_right = right.copy()
                if left_corners is not None:
                    cv2.drawChessboardCorners(preview_left, pattern, left_corners, True)
                if right_corners is not None:
                    cv2.drawChessboardCorners(preview_right, pattern, right_corners, True)
                preview = np.hstack((preview_left, preview_right))
                cv2.putText(
                    preview,
                    f"pairs {len(object_points)}/{args.samples} - Q quits",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0) if both_found else (0, 0, 255),
                    2,
                )
                cv2.imshow("ELP stereo calibration", preview)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        camera.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    if image_size is None or len(object_points) < 8:
        raise SystemExit(
            f"Calibration needs at least 8 valid pairs; collected {len(object_points)}"
        )

    result = calibrate(object_points, left_points, right_points, image_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    baseline_m = float(np.linalg.norm(result["T"]))
    summary = {
        "calibration": str(args.output),
        "pairs": len(object_points),
        "pattern_inner_corners": [args.columns, args.rows],
        "square_mm": args.square_mm,
        "image_size": list(image_size),
        "baseline_m": round(baseline_m, 6),
        "rms_left_px": round(float(result["rms_left"]), 4),
        "rms_right_px": round(float(result["rms_right"]), 4),
        "rms_stereo_px": round(float(result["rms_stereo"]), 4),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
