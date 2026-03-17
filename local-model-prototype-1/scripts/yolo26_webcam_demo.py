#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Ultralytics YOLO on a webcam feed with color-coded overlays"
    )
    parser.add_argument(
        "--model",
        default="/workspace/models/yolo26n.engine",
        help="Preferred model or engine path",
    )
    parser.add_argument(
        "--fallback-model",
        default="yolo26n.pt",
        help="Fallback model name or path if the preferred engine is missing",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam source index, usually 0 inside the container",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Inference device, normally cuda on Jetson",
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=2,
        help="Bounding box line width",
    )
    parser.add_argument(
        "--log-every",
        type=float,
        default=2.0,
        help="Seconds between console summaries",
    )
    return parser


def parse_source(source: str):
    return int(source) if source.isdigit() else source


def resolve_model_path(preferred: str, fallback: str) -> str:
    preferred_path = Path(preferred)
    if preferred_path.exists():
        return str(preferred_path)
    return fallback


def load_model(model_path: str) -> YOLO:
    if model_path.endswith(".engine"):
        return YOLO(model_path, task="detect")
    return YOLO(model_path)


def draw_detection(frame, box, names, line_width: int) -> str:
    class_id = int(box.cls[0].item())
    confidence = float(box.conf[0].item())
    label = str(names[class_id])
    x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]

    color = (0, 255, 0) if label == "person" else (255, 0, 0)
    caption = f"{label} {confidence:.2f}"

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, line_width)

    (text_width, text_height), baseline = cv2.getTextSize(
        caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    )
    text_top = max(0, y1 - text_height - baseline - 6)
    text_bottom = text_top + text_height + baseline + 6

    cv2.rectangle(
        frame,
        (x1, text_top),
        (x1 + text_width + 10, text_bottom),
        color,
        thickness=-1,
    )
    cv2.putText(
        frame,
        caption,
        (x1 + 5, text_bottom - baseline - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    return label


def main() -> int:
    args = build_parser().parse_args()
    model_path = resolve_model_path(args.model, args.fallback_model)

    print(f"Using model: {model_path}")
    model = load_model(model_path)

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Failed to open webcam source: {args.source}")

    window_name = "Jetson Nano YOLO Webcam Demo"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frame_count = 0
    last_log_time = time.monotonic()
    fps_window_start = time.monotonic()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from webcam.")
                break

            results = model.predict(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                device=args.device,
                verbose=False,
            )

            result = results[0]
            names = result.names
            counts = Counter()

            if result.boxes is not None:
                for box in result.boxes:
                    label = draw_detection(frame, box, names, args.line_width)
                    counts[label] += 1

            frame_count += 1
            now = time.monotonic()
            elapsed = max(now - fps_window_start, 1e-6)
            fps = frame_count / elapsed

            cv2.putText(
                frame,
                f"YOLO | FPS {fps:.1f}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if now - last_log_time >= args.log_every:
                summary = ", ".join(
                    f"{label}: {count}" for label, count in sorted(counts.items())
                ) or "no detections"
                print(
                    f"[{time.strftime('%H:%M:%S')}] frame={frame_count} {summary}",
                    flush=True,
                )
                last_log_time = now

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

        return 0

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
