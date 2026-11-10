#!/usr/bin/env python3
"""Build a short MP4 from committed bus.jpg with per-frame index overlay."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

EVIDENCE_ROUND = 26
DEFAULT_FRAME_COUNT = 45
DEFAULT_FPS = 15
FRAME_LABEL_PREFIX = "video_frame_"

V0_3_ROOT = Path(__file__).resolve().parents[1]
BUS_JPG = V0_3_ROOT / "tests" / "fixtures" / "bus.jpg"


def make_video(
    output_path: Path,
    frame_count: int = DEFAULT_FRAME_COUNT,
    fps: int = DEFAULT_FPS,
) -> Path:
    image = cv2.imread(str(BUS_JPG))
    if image is None:
        raise RuntimeError(f"failed to read fixture image: {BUS_JPG}")

    height, width = image.shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"failed to open video writer: {output_path}")

    for index in range(frame_count):
        frame = image.copy()
        cv2.putText(
            frame,
            f"{FRAME_LABEL_PREFIX}{index}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 0),
            2,
            lineType=cv2.LINE_AA,
        )
        writer.write(frame)

    writer.release()
    return output_path


def main() -> int:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else V0_3_ROOT / "tests" / "fixtures" / "bus.mp4"
    path = make_video(output)
    print(f"video_written={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
