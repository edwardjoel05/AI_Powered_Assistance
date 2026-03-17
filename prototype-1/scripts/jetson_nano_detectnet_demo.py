#!/usr/bin/env python3

"""
Live object detection demo for Jetson Nano using NVIDIA jetson-inference.

This script is intentionally simple:
- capture frames from a USB webcam or CSI camera
- run object detection with a built-in pretrained model
- render boxes/labels/confidence on the display
- print periodic console summaries for demo visibility
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter

import jetson.inference
import jetson.utils


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Live object detection demo for Jetson Nano",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            jetson.inference.detectNet.Usage()
            + jetson.utils.videoSource.Usage()
            + jetson.utils.videoOutput.Usage()
            + jetson.utils.logUsage()
        ),
    )

    parser.add_argument(
        "--input",
        type=str,
        default="/dev/video0",
        help="Input stream URI, for example /dev/video0 or csi://0",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="display://0",
        help="Output URI, for example display://0 or file://output.mp4",
    )
    parser.add_argument(
        "--network",
        type=str,
        default="ssd-mobilenet-v2",
        help="Built-in detection network to load",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Minimum detection confidence",
    )
    parser.add_argument(
        "--overlay",
        type=str,
        default="box,labels,conf",
        help="Overlay flags: box, labels, conf, none",
    )
    parser.add_argument(
        "--log-every",
        type=float,
        default=2.0,
        help="Seconds between console summaries",
    )
    parser.add_argument(
        "--show-frame-count",
        action="store_true",
        help="Include the processed frame count in the display status bar",
    )
    return parser


def summarize_detections(net: jetson.inference.detectNet, detections) -> str:
    counts = Counter()

    for detection in detections:
        label = net.GetClassDesc(detection.ClassID)
        counts[label] += 1

    if not counts:
        return "no detections"

    summary_parts = [f"{label}: {counts[label]}" for label in sorted(counts)]
    return ", ".join(summary_parts)


def main() -> int:
    parser = build_parser()
    args, jetson_argv = parser.parse_known_args()
    jetson_argv = [sys.argv[0]] + jetson_argv

    net = jetson.inference.detectNet(args.network, jetson_argv, args.threshold)
    input_stream = jetson.utils.videoSource(args.input, argv=jetson_argv)
    output_stream = jetson.utils.videoOutput(args.output, argv=jetson_argv)

    print(f"Input  : {args.input}")
    print(f"Output : {args.output}")
    print(f"Network: {args.network}")
    print(f"Thresh : {args.threshold}")
    print("Starting live detection. Press Ctrl+C to stop.")

    total_frames = 0
    last_log_time = time.monotonic()

    try:
        while input_stream.IsStreaming() and output_stream.IsStreaming():
            image = input_stream.Capture()

            if image is None:
                continue

            detections = net.Detect(image, overlay=args.overlay)
            total_frames += 1

            now = time.monotonic()
            if now - last_log_time >= args.log_every:
                summary = summarize_detections(net, detections)
                print(
                    f"[{time.strftime('%H:%M:%S')}] "
                    f"frame={total_frames} "
                    f"detections={len(detections)} "
                    f"{summary}",
                    flush=True,
                )
                last_log_time = now

            output_stream.Render(image)

            status_parts = [
                f"{args.network}",
                f"{net.GetNetworkFPS():.1f} FPS",
                f"{len(detections)} detections",
            ]

            if args.show_frame_count:
                status_parts.append(f"frame {total_frames}")

            output_stream.SetStatus(" | ".join(status_parts))

        print("Stream ended.")
        return 0

    except KeyboardInterrupt:
        print("\nStopping demo.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
