#!/usr/bin/env python3

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a YOLO26 model to a TensorRT engine on Jetson"
    )
    parser.add_argument(
        "--model",
        default="yolo26n.pt",
        help="Model name or path, for example yolo26n.pt",
    )
    parser.add_argument(
        "--output-dir",
        default="/workspace/models",
        help="Directory where the exported engine should be stored",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size to optimize for",
    )
    parser.add_argument(
        "--workspace",
        type=float,
        default=2.0,
        help="TensorRT workspace size in GiB",
    )
    parser.add_argument(
        "--device",
        default="0",
        help="Export device. GPU zero is the normal Jetson GPU path.",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Enable FP16 TensorRT export",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {args.model}")
    model = YOLO(args.model)

    print("Exporting to TensorRT engine...")
    exported_path = Path(
        model.export(
            format="engine",
            imgsz=args.imgsz,
            batch=1,
            workspace=args.workspace,
            half=args.half,
            device=args.device,
            verbose=False,
        )
    )

    target_path = output_dir / exported_path.name
    if exported_path.resolve() != target_path.resolve():
        shutil.move(str(exported_path), str(target_path))

    print(f"TensorRT engine written to: {target_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
