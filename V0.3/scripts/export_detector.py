#!/usr/bin/env python3
"""Prepare the production FP16 detector on the Jetson that will run it."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["yolo26n", "yolo11n"], default="yolo26n")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild an existing engine on this device")
    args = parser.parse_args()
    model_dir = Path(__file__).resolve().parents[1] / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    engine = model_dir / f"{args.model}.engine"
    if engine.is_file() and not args.rebuild:
        print(f"Using existing engine: {engine}")
        return 0

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        parser.error("Run this export on the target Jetson with CUDA-enabled NVIDIA PyTorch")
    weights = model_dir / f"{args.model}.pt"
    model = YOLO(str(weights))
    options = dict(format="engine", imgsz=640, batch=1, dynamic=False,
                   quantize=16, device=0, workspace=2, nms=False)
    if args.model == "yolo26n":
        options["end2end"] = True
    exported = model.export(**options)
    print(f"Detector ready: {exported}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
