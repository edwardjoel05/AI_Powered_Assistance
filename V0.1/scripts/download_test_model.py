#!/usr/bin/env python3
"""Download the small YOLO model used by the V0.1 integration tests."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "local-model-prototype-1" / "webcam-yolo-app"
MODEL_PATH = MODEL_DIR / "yolov8n.pt"
CACHE_DIR = REPO_ROOT / ".cache"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))


def main() -> None:
    from ultralytics import YOLO

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(MODEL_DIR)
    YOLO(MODEL_PATH.name)
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Ultralytics did not create {MODEL_PATH}")
    print(f"Model ready: {MODEL_PATH}")


if __name__ == "__main__":
    main()
