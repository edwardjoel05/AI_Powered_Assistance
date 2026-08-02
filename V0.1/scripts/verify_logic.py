#!/usr/bin/env python3
# harness-round-12
"""Exercise detector + overlay entry points on committed bus.jpg fixture."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

V0_1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_1_ROOT.parent
sys.path[:0] = [str(REPO_ROOT), str(V0_1_ROOT)]

from src.detector import YoloDetector  # noqa: E402
from src.overlay import collect_overlay_labels, draw_detections  # noqa: E402

BUS_JPG = V0_1_ROOT / "tests" / "fixtures" / "bus.jpg"
WEIGHTS = REPO_ROOT / "local-model-prototype-1" / "webcam-yolo-app" / "yolov8n.pt"
OUTPUT = Path(sys.argv[1]) if len(sys.argv) > 1 else None


def main() -> int:
    print("verify_logic: importing src.detector.YoloDetector")
    print("verify_logic: importing src.overlay.draw_detections, collect_overlay_labels")

    assert BUS_JPG.exists(), f"missing fixture: {BUS_JPG}"
    assert WEIGHTS.exists(), f"missing weights: {WEIGHTS}"

    frame = cv2.imread(str(BUS_JPG))
    assert frame is not None and isinstance(frame, np.ndarray)

    detector = YoloDetector(
        engine_path=V0_1_ROOT / "models" / "missing.engine",
        fallback_path=WEIGHTS,
        image_size=640,
        conf_threshold=0.25,
        device="cpu",
    )
    result = detector.detect(frame)
    detections = result["detections"]
    assert len(detections) > 0, "expected non-empty YOLO detections on bus.jpg"

    labels = collect_overlay_labels(detections)
    annotated = draw_detections(frame, detections)
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame), "overlay must modify the frame"
    assert all(label.endswith("%") for label in labels)

    if OUTPUT is not None:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUTPUT), annotated)
        print(f"saved_annotated_frame={OUTPUT}")

    first = detections[0]
    print(f"logic_ok detections={len(detections)}")
    print(f"first_label={labels[0]}")
    print(f"overlay_labels={labels}")
    print(f"first_confidence={round(first.confidence, 3)}")
    print(f"inference_ms={result['inference_ms']}")
    print(f"bbox=({first.x1}, {first.y1}, {first.x2}, {first.y2})")
    print(f"annotated_frame_changed_pixels={int(np.count_nonzero(annotated != frame))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())