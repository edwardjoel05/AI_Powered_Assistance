"""Tests for YOLO detector using real model weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.detector import YoloDetector, parse_yolo_results, resolve_model_path

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOTYPE_WEIGHTS = REPO_ROOT / "local-model-prototype-1" / "webcam-yolo-app" / "yolov8n.pt"


@pytest.mark.skipif(not PROTOTYPE_WEIGHTS.exists(), reason="prototype weights not available")
def test_resolve_model_path_prefers_missing_engine_fallback() -> None:
    engine = Path("models/nonexistent.engine")
    resolved = resolve_model_path(engine, PROTOTYPE_WEIGHTS)
    assert resolved == str(PROTOTYPE_WEIGHTS)


@pytest.mark.skipif(not PROTOTYPE_WEIGHTS.exists(), reason="prototype weights not available")
def test_detector_returns_structured_detections_on_synthetic_frame() -> None:
    detector = YoloDetector(
        engine_path="models/missing.engine",
        fallback_path=str(PROTOTYPE_WEIGHTS),
        image_size=320,
        conf_threshold=0.25,
        device="cpu",
    )

    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    cv2 = pytest.importorskip("cv2")
    cv2.rectangle(frame, (80, 80), (240, 240), (0, 255, 0), -1)

    result = detector.detect(frame)

    assert "detections" in result
    assert "inference_ms" in result
    assert isinstance(result["inference_ms"], float)
    for detection in result["detections"]:
        assert detection.label
        assert 0.0 <= detection.confidence <= 1.0
        assert detection.x2 >= detection.x1
        assert detection.y2 >= detection.y1


def test_parse_yolo_results_empty_when_no_boxes() -> None:
    class EmptyBoxes:
        boxes = None

    class Names:
        names = {0: "person"}

    assert parse_yolo_results(EmptyBoxes(), {0: "person"}) == []