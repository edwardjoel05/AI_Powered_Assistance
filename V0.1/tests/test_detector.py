"""Tests for YOLO detector using real model weights."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from src.detector import YoloDetector, parse_yolo_results, resolve_model_path

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOTYPE_WEIGHTS = REPO_ROOT / "local-model-prototype-1" / "webcam-yolo-app" / "yolov8n.pt"
BUS_JPG = Path(__file__).resolve().parent / "fixtures" / "bus.jpg"


@pytest.mark.skipif(not PROTOTYPE_WEIGHTS.exists(), reason="prototype weights not available")
def test_resolve_model_path_prefers_missing_engine_fallback() -> None:
    engine = Path("models/nonexistent.engine")
    resolved = resolve_model_path(engine, PROTOTYPE_WEIGHTS)
    assert resolved == str(PROTOTYPE_WEIGHTS)


@pytest.mark.skipif(not PROTOTYPE_WEIGHTS.exists(), reason="prototype weights not available")
@pytest.mark.skipif(not BUS_JPG.exists(), reason="bus.jpg fixture not available")
def test_detector_returns_non_empty_detections_on_bus_image() -> None:
    frame = cv2.imread(str(BUS_JPG))
    assert frame is not None

    detector = YoloDetector(
        engine_path="models/missing.engine",
        fallback_path=str(PROTOTYPE_WEIGHTS),
        image_size=640,
        conf_threshold=0.25,
        device="cpu",
    )

    result = detector.detect(frame)

    assert "detections" in result
    assert "inference_ms" in result
    assert isinstance(result["inference_ms"], float)
    assert len(result["detections"]) > 0

    for detection in result["detections"]:
        assert detection.label
        assert 0.0 < detection.confidence <= 1.0
        assert detection.x2 >= detection.x1
        assert detection.y2 >= detection.y1


def test_parse_yolo_results_empty_when_no_boxes() -> None:
    class EmptyBoxes:
        boxes = None

    assert parse_yolo_results(EmptyBoxes(), {0: "person"}) == []