# harness-round-12
"""Tests for YOLO detector using real model weights."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from src.detector import YoloDetector, parse_yolo_results, resolve_model_path

V0_2_ROOT = Path(__file__).resolve().parents[1]
STANDALONE_WEIGHTS = V0_2_ROOT / "models" / "yolo11n.pt"
BUS_JPG = Path(__file__).resolve().parent / "fixtures" / "bus.jpg"


@pytest.mark.skipif(not STANDALONE_WEIGHTS.exists(), reason="V0.2 test weights not available")
def test_resolve_model_path_prefers_missing_engine_fallback() -> None:
    engine = Path("models/nonexistent.engine")
    resolved = resolve_model_path(engine, STANDALONE_WEIGHTS)
    assert resolved == str(STANDALONE_WEIGHTS)


@pytest.mark.skipif(not STANDALONE_WEIGHTS.exists(), reason="V0.2 test weights not available")
def test_detector_returns_non_empty_detections_on_bus_image() -> None:
    assert STANDALONE_WEIGHTS.exists(), f"missing weights: {STANDALONE_WEIGHTS}"
    assert BUS_JPG.exists(), f"missing fixture: {BUS_JPG}"
    frame = cv2.imread(str(BUS_JPG))
    assert frame is not None

    detector = YoloDetector(
        engine_path="models/missing.engine",
        fallback_path=str(STANDALONE_WEIGHTS),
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
