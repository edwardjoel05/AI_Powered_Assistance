"""Integration tests for detector + overlay on real fixture imagery."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from shared.detection_types import format_label
from src.detector import YoloDetector
from src.overlay import collect_overlay_labels, draw_detections

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOTYPE_WEIGHTS = REPO_ROOT / "local-model-prototype-1" / "webcam-yolo-app" / "yolov8n.pt"
BUS_JPG = Path(__file__).resolve().parent / "fixtures" / "bus.jpg"


@pytest.mark.skipif(not PROTOTYPE_WEIGHTS.exists(), reason="prototype weights not available")
@pytest.mark.skipif(not BUS_JPG.exists(), reason="bus.jpg fixture not available")
def test_detector_finds_objects_on_bus_image() -> None:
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

    assert len(result["detections"]) > 0
    first = result["detections"][0]
    assert first.label
    assert 0.0 < first.confidence <= 1.0
    assert first.x2 > first.x1
    assert first.y2 > first.y1


@pytest.mark.skipif(not PROTOTYPE_WEIGHTS.exists(), reason="prototype weights not available")
@pytest.mark.skipif(not BUS_JPG.exists(), reason="bus.jpg fixture not available")
def test_pipeline_produces_percent_labels_on_annotated_frame() -> None:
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
    detections = result["detections"]
    assert len(detections) > 0

    labels = collect_overlay_labels(detections)
    assert all(label.endswith("%") for label in labels)
    assert "%" in labels[0]

    annotated = draw_detections(frame, detections)
    assert annotated.shape == frame.shape
    assert not (annotated == frame).all()

    expected = format_label(detections[0].label, detections[0].confidence)
    assert expected in labels