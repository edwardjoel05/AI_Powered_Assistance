# harness-round-12
"""Tests for shared detection type formatting."""

from __future__ import annotations

from shared.detection_types import Detection, format_confidence, format_label


def test_format_confidence_whole_percent() -> None:
    assert format_confidence(0.823) == "82%"
    assert format_confidence(1.0) == "100%"


def test_format_label_includes_class_and_percent() -> None:
    assert format_label("chair", 0.82) == "chair 82%"


def test_detection_as_dict_round_trip_fields() -> None:
    detection = Detection(label="person", confidence=0.91, x1=10.0, y1=20.0, x2=110.0, y2=220.0)
    data = detection.as_dict()
    assert data["label"] == "person"
    assert data["confidence"] == 0.91
    assert data["x1"] == 10.0
    assert data["y2"] == 220.0