"""Tests for navigation-relevance filtering."""

from __future__ import annotations

from shared.detection_types import Detection
from src.relevance_filter import (
    NavigationRelevanceConfig,
    filter_navigation_relevant,
    is_navigation_relevant,
)


def _det(label: str, x1: float, y1: float, x2: float, y2: float) -> Detection:
    return Detection(label, 0.8, x1, y1, x2, y2)


def test_dynamic_hazard_is_kept_even_when_small() -> None:
    config = NavigationRelevanceConfig(enabled=True)
    person = _det("person", 10, 10, 30, 60)
    assert is_navigation_relevant(person, 1280, 720, config)


def test_small_hanging_shirt_mislabeled_as_suitcase_is_suppressed() -> None:
    config = NavigationRelevanceConfig(enabled=True)
    shirt_as_suitcase = _det("suitcase", 500, 80, 650, 300)
    assert not is_navigation_relevant(shirt_as_suitcase, 1280, 720, config)


def test_large_static_object_in_forward_path_is_kept() -> None:
    config = NavigationRelevanceConfig(enabled=True)
    couch = _det("couch", 300, 250, 1000, 700)
    assert is_navigation_relevant(couch, 1280, 720, config)


def test_large_static_object_outside_forward_path_is_suppressed() -> None:
    config = NavigationRelevanceConfig(enabled=True)
    couch = _det("couch", 0, 200, 230, 720)
    assert not is_navigation_relevant(couch, 1280, 720, config)


def test_filter_preserves_input_order() -> None:
    config = NavigationRelevanceConfig(enabled=True)
    detections = [
        _det("suitcase", 500, 80, 650, 300),
        _det("person", 10, 10, 30, 60),
        _det("couch", 300, 250, 1000, 700),
    ]
    kept = filter_navigation_relevant(detections, 1280, 720, config)
    assert [d.label for d in kept] == ["person", "couch"]


def test_config_mapping() -> None:
    config = NavigationRelevanceConfig.from_mapping(
        {
            "enabled": True,
            "dynamic_labels": ["person", "dog"],
            "min_static_area_ratio": 0.08,
            "min_static_bottom_ratio": 0.60,
            "forward_center_x": [0.25, 0.75],
        }
    )
    assert config.enabled is True
    assert config.dynamic_labels == {"person", "dog"}
    assert config.min_static_area_ratio == 0.08
    assert config.min_static_bottom_ratio == 0.60
    assert config.forward_center_x == (0.25, 0.75)
