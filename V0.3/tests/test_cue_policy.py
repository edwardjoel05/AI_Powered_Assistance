"""Unit tests for cue policy: direction, priority, cooldown, phrases."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

V0_3_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_3_ROOT.parent
for path in (str(REPO_ROOT), str(V0_3_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from shared.detection_types import Detection
from src.cue_policy import CuePolicy, CuePolicyConfig, direction_for_box


def _det(
    label: str,
    conf: float,
    x1: float,
    x2: float,
    y1: float = 0.0,
    y2: float = 100.0,
) -> Detection:
    return Detection(label=label, confidence=conf, x1=x1, y1=y1, x2=x2, y2=y2)


# --- direction bins ---


def test_direction_left() -> None:
    # center at 0.15 of width 100
    assert direction_for_box(0, 30, 100) == "left"


def test_direction_center() -> None:
    assert direction_for_box(40, 60, 100) == "center"


def test_direction_right() -> None:
    assert direction_for_box(70, 100, 100) == "right"


def test_direction_custom_bins() -> None:
    assert direction_for_box(0, 40, 100, left_max=0.5, right_min=0.8) == "left"
    assert direction_for_box(60, 80, 100, left_max=0.5, right_min=0.8) == "center"
    assert direction_for_box(85, 100, 100, left_max=0.5, right_min=0.8) == "right"


def test_direction_zero_width_safe() -> None:
    # frame_w clamps to 1; center at 0 falls in left bin — must not raise
    assert direction_for_box(0, 0, 0) == "left"
    assert direction_for_box(0.5, 0.5, 0) == "center"


# --- filter / priority ---


def test_filters_low_confidence() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.5,
            class_priority={"person": 100},
        )
    )
    dets = [_det("person", 0.3, 40, 60)]
    assert policy.filter_and_rank(dets, 100) == []


def test_class_specific_confidence_suppresses_uncertain_luggage_only() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.35,
            class_min_confidence={"suitcase": 0.80},
            class_priority={"person": 100, "suitcase": 45},
            max_labels_per_utterance=5,
        )
    )
    dets = [
        _det("suitcase", 0.72, 40, 60),
        _det("person", 0.50, 10, 30),
    ]
    ranked = policy.filter_and_rank(dets, 100)
    assert [candidate.detection.label for candidate in ranked] == ["person"]


def test_class_specific_confidence_allows_clear_luggage_detection() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.35,
            class_min_confidence={"suitcase": 0.80},
            class_priority={"suitcase": 45},
        )
    )
    ranked = policy.filter_and_rank([_det("suitcase", 0.86, 40, 60)], 100)
    assert len(ranked) == 1
    assert ranked[0].detection.label == "suitcase"


def test_filters_unknown_labels_when_not_allowed() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.1,
            class_priority={"person": 100},
            allow_unknown=False,
        )
    )
    dets = [_det("banana", 0.99, 40, 60)]
    assert policy.filter_and_rank(dets, 100) == []


def test_allow_unknown_gives_zero_priority() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.1,
            class_priority={"person": 100},
            allow_unknown=True,
        )
    )
    dets = [_det("banana", 0.99, 40, 60)]
    ranked = policy.filter_and_rank(dets, 100)
    assert len(ranked) == 1
    assert ranked[0].priority == 0
    assert ranked[0].detection.label == "banana"


def test_picks_highest_priority_over_confidence() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.1,
            class_priority={"person": 100, "chair": 55, "bus": 75},
        )
    )
    dets = [
        _det("chair", 0.99, 40, 60),
        _det("person", 0.50, 10, 20),
        _det("bus", 0.90, 70, 90),
    ]
    ranked = policy.filter_and_rank(dets, 100)
    assert ranked[0].detection.label == "person"
    assert ranked[0].direction == "left"


def test_tiebreak_confidence_then_area() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.1,
            class_priority={"person": 100},
            max_labels_per_utterance=5,  # expose full ranking for assertions
        )
    )
    dets = [
        _det("person", 0.6, 40, 50, y2=50),  # smaller area
        _det("person", 0.8, 40, 50, y2=50),  # higher conf
    ]
    ranked = policy.filter_and_rank(dets, 100)
    assert ranked[0].detection.confidence == 0.8

    dets2 = [
        _det("person", 0.7, 0, 10, y2=10),  # area 100
        _det("person", 0.7, 0, 50, y2=50),  # area 2500
    ]
    ranked2 = policy.filter_and_rank(dets2, 100)
    assert len(ranked2) == 2
    assert box_area_proxy(ranked2[0].detection) > box_area_proxy(ranked2[1].detection)


def box_area_proxy(d: Detection) -> float:
    return (d.x2 - d.x1) * (d.y2 - d.y1)


def test_max_labels_one_by_default() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.1,
            class_priority={"person": 100, "chair": 55},
            max_labels_per_utterance=1,
        )
    )
    dets = [_det("person", 0.9, 40, 60), _det("chair", 0.9, 70, 90)]
    ranked = policy.filter_and_rank(dets, 100)
    assert len(ranked) == 1


# --- phrases ---


def test_phrase_left_center_right() -> None:
    policy = CuePolicy(CuePolicyConfig(class_priority={"person": 100, "chair": 55}))
    assert policy.build_phrase("person", "left") == "person on the left"
    assert policy.build_phrase("chair", "center") == "chair ahead"
    assert policy.build_phrase("person", "right") == "person on the right"


def test_custom_phrase_template() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            phrase_template="{label} is {direction}",
            direction_words={"left": "leftward", "center": "ahead", "right": "rightward"},
        )
    )
    assert policy.build_phrase("bus", "left") == "bus is leftward"


# --- cooldown / change-of-scene ---


def test_evaluate_returns_none_when_empty() -> None:
    policy = CuePolicy(CuePolicyConfig(class_priority={"person": 100}))
    assert policy.evaluate([], 100) is None


def test_first_cue_always_speaks() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.1,
            class_priority={"person": 100},
            cooldown_seconds=10.0,
        )
    )
    dets = [_det("person", 0.9, 40, 60)]
    cand = policy.evaluate(dets, 100, now=0.0)
    assert cand is not None
    assert cand.phrase == "person ahead"
    policy.mark_spoken(cand, now=0.0)


def test_cooldown_blocks_same_label_direction() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.1,
            class_priority={"person": 100},
            cooldown_seconds=2.0,
        )
    )
    dets = [_det("person", 0.9, 40, 60)]
    c1 = policy.evaluate(dets, 100, now=1.0)
    assert c1 is not None
    policy.mark_spoken(c1, now=1.0)

    c2 = policy.evaluate(dets, 100, now=1.5)
    assert c2 is None

    c3 = policy.evaluate(dets, 100, now=3.5)
    assert c3 is not None


def test_scene_change_bypasses_cooldown() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.1,
            class_priority={"person": 100, "chair": 55},
            cooldown_seconds=10.0,
        )
    )
    person = [_det("person", 0.9, 40, 60)]
    chair = [_det("chair", 0.9, 40, 60)]

    c1 = policy.evaluate(person, 100, now=0.0)
    assert c1 is not None
    policy.mark_spoken(c1, now=0.0)

    c2 = policy.evaluate(chair, 100, now=0.1)
    assert c2 is not None
    assert c2.detection.label == "chair"


def test_direction_change_bypasses_cooldown() -> None:
    policy = CuePolicy(
        CuePolicyConfig(
            min_confidence=0.1,
            class_priority={"person": 100},
            cooldown_seconds=10.0,
        )
    )
    left = [_det("person", 0.9, 0, 20)]
    right = [_det("person", 0.9, 80, 100)]

    c1 = policy.evaluate(left, 100, now=0.0)
    assert c1 is not None
    assert c1.direction == "left"
    policy.mark_spoken(c1, now=0.0)

    c2 = policy.evaluate(right, 100, now=0.1)
    assert c2 is not None
    assert c2.direction == "right"
    assert "right" in c2.phrase


def _new_object_policy(**overrides) -> CuePolicy:
    values = {
        "min_confidence": 0.1,
        "class_priority": {"person": 100, "chair": 55},
        "announcement_mode": "new_objects",
        "object_match_iou": 0.30,
        "object_absence_seconds": 2.0,
        "new_object_min_interval_seconds": 0.0,
    }
    values.update(overrides)
    return CuePolicy(CuePolicyConfig(**values))


def test_new_object_mode_does_not_repeat_persistent_object() -> None:
    policy = _new_object_policy()
    person = [_det("person", 0.9, 40, 60)]

    first = policy.evaluate(person, 100, now=1.0)
    assert first is not None
    policy.mark_spoken(first, now=1.0)

    for now in (2.0, 4.0, 6.0, 8.0, 10.0):
        assert policy.evaluate(person, 100, now=now) is None


def test_new_object_mode_announces_additional_object() -> None:
    policy = _new_object_policy()
    person = _det("person", 0.9, 10, 30)
    first = policy.evaluate([person], 100, now=1.0)
    assert first is not None
    policy.mark_spoken(first, now=1.0)

    chair = _det("chair", 0.9, 70, 90)
    second = policy.evaluate([person, chair], 100, now=1.1)
    assert second is not None
    assert second.detection.label == "chair"


def test_new_object_mode_tolerates_brief_detection_gap() -> None:
    policy = _new_object_policy(object_absence_seconds=2.0)
    person = [_det("person", 0.9, 40, 60)]
    first = policy.evaluate(person, 100, now=1.0)
    assert first is not None
    policy.mark_spoken(first, now=1.0)

    assert policy.evaluate([], 100, now=2.0) is None
    assert policy.evaluate(person, 100, now=2.5) is None


def test_new_object_mode_reannounces_after_object_leaves() -> None:
    policy = _new_object_policy(object_absence_seconds=2.0)
    person = [_det("person", 0.9, 40, 60)]
    first = policy.evaluate(person, 100, now=1.0)
    assert first is not None
    policy.mark_spoken(first, now=1.0)

    assert policy.evaluate([], 100, now=3.1) is None
    returned = policy.evaluate(person, 100, now=3.2)
    assert returned is not None


def test_new_object_mode_does_not_repeat_when_direction_changes() -> None:
    policy = _new_object_policy(object_match_iou=0.10)
    left = [_det("person", 0.9, 20, 50)]
    center = [_det("person", 0.9, 30, 60)]
    first = policy.evaluate(left, 100, now=1.0)
    assert first is not None
    policy.mark_spoken(first, now=1.0)

    assert policy.evaluate(center, 100, now=1.1) is None


def test_config_from_mapping() -> None:
    cfg = CuePolicyConfig.from_mapping(
        {
            "cooldown_seconds": 1.5,
            "min_confidence": 0.55,
            "direction_bins": {"left_max": 0.3, "right_min": 0.7},
            "class_priority": {"person": 100},
            "class_min_confidence": {"suitcase": 0.80},
            "announcement_mode": "new_objects",
            "object_match_iou": 0.25,
            "object_absence_seconds": 3.0,
            "new_object_min_interval_seconds": 0.5,
        }
    )
    assert cfg.cooldown_seconds == 1.5
    assert cfg.min_confidence == 0.55
    assert cfg.left_max == 0.3
    assert cfg.class_priority["person"] == 100
    assert cfg.class_min_confidence["suitcase"] == 0.80
    assert cfg.announcement_mode == "new_objects"
    assert cfg.object_match_iou == 0.25
    assert cfg.object_absence_seconds == 3.0
    assert cfg.new_object_min_interval_seconds == 0.5
