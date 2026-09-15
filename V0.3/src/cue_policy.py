# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Cue policy: direction bins, class priority, cooldown, and phrase building.

Selects a single highest-priority navigation-relevant detection and turns it
into a short spoken phrase (e.g. "person on the left", "chair ahead").
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from shared.detection_types import Detection


def direction_for_box(
    x1: float,
    x2: float,
    frame_w: int | float,
    left_max: float = 0.33,
    right_min: float = 0.67,
) -> str:
    """Map bbox horizontal center to left / center / right."""
    width = max(float(frame_w), 1.0)
    cx = (float(x1) + float(x2)) / 2.0 / width
    if cx < left_max:
        return "left"
    if cx > right_min:
        return "right"
    return "center"


def box_area(detection: Detection) -> float:
    return max(0.0, detection.x2 - detection.x1) * max(0.0, detection.y2 - detection.y1)


@dataclass(frozen=True)
class CueCandidate:
    detection: Detection
    direction: str
    priority: int
    phrase: str


@dataclass
class CuePolicyConfig:
    cooldown_seconds: float = 2.25
    min_confidence: float = 0.40
    left_max: float = 0.33
    right_min: float = 0.67
    class_priority: dict[str, int] = field(default_factory=dict)
    allow_unknown: bool = False
    max_labels_per_utterance: int = 1
    phrase_template: str = "{label} {direction}"
    direction_words: dict[str, str] = field(
        default_factory=lambda: {
            "left": "on the left",
            "center": "ahead",
            "right": "on the right",
        }
    )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> CuePolicyConfig:
        if not data:
            return cls()
        bins = data.get("direction_bins") or {}
        return cls(
            cooldown_seconds=float(data.get("cooldown_seconds", 2.25)),
            min_confidence=float(data.get("min_confidence", 0.40)),
            left_max=float(bins.get("left_max", 0.33)),
            right_min=float(bins.get("right_min", 0.67)),
            class_priority={str(k): int(v) for k, v in (data.get("class_priority") or {}).items()},
            allow_unknown=bool(data.get("allow_unknown", False)),
            max_labels_per_utterance=int(data.get("max_labels_per_utterance", 1)),
            phrase_template=str(data.get("phrase_template", "{label} {direction}")),
            direction_words={
                str(k): str(v)
                for k, v in (
                    data.get("direction_words")
                    or {
                        "left": "on the left",
                        "center": "ahead",
                        "right": "on the right",
                    }
                ).items()
            },
        )


class CuePolicy:
    """Stateful policy: pick top object, build phrase, enforce cooldown."""

    def __init__(self, config: CuePolicyConfig | Mapping[str, Any] | None = None) -> None:
        if isinstance(config, CuePolicyConfig):
            self.config = config
        else:
            self.config = CuePolicyConfig.from_mapping(config)
        self._last_spoken_at: float = 0.0
        self._last_key: tuple[str, str] | None = None

    def reset(self) -> None:
        self._last_spoken_at = 0.0
        self._last_key = None

    def priority_for(self, label: str) -> int | None:
        if label in self.config.class_priority:
            return self.config.class_priority[label]
        if self.config.allow_unknown:
            return 0
        return None

    def build_phrase(
        self,
        label: str,
        direction: str,
        distance_m: float | None = None,
    ) -> str:
        direction_word = self.config.direction_words.get(direction, direction)
        if distance_m is not None and "{distance}" not in self.config.phrase_template:
            return f"{label} {direction_word}, about {distance_m:.1f} metres"
        return self.config.phrase_template.format(
            label=label,
            direction=direction_word,
            distance="" if distance_m is None else f"{distance_m:.1f} metres",
        ).strip()

    def filter_and_rank(
        self,
        detections: Sequence[Detection],
        frame_w: int | float,
        distances_m: Sequence[float | None] | None = None,
    ) -> list[CueCandidate]:
        candidates: list[CueCandidate] = []
        for index, det in enumerate(detections):
            if det.confidence < self.config.min_confidence:
                continue
            priority = self.priority_for(det.label)
            if priority is None:
                continue
            direction = direction_for_box(
                det.x1,
                det.x2,
                frame_w,
                left_max=self.config.left_max,
                right_min=self.config.right_min,
            )
            meters = None
            if distances_m is not None and len(distances_m) == len(detections) and index < len(distances_m):
                meters = distances_m[index]
            phrase = self.build_phrase(det.label, direction, distance_m=meters)
            candidates.append(
                CueCandidate(
                    detection=det,
                    direction=direction,
                    priority=priority,
                    phrase=phrase,
                )
            )

        candidates.sort(
            key=lambda c: (
                c.priority,
                c.detection.confidence,
                box_area(c.detection),
            ),
            reverse=True,
        )
        limit = max(1, self.config.max_labels_per_utterance)
        return candidates[:limit]

    def should_speak(
        self,
        candidate: CueCandidate,
        now: float | None = None,
    ) -> bool:
        """Speak if cooldown elapsed or (label, direction) changed from last cue."""
        key = (candidate.detection.label, candidate.direction)
        t = time.monotonic() if now is None else now
        if self._last_key is None:
            return True
        if key != self._last_key:
            return True
        if (t - self._last_spoken_at) >= self.config.cooldown_seconds:
            return True
        return False

    def mark_spoken(self, candidate: CueCandidate, now: float | None = None) -> None:
        self._last_key = (candidate.detection.label, candidate.direction)
        self._last_spoken_at = time.monotonic() if now is None else now

    def evaluate(
        self,
        detections: Sequence[Detection],
        frame_w: int | float,
        now: float | None = None,
        distances_m: Sequence[float | None] | None = None,
    ) -> CueCandidate | None:
        """Return a candidate to speak, or None if nothing should be uttered."""
        ranked = self.filter_and_rank(detections, frame_w, distances_m=distances_m)
        if not ranked:
            return None
        # V0.2: single top object per utterance
        top = ranked[0]
        if not self.should_speak(top, now=now):
            return None
        return top
