# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Cue policy: direction bins, class priority, cooldown, and phrase building.

Selects a single highest-priority navigation-relevant detection and turns it
into a short spoken phrase (e.g. "person on the left", "chair ahead").
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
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
    track_id: int | None = None


@dataclass
class CuePolicyConfig:
    cooldown_seconds: float = 2.25
    min_confidence: float = 0.40
    left_max: float = 0.33
    right_min: float = 0.67
    class_priority: dict[str, int] = field(default_factory=dict)
    class_min_confidence: dict[str, float] = field(default_factory=dict)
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
    announcement_mode: str = "cooldown"
    object_match_iou: float = 0.30
    object_absence_seconds: float = 2.0
    new_object_min_interval_seconds: float = 0.75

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
            class_min_confidence={
                str(k).lower(): float(v)
                for k, v in (data.get("class_min_confidence") or {}).items()
            },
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
            announcement_mode=str(data.get("announcement_mode", "cooldown")),
            object_match_iou=float(data.get("object_match_iou", 0.30)),
            object_absence_seconds=float(data.get("object_absence_seconds", 2.0)),
            new_object_min_interval_seconds=float(
                data.get("new_object_min_interval_seconds", 0.75)
            ),
        )


@dataclass
class _ObjectTrack:
    track_id: int
    candidate: CueCandidate
    last_seen_at: float
    announced: bool = False


def _intersection_over_union(a: Detection, b: Detection) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - intersection
    return intersection / union if union > 0.0 else 0.0


class CuePolicy:
    """Stateful policy: pick top object, build phrase, enforce cooldown."""

    def __init__(self, config: CuePolicyConfig | Mapping[str, Any] | None = None) -> None:
        if isinstance(config, CuePolicyConfig):
            self.config = config
        else:
            self.config = CuePolicyConfig.from_mapping(config)
        self._last_spoken_at: float = 0.0
        self._last_key: tuple[str, str] | None = None
        self._tracks: list[_ObjectTrack] = []
        self._next_track_id = 1

    def reset(self) -> None:
        self._last_spoken_at = 0.0
        self._last_key = None
        self._tracks.clear()
        self._next_track_id = 1

    def priority_for(self, label: str) -> int | None:
        if label in self.config.class_priority:
            return self.config.class_priority[label]
        if self.config.allow_unknown:
            return 0
        return None

    def build_phrase(self, label: str, direction: str) -> str:
        direction_word = self.config.direction_words.get(direction, direction)
        return self.config.phrase_template.format(
            label=label,
            direction=direction_word,
        ).strip()

    def _filter_and_rank_all(
        self,
        detections: Sequence[Detection],
        frame_w: int | float,
    ) -> list[CueCandidate]:
        candidates: list[CueCandidate] = []
        for det in detections:
            min_confidence = self.config.class_min_confidence.get(
                det.label.lower(), self.config.min_confidence
            )
            if det.confidence < min_confidence:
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
            phrase = self.build_phrase(det.label, direction)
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
        return candidates

    def filter_and_rank(
        self,
        detections: Sequence[Detection],
        frame_w: int | float,
    ) -> list[CueCandidate]:
        candidates = self._filter_and_rank_all(detections, frame_w)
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
        if candidate.track_id is not None:
            for track in self._tracks:
                if track.track_id == candidate.track_id:
                    track.announced = True
                    break
        self._last_key = (candidate.detection.label, candidate.direction)
        self._last_spoken_at = time.monotonic() if now is None else now

    def _evaluate_new_objects(
        self,
        detections: Sequence[Detection],
        frame_w: int | float,
        now: float,
    ) -> CueCandidate | None:
        """Announce each physical object once while it remains in the scene."""
        absence_s = max(0.0, self.config.object_absence_seconds)
        self._tracks = [
            track for track in self._tracks if (now - track.last_seen_at) <= absence_s
        ]

        candidates = self._filter_and_rank_all(detections, frame_w)
        matches: list[tuple[float, int, int]] = []
        for candidate_index, candidate in enumerate(candidates):
            for track_index, track in enumerate(self._tracks):
                if candidate.detection.label != track.candidate.detection.label:
                    continue
                iou = _intersection_over_union(
                    candidate.detection, track.candidate.detection
                )
                if iou >= self.config.object_match_iou:
                    matches.append((iou, candidate_index, track_index))

        matched_candidates: set[int] = set()
        matched_tracks: set[int] = set()
        candidate_tracks: dict[int, _ObjectTrack] = {}
        for _, candidate_index, track_index in sorted(matches, reverse=True):
            if candidate_index in matched_candidates or track_index in matched_tracks:
                continue
            matched_candidates.add(candidate_index)
            matched_tracks.add(track_index)
            track = self._tracks[track_index]
            track.candidate = replace(
                candidates[candidate_index], track_id=track.track_id
            )
            track.last_seen_at = now
            candidate_tracks[candidate_index] = track

        for candidate_index, candidate in enumerate(candidates):
            if candidate_index in candidate_tracks:
                continue
            track = _ObjectTrack(
                track_id=self._next_track_id,
                candidate=replace(candidate, track_id=self._next_track_id),
                last_seen_at=now,
            )
            self._next_track_id += 1
            self._tracks.append(track)
            candidate_tracks[candidate_index] = track

        min_interval = max(0.0, self.config.new_object_min_interval_seconds)
        if self._last_spoken_at > 0.0 and (now - self._last_spoken_at) < min_interval:
            return None

        # Candidates are already ordered by hazard priority, confidence, and area.
        for candidate_index in range(len(candidates)):
            track = candidate_tracks[candidate_index]
            if not track.announced:
                return track.candidate
        return None

    def evaluate(
        self,
        detections: Sequence[Detection],
        frame_w: int | float,
        now: float | None = None,
    ) -> CueCandidate | None:
        """Return a candidate to speak, or None if nothing should be uttered."""
        t = time.monotonic() if now is None else now
        if self.config.announcement_mode == "new_objects":
            return self._evaluate_new_objects(detections, frame_w, t)

        ranked = self.filter_and_rank(detections, frame_w)
        if not ranked:
            return None
        # V0.3: single top object per utterance
        top = ranked[0]
        if not self.should_speak(top, now=t):
            return None
        return top
