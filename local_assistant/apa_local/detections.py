"""What an object detector saw in the photo, turned into words for the AI and a safety check.

Why: on both test sets the only answers that were completely wrong missed a person right in
front of the user (a man walking ahead in a busy station; a vendor sitting on the sidewalk).
A detector finds those people reliably; the language model alone does not. So the photo goes
to the model together with a short line like

    Detector found: person ahead, very close, in your path; 4 people on the right, farther away.

and, after the model answers, `path_warning` is used to make sure an answer never says the
way is clear when the detector saw someone or something right in front.

Where detections come from:
- On the Jetson: V0.2 already runs a detector (YOLO-World) and can share its boxes with
  `apa_local.detection_share.DetectionSharer` (two lines in V0.2), read here with
  `SharedDetections`. No second detector runs, so no extra memory.
- On a Mac (and in `test`): `YoloDetector` runs a standard YOLO model on the same photo.
  Needs `pip install ultralytics` (see requirements-detector.txt).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Seen:
    """One detected object; box corners as fractions of the image (0 = left/top, 1 = right/bottom)."""
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    distance_m: float | None = None  # measured depth, when V0.2 provides it

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def height(self) -> float:
        return self.y2 - self.y1


# Objects worth telling a blind user about. Accessories that belong to a person (handbag,
# backpack, tie) are left out: the person is what matters.
RELEVANT = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "train", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "dog", "cat", "horse", "suitcase",
    "chair", "couch", "sofa", "potted plant", "bed", "dining table", "table", "desk", "toilet",
    "tv", "laptop", "refrigerator", "sink", "door", "open door", "closed door", "glass door",
    "stairs", "staircase", "step", "elevator", "escalator", "handrail", "railing", "trash can",
    "counter", "pole", "bollard", "scooter", "stroller", "wheelchair", "cone", "barrier",
}
# Things that block the way if they're right in front (doors and stairs are told, not blocked).
# A "train" filling the view usually means the user is on or beside one (it fired inside a
# carriage), so it's described but never called an obstacle.
OBSTACLES = RELEVANT - {"traffic light", "stop sign", "door", "open door", "closed door",
                        "glass door", "elevator", "escalator", "handrail", "railing", "tv", "train"}
PLURAL = {"person": "people", "bus": "buses", "bench": "benches", "couch": "couches",
          "glass door": "glass doors", "staircase": "staircases", "stairs": "stairs"}


def position(s: Seen) -> str:
    if s.cx < 0.33:
        return "on the left"
    if s.cx > 0.67:
        return "on the right"
    return "ahead"


def closeness(s: Seen) -> str:
    """Words only: measured depth when there is one, else how big the box is. Box size is
    rough, so it never becomes a number."""
    if s.distance_m is not None:
        if s.distance_m < 1.5:
            return "very close"
        if s.distance_m < 4:
            return "a few steps away"
        return "farther away"
    if s.height >= 0.6 or (s.y2 >= 0.9 and s.height >= 0.4):
        return "very close"
    if s.height >= 0.3:
        return "close"
    if s.height >= 0.12:
        return "a few steps away"
    return "farther away"


def in_path(s: Seen) -> bool:
    """Very close and overlapping the middle of the view, i.e. where the user is walking."""
    overlaps_middle = s.x1 < 0.65 and s.x2 > 0.35
    return s.label in OBSTACLES and overlaps_middle and closeness(s) == "very close"


# People are found reliably; other classes gave false hits at lower confidence on the test
# photos (a "train" on an empty pier at 0.46, a "stop sign" in a mall at 0.43, a "tv" for a
# classroom notice board at 0.45), so they need more confidence before the AI hears about them.
MIN_CONFIDENCE = {"person": 0.35}
DEFAULT_MIN_CONFIDENCE = 0.5
# Friendlier names for some YOLO (COCO) classes.
NAMES = {"dining table": "table", "tv": "screen", "potted plant": "plant", "couch": "sofa"}


def relevant(seen: list[Seen]) -> list[Seen]:
    keep = [s for s in seen if s.label in RELEVANT
            and s.confidence >= MIN_CONFIDENCE.get(s.label, DEFAULT_MIN_CONFIDENCE)]
    # In the path first, people first among those, then biggest (closest) first.
    return sorted(keep, key=lambda s: (not in_path(s), s.label != "person", -s.height))


def summary(seen: list[Seen], max_items: int = 6) -> str:
    """"person ahead, very close, in your path; 4 people on the right, farther away" """
    groups: dict[tuple[str, str, str, bool], int] = {}
    for s in relevant(seen):
        key = (s.label, position(s), closeness(s), in_path(s))
        groups[key] = groups.get(key, 0) + 1
    parts = []
    for (label, pos, near, path), n in list(groups.items())[:max_items]:
        label = NAMES.get(label, label)
        name = label if n == 1 else f"{n} {PLURAL.get(label, label + 's')}"
        parts.append(f"{name} {pos}, {near}" + (", in your path" if path else ""))
    return "; ".join(parts)


def prompt_text(seen: list[Seen] | None) -> str:
    """The line added to the photo message, or "" when there's nothing to add."""
    if seen is None:
        return ""
    found = summary(seen)
    if not found:
        return ("An object detector also checked this photo and found no people, vehicles or "
                "furniture.")
    return ("An object detector also checked this photo. It is more reliable than you about "
            "where people and obstacles are, so mention anything it marks as in the user's path; "
            f"don't read the list out. Detector found: {found}.")


def path_warning(seen: list[Seen] | None) -> str:
    """"There's a person right in front of you." when the detector saw something in the
    user's path, else ""."""
    if not seen:
        return ""
    blocking = [s for s in relevant(seen) if in_path(s)]
    if not blocking:
        return ""
    label = NAMES.get(blocking[0].label, blocking[0].label)
    article = "an" if label[0] in "aeiou" else "a"
    return f"There's {article} {label} right in front of you."


# ------------------------------------------------------------------------- sources
class YoloDetector:
    """Runs a YOLO model on the photo (Mac, tests). Standard COCO classes: people, vehicles,
    chairs, benches, etc. Loaded on first use; ~0.1-0.4 s per photo on a laptop CPU."""

    def __init__(self, model: str = "yolo11s.pt", min_confidence: float = 0.25) -> None:
        from ultralytics import (
            YOLO,  # optional dependency; ImportError is handled by create_detector
        )

        self.model = YOLO(model)
        self.min_confidence = min_confidence

    def detect(self, frame) -> list[Seen]:
        if frame is None:
            return []
        r = self.model.predict(frame, conf=self.min_confidence, verbose=False)[0]
        h, w = r.orig_shape
        out = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            out.append(Seen(r.names[int(b.cls)], float(b.conf), x1 / w, y1 / h, x2 / w, y2 / h))
        return out


class SharedDetections:
    """Reads the boxes V0.2 shared (see detection_share.py). Old files are ignored so the
    model never hears about a scene from seconds ago."""

    def __init__(self, path: str, max_age_s: float = 1.0) -> None:
        self.path = Path(path)
        self.max_age_s = max_age_s

    def detect(self, frame=None) -> list[Seen] | None:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return None
        if time.time() - float(data.get("time", 0)) > self.max_age_s:
            log.warning("shared detections are stale; ignoring them")
            return None
        w, h = float(data["width"]), float(data["height"])
        return [Seen(str(d["label"]), float(d["confidence"]), float(d["x1"]) / w, float(d["y1"]) / h,
                     float(d["x2"]) / w, float(d["y2"]) / h, d.get("distance_m"))
                for d in data.get("detections", [])]


def create_detector(source: str, model: str = "yolo11s.pt", min_confidence: float = 0.25,
                    max_age_s: float = 1.0):
    """source: "none", "yolo", or "file:/dev/shm/apa_detections.json". Never raises: without a
    detector the assistant still works, just without this extra help."""
    source = (source or "none").strip()
    if source == "none":
        return None
    if source.startswith("file:"):
        return SharedDetections(source[5:], max_age_s)
    if source == "yolo":
        try:
            return YoloDetector(model, min_confidence)
        except ImportError:
            log.warning("detection.source is yolo but ultralytics isn't installed "
                        "(pip install -r requirements-detector.txt); continuing without it")
        except Exception as e:  # model download failed, etc.
            log.warning("object detector unavailable: %s", e)
        return None
    log.warning("unknown detection.source %r; continuing without a detector", source)
    return None
