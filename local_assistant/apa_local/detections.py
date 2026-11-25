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
import math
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
    # True when the box already passed a cut-off tuned for its model and word (hazard models,
    # section 23), so the general MIN_CONFIDENCE table doesn't apply to it.
    checked: bool = False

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
    "counter", "pole", "bollard", "scooter", "stroller", "wheelchair", "cone", "barrier", "curb",
}
# Hazards the standard (COCO) detector can't see, looked for by an open-vocabulary YOLOE model
# added next to it (detection.hazard_model, CombinedDetector). Only these words are taken from
# it; people, cars etc. still come from the standard detector.
HAZARD_WORDS = ["stairs", "door", "railing", "curb", "pole"]
# Things that block the way if they're right in front (doors and stairs are told, not blocked).
# A "train" filling the view usually means the user is on or beside one (it fired inside a
# carriage), so it's described but never called an obstacle.
OBSTACLES = RELEVANT - {"traffic light", "stop sign", "door", "open door", "closed door",
                        "glass door", "elevator", "escalator", "handrail", "railing", "tv", "train"}
PLURAL = {"person": "people", "bus": "buses", "bench": "benches", "couch": "couches",
          "glass door": "glass doors", "staircase": "staircases", "stairs": "stairs"}


# Labels that are already plural: "stairs", never "a stairs" (V0.2's boxes gave
# "There's a stairs right in front of you", RESULTS §19).
PLURAL_ONLY = {"stairs"}


def a_label(label: str) -> str:
    """"a bench", "an elevator", "stairs"."""
    if label in PLURAL_ONLY:
        return label
    return ("an " if label[0] in "aeiou" else "a ") + label


def there_is(label: str) -> str:
    """"There's a bench" / "There are stairs"."""
    return f"There are {label}" if label in PLURAL_ONLY else f"There's {a_label(label)}"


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
# The hazard words start at YOLOE's own default (0.25): COCO has none of them, so the only
# other source is V0.2's shared boxes. To be tuned on the hazard photos (test_sets/detector/hazards),
# never on the dev/ sets (set1, set2, unseen).
MIN_CONFIDENCE = {"person": 0.35, **{w: 0.25 for w in HAZARD_WORDS}}
DEFAULT_MIN_CONFIDENCE = 0.5
# Friendlier names for some YOLO (COCO) classes.
NAMES = {"dining table": "table", "tv": "screen", "potted plant": "plant", "couch": "sofa"}


def relevant(seen: list[Seen]) -> list[Seen]:
    keep = [s for s in seen if s.label in RELEVANT
            and (s.checked or s.confidence >= MIN_CONFIDENCE.get(s.label, DEFAULT_MIN_CONFIDENCE))]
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


def describe(seen: list[Seen] | None, max_items: int = 3) -> str:
    """A spoken fallback, "I can see 3 people ahead, farther away, and a bench ahead, close.",
    for when the safety filter removed everything the model said (it claimed "the path is
    clear" and nothing else), so the user still hears what's there."""
    if not seen:
        return ""
    groups: dict[tuple[str, str, str], int] = {}
    for s in relevant(seen):
        key = (NAMES.get(s.label, s.label), position(s), closeness(s))
        groups[key] = groups.get(key, 0) + 1
    parts = []
    for (label, pos, near), n in list(groups.items())[:max_items]:
        name = a_label(label) if n == 1 else f"{n} {PLURAL.get(label, label + 's')}"
        parts.append(f"{name} {pos}, {near}")
    if not parts:
        return ""
    joined = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]
    return f"I can see {joined}."


def prompt_text(seen: list[Seen] | None, style: str = "summary") -> str:
    """The line added to the photo message, or "" when there's nothing to add.

    Two wordings, each kept the way it was tested:
    - "summary": for a detector that saw the whole photo (the assistant's own YOLO11s and
      hazard models). Every test-set result in RESULTS.md up to section 29 used this wording.
    - "proposals": for boxes from the vest program (V0.3: YOLO26n on the middle part of a
      wide-angle frame; `jetson_service`). See _proposals_text."""
    if style == "proposals":
        return _proposals_text(seen)
    if seen is None:
        return ""
    found = summary(seen)
    if not found:
        return ("An object detector also checked this photo and found no people, vehicles or "
                "furniture.")
    return ("An object detector also checked this photo. It is more reliable than you about "
            "where people and obstacles are, so mention anything it marks as in the user's path; "
            f"don't read the list out. Detector found: {found}.")


def _proposals_text(seen: list[Seen] | None) -> str:
    """An's wording for the vest (docs/Local_Assistant_Guide.md): up to six boxes with scores,
    called fallible proposals. V0.3 only looks at the middle of the frame, so no boxes is never
    reported as "found nothing"."""
    if not seen:
        return ""
    # Retain navigation priority while allowing questions about other COCO
    # objects (e.g. bottles or keyboards) to benefit from the same detector.
    # `checked` boxes already passed a cut-off tuned for their model and word (hazard models),
    # which can be below the general table: a pole at 0.12 must still reach the model.
    candidates = [s for s in seen
                  if s.checked or s.confidence >= MIN_CONFIDENCE.get(s.label, DEFAULT_MIN_CONFIDENCE)]
    candidates.sort(key=lambda s: (not in_path(s), s.label != "person", -s.confidence))
    evidence = [{"object": s.label, "confidence": round(s.confidence, 2),
                 "position": position(s),
                 "box": [round(v, 3) for v in (s.x1, s.y1, s.x2, s.y2)]}
                for s in candidates[:6]]
    if not evidence:
        return ""
    found = summary(candidates)
    return ("An object detector also checked this photo. These are fallible proposals, "
            "not proof that an object or hazard exists. Use them with the image; say when uncertain. "
            "Coverage may be partial, so missing detections do not mean the scene is empty. "
            "Boxes are normalized image coordinates, not measured distance. "
            "Prioritize people or objects marked in the user's path; don't read scores or boxes aloud. "
            + (f"Detector found: {found}. " if found else "")
            + "Object proposals: " + json.dumps(evidence, separators=(",", ":")))


# When the assistant itself warns about stairs and poles (RESULTS section 24). Chosen on the
# dev half of test_sets/detector/hazards with tuned YOLO-World (scripts/tune_hazard_warnings.py): at
# these settings every dev warning was right (stairs 9/9, poles 11/11). Stairs need a high
# score: at 0.1 a quarter of the warnings were wrong (ramps and curbs called stairs). A pole
# only matters in the walking path, so it must overlap the middle of the view.
HAZARD_WARN = {
    "stairs": {"conf": 0.3, "middle": False, "near": "close"},
    "pole": {"conf": 0.1, "middle": True, "near": "a few steps away"},
}
_NEAR_RANK = {"very close": 0, "close": 1, "a few steps away": 2, "farther away": 3}
# Box height says nothing about how far a pole is: a street lamp 30 m away is still a tall box
# (it was called "close" on the street, fountain and tram photos). Where its foot meets the
# ground does: on level ground, nearer things touch down lower in the view. A pole is thin, so
# a wide "pole" box (a handrail, section 24) isn't one.
POLE_MIN_BASE = 0.6    # foot in the lower 40% of the view, else no warning
POLE_CLOSE_BASE = 0.85
POLE_MAX_WIDTH = 0.15


def _pole_ok(s: Seen) -> bool:
    return s.y2 >= POLE_MIN_BASE and (s.x2 - s.x1) <= POLE_MAX_WIDTH


def _how_near(s: Seen) -> str:
    if s.label == "pole":
        return "close" if s.y2 >= POLE_CLOSE_BASE else "a few steps away"
    return closeness(s)


def trusted(s: Seen) -> bool:
    """False for a stairs/pole box too weak to warn about (HAZARD_WARN). Such boxes still go to
    the AI as a hint, but never trigger a spoken warning or correction."""
    rule = HAZARD_WARN.get(s.label)
    return rule is None or s.confidence >= rule["conf"]


def hazard_warning(seen: list[Seen] | None) -> list[tuple[str, str]]:
    """[(word, "There are stairs on the left, close.")] for each HAZARD_WARN word the detector
    saw near enough, the nearest one per word."""
    out = []
    for word, rule in HAZARD_WARN.items():
        hits = [s for s in (seen or []) if s.label == word and s.confidence >= rule["conf"]
                and (not rule["middle"] or (s.x1 < 0.65 and s.x2 > 0.35))
                and (word != "pole" or _pole_ok(s))
                and _NEAR_RANK[_how_near(s)] <= _NEAR_RANK[rule["near"]]]
        if hits:
            s = min(hits, key=lambda s: (_NEAR_RANK[_how_near(s)], -s.y2))
            out.append((word, f"{there_is(NAMES.get(word, word))} {position(s)}, {_how_near(s)}."))
    return out


def person_nearby(seen: list[Seen] | None) -> str:
    """"There's a person ahead, close." for the nearest person the detector saw ahead (not
    beside or far away), else "". Used to correct "there's no one in your path" (LFM3 said
    that twice with a man a few steps ahead, Oct 29)."""
    return _nearest_ahead(seen, {"person"})


def something_nearby(seen: list[Seen] | None) -> str:
    """"There's a dog ahead, close." for the nearest obstacle the detector saw ahead (a
    person if there is one), else "". Used to correct "there's nothing in your path": LFM3
    said "No, there's nothing directly in your path" with a corgi sitting a few steps ahead
    (held-out set, Oct 31)."""
    return _nearest_ahead(seen, OBSTACLES)


def _nearest_ahead(seen: list[Seen] | None, labels: set[str]) -> str:
    """The nearest of `labels` overlapping the middle of the view and not far away, people
    first, as "There's a <thing> <where>, <how close>."."""
    if not seen:
        return ""
    near = [s for s in relevant(seen) if s.label in labels and s.x1 < 0.65 and s.x2 > 0.35
            and closeness(s) != "farther away" and trusted(s)]
    if not near:
        return ""
    s = max(near, key=lambda s: (s.label == "person", s.height))
    label = NAMES.get(s.label, s.label)
    return f"{there_is(label)} {position(s)}, {closeness(s)}."


def path_warning(seen: list[Seen] | None) -> str:
    """"There's a person right in front of you." when the detector saw something in the
    user's path, else ""."""
    if not seen:
        return ""
    blocking = [s for s in relevant(seen) if in_path(s) and trusted(s)]
    if not blocking:
        return ""
    label = NAMES.get(blocking[0].label, blocking[0].label)
    return f"{there_is(label)} right in front of you."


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


COCO_NAMES = (
    "person bicycle car motorcycle airplane bus train truck boat|traffic light|fire hydrant|stop sign|"
    "parking meter|bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella "
    "handbag tie suitcase frisbee skis snowboard|sports ball|kite|baseball bat|baseball glove|"
    "skateboard surfboard|tennis racket|bottle|wine glass|cup fork knife spoon bowl banana apple "
    "sandwich orange broccoli carrot|hot dog|pizza donut cake chair couch|potted plant|bed|"
    "dining table|toilet tv laptop mouse remote keyboard|cell phone|microwave oven toaster sink "
    "refrigerator book clock vase scissors|teddy bear|hair drier|toothbrush"
)


def _coco_names() -> list[str]:
    names: list[str] = []
    for chunk in COCO_NAMES.split("|"):
        if chunk in ("traffic light", "fire hydrant", "stop sign", "parking meter", "sports ball", "baseball bat",
                     "baseball glove", "tennis racket", "wine glass", "hot dog", "potted plant",
                     "dining table", "cell phone", "teddy bear", "hair drier"):
            names.append(chunk)
        else:
            names.extend(chunk.split())
    assert len(names) == 80, len(names)
    return names


@dataclass
class Vocab:
    """An ONNX model's class list from `<model>.names.txt` (written by export_detector.py).
    One class per line: `label[=word] [cut-off]`, e.g. `handrail=railing 0.12`: boxes labelled
    "handrail" are reported as "railing", and only from score 0.12 up. `# input size 960`
    sets the input size. Lines starting with # are otherwise comments."""
    labels: list[str]
    words: dict[str, str]       # label -> word reported to the assistant
    cutoffs: dict[str, float]   # label -> tuned cut-off
    size: int | None = None


def parse_names(text: str) -> Vocab:
    import re

    v = Vocab([], {}, {})
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            m = re.search(r"input size (\d+)", line)
            if m:
                v.size = int(m.group(1))
            continue
        if not line:
            continue
        parts = line.rsplit(" ", 1)
        cut = None
        if len(parts) == 2:
            try:
                cut = float(parts[1])
                line = parts[0]
            except ValueError:
                pass  # a label with a space in it, e.g. "glass door"
        label, _, word = line.partition("=")
        label = label.strip()
        v.labels.append(label)
        if word.strip():
            v.words[label] = word.strip()
        if cut is not None:
            v.cutoffs[label] = cut
    return v


def vocab_for(model: str | Path) -> Vocab:
    """`<model>.names.txt` next to the model, else the 80 COCO names."""
    f = Path(model).with_suffix(".names.txt")
    if f.is_file():
        return parse_names(f.read_text())
    return Vocab(_coco_names(), {}, {})


def names_for(model: str | Path) -> list[str]:
    return vocab_for(model).labels


def _onnxruntime_session(model: str, backend: str = "auto"):
    """An onnxruntime session (GPU if it has CUDA), or None to use OpenCV instead.

    Why: the Jetson's OpenCV 4.8 runs these models on the CPU only (~630 ms per photo for
    YOLO11s) and computes YOLO-World's class scores wrongly (up to 3x too high, so it "found"
    stairs in almost every photo; section 25). onnxruntime-gpu fixes both. Set
    APA_DETECTOR_BACKEND=opencv to force OpenCV (or =onnxruntime to require onnxruntime)."""
    import os

    choice = os.environ.get("APA_DETECTOR_BACKEND", backend)  # detection.backend in config
    if choice == "opencv":
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        if choice == "onnxruntime":
            raise
        return None
    available = ort.get_available_providers()
    # Capping onnxruntime's GPU memory pool made no difference on the Jetson (0.60 GB either
    # way, RESULTS section 29), so its defaults are used.
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    opts = ort.SessionOptions()
    opts.log_severity_level = 3  # warnings about unused initializers etc. are noise
    session = ort.InferenceSession(model, opts, providers=providers)
    log.info("detector %s on onnxruntime (%s)", Path(model).name, session.get_providers()[0])
    return session


class OnnxDetector:
    """The same YOLO model, exported to ONNX and run with OpenCV, so the Jetson needs no
    PyTorch (which alone takes up to 1 GB of memory). Export once on a Mac with
    `python scripts/export_detector.py`, then copy models/yolo11s.onnx over.

    Reads both output layouts: the classic (1, 4 + classes [+ 32 mask coefficients], 8400)
    of YOLO11/YOLO26/YOLOE-seg, and YOLO26's NMS-free (1, N, 6) = x1, y1, x2, y2, score, class
    (export_detector.py --e2e)."""

    def __init__(self, model: str = "models/yolo11s.onnx", min_confidence: float = 0.25,
                 size: int | None = None, names: list[str] | None = None,
                 backend: str = "auto") -> None:
        import cv2

        if not Path(model).is_file():
            raise FileNotFoundError(f"{model} not found (python scripts/export_detector.py on a Mac)")
        self.session = _onnxruntime_session(model, backend)
        self.net = None if self.session else cv2.dnn.readNetFromONNX(model)
        vocab = Vocab(names, {}, {}) if names else vocab_for(model)
        self.names, self.words, self.cutoffs = vocab.labels, vocab.words, vocab.cutoffs
        self.size = size or vocab.size or 640
        # With tuned cut-offs, the raw cut-off only needs to be below the lowest of them.
        self.min_confidence = min([min_confidence, *self.cutoffs.values()])

    def detect(self, frame) -> list[Seen]:
        import cv2
        import numpy as np

        if frame is None:
            return []
        h, w = frame.shape[:2]
        scale = min(self.size / w, self.size / h)  # letterbox: keep the shape, pad the rest
        nw, nh = round(w * scale), round(h * scale)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)
        if self.session:
            outs = self.session.run(None, {self.session.get_inputs()[0].name: blob})
        else:
            self.net.setInput(blob)
            outs = self.net.forward(self.net.getUnconnectedOutLayersNames())
        # Seg models (YOLOE) also output mask prototypes (4-D); the boxes are the 3-D output.
        boxes, cls, conf = self._boxes(next(o for o in outs if o.ndim == 3)[0])
        return self._to_seen(boxes, cls, conf, w, h, scale, left, top)

    def _boxes(self, out):
        """Raw network output (batch dim removed) -> boxes [x, y, w, h] in letterbox pixels,
        class ids, confidences; NMS already applied."""
        import cv2
        import numpy as np

        if out.ndim == 2 and out.shape[1] == 6:  # NMS-free: x1, y1, x2, y2, score, class
            out = out[out[:, 4] >= self.min_confidence]
            boxes = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in out[:, :4]]
            return boxes, out[:, 5].astype(int), out[:, 4]
        out = out.T  # (8400, 4 + classes [+ 32]): cx, cy, w, h, scores... [mask coefficients]
        scores = out[:, 4:4 + len(self.names)]
        cls = scores.argmax(axis=1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= self.min_confidence
        out, cls, conf = out[keep], cls[keep], conf[keep]
        boxes = [[float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)] for cx, cy, bw, bh in out[:, :4]]
        # Per-class non-maximum suppression: shift each class far apart so boxes of different
        # classes never suppress each other.
        shifted = [[b[0] + c * 4096, b[1], b[2], b[3]] for b, c in zip(boxes, cls)]
        idx = np.array(cv2.dnn.NMSBoxes(shifted, conf.tolist(), self.min_confidence, 0.45), dtype=int).flatten()
        return [boxes[i] for i in idx], cls[idx], conf[idx]

    def _to_seen(self, boxes, cls, conf, w, h, scale, left, top) -> list[Seen]:
        seen = []
        for i in range(len(boxes)):
            x, y, bw, bh = boxes[i]
            x1 = max(0.0, (x - left) / scale) / w
            y1 = max(0.0, (y - top) / scale) / h
            x2 = min(float(w), (x + bw - left) / scale) / w
            y2 = min(float(h), (y + bh - top) / scale) / h
            label = self.names[int(cls[i])]
            if label in self.cutoffs and conf[i] < self.cutoffs[label]:
                continue
            seen.append(Seen(self.words.get(label, label), float(conf[i]), x1, y1, x2, y2,
                             checked=label in self.cutoffs))
        return seen


def _iou(a: Seen, b: Seen) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


class CombinedDetector:
    """The standard detector plus one or more open-vocabulary ones (YOLOE, YOLO-World) for the
    hazards COCO lacks. Only their `keep` words are added, so people, cars etc. are never
    counted twice and their mistakes on everyday objects (YOLO-World called a drink bottle a
    "stop sign") can't get in. The same thing seen by two models (same word, boxes overlapping
    by more than half) is kept once, so the AI never hears "2 doors" for one door."""

    def __init__(self, base, extras, keep: list[str] | None = None) -> None:
        self.base = base
        self.extras = list(extras) if isinstance(extras, (list, tuple)) else [extras]
        self.keep = set(keep or HAZARD_WORDS)

    @property
    def extra(self):  # the first extra model (older single-model code and tests)
        return self.extras[0]

    def detect(self, frame) -> list[Seen] | None:
        seen = self.base.detect(frame)
        more: list[Seen] = []
        for det in self.extras:
            try:
                more += [s for s in det.detect(frame) if s.label in self.keep]
            except Exception as e:  # a hazard model must never cost the standard boxes
                log.warning("hazard detector failed: %s", e)
        kept: list[Seen] = []
        for s in sorted(more, key=lambda s: -s.confidence):
            if not any(k.label == s.label and _iou(k, s) > 0.5 for k in kept):
                kept.append(s)
        if kept:
            log.info("hazard detectors: %s", ", ".join(f"{s.label} {s.confidence:.2f}" for s in kept))
        if seen is None and not kept:
            return None
        return (seen or []) + kept


def add_hazards(seen: list[Seen] | None, frame, extras) -> list[Seen] | None:
    """Boxes that came from somewhere else (the vest's YOLO26n, which only knows everyday
    objects) plus the stairs and poles the hazard models find in the same photo, each kept
    once. Only boxes strong enough for the assistant's own spoken warning (HAZARD_WARN) are
    added. On the old 111 questions with the vest's boxes (RESULTS section 30) both pole
    warnings were right, but the same models' door boxes put two doors on the wrong side ("on
    the right, very close"), a railing box added a railing that isn't there, and a weak stairs
    box on a ramp made the model say "there are stairs on the left very close to you". A
    failing hazard model never costs the given boxes."""
    if not extras:
        return seen

    class _Given:
        def detect(self, _frame):
            return seen

    given = seen or []
    found = CombinedDetector(_Given(), extras, keep=list(HAZARD_WARN)).detect(frame) or []
    added = [s for s in found[len(given):] if trusted(s)]
    return given + added if (seen is not None or added) else None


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
        return parse_shared(data)


class SharedHazards:
    """Hazard boxes (stairs, doors, railings, poles) taken from V0.2's shared detections
    instead of running a second YOLO-World here (RESULTS section 29). V0.2 should run
    YOLO-World with the same tuned words (vocab/yolov8s-worldv2-tuned.names.txt, see
    vocab/v02-model-classes.yaml): its labels are mapped to hazard words and cut with the
    tuned cut-offs. V0.2's depth distances are dropped: they made answers worse (section 19).
    Listed in config as `detection.hazard_models: ["file:/dev/shm/apa_detections.json"]`."""

    def __init__(self, path: str, vocab: str | Path, max_age_s: float = 1.0) -> None:
        self.shared = SharedDetections(path, max_age_s)
        if not Path(vocab).is_file():
            raise FileNotFoundError(f"hazard vocabulary {vocab} not found")
        v = parse_names(Path(vocab).read_text())
        self.words, self.cutoffs = v.words, v.cutoffs

    def detect(self, frame=None) -> list[Seen]:
        out = []
        for s in self.shared.detect() or []:
            word = self.words.get(s.label, s.label)
            cut = self.cutoffs.get(s.label)
            if word not in HAZARD_WORDS or cut is None or s.confidence < cut:
                continue
            out.append(Seen(word, s.confidence, s.x1, s.y1, s.x2, s.y2, checked=True))
        return out


def parse_shared(data: dict) -> list[Seen]:
    """V0.2's shared format (detection_share.py) -> Seen boxes, 0-1 of the frame."""
    w, h = float(data["width"]), float(data["height"])
    if not all(math.isfinite(v) and v > 0 for v in (w, h)):
        raise ValueError("Invalid detection frame dimensions")
    result = []
    for d in data.get("detections", [])[:32]:
        try:
            confidence = float(d["confidence"])
            box = [float(d[k]) / scale for k, scale in
                   (("x1", w), ("y1", h), ("x2", w), ("y2", h))]
            if not all(math.isfinite(v) for v in [confidence, *box]) or not 0 <= confidence <= 1:
                continue
            x1, y1, x2, y2 = [max(0.0, min(1.0, v)) for v in box]
            if x2 <= x1 or y2 <= y1:
                continue
            depth = d.get("distance_m")
            if depth is not None:
                depth = float(depth)
                if not math.isfinite(depth) or depth <= 0:
                    depth = None
            result.append(Seen(str(d["label"])[:64], confidence, x1, y1, x2, y2, depth))
        except (KeyError, TypeError, ValueError):
            continue
    return result


def load_detections_file(path: str | Path) -> list[Seen] | None:
    """One saved V0.2 result for one photo (scripts/export_v02_detections.py), no age check:
    lets `test --detections` compare V0.2's detector with the assistant's own."""
    try:
        return parse_shared(json.loads(Path(path).read_text()))
    except (OSError, ValueError, KeyError):
        return None


def create_detector(source: str, model: str = "yolo11s.pt", min_confidence: float = 0.25,
                    max_age_s: float = 1.0, backend: str = "auto"):
    """source: "none", "yolo" (PyTorch YOLO; Mac), "onnx" (the same model through OpenCV, no
    PyTorch; Jetson) or "file:/dev/shm/apa_detections.json" (V0.2's boxes). Never raises:
    without a detector the assistant still works, just without this extra help."""
    source = (source or "none").strip()
    if source == "none":
        return None
    if source.startswith("file:"):
        return SharedDetections(source[5:], max_age_s)
    if source == "onnx":
        try:
            return OnnxDetector(model, min_confidence, backend=backend)
        except Exception as e:  # missing file, OpenCV too old, etc.
            log.warning("object detector unavailable: %s", e)
            return None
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
