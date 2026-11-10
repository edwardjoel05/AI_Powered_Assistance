import json
import time

from apa_local.assistant import NOT_CLEAR, finish_answer
from apa_local.detection_share import DetectionSharer
from apa_local.detections import (
    Seen,
    SharedDetections,
    closeness,
    create_detector,
    in_path,
    path_warning,
    position,
    prompt_text,
    summary,
)

# Boxes measured by YOLO on the test photos (fractions of the image).
CONCOURSE_MAN = Seen("person", 0.92, 0.28, 0.41, 0.60, 0.99)      # set1 busy hall, right in front
VENDOR = Seen("person", 0.95, 0.53, 0.00, 1.00, 0.99)              # set2 sidewalk vendor
FAR_PERSON = Seen("person", 0.8, 0.45, 0.40, 0.52, 0.55)           # small, far ahead
LEFT_PERSON = Seen("person", 0.8, 0.00, 0.30, 0.20, 1.00)          # close but beside you
PHANTOM_TRAIN = Seen("train", 0.46, 0.30, 0.50, 0.70, 0.60)        # pier photo false hit


def test_position_and_closeness():
    assert position(CONCOURSE_MAN) == "ahead" and closeness(CONCOURSE_MAN) == "very close"
    assert position(LEFT_PERSON) == "on the left"
    assert closeness(FAR_PERSON) == "a few steps away"
    assert closeness(Seen("person", 0.9, 0, 0, 1, 1, distance_m=6.0)) == "farther away"  # depth wins


def test_in_path_needs_close_and_middle():
    assert in_path(CONCOURSE_MAN) and in_path(VENDOR)
    assert not in_path(FAR_PERSON) and not in_path(LEFT_PERSON)
    assert not in_path(Seen("train", 0.9, 0.2, 0.0, 0.8, 1.0))  # inside a carriage


def test_summary_groups_and_filters_weak_non_people():
    text = summary([CONCOURSE_MAN, LEFT_PERSON, PHANTOM_TRAIN,
                    Seen("person", 0.6, 0.8, 0.5, 0.85, 0.65), Seen("person", 0.6, 0.86, 0.5, 0.9, 0.64)])
    assert text.startswith("person ahead, very close, in your path")
    assert "2 people on the right" in text and "train" not in text


def test_prompt_text():
    # "summary": the assistant's own detector saw the whole photo (all results to section 29)
    assert prompt_text(None) == ""
    assert "found no people" in prompt_text([])
    text = prompt_text([CONCOURSE_MAN])
    assert "Detector found: person ahead, very close, in your path" in text
    assert "more reliable than you" in text and "proposals" not in text
    # "proposals": the vest's boxes cover part of the frame, so no boxes says nothing
    assert prompt_text(None, "proposals") == "" and prompt_text([], "proposals") == ""
    assert "Detector found: person ahead, very close, in your path" in prompt_text([CONCOURSE_MAN], "proposals")


def test_detector_prompt_includes_confidence_and_non_navigation_objects():
    bottle = Seen("bottle", 0.89, 0.05, 0.3, 0.2, 0.65)
    text = prompt_text([bottle, PHANTOM_TRAIN], "proposals")
    assert '"object":"bottle","confidence":0.89,"position":"on the left"' in text
    assert "train" not in text
    assert "fallible proposals" in text and "not measured distance" in text
    assert prompt_text([PHANTOM_TRAIN], "proposals") == ""


def test_invalid_detector_boxes_are_not_sent_to_the_model():
    from apa_local.detections import parse_shared
    good = {"label": "person", "confidence": .9, "x1": 10, "y1": 10, "x2": 90, "y2": 90}
    data = {"width": 100, "height": 100, "detections": [good,
        dict(good, confidence=float("nan")), dict(good, x2=5), dict(good, x1=float("inf"))]}
    assert len(parse_shared(data)) == 1


def test_tuned_hazard_boxes_reach_the_model_below_the_general_cutoff():
    # A hazard model's box passed its own tuned cut-off (checked), e.g. a pole at 0.12. The
    # general table would want 0.25; the merge of the two prompt versions dropped such boxes.
    pole = Seen("pole", 0.12, 0.45, 0.2, 0.5, 0.9, checked=True)
    assert "Detector found: pole ahead" in prompt_text([pole])
    text = prompt_text([pole], "proposals")
    assert "Detector found: pole ahead" in text and '"object":"pole"' in text
    assert prompt_text([Seen("pole", 0.12, 0.45, 0.2, 0.5, 0.9)], "proposals") == ""  # unchecked: too weak


def test_path_warning():
    assert path_warning([FAR_PERSON, VENDOR]) == "There's a person right in front of you."
    assert path_warning([FAR_PERSON, LEFT_PERSON]) == ""
    assert path_warning(None) == ""


def test_finish_answer_with_detector_fixes_the_two_wrong_answers():
    # set2 sidewalk vendor, as said on Oct 26 after the text cleanup
    out = finish_answer("The sidewalk ahead looks clear, but there's a red tricycle parked close to the "
                        "user's left side.", "", "Is the sidewalk clear?", [VENDOR])
    assert out.startswith("There's a person right in front of you. There's a red tricycle")
    assert NOT_CLEAR not in out and "check with your cane" in out
    # set1 busy hall: the model described the banner and missed the man
    out = finish_answer("Ahead of you there's a large blue advertisement banner.", "", "What's ahead of me?",
                        [CONCOURSE_MAN])
    assert out.startswith("There's a person right in front of you.")
    out = finish_answer("There isn't anyone visible in your path right now.", "", "Is anyone in my way?",
                        [CONCOURSE_MAN])
    assert out == "There's a person right in front of you."


def test_finish_answer_leaves_other_questions_alone():
    assert finish_answer("The total is 17,000.", "", "What's the total?", [VENDOR]) == "The total is 17,000."
    assert finish_answer("A door on your left.", "", "Where's the door?", [FAR_PERSON]) == "A door on your left."


def test_shared_detections_roundtrip_and_staleness(tmp_path):
    path = tmp_path / "det.json"
    from shared_detection_stub import Detection
    sharer = DetectionSharer(str(path), interval_s=0)
    assert sharer.offer([Detection("person", 0.9, 358, 295, 768, 713)], 1280, 720, [0.9])
    seen = SharedDetections(str(path)).detect()
    assert seen and seen[0].label == "person" and seen[0].distance_m == 0.9
    assert abs(seen[0].x1 - 0.28) < 0.01 and closeness(seen[0]) == "very close"
    data = json.loads(path.read_text())
    data["time"] = time.time() - 10
    path.write_text(json.dumps(data))
    assert SharedDetections(str(path), max_age_s=1).detect() is None
    assert SharedDetections(str(tmp_path / "missing.json")).detect() is None


def test_create_detector_never_raises():
    assert create_detector("none") is None
    assert create_detector("bogus") is None
    assert isinstance(create_detector("file:/tmp/x.json"), SharedDetections)


def test_coco_names_and_onnx_missing_file():
    from apa_local.detections import _coco_names
    names = _coco_names()
    assert len(names) == 80 and names[13] == "bench" and names[56] == "chair" and names[59] == "bed"
    assert create_detector("onnx", "/nonexistent/yolo11s.onnx") is None


def test_auto_detector_picks_onnx_when_only_the_file_exists(tmp_path, monkeypatch):
    import importlib.util

    import apa_local.__main__ as m
    from apa_local.config import Config
    cfg = Config()
    cfg.detection.source = "auto"
    cfg.detection.model = str(tmp_path / "yolo11s.pt")
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "ultralytics" else real(n, *a))
    assert m.make_detector(cfg) is None                      # no file yet -> no detector
    calls = []
    monkeypatch.setattr(m, "create_detector", lambda src, model, *a: calls.append((src, model)) or "det")
    (tmp_path / "yolo11s.onnx").write_bytes(b"x")
    assert m.make_detector(cfg) == "det" and calls == [("onnx", str(tmp_path / "yolo11s.onnx"))]


def test_no_one_in_path_is_corrected_by_a_person_seen_ahead():
    # LFM3, set 2 bus stop: man a few steps ahead (box ~0.36-0.44 wide, ~40% of the height)
    man = Seen("person", 0.88, 0.40, 0.45, 0.48, 0.85)
    from apa_local.detections import person_nearby
    assert person_nearby([man]) == "There's a person ahead, close."
    out = finish_answer("No, there is no one directly in your path.", "", "Is anyone in my way?", [man])
    assert out.startswith("There's a person ahead, close.") and "no one" not in out
    # someone far away (tiny box) doesn't override the answer
    tiny = Seen("person", 0.8, 0.48, 0.45, 0.50, 0.52)
    assert finish_answer("No, there is no one directly in your path.", "", "Is anyone in my way?",
                         [tiny]).startswith("No, there is no one")


def test_nothing_in_path_is_corrected_by_a_thing_seen_ahead():
    # LFM3, held-out set (Oct 31): corgi sitting a few steps ahead on a dirt path
    dog = Seen("dog", 0.9, 0.42, 0.55, 0.58, 0.88)
    from apa_local.detections import something_nearby
    assert something_nearby([dog]) == "There's a dog ahead, close."
    out = finish_answer("No, there’s nothing directly in your path.", "", "Is anything in my way?", [dog])
    assert out.startswith("There's a dog ahead, close.") and "nothing" not in out
    # "no one" is about people: a dog doesn't make it wrong
    assert finish_answer("No one is in your way.", "", "Is anyone in my way?", [dog]).startswith("No one")
    # a person ahead is named before a thing
    man = Seen("person", 0.88, 0.40, 0.45, 0.48, 0.85)
    assert something_nearby([dog, man]) == "There's a person ahead, close."
    # far away, off to the side, or not an obstacle (a door): the answer stands
    far = Seen("dog", 0.9, 0.48, 0.60, 0.52, 0.66)
    side = Seen("dog", 0.9, 0.05, 0.55, 0.25, 0.88)
    door = Seen("door", 0.9, 0.40, 0.20, 0.60, 0.90)
    for s in (far, side, door):
        assert finish_answer("There's nothing in your path.", "", "Is anything in my way?",
                             [s]).startswith("There's nothing in your path.")


def test_detector_description_when_filter_left_only_warnings():
    from apa_local.assistant import CANT_TELL_SAFE
    from apa_local.detections import describe
    far = [Seen("person", 0.8, 0.40, 0.45, 0.44, 0.55), Seen("person", 0.8, 0.50, 0.45, 0.54, 0.55),
           Seen("bench", 0.9, 0.40, 0.50, 0.60, 0.85)]
    assert describe(far) == "I can see 2 people ahead, farther away, and a bench ahead, close."
    # ramp, LFM3: the model said the path was safe; only the warning was left
    out = finish_answer("The path ahead is clear and safe to walk.", "", "Is the path ahead clear?", far)
    # In the order the device says it: the replaced sentence is spoken as it streams in; only
    # at the end is it known that nothing else was left, so the description comes after.
    assert out == f"{CANT_TELL_SAFE} I can see 2 people ahead, farther away, and a bench ahead, close."
    # a real description is left alone
    out = finish_answer("A wooden ramp goes ahead with railings.", "", "Is the path ahead clear?", far)
    assert "I can see" not in out
    # with a path warning, no extra description (it would repeat the warning)
    out = finish_answer("No obstacles here.", "", "Is the sidewalk clear?", [VENDOR])
    assert out.startswith("There's a person right in front of you.") and "I can see" not in out


def test_load_detections_file_reads_v02_format(tmp_path):
    from apa_local.detections import load_detections_file
    f = tmp_path / "01_photo.json"
    f.write_text(json.dumps({"time": 0, "width": 200, "height": 100, "detections": [
        {"label": "door", "confidence": 0.4, "x1": 50, "y1": 10, "x2": 150, "y2": 90, "distance_m": 2.1}]}))
    (door,) = load_detections_file(f)  # no age check: saved per photo for tests
    assert door.label == "door" and door.x1 == 0.25 and door.y2 == 0.9 and door.distance_m == 2.1
    assert load_detections_file(tmp_path / "missing.json") is None


# ---- YOLO26 NMS-free output, YOLOE class lists, the hazard add-on (Nov 1) ----
def _bare_onnx(names, min_conf=0.25):
    """An OnnxDetector without a network, to test the output parsing alone."""
    from apa_local.detections import OnnxDetector
    d = object.__new__(OnnxDetector)
    d.names, d.min_confidence, d.size = names, min_conf, 640
    d.words, d.cutoffs = {}, {}
    return d


def test_onnx_reads_the_nms_free_output():
    import numpy as np
    from apa_local.detections import _coco_names
    d = _bare_onnx(_coco_names())
    out = np.zeros((300, 6), np.float32)          # x1, y1, x2, y2, score, class (letterbox px)
    out[0] = [100, 200, 300, 600, 0.9, 0]         # person
    out[1] = [10, 10, 50, 50, 0.1, 56]            # chair below the cut-off
    boxes, cls, conf = d._boxes(out)
    assert boxes == [[100.0, 200.0, 200.0, 400.0]] and list(cls) == [0] and abs(conf[0] - 0.9) < 1e-6
    seen = d._to_seen(boxes, cls, conf, 640, 640, 1.0, 0, 0)
    assert seen[0].label == "person" and seen[0].x1 == 100 / 640 and seen[0].y2 == 600 / 640


def test_onnx_custom_names_ignore_mask_coefficients(tmp_path):
    import numpy as np
    from apa_local.detections import HAZARD_WORDS, names_for
    d = _bare_onnx(HAZARD_WORDS)
    out = np.zeros((4 + 5 + 32, 8400), np.float32)  # YOLOE-seg: box, 5 scores, 32 mask coefficients
    out[:4, 7] = [320, 320, 100, 200]
    out[4 + 3, 7] = 0.6                             # "curb"
    out[4 + 5:, :] = 5.0                            # big mask coefficients must not count as scores
    boxes, cls, conf = d._boxes(out)
    assert [HAZARD_WORDS[c] for c in cls] == ["curb"] and abs(conf[0] - 0.6) < 1e-6
    (tmp_path / "m.onnx").write_bytes(b"x")
    assert len(names_for(tmp_path / "m.onnx")) == 80          # no names file -> COCO
    (tmp_path / "m.names.txt").write_text("stairs\ncurb\n")
    assert names_for(tmp_path / "m.onnx") == ["stairs", "curb"]


class _Fixed:
    def __init__(self, seen):
        self.seen = seen

    def detect(self, frame):
        if isinstance(self.seen, Exception):
            raise self.seen
        return self.seen


def test_combined_detector_adds_only_hazard_words():
    from apa_local.detections import CombinedDetector
    person = Seen("person", 0.9, 0.4, 0.2, 0.6, 0.9)
    stairs = Seen("stairs", 0.3, 0.3, 0.6, 0.7, 1.0)
    extra = _Fixed([Seen("person", 0.8, 0.4, 0.2, 0.6, 0.9), stairs])  # YOLOE seeing the same man
    combined = CombinedDetector(_Fixed([person]), extra)
    assert combined.detect("frame") == [person, stairs]
    assert "stairs ahead" in summary(combined.detect("frame"))
    # the hazard model failing never costs the standard boxes
    assert CombinedDetector(_Fixed([person]), _Fixed(RuntimeError("boom"))).detect("f") == [person]
    assert CombinedDetector(_Fixed(None), _Fixed([])).detect("f") is None


def test_make_detector_wraps_only_when_hazard_model_is_set(monkeypatch):
    import apa_local.__main__ as m
    from apa_local.config import Config
    from apa_local.detections import CombinedDetector
    cfg = Config()
    cfg.detection.source = "yolo"
    monkeypatch.setattr(m, "create_detector", lambda src, model, *a: (src, model))
    assert m.make_detector(cfg)[0] == "yolo"
    cfg.detection.hazard_model = "models/yoloe-11s-hazards.onnx"
    det = m.make_detector(cfg)
    assert isinstance(det, CombinedDetector) and det.extra[0] == "onnx"
    assert det.extra[1].endswith("models/yoloe-11s-hazards.onnx")


def test_stairs_are_never_a_stairs():
    from apa_local.detections import describe, something_nearby
    stairs = Seen("stairs", 0.4, 0.3, 0.3, 0.7, 1.0)
    assert path_warning([stairs]) == "There are stairs right in front of you."
    assert something_nearby([stairs]) == "There are stairs ahead, very close."
    assert describe([stairs]) == "I can see stairs ahead, very close."
    assert path_warning([Seen("bench", 0.9, 0.3, 0.3, 0.7, 1.0)]) == "There's a bench right in front of you."


# ---- tuned vocabularies, several hazard models (section 23) ----
def test_names_file_maps_words_and_cutoffs():
    from apa_local.detections import parse_names
    v = parse_names("# tuned on dev; input size 960\nstairs 0.1\nhandrail=railing 0.12\n"
                    "glass door=door 0.2\nglass door2\nperson\n")
    assert v.labels == ["stairs", "handrail", "glass door", "glass door2", "person"]
    assert v.words == {"handrail": "railing", "glass door": "door"}
    assert v.cutoffs == {"stairs": 0.1, "handrail": 0.12, "glass door": 0.2}
    assert v.size == 960


def test_onnx_maps_labels_and_applies_tuned_cutoffs():
    import numpy as np
    d = _bare_onnx(["stairs", "handrail", "person"], min_conf=0.05)
    d.words, d.cutoffs = {"handrail": "railing"}, {"stairs": 0.3, "handrail": 0.1}
    boxes = [[0, 0, 10, 10], [20, 20, 10, 10], [40, 40, 10, 10], [60, 60, 10, 10]]
    seen = d._to_seen(boxes, np.array([0, 0, 1, 2]), np.array([0.2, 0.4, 0.15, 0.9]), 640, 640, 1.0, 0, 0)
    assert [(s.label, s.checked) for s in seen] == [("stairs", True), ("railing", True), ("person", False)]
    # a checked box passes relevant() below the general 0.25 cut-off for hazard words
    from apa_local.detections import relevant
    low = Seen("railing", 0.12, 0.3, 0.3, 0.7, 0.9, checked=True)
    assert relevant([low]) == [low]
    assert relevant([Seen("railing", 0.12, 0.3, 0.3, 0.7, 0.9)]) == []


def test_combined_detector_merges_several_models_without_duplicates():
    from apa_local.detections import CombinedDetector
    door_a = Seen("door", 0.3, 0.40, 0.2, 0.60, 0.9, checked=True)
    door_b = Seen("door", 0.5, 0.41, 0.2, 0.61, 0.9, checked=True)   # same door, other model
    pole = Seen("pole", 0.2, 0.05, 0.1, 0.10, 0.9, checked=True)
    rail = Seen("railing", 0.2, 0.7, 0.5, 1.0, 0.8, checked=True)
    c = CombinedDetector(_Fixed([]), [_Fixed([door_a, pole]), _Fixed([door_b, rail]), _Fixed(RuntimeError("x"))])
    got = c.detect("f")
    assert sorted(s.label for s in got) == ["door", "pole", "railing"]
    assert [s for s in got if s.label == "door"] == [door_b]          # the higher score is kept


def test_make_detector_with_a_list_of_hazard_models(monkeypatch):
    import apa_local.__main__ as m
    from apa_local.config import Config
    from apa_local.detections import CombinedDetector
    cfg = Config()
    cfg.detection.source = "yolo"
    monkeypatch.setattr(m, "create_detector", lambda src, model, *a: (src, model))
    cfg.detection.hazard_models = ["models/a.onnx", "models/b.onnx"]
    det = m.make_detector(cfg)
    assert isinstance(det, CombinedDetector) and [e[1].split("/")[-1] for e in det.extras] == ["a.onnx", "b.onnx"]


# ---- direct stairs / pole warnings (section 24) ----
def test_hazard_warning_rules():
    from apa_local.detections import hazard_warning
    stairs_side = Seen("stairs", 0.35, 0.0, 0.3, 0.3, 0.9, checked=True)       # left, close-ish
    weak_stairs = Seen("stairs", 0.12, 0.3, 0.3, 0.7, 1.0, checked=True)       # too weak to warn
    pole_side = Seen("pole", 0.5, 0.0, 0.1, 0.05, 0.9, checked=True)           # not in the path
    pole_ahead = Seen("pole", 0.15, 0.45, 0.4, 0.52, 0.8, checked=True)       # foot at 0.8
    assert hazard_warning([weak_stairs, pole_side]) == []
    got = dict(hazard_warning([stairs_side, pole_ahead]))
    assert got["stairs"].startswith("There are stairs on the left")
    assert got["pole"].startswith("There's a pole ahead")
    # a weak stairs box no longer says "right in front of you" (ramps, curbs: section 23)
    assert path_warning([weak_stairs]) == ""


def test_answers_get_a_hazard_warning_only_when_missing():
    from apa_local.assistant import finish_answer
    stairs = Seen("stairs", 0.5, 0.3, 0.3, 0.7, 0.75, checked=True)
    out = finish_answer("The door is straight ahead.", "", "Where is the door?", [stairs])
    assert out.startswith("There are stairs ahead") and "door is straight ahead" in out
    same = finish_answer("Yes, there are steps going up ahead.", "", "Are there stairs?", [stairs])
    assert same.count("stair") + same.count("step") == 1               # not said twice
    reading = finish_answer("It says EXIT.", "", "What does the sign say?", [stairs])
    assert "stairs" not in reading


def test_far_or_wide_poles_get_no_warning():
    from apa_local.detections import hazard_warning
    far_lamp = Seen("pole", 0.4, 0.48, 0.0, 0.52, 0.45, checked=True)      # tall box, foot high up
    handrail = Seen("pole", 0.3, 0.16, 0.2, 0.97, 0.8, checked=True)       # wide: not a pole
    assert hazard_warning([far_lamp, handrail]) == []
    near = Seen("pole", 0.2, 0.47, 0.2, 0.53, 0.95, checked=True)
    assert hazard_warning([near]) == [("pole", "There's a pole ahead, close.")]


def test_clear_claim_with_describing_words_is_replaced_whole():
    from apa_local.assistant import clean_answer
    out = clean_answer("The metal walkway ahead is clear and there's a railing on the left.", "")
    assert out == "I don't see anything in the way and there's a railing on the left."


def test_steps_away_is_not_a_mention_of_stairs():
    from apa_local.assistant import finish_answer
    stairs = Seen("stairs", 0.5, 0.3, 0.3, 0.7, 0.75, checked=True)
    out = finish_answer("A man is a few steps away.", "", "What's ahead of me?", [stairs])
    assert out.startswith("There are stairs ahead")


def test_default_config_works_without_the_hazard_model_file(tmp_path, monkeypatch):
    # config.yaml turns the YOLO-World hazard model on; a machine without the file must still
    # get the standard detector, not crash or lose detection.
    import apa_local.__main__ as m
    from apa_local.config import load_config
    from apa_local.detections import create_detector
    cfg = load_config()
    assert cfg.detection.hazard_models == ["models/yolov8s-worldv2-tuned.onnx"]
    cfg.detection.hazard_models = [str(tmp_path / "missing.onnx")]
    cfg.detection.source = "yolo"
    # the standard detector works; the hazard model goes through the real loader (file missing)
    monkeypatch.setattr(m, "create_detector",
                        lambda src, model, *a: "standard" if src == "yolo" else create_detector(src, model, *a))
    assert m.make_detector(cfg) == "standard"


def test_walking_questions_get_the_stairs_hint_others_do_not():
    from apa_local.prompt import PromptBudget, build_messages
    def user_text(q):
        msgs, _ = build_messages(q, "aGk=", None, [], PromptBudget())
        return msgs[-1]["content"] if isinstance(msgs[-1]["content"], str) else str(msgs[-1]["content"])
    assert "stairs, steps or drop" in user_text("Is it safe to walk forward?")
    assert "stairs, steps or drop" in user_text("Is anything in my way?")
    assert "stairs, steps or drop" not in user_text("Where is the door?")
    assert "stairs, steps or drop" not in user_text("What does the sign say?")


# ---- hazard boxes from V0.2 (section 29) ----
def test_shared_hazards_map_labels_apply_cutoffs_and_drop_depth(tmp_path):
    import json
    import time as _t
    from apa_local.detections import SharedHazards
    (tmp_path / "v.names.txt").write_text("stairs 0.1\nbanister=railing 0.06\npole 0.1\nperson\n")
    f = tmp_path / "shared.json"
    def box(label, conf, **kw):
        return {"label": label, "confidence": conf, "x1": 100, "y1": 100, "x2": 200, "y2": 400, **kw}
    f.write_text(json.dumps({"time": _t.time(), "width": 640, "height": 480, "detections": [
        box("stairs", 0.3, distance_m=9.0), box("banister", 0.07), box("pole", 0.05), box("person", 0.9)]}))
    got = SharedHazards(str(f), tmp_path / "v.names.txt").detect()
    assert [(s.label, s.checked, s.distance_m) for s in got] == [("stairs", True, None), ("railing", True, None)]
    f.write_text(json.dumps({"time": _t.time() - 10, "width": 640, "height": 480, "detections": [box("stairs", 0.9)]}))
    assert SharedHazards(str(f), tmp_path / "v.names.txt").detect() == []      # stale: nothing


def test_make_detector_reads_hazards_from_v02_file(monkeypatch, tmp_path):
    import apa_local.__main__ as m
    from apa_local.config import Config
    from apa_local.detections import CombinedDetector, SharedHazards
    cfg = Config()
    cfg.detection.source = "yolo"
    cfg.detection.hazard_models = ["file:/dev/shm/apa_detections.json"]
    real = m.create_detector
    monkeypatch.setattr(m, "create_detector", lambda src, model, *a: "standard" if src == "yolo" else real(src, model, *a))
    det = m.make_detector(cfg)
    assert isinstance(det, CombinedDetector) and isinstance(det.extras[0], SharedHazards)
    cfg.detection.hazard_vocab = str(tmp_path / "missing.names.txt")          # no vocab: skipped
    assert m.make_detector(cfg) == "standard"
