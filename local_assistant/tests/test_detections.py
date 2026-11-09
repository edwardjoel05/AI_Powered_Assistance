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
    assert prompt_text(None) == ""
    assert prompt_text([]) == ""
    assert "Detector found: person ahead, very close, in your path" in prompt_text([CONCOURSE_MAN])


def test_detector_prompt_includes_confidence_and_non_navigation_objects():
    bottle = Seen("bottle", 0.89, 0.05, 0.3, 0.2, 0.65)
    text = prompt_text([bottle, PHANTOM_TRAIN])
    assert '"object":"bottle","confidence":0.89,"position":"on the left"' in text
    assert "train" not in text
    assert "fallible proposals" in text and "not measured distance" in text
    assert prompt_text([PHANTOM_TRAIN]) == ""


def test_invalid_detector_boxes_are_not_sent_to_the_model():
    from apa_local.detections import parse_shared
    good = {"label": "person", "confidence": .9, "x1": 10, "y1": 10, "x2": 90, "y2": 90}
    data = {"width": 100, "height": 100, "detections": [good,
        dict(good, confidence=float("nan")), dict(good, x2=5), dict(good, x1=float("inf"))]}
    assert len(parse_shared(data)) == 1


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
    assert out.startswith("I can see 2 people ahead") and out.endswith(CANT_TELL_SAFE)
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
