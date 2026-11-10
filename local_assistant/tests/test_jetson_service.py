"""Real HTTP framing plus upstream assistant routing, without hardware or models."""
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

from apa_local.assistant import Assistant
from apa_local.config import Config
from apa_local.hardware import FakeHardware
from apa_local.jetson_service import Handler, Runtime
from apa_local.llm import LlmResult
from apa_local.profile import UserProfile
from http.server import ThreadingHTTPServer


class FakeLlm:
    def health(self, **kwargs):
        return True

    def chat(self, messages, on_sentence=None, **kwargs):
        if on_sentence:
            on_sentence("There is a chair on the right.")
        return LlmResult("There is a chair on the right.")


@pytest.fixture
def runtime(tmp_path):
    r = Runtime.__new__(Runtime)
    r.cfg = Config()
    r.cfg.camera.source = "file:" + str(tmp_path / "missing.jpg")
    r.cfg.detection.source = "none"
    r.llm = FakeLlm()
    r.assistant = Assistant(r.llm, FakeHardware(), UserProfile())
    r.lock = threading.Lock()
    r.stt = None
    return r


def test_question_stream_and_completion(runtime):
    events = []
    result = runtime.ask({"text": "Describe what you see"}, events.append)
    assert events[0] == {"type": "question", "text": "Describe what you see", "speech_to_text_s": 0.0}
    assert events[1]["type"] == "sentence"
    assert result["source"] == "llm"
    assert "chair" in result["answer"]
    assert result["image_sent"] is False


def test_voice_command_does_not_call_llm(runtime):
    runtime.llm.health = lambda **_kwargs: False
    runtime.llm.chat = lambda *_a, **_kw: pytest.fail("A volume command must bypass the LLM")
    result = runtime.ask({"text": "volume up"}, lambda _event: None)
    assert result["source"] == "command"


def test_service_rejects_external_model_backend():
    cfg = Config()
    cfg.llm.base_url = "https://example.com/v1"
    with pytest.raises(ValueError, match="loopback"):
        Runtime(cfg)


def test_background_scene_preserves_capture_age(tmp_path):
    import numpy as np
    from apa_local.camera import SharedFrameCamera
    from apa_local.detections import SharedDetections
    from apa_local.frame_share import FrameSharer
    from apa_local.detection_share import DetectionSharer
    photo, boxes = tmp_path / "frame.jpg", tmp_path / "detections.json"
    captured = time.time() - 10
    assert FrameSharer(str(photo), interval_s=0).offer(np.zeros((20, 20, 3), np.uint8), captured_at=captured)
    assert DetectionSharer(str(boxes), interval_s=0).offer([], 20, 20, captured_at=captured)
    assert SharedFrameCamera(str(photo), max_age_s=1).frame() is None
    assert SharedDetections(str(boxes), max_age_s=1).detect(None) is None


def test_old_detections_are_not_grounding(runtime):
    image, seen = runtime.observe({"observations": {"time": 1, "width": 10, "height": 10, "detections": []}})
    assert seen is None


def test_no_boxes_does_not_claim_absence_in_a_partial_camera_roi(runtime):
    image, seen = runtime.observe({"observations": {"time": time.time(), "width": 10, "height": 10, "detections": []}})
    assert seen is None


def test_explicit_photo_does_not_borrow_other_live_camera_boxes(runtime, tmp_path):
    import cv2
    import base64
    import numpy as np
    path = tmp_path / "live_boxes.json"
    path.write_text(json.dumps({"time": time.time(), "width": 20, "height": 20,
        "detections": [{"label": "person", "confidence": 1, "x1": 0, "y1": 0, "x2": 19, "y2": 19}]}))
    runtime.cfg.detection.source = "file:" + str(path)
    ok, jpg = cv2.imencode(".jpg", np.zeros((20, 20, 3), np.uint8))
    image, seen = runtime.observe({"image_b64": base64.b64encode(jpg).decode()})
    assert image and seen is None


def test_matched_detector_evidence_reaches_real_assistant_prompt(runtime):
    import cv2
    import base64
    import numpy as np
    captured_messages = []
    original = runtime.llm.chat
    def capture(messages, **kwargs):
        captured_messages.extend(messages)
        return original(messages, **kwargs)
    runtime.llm.chat = capture
    ok, jpg = cv2.imencode(".jpg", np.zeros((20, 20, 3), np.uint8))
    result = runtime.ask({"text": "What objects are ahead?",
        "image_b64": base64.b64encode(jpg).decode(), "observations": {
            "time": time.time(), "source": "yolo26n", "frame_id": "same-photo-1",
            "width": 20, "height": 20, "detections": [
                {"label": "bottle", "confidence": .91, "x1": 1, "y1": 1, "x2": 6, "y2": 15}]}},
        lambda _event: None)
    context = result["grounding"]["context"]
    assert result["grounding"]["used"]
    assert result["grounding"]["frame_id"] == "same-photo-1"
    assert '"object":"bottle","confidence":0.91' in context
    photo_message = next(m for m in captured_messages if isinstance(m["content"], list))
    assert any(context in part.get("text", "") for part in photo_message["content"])


def test_file_fallback_requires_the_same_capture_timestamp(runtime, tmp_path):
    import numpy as np
    from apa_local.frame_share import FrameSharer
    from apa_local.detection_share import DetectionSharer
    photo, boxes = tmp_path / "photo.jpg", tmp_path / "boxes.json"
    runtime.cfg.camera.source = "file:" + str(photo)
    runtime.cfg.detection.source = "file:" + str(boxes)
    frames = FrameSharer(str(photo), interval_s=0)
    captured = time.time() - .2
    assert frames.offer(np.zeros((20, 20, 3), np.uint8), captured_at=captured)
    assert DetectionSharer(str(boxes), interval_s=0).offer([
        {"label": "person", "confidence": .9, "x1": 2, "y1": 2, "x2": 18, "y2": 18}],
        20, 20, captured_at=captured)
    image, seen = runtime.observe({})
    assert image and seen and seen[0].label == "person"
    assert frames.offer(np.zeros((20, 20, 3), np.uint8), captured_at=time.time() - .05)
    image, seen = runtime.observe({})
    assert image and seen is None  # both files are fresh, but describe different frames


def test_http_health_busy_limit_and_stream(runtime):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.runtime = runtime
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:" + str(server.server_port)
    try:
        with urllib.request.urlopen(url + "/health") as response:
            assert json.load(response)["ready"]
        data = json.dumps({"text": "What is nearby?"}).encode()
        request = urllib.request.Request(url + "/ask", data=data)
        runtime.lock.acquire()
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 409
        runtime.lock.release()
        with urllib.request.urlopen(request) as response:
            events = [json.loads(line) for line in response]
        assert [event["type"] for event in events] == ["question", "sentence", "done"]
    finally:
        server.shutdown()
        server.server_close()


def test_reading_questions_get_a_sharper_photo_when_the_vest_sent_a_bigger_frame(runtime):
    import base64

    import cv2
    import numpy as np
    from apa_local.assistant import Reply

    def width(b64):
        return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR).shape[1]

    got = []
    runtime.assistant.handle = lambda q, image, seen: got.append(width(image)) or Reply("ok", "llm")
    big = base64.b64encode(cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))[1]).decode()
    runtime.ask({"text": "What does the sign say?", "image_b64": big}, lambda e: None)   # as `test` does
    runtime.ask({"text": "Is anyone in my way?", "image_b64": big}, lambda e: None)
    runtime.ask({"text": "What does the sign say?", "image_b64": _photo_b64()}, lambda e: None)  # 60 px wide
    runtime.cfg.camera.read_width = 0
    runtime.ask({"text": "What does the sign say?", "image_b64": big}, lambda e: None)   # switched off
    assert got == [960, 640, 60, 640]


# --- stairs and poles on the vest (optional hazard models in the bridge) -----------------
def _photo_b64():
    import base64

    import cv2
    import numpy as np
    ok, jpg = cv2.imencode(".jpg", np.zeros((40, 60, 3), np.uint8))
    return base64.b64encode(jpg).decode()


class FakeHazardModel:
    def __init__(self, boxes=None, fail=False):
        self.boxes, self.fail, self.frames = boxes or [], fail, []

    def detect(self, frame):
        self.frames.append(frame.shape)
        if self.fail:
            raise RuntimeError("model crashed")
        return self.boxes


def test_hazard_models_are_off_unless_configured(runtime):
    assert not Config().detection.hazard_models          # so An's deployment loads nothing extra
    image, seen = runtime.observe({"image_b64": _photo_b64()})
    assert image and seen is None


def test_bridge_adds_stairs_to_the_vests_boxes_and_the_device_says_them(runtime):
    from apa_local.detections import Seen
    stairs = Seen("stairs", 0.5, 0.3, 0.3, 0.7, 0.75, checked=True)
    # Only stairs and poles strong enough for a spoken warning are taken: door boxes put doors
    # on the wrong side, and a weak stairs box made the model call a ramp stairs (RESULTS 30).
    model = FakeHazardModel([stairs, Seen("person", 0.9, 0, 0, 1, 1),
                             Seen("door", 0.8, 0.7, 0.1, 0.95, 0.9, checked=True),
                             Seen("railing", 0.8, 0.0, 0.4, 0.3, 0.6, checked=True),
                             Seen("stairs", 0.2, 0.0, 0.5, 0.2, 0.9, checked=True)])
    runtime.hazards = [model]
    events = []
    result = runtime.ask({"text": "Where is the chair?", "image_b64": _photo_b64(), "observations": {
        "time": time.time(), "source": "yolo26n", "frame_id": "f1", "width": 60, "height": 40,
        "detections": [{"label": "chair", "confidence": .9, "x1": 40, "y1": 10, "x2": 58, "y2": 30}]}},
        events.append)
    assert model.frames == [(40, 60, 3)]                  # ran once, on the question's photo
    assert result["detections"] == 2                      # the vest's chair + the stairs
    spoken = [e["text"] for e in events if e["type"] == "sentence"]
    assert spoken == ["There are stairs ahead, close.", "There is a chair on the right."]
    assert result["answer"] == " ".join(spoken)
    assert '"object":"stairs"' in result["grounding"]["context"]
    assert "door" not in result["grounding"]["context"] and "railing" not in result["grounding"]["context"]


def test_hazard_models_see_the_frame_the_vest_sent_not_the_smaller_jpeg(runtime):
    import base64

    import cv2
    import numpy as np
    ok, jpg = cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))
    model = FakeHazardModel()
    runtime.hazards = [model]
    image, _ = runtime.observe({"image_b64": base64.b64encode(jpg).decode()})
    assert model.frames == [(720, 1280, 3)]               # as `test --with-hazards` gives it
    small = cv2.imdecode(np.frombuffer(base64.b64decode(image), np.uint8), cv2.IMREAD_COLOR)
    assert small.shape[1] == runtime.cfg.camera.max_width < 1280   # what the language model gets


def test_a_failing_hazard_model_never_costs_the_answer_or_the_vests_boxes(runtime):
    runtime.hazards = [FakeHazardModel(fail=True)]
    image, seen = runtime.observe({"image_b64": _photo_b64(), "observations": {
        "time": time.time(), "width": 60, "height": 40,
        "detections": [{"label": "person", "confidence": .9, "x1": 2, "y1": 2, "x2": 30, "y2": 38}]}})
    assert image and [s.label for s in seen] == ["person"]


def test_weak_hazard_boxes_alone_leave_the_vest_without_boxes(runtime):
    from apa_local.detections import Seen, add_hazards
    weak = FakeHazardModel([Seen("stairs", 0.2, 0.0, 0.5, 0.2, 0.9, checked=True)])
    runtime.hazards = [weak]
    image, seen = runtime.observe({"image_b64": _photo_b64()})
    assert image and seen is None                         # not "the detector found nothing"
    chair = Seen("chair", 0.9, 0.6, 0.2, 0.9, 0.8)
    assert add_hazards([chair], None, [weak]) == [chair] and add_hazards([], None, [weak]) == []
    assert add_hazards(None, None, [weak]) is None and add_hazards(None, None, []) is None


def test_bridge_only_runs_hazard_models_on_onnxruntime(monkeypatch):
    # The Jetson's OpenCV 4.8 scores YOLO-World up to 3x too high (RESULTS section 25): on the
    # vest that would be false stairs warnings, so without onnxruntime the model is left out.
    import apa_local.__main__ as m
    calls = []
    monkeypatch.setattr(m, "create_detector", lambda *a: calls.append(a) or "model")
    cfg = Config()
    cfg.detection.hazard_models = ["models/yolov8s-worldv2-tuned.onnx"]
    assert m.make_hazard_detectors(cfg, need_onnxruntime=True) == ["model"] and calls[-1][-1] == "onnxruntime"
    assert m.make_hazard_detectors(cfg) == ["model"] and calls[-1][-1] == "auto"


def test_dropped_detections_are_reported(runtime):
    result = runtime.ask({"text": "What is ahead?", "image_b64": _photo_b64(), "observations": {
        "time": time.time() - 3, "width": 60, "height": 40,
        "detections": [{"label": "person", "confidence": .9, "x1": 2, "y1": 2, "x2": 30, "y2": 38}]}},
        lambda _event: None)
    assert result["detections"] is None and result["detections_dropped"].startswith("observations 3.")
    fresh = runtime.ask({"text": "What is ahead?", "image_b64": _photo_b64()}, lambda _event: None)
    assert "detections_dropped" not in fresh
