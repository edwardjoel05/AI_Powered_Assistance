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
