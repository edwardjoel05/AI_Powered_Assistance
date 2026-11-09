import json
import io
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from src.local_assistant import LocalAssistant
from src.scene_share import ScenePublisher
from src.web_dashboard import WebDashboard


def test_offline_adapter_rejects_remote_endpoint():
    with pytest.raises(ValueError):
        LocalAssistant({"service_url": "https://example.com"})


def test_command_router_available_while_language_model_is_offline(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: io.BytesIO(b'{"ready":false}'))
    assistant = LocalAssistant({"enabled": True})
    assistant._pactl_listing = lambda _kind: ""
    assistant._connect()
    assert assistant._available
    assert assistant.status().state == "READY"
    assert assistant.ask_text("What time is it?", np.zeros((20, 20, 3), dtype=np.uint8))


def test_safety_interrupt_stops_local_playback():
    assistant = LocalAssistant({"enabled": True})
    class Player:
        stopped = False
        def stop(self):
            self.stopped = True
    player = Player()
    assistant._player = player
    assistant.interrupt_for_safety()
    assert player.stopped
    assert assistant._interrupt.is_set()


def test_local_text_work_is_bounded():
    assistant = LocalAssistant({"enabled": True})
    assistant._available = True
    assistant._set_status("READY", "test")
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    assert assistant.ask_text("Describe the scene", frame)
    assert not assistant.ask_text("Do not queue another question", frame)
    assert assistant._turns.qsize() == 1


def test_question_keeps_its_matching_photo_and_detections():
    assistant = LocalAssistant({"enabled": True})
    assistant._available = True
    assistant._set_status("READY", "test")
    matched_frame = np.full((20, 20, 3), 30, dtype=np.uint8)
    observations = {"time": time.time(), "frame_id": "photo-a", "detections": []}
    assistant.scene_provider = lambda: (matched_frame, observations)
    assert assistant.ask_text("What is ahead?", np.zeros_like(matched_frame))
    turn = assistant._turns.get_nowait()
    assistant.scene_provider = lambda: (np.full_like(matched_frame, 90), {"frame_id": "photo-b"})
    assert turn.observations["frame_id"] == "photo-a"
    assert np.all(turn.frame == 30)
    matched_frame[:] = 70
    assert np.all(turn.frame == 30)


def test_question_without_a_matching_scene_does_not_borrow_other_boxes():
    assistant = LocalAssistant({"enabled": True})
    assistant._available = True
    assistant._set_status("READY", "test")
    assistant._snapshot_observations = lambda: pytest.fail("Unpaired boxes must not be borrowed")
    assert assistant.ask_text("What is ahead?", np.zeros((20, 20, 3), dtype=np.uint8))
    assert assistant._turns.get_nowait().observations is None


def test_scene_export_worker_cannot_block_detection():
    entered, release = threading.Event(), threading.Event()
    class Frames:
        def offer(self, _frame, **_kwargs):
            entered.set()
            release.wait(2)
            return True
    class Detections:
        def offer(self, *_args, **_kwargs):
            pass
    publisher = ScenePublisher(Frames(), Detections(), interval_s=0)
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    try:
        publisher.offer(frame, [])
        assert entered.wait(1)
        snapshot = publisher.snapshot()
        assert snapshot is not None and snapshot[1]["source"] == "yolo26n"
        snapshot[1]["time"] = time.time() - 10
        assert publisher.snapshot() is None
        started = time.monotonic()
        for _ in range(100):
            publisher.offer(frame, [])
        assert time.monotonic() - started < 0.5
    finally:
        release.set()
        publisher.close()


def test_dashboard_local_question_authorization_and_answer():
    dashboard = WebDashboard(host="127.0.0.1", port=0)
    dashboard.start()
    dashboard.update_status("READY", "local", answer="A chair is on the right.")
    try:
        url = dashboard.url.rstrip("/")
        data = json.dumps({"text": "What is ahead?"}).encode()
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(url + "/assistant/text", data=data))
        assert error.value.code == 403
        request = urllib.request.Request(url + "/assistant/text", data=data, headers={"X-APA-Control": "1"})
        with urllib.request.urlopen(request) as response:
            assert response.status == 202
        assert dashboard.actions() == [("ask_text", "What is ahead?")]
        with urllib.request.urlopen(url + "/status.json") as response:
            assert "chair" in json.load(response)["answer"]
    finally:
        dashboard.stop()
