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


# --- Answers and safety cues: the cue goes first, the answer is never lost ---

def _speaking_assistant(monkeypatch, busy, timeout=0.5):
    """A LocalAssistant with a fake speaker; returns it and the list of
    sentences that played to the end."""
    import src.local_assistant as la
    played = []

    class FakePlayer:
        def __init__(self, _sink, _rate):
            self.stopped = False
            self.data = []

        def write(self, audio):
            if self.stopped:
                raise BrokenPipeError("player stopped")
            self.data.append(audio)

        def close(self):
            played.append(b"".join(self.data).decode())

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(la, "_PulsePlayer", FakePlayer)
    monkeypatch.setattr(la, "SAFETY_SETTLE_SECONDS", 0.01)
    assistant = LocalAssistant({"enabled": True, "safety_resume_timeout_seconds": timeout},
                               {"model_path": "voice.onnx"}, safety_busy=busy)
    assistant._speaker_sink = "speaker"
    assistant._load_voice = lambda: 22050
    assistant._audio_chunks = lambda text: iter([text.encode()])
    return assistant, played


def _busy_for(calls):
    """safety_busy that reports a cue playing for the first `calls` checks."""
    state = {"n": 0}

    def busy():
        state["n"] += 1
        return state["n"] <= calls
    return busy


def test_answer_without_a_cue_is_spoken_at_once(monkeypatch):
    assistant, played = _speaking_assistant(monkeypatch, busy=lambda: False)
    start = time.monotonic()
    assistant._say_sentence("There is a door ahead.")
    assert played == ["There is a door ahead."]
    assert time.monotonic() - start < 0.05


def test_cue_while_the_answer_is_coming_does_not_lose_it(monkeypatch):
    # Nov 20: "person ahead" fired while the model was thinking, and the whole
    # answer was silently dropped.
    assistant, played = _speaking_assistant(monkeypatch, busy=_busy_for(5))
    assistant.interrupt_for_safety()
    assistant._say_sentence("You are in a kitchen.")
    assert played == ["You are in a kitchen."]
    assert not assistant._interrupt.is_set()


def test_sentence_cut_off_by_a_cue_is_said_again(monkeypatch):
    assistant, played = _speaking_assistant(monkeypatch, busy=lambda: False)
    attempts = {"n": 0}

    def chunks(_text):
        attempts["n"] += 1
        yield b"The pot "
        if attempts["n"] == 1:
            assistant.interrupt_for_safety()  # stops the player: next write breaks
        yield b"is on your right."
    assistant._audio_chunks = chunks
    assistant._say_sentence("The pot is on your right.")
    assert attempts["n"] == 2
    assert played == ["The pot is on your right."]


def test_broken_pipe_without_a_cue_is_still_an_error(monkeypatch):
    assistant, _played = _speaking_assistant(monkeypatch, busy=lambda: False)

    def chunks(_text):
        assistant._player.stopped = True  # speaker died on its own
        yield b"Hello."
    assistant._audio_chunks = chunks
    with pytest.raises(BrokenPipeError):
        assistant._say_sentence("Hello.")


def test_answer_is_dropped_when_cues_never_stop(monkeypatch):
    assistant, played = _speaking_assistant(monkeypatch, busy=lambda: True, timeout=0.05)
    assistant.interrupt_for_safety()
    assistant._say_sentence("First sentence.")
    start = time.monotonic()
    assistant._say_sentence("Second sentence.")
    assert played == []
    assert assistant._answer_dropped
    assert time.monotonic() - start < 0.02  # the rest of the answer doesn't wait again
