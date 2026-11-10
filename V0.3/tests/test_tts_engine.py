"""Unit tests for non-blocking TTS engine (log + mock backends)."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

V0_3_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_3_ROOT.parent
for path in (str(REPO_ROOT), str(V0_3_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.tts_engine import LogBackend, TtsEngine, create_backend


class RecordingBackend:
    """Mock backend that records spoken phrases."""

    def __init__(self, delay: float = 0.0) -> None:
        self.phrases: list[str] = []
        self.delay = delay
        self._lock = threading.Lock()
        self.closed = False

    def speak(self, phrase: str) -> None:
        if self.delay > 0:
            time.sleep(self.delay)
        with self._lock:
            self.phrases.append(phrase)

    def close(self) -> None:
        self.closed = True


def test_log_backend_speaks_to_stdout(capsys) -> None:
    backend = LogBackend(prefix="CUE:")
    backend.speak("person ahead")
    captured = capsys.readouterr()
    assert "CUE: person ahead" in captured.out


def test_create_backend_log() -> None:
    b = create_backend("log")
    assert isinstance(b, LogBackend)


def test_create_backend_unknown_raises() -> None:
    try:
        create_backend("cloud-tts")
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "Unknown TTS backend" in str(exc)


def test_engine_speaks_via_mock() -> None:
    backend = RecordingBackend()
    engine = TtsEngine(backend=backend, enabled=True)
    try:
        assert engine.speak("chair ahead") is True
        # Wait for worker to process
        deadline = time.time() + 2.0
        while engine.spoken_count < 1 and time.time() < deadline:
            time.sleep(0.02)
        assert engine.spoken_count == 1
        assert backend.phrases == ["chair ahead"]
    finally:
        engine.close()


def test_engine_disabled_does_not_speak() -> None:
    backend = RecordingBackend()
    engine = TtsEngine(backend=backend, enabled=False)
    try:
        assert engine.speak("person ahead") is False
        time.sleep(0.1)
        assert backend.phrases == []
        assert engine.spoken_count == 0
    finally:
        engine.close()


def test_engine_reports_active_speech_state() -> None:
    started = threading.Event()
    release = threading.Event()

    class BlockingBackend:
        def speak(self, phrase: str) -> None:
            started.set()
            release.wait(timeout=1.0)

        def close(self) -> None:
            return None

    engine = TtsEngine(backend=BlockingBackend())
    try:
        assert engine.speak("speaker check") is True
        assert started.wait(timeout=1.0)
        assert engine.is_speaking is True
        release.set()
        deadline = time.time() + 1.0
        while engine.is_speaking and time.time() < deadline:
            time.sleep(0.01)
        assert engine.is_speaking is False
        assert engine.last_error is None
    finally:
        release.set()
        engine.close()


def test_engine_ignores_empty_phrase() -> None:
    backend = RecordingBackend()
    engine = TtsEngine(backend=backend, enabled=True)
    try:
        assert engine.speak("   ") is False
        assert engine.speak("") is False
    finally:
        engine.close()


def test_queue_maxsize_one_drops_stale() -> None:
    """Slow backend: enqueue several phrases; newest should win, some dropped."""
    backend = RecordingBackend(delay=0.15)
    engine = TtsEngine(backend=backend, enabled=True, queue_maxsize=1)
    try:
        # First phrase goes to worker immediately
        engine.speak("first")
        time.sleep(0.02)
        # While worker speaks "first", fill/replace the single queue slot
        engine.speak("stale-a")
        engine.speak("stale-b")
        engine.speak("newest")
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if engine.spoken_count >= 2 and "newest" in backend.phrases:
                break
            time.sleep(0.02)
        assert "newest" in backend.phrases
        # Should not have spoken every intermediate phrase
        assert "stale-a" not in backend.phrases or "stale-b" not in backend.phrases
        assert engine.dropped_count >= 1 or len(backend.phrases) < 4
    finally:
        engine.close()


def test_engine_context_manager() -> None:
    backend = RecordingBackend()
    with TtsEngine(backend=backend) as engine:
        engine.speak("bus ahead")
        deadline = time.time() + 2.0
        while engine.spoken_count < 1 and time.time() < deadline:
            time.sleep(0.02)
        assert backend.phrases == ["bus ahead"]
    assert backend.closed


def test_log_backend_via_engine(capsys) -> None:
    engine = TtsEngine(backend="log", enabled=True)
    try:
        engine.speak("person on the left")
        deadline = time.time() + 2.0
        while engine.spoken_count < 1 and time.time() < deadline:
            time.sleep(0.02)
        assert engine.spoken_count == 1
    finally:
        engine.close()
    captured = capsys.readouterr()
    assert "CUE: person on the left" in captured.out
