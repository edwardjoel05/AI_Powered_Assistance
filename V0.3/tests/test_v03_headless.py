"""V0.3 logger, GPIO stub, depth stub, distance phrases, TTS log backend."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from shared.detection_types import Detection
from src.cue_policy import CuePolicy, CuePolicyConfig
from src.depth_backend import StubDepthEstimator, create_depth_backend
from src.frame_builder import build_frame, yolo_to_spatial
from src.gpio_button import GpioButton
from src.run_logger import RunLogger
from src.tts_engine import LogBackend, TtsEngine, create_backend


def test_gpio_stub_never_presses() -> None:
    button = GpioButton(enabled=True)
    event = button.poll()
    assert event.pressed is False
    assert event.released is False
    assert event.held is False
    assert button.available is False
    button.close()


def test_stub_depth_returns_map() -> None:
    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    dets = [Detection("chair", 0.9, 10, 5, 30, 25)]
    out = StubDepthEstimator(meters=1.5).estimate(frame, dets)
    assert out["depth_map"].shape == (40, 60)
    assert out["distance_estimate"].meters == 1.5
    assert out["per_detection_meters"] == [1.5]


def test_create_stub_backend() -> None:
    backend = create_depth_backend({"backend": "stub", "stub_meters": 3.0}, "cpu")
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    out = backend.estimate(frame, [])
    assert out["depth_map"][0, 0] == 3.0


def test_nav_phrase_includes_distance() -> None:
    policy = CuePolicy(
        CuePolicyConfig(min_confidence=0.1, class_priority={"person": 100})
    )
    dets = [Detection("person", 0.9, 40, 0, 60, 100)]
    cand = policy.evaluate(dets, 100, now=0.0, distances_m=[1.2])
    assert cand is not None
    assert "1.2 metres" in cand.phrase


def test_run_logger_writes_jsonl(tmp_path: Path) -> None:
    logger = RunLogger(tmp_path / "run", tee_path=tmp_path / "tee.log", frame_every_n=1)
    logger.set_run_meta(depth_model="stub")
    logger.event("ptt_press", pin=18)
    logger.metrics({"fps": 4.0, "depth_ms": 12.0})
    logger.frame(0, {"det": 1})
    logger.cue("Stop. Obstacle ahead.", priority=100, reason="obstacle", interrupt=True)
    logger.conversation({"question": "where is the chair", "text": "ahead"})
    logger.finish(processed=3)
    run = json.loads((tmp_path / "run" / "run.json").read_text())
    assert run["depth_model"] == "stub"
    assert run["processed"] == 3
    events = (tmp_path / "run" / "events.jsonl").read_text().strip().splitlines()
    assert json.loads(events[0])["kind"] == "ptt_press"
    assert "EVENT ptt_press" in (tmp_path / "tee.log").read_text()


def test_log_tts_backend(capsys) -> None:
    backend = create_backend("log")
    assert isinstance(backend, LogBackend)
    engine = TtsEngine(backend=backend, enabled=True)
    try:
        assert engine.speak("chair ahead") is True
        deadline = time.time() + 2.0
        while engine.spoken_count < 1 and time.time() < deadline:
            time.sleep(0.02)
        assert engine.spoken_count == 1
    finally:
        engine.close()
    assert "CUE: chair ahead" in capsys.readouterr().out


def test_build_frame_registers_depth() -> None:
    bgr = np.zeros((80, 100, 3), dtype=np.uint8)
    depth = np.full((80, 100), 2.0, dtype=np.float32)
    dets = [Detection("door", 0.8, 10, 10, 40, 50)]
    K = np.array([[80.0, 0, 50], [0, 80.0, 40], [0, 0, 1]])
    frame = build_frame(0.1, bgr, depth, dets, K)
    frame.validate()
    spatial = yolo_to_spatial(dets)
    assert spatial[0].bbox == (10, 10, 40, 50)
    assert spatial[0].dynamic is False
