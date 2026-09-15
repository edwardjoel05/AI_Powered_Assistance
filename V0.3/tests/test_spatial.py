"""Spatial stack tests promoted from the experiment (no web viewer / runtime)."""

from __future__ import annotations

import io
import json
import time

import cv2
import numpy as np
import pytest

from src.spatial.conversation import Conversation, LocalVLM, grounded_answer
from src.spatial.cues import Arbiter, Cue, CuePolicy
from src.spatial.geometry import vector_pose
from src.spatial.slam import Edge, Features, Keyframe, PoseGraph, RGBDSLAM
from src.spatial.sources import Recording, SyntheticRoom
from src.spatial.types import Frame, Tracking
from src.spatial.world import Observation, ObjectNode, WorldMap


@pytest.fixture(scope="module")
def sequence():
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    room = SyntheticRoom(frames=70)
    frames = list(room)
    return frames, room.ground_truth


def test_actual_visual_slam_returns_to_start_and_closes_loop(sequence):
    frames, gt = sequence
    slam = RGBDSLAM()
    results = [slam.process(f) for f in frames]
    assert all(r.pose is not None for r in results)
    assert len(slam.graph.keyframes) > 8
    assert slam.loop_count >= 1
    errors = [np.linalg.norm(r.pose[:3, 3] - g[:3, 3]) for r, g in zip(results, gt)]
    assert np.sqrt(np.mean(np.square(errors))) < 0.15
    assert np.linalg.norm(results[-1].pose[:3, 3]) < 0.15
    assert any(e.loop for e in slam.graph.edges)


def test_pose_graph_reduces_drift():
    graph = PoseGraph()
    features = Features(np.empty((0, 2)), None, np.empty((0, 3)))
    for i in range(4):
        graph.keyframes.append(
            Keyframe(
                i,
                i,
                vector_pose(np.array([i * 1.1, 0, 0, 0, 0, 0])),
                features,
                np.empty((0, 3)),
                np.empty((0, 3)),
            )
        )
    for i in range(3):
        graph.edges.append(Edge(i, i + 1, vector_pose(np.array([1.0, 0, 0, 0, 0, 0]))))
    graph.edges.append(Edge(0, 3, vector_pose(np.array([3.0, 0, 0, 0, 0, 0])), True))
    graph.optimize()
    assert graph.last_optimization["after"] < graph.last_optimization["before"]
    assert graph.keyframes[3].pose[0, 3] == pytest.approx(3, abs=0.001)
    np.testing.assert_allclose(graph.keyframes[0].pose, np.eye(4))


def test_lost_tracking_cannot_write_map_and_can_recover(sequence):
    frames, _ = sequence
    slam = RGBDSLAM()
    slam.process(frames[0])
    count = len(slam.graph.keyframes)
    lost = Frame(0.01, np.zeros_like(frames[0].rgb), frames[0].depth, frames[0].K)
    result = slam.process(lost)
    assert result.pose is None and result.status == "lost"
    assert len(slam.graph.keyframes) == count
    assert slam.process(frames[1]).pose is not None


def test_monocular_and_duplicate_timestamps_rejected(sequence):
    f = sequence[0][0]
    mono = Frame(0, f.rgb, f.depth, f.K, metric=False)
    with pytest.raises(ValueError, match="metric"):
        RGBDSLAM().process(mono)
    slam = RGBDSLAM()
    slam.process(f)
    with pytest.raises(ValueError, match="increasing"):
        slam.process(f)


def test_objects_and_cloud_follow_loop_corrections(sequence):
    f = sequence[0][0]
    slam = RGBDSLAM()
    r = slam.process(f)
    world = WorldMap(slam.graph)
    world.observe(f, r)
    assert world.objects
    before = world.objects[0].position(slam.graph).copy()
    cloud, _ = world.cloud()
    slam.graph.keyframes[0].pose[0, 3] += 0.4
    np.testing.assert_allclose(world.objects[0].position(slam.graph), before + [0.4, 0, 0])
    after, _ = world.cloud()
    assert np.mean(after[:, 0]) - np.mean(cloud[:, 0]) == pytest.approx(0.4, abs=0.03)


def test_map_export_reload_and_relocalize(sequence, tmp_path):
    frames, _ = sequence
    slam = RGBDSLAM()
    world = WorldMap(slam.graph)
    for f in frames[:8]:
        r = slam.process(f)
        world.observe(f, r)
    world.export(tmp_path, r.pose, f.timestamp, r.status)
    second = RGBDSLAM()
    restored = WorldMap.load(tmp_path, second.graph)
    assert len(restored.objects) == len(world.objects)
    assert all(o.last_seen < 0 for o in restored.objects)
    localized = second.process(frames[0])
    assert localized.pose is not None
    assert np.linalg.norm(localized.pose[:3, 3]) < 0.1
    assert (tmp_path / "cloud.ply").read_text().startswith("ply")


def test_dynamic_objects_expire(sequence):
    f = sequence[0][0]
    slam = RGBDSLAM()
    r = slam.process(f)
    world = WorldMap(slam.graph)
    world.objects = [
        ObjectNode(1, "person", True, False, [Observation(0, np.array([0, 0, 2]), 0, 0.9)])
    ]
    assert world.summary(r.pose, 0, "tracking")["objects"]
    assert not world.summary(r.pose, 3, "tracking")["objects"]


def flat_frame(depth=3, timestamp=0):
    K = np.array([[100.0, 0, 50], [0, 100, 40], [0, 0, 1]])
    return Frame(timestamp, np.zeros((80, 100, 3), np.uint8), np.full((80, 100), depth, np.float32), K)


def test_unlabeled_obstacle_urgent_even_without_localization():
    cue = CuePolicy().evaluate(flat_frame(0.6), Tracking("lost", None))
    assert cue.reason == "obstacle" and cue.priority == 100
    assert "Stop" in cue.text


def test_missing_depth_is_unknown_not_clear():
    cue = CuePolicy().evaluate(flat_frame(float("nan")), Tracking("tracking", np.eye(4)))
    assert cue.reason == "depth_unknown"


def test_caution_requires_temporal_confirmation():
    policy = CuePolicy()
    assert policy.evaluate(flat_frame(1.5), Tracking("tracking", np.eye(4))) is None
    assert policy.evaluate(flat_frame(1.5, 0.1), Tracking("tracking", np.eye(4))).priority == 60


class OutputSpy:
    def __init__(self):
        self.events = []

    def emit(self, cue, interrupt=False):
        self.events.append((cue, interrupt))


def test_hazards_interrupt_and_block_conversation_and_expire():
    spy = OutputSpy()
    arbiter = Arbiter(spy)
    assert arbiter.submit(Cue("Description", 10, "none", "conversation", 0), 0)
    assert arbiter.submit(Cue("Stop", 100, "both", "obstacle", 0.1), 0.1)
    assert spy.events[-1][1] is True
    assert not arbiter.submit(Cue("Description", 10, "none", "conversation", 0.2), 0.2)
    assert not arbiter.submit(Cue("Old", 100, "both", "obstacle", 0), 2)
    assert arbiter.conversation_allowed(2)


def test_door_is_not_exit_and_lost_pose_withholds_directions(sequence):
    frame = sequence[0][0]
    slam = RGBDSLAM()
    r = slam.process(frame)
    world = WorldMap(slam.graph)
    world.observe(frame, r)
    summary = world.summary(r.pose, 0, r.status)
    assert "not verified an exit" in grounded_answer("Where is the exit?", summary)
    lost = world.summary(None, 0, "lost")
    assert not lost["objects"]
    assert "cannot give map directions" in grounded_answer("Where is the chair?", lost)


@pytest.mark.parametrize(
    "endpoint",
    ["https://example.com", "http://192.168.1.5:8080", "http://localhost.evil.test:8080"],
)
def test_vlm_rejects_nonlocal_transport(endpoint):
    with pytest.raises(ValueError, match="loopback"):
        LocalVLM(endpoint=endpoint)


def test_slow_vlm_does_not_block_and_concurrent_questions_are_rejected():
    class Slow:
        def answer(self, *args):
            time.sleep(0.2)
            return {"text": "A room", "backend": "test", "model_generated": True}

    c = Conversation(Slow())
    try:
        start = time.monotonic()
        assert c.ask("describe", {"timestamp": 0, "tracking": "tracking", "objects": []})
        assert time.monotonic() - start < 0.1
        assert not c.ask("again", {"timestamp": 0, "tracking": "tracking", "objects": []})
        time.sleep(0.25)
        assert c.poll()["text"] == "A room"
    finally:
        c.close()


def test_vlm_failure_uses_grounded_fallback():
    class Failed:
        def answer(self, *args):
            raise TimeoutError("unavailable")

    c = Conversation(Failed())
    try:
        c.ask("describe", {"timestamp": 0, "tracking": "tracking", "objects": []})
        deadline = time.monotonic() + 2
        result = None
        while result is None and time.monotonic() < deadline:
            result = c.poll()
            time.sleep(0.01)
        assert result["backend"] == "deterministic fallback"
        assert not result["model_generated"]
    finally:
        c.close()


@pytest.mark.parametrize("backend", ["llamacpp", "ollama"])
def test_local_vlm_sends_map_and_image_and_caps_generation(backend):
    sent = {}

    class Opener:
        def open(self, request, timeout):
            sent.update(json.loads(request.data))
            body = (
                {"message": {"content": "A chair."}}
                if backend == "ollama"
                else {"choices": [{"message": {"content": "A chair."}}]}
            )
            return io.BytesIO(json.dumps(body).encode())

    vlm = LocalVLM(backend, min_available_gb=0)
    vlm.opener = Opener()
    answer = vlm.answer("describe", {"objects": [], "tracking": "tracking"}, np.zeros((64, 64, 3), np.uint8))
    assert answer["model_generated"]
    assert "spatial_facts" in json.dumps(sent)


def test_spatial_questions_bypass_unreliable_language_model():
    class Model:
        def answer(self, *args):
            raise AssertionError("A location question must not invoke this model")

    c = Conversation(Model())
    try:
        c.ask("Where is the exit?", {"timestamp": 0, "tracking": "tracking", "objects": []})
        result = None
        deadline = time.monotonic() + 1
        while result is None and time.monotonic() < deadline:
            result = c.poll()
            time.sleep(0.01)
        assert result["backend"] == "deterministic map query"
        assert "not verified an exit" in result["text"]
    finally:
        c.close()


def test_real_recording_roundtrip(sequence, tmp_path):
    f = sequence[0][0]
    cv2.imwrite(str(tmp_path / "rgb.png"), cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR))
    np.save(tmp_path / "depth.npy", f.depth)
    data = {
        "metric": True,
        "rectified": True,
        "K": f.K.tolist(),
        "frames": [{"timestamp": 0, "rgb": "rgb.png", "depth": "depth.npy"}],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    replay = list(Recording(path))
    np.testing.assert_array_equal(replay[0].rgb, f.rgb)
    np.testing.assert_array_equal(replay[0].depth, f.depth)
    assert RGBDSLAM().process(replay[0]).pose is not None
