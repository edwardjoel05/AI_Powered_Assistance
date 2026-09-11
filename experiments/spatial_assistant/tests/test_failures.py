import io
import json
import time
import numpy as np
import pytest

from spatial_assistant.conversation import LocalVLM,Conversation
from spatial_assistant.runtime import Experiment
from spatial_assistant.sources import SyntheticRoom,TUMRecording
from spatial_assistant.types import Detection,Frame,Tracking
from spatial_assistant.slam import RGBDSLAM
from spatial_assistant.world import WorldMap


def test_mask_excludes_foreground_occluder_from_door_depth():
    frame=next(iter(SyntheticRoom()))
    slam=RGBDSLAM();tracking=slam.process(frame)
    world=WorldMap(slam.graph);world.observe(frame,tracking)
    doors=[o for o in world.objects if o.label=="door"]
    assert doors and all(o.position(slam.graph)[2]>5.8 for o in doors)


@pytest.mark.parametrize("backend",["llamacpp","ollama"])
def test_local_vlm_sends_map_and_image_and_caps_generation(backend):
    sent={}
    class Opener:
        def open(self,request,timeout):
            sent.update(json.loads(request.data))
            body={"message":{"content":"A chair."}} if backend=="ollama" else {"choices":[{"message":{"content":"A chair."}}]}
            return io.BytesIO(json.dumps(body).encode())
    vlm=LocalVLM(backend,min_available_gb=0)
    vlm.opener=Opener()
    answer=vlm.answer("describe",{"objects":[],"tracking":"tracking"},np.zeros((64,64,3),np.uint8))
    assert answer["model_generated"]
    assert "spatial_facts" in json.dumps(sent)
    if backend=="ollama":
        assert sent["keep_alive"]==0
        assert sent["messages"][1]["images"]
        assert sent["options"]["num_predict"]==96
    else:
        assert sent["max_tokens"]==96
        assert sent["messages"][1]["content"][1]["type"]=="image_url"


def test_vlm_memory_reserve_stops_request():
    vlm=LocalVLM(min_available_gb=1000000)
    with pytest.raises(RuntimeError,match="memory"):
        vlm.answer("describe",{})


def test_repetitive_model_output_rejected():
    class Opener:
        def open(self,*args,**kwargs):
            return io.BytesIO(json.dumps({"choices":[{"message":{"content":"A chair. A chair. A chair. A chair."}}]}).encode())
    vlm=LocalVLM(min_available_gb=0);vlm.opener=Opener()
    with pytest.raises(ValueError,match="Repetitive"):
        vlm.answer("describe",{"objects":[],"tracking":"tracking"})


def test_runtime_rejects_out_of_order_before_output(tmp_path):
    exp=Experiment(tmp_path)
    frame=next(iter(SyntheticRoom()))
    try:
        exp.process(frame)
        before=len(exp.outputs.events)
        with pytest.raises(ValueError,match="increasing"):
            exp.process(frame)
        assert len(exp.outputs.events)==before
    finally:exp.close()


def test_movement_suppresses_late_conversation(tmp_path):
    class Model:
        backend="test"
        def answer(self,*args):
            time.sleep(.1)
            return {"text":"The chair is ahead.","backend":"test","model_generated":True}
    exp=Experiment(tmp_path,vlm=Model())
    try:
        exp.process(next(iter(SyntheticRoom())))
        exp.arbiter.block_until=-1
        assert exp.ask("chair")
        exp.tracking.pose=exp.tracking.pose.copy()
        exp.tracking.pose[0,3]+=.5
        deadline=time.monotonic()+2
        while not exp.answers and time.monotonic()<deadline:
            exp.poll_conversation();time.sleep(.02)
        assert exp.answers[-1]["stale"] is True
        assert exp.answers[-1]["spoken"] is False
    finally:exp.close()


def test_watchdog_marks_stale_and_emits_fault(tmp_path):
    exp=Experiment(tmp_path)
    try:
        exp.stream_active=True
        exp.last_arrival=time.monotonic()-2
        deadline=time.monotonic()+1
        while exp.latest_state["status"]!="stale" and time.monotonic()<deadline:
            time.sleep(.02)
        assert exp.latest_state["status"]=="stale"
        assert exp.outputs.events[-1]["reason"]=="sensor_stale"
    finally:exp.close()


def test_tum_disallows_naive_depth_undistortion(tmp_path):
    with pytest.raises(ValueError,match="preregistered"):
        TUMRecording(tmp_path,np.eye(3),distortion=[.1,0,0,0,0])


def test_spatial_questions_bypass_unreliable_language_model():
    class Model:
        def answer(self,*args):
            raise AssertionError("A location question must not invoke this model")
    c=Conversation(Model())
    try:
        c.ask("Where is the exit?",{"timestamp":0,"tracking":"tracking","objects":[]})
        result=None
        deadline=time.monotonic()+1
        while result is None and time.monotonic()<deadline:
            result=c.poll();time.sleep(.01)
        assert result["backend"]=="deterministic map query"
        assert "not verified an exit" in result["text"]
    finally:c.close()
