from __future__ import annotations

import base64
import json
from pathlib import Path
import threading
import time
import cv2
import numpy as np
import psutil

from .conversation import Conversation
from .cues import Arbiter, CuePolicy, Cue
from .geometry import inverse, transform, pose_vector
from .outputs import Outputs
from .slam import RGBDSLAM
from .types import Tracking
from .world import WorldMap


class Experiment:
    def __init__(self,directory,speech="log",haptic_port=None,vlm=None,load_map=None,detector=None):
        self.directory=Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        self.slam=RGBDSLAM()
        self.world=WorldMap.load(load_map,self.slam.graph) if load_map else WorldMap(self.slam.graph)
        self.outputs=Outputs(self.directory,speech,haptic_port)
        self.arbiter=Arbiter(self.outputs)
        self.policy=CuePolicy()
        self.conversation=Conversation(vlm)
        self.detector=detector
        self.tracking=Tracking("initializing",None)
        self.lock=threading.RLock()
        self.latest_frame=None
        self.latest_state={"status":"waiting","source":"No frames yet","frames":0}
        self.cloud_cache=[]
        self.trajectory=[]
        self.trajectory_timestamps=[]
        self.frame_metrics=[]
        self.timeline=[]
        self.answers=[]
        self.last_arrival=time.monotonic()
        self.finished=False
        self.closed=False
        self.stream_active=False
        self.stop=threading.Event()
        self.watcher=threading.Thread(target=self._watchdog,daemon=True,name="sensor-watchdog")
        self.watcher.start()

    def _watchdog(self):
        while not self.stop.wait(.1):
            now=time.monotonic()
            # Wall clock, independent of recording timestamps or SLAM progress.
            if self.stream_active and now-self.last_arrival>1.0:
                with self.lock:
                    self.arbiter.submit(Cue("Sensor stream delayed. Pause and check.",90,"both",
                                            "sensor_stale",now,pattern="fault",intensity=.6),now)
                    self.latest_state["status"]="stale"
            self.poll_conversation()

    def process(self,frame):
        started=time.perf_counter()
        frame.validate()
        # Reject synchronization errors before emitting any cue or map update.
        if frame.timestamp<=self.slam.last_timestamp:
            raise ValueError("Frame timestamps must be strictly increasing")
        self.last_arrival=time.monotonic()
        self.stream_active=True
        # Fast local depth warning comes BEFORE potentially expensive map work.
        # Timestamp conversion gives output expiration wall-clock semantics.
        hazard=self.policy.evaluate(frame,self.tracking)
        if hazard:
            with self.lock:
                now=time.monotonic()
                hazard=Cue(**{**hazard.as_dict(),"timestamp":now})
                self.arbiter.submit(hazard,now)
        cue_ms=(time.perf_counter()-started)*1000
        if self.detector:
            frame.detections=self.detector.detect(frame)
        track_start=time.perf_counter()
        tracking=self.slam.process(frame)
        slam_ms=(time.perf_counter()-track_start)*1000
        # Mapping mutations are isolated from HTTP query snapshots.
        self.world.observe(frame,tracking)
        if tracking.new_keyframe or not self.cloud_cache:
            xyz,rgb=self.world.cloud(limit=9000)
            self.cloud_cache=np.c_[np.round(xyz,3),rgb].tolist()
        if tracking.pose is not None:
            anchor=tracking.keyframe_id
            local=inverse(self.slam.graph.keyframes[anchor].pose) @ tracking.pose
            self.trajectory.append((anchor,local))
            self.trajectory_timestamps.append(frame.timestamp)
        jpg=cv2.imencode(".jpg",cv2.cvtColor(frame.rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,70])[1]
        summary=self.world.summary(tracking.pose,frame.timestamp,tracking.status)
        summary["pose"]=tracking.pose.tolist() if tracking.pose is not None else None
        metric={"timestamp":frame.timestamp,"tracking":tracking.status,"inliers":tracking.inliers,
                "matches":tracking.matches,"reprojection_error_px":tracking.reprojection_error,
                "slam_ms":round(slam_ms,2),"cue_ms":round(cue_ms,2),
                "total_ms":round((time.perf_counter()-started)*1000,2),
                "rss_mb":round(psutil.Process().memory_info().rss/1024**2,1),
                "available_ram_mb":round(psutil.virtual_memory().available/1024**2,1)}
        path=[(self.slam.graph.keyframes[a].pose @ local)[:3,3].round(3).tolist()
              for a,local in self.trajectory]
        with self.lock:
            self.tracking=tracking
            self.latest_frame=frame
            self.frame_metrics.append(metric)
            self.latest_state={"status":tracking.status,"source":frame.source,
                "frames":len(self.frame_metrics),"keyframes":len(self.slam.graph.keyframes),
                "loops":self.slam.loop_count,"objects":summary["objects"],"summary":summary,
                "pose":summary["pose"],"cloud":self.cloud_cache,"trajectory":path,
                "image":"data:image/jpeg;base64,"+base64.b64encode(jpg).decode(),
                "metrics":metric,"finished":False,"vlm":self.conversation.vlm.backend if self.conversation.vlm else "off / deterministic map query"}
            self.timeline.append({k:v for k,v in self.latest_state.items() if k not in {"cloud","summary"}})
            if tracking.pose is None:
                now=time.monotonic()
                self.arbiter.submit(Cue("Position tracking lost. Map directions paused.",90,"both",
                                       "tracking_lost",now,pattern="fault",intensity=.6),now)
        self.poll_conversation()
        return tracking

    def ask(self,question,include_image=False):
        if not isinstance(question,str) or not question.strip() or len(question)>1000:
            raise ValueError("Question must contain 1 to 1000 characters")
        with self.lock:
            if self.latest_frame is None:
                raise ValueError("No map observation is available yet")
            if self.latest_state["status"]=="stale":
                raise ValueError("Sensor stream is stale; wait for a fresh observation")
            if not self.arbiter.conversation_allowed(time.monotonic()):
                raise ValueError("An active local warning has priority; ask again after it clears")
            snapshot=json.loads(json.dumps(self.latest_state["summary"]))
            image=self.latest_frame.rgb.copy() if include_image else None
            return self.conversation.ask(question.strip(),snapshot,image)

    def poll_conversation(self):
        result=self.conversation.poll()
        if result is None:
            return
        with self.lock:
            now=time.monotonic()
            stale=now-result["requested_monotonic"]>15 or self.tracking.pose is None
            if result.get("snapshot_pose") is not None and self.tracking.pose is not None:
                delta=pose_vector(inverse(np.array(result["snapshot_pose"])) @ self.tracking.pose)
                stale |= np.linalg.norm(delta[:3])>.3 or np.linalg.norm(delta[3:])>.25
            stale |= self.latest_state.get("status")=="stale"
            result["stale"]=bool(stale)
            result["spoken"]=False
            if not stale:
                result["spoken"]=self.arbiter.submit(Cue(result["text"],10,"none","conversation",now,
                                                          ttl=2),now)
            self.answers.append(result)
            self.answers=self.answers[-30:]
            with (self.directory/"conversation.jsonl").open("a") as f:
                f.write(json.dumps(result)+"\n")

    def state(self):
        with self.lock:
            return {**self.latest_state,"cues":list(self.outputs.events),"answers":list(self.answers)}

    def finish(self,ground_truth=None):
        self.stream_active=False
        self.finished=True
        if not self.frame_metrics:
            raise ValueError("Source produced no frames")
        self.world.export(self.directory,self.tracking.pose,self.latest_frame.timestamp,self.tracking.status)
        from scipy.spatial.transform import Rotation
        with (self.directory/"trajectory.tum").open("w") as f:
            f.write("# timestamp tx ty tz qx qy qz qw; initial camera frame, metric\n")
            for timestamp,(anchor,local) in zip(self.trajectory_timestamps,self.trajectory):
                pose=self.slam.graph.keyframes[anchor].pose @ local
                quat=Rotation.from_matrix(pose[:3,:3]).as_quat()
                f.write(" ".join(f"{v:.8f}" for v in [timestamp,*pose[:3,3],*quat])+"\n")
        metrics={"frames":len(self.frame_metrics),"tracked_frames":sum(m["tracking"]!="lost" for m in self.frame_metrics),
                 "keyframes":len(self.slam.graph.keyframes),"loop_closures":self.slam.loop_count,
                 "object_nodes":len(self.world.objects),"cloud_points":len(self.world.cloud()[0]),
                 "p50_frame_ms":round(float(np.median([m["total_ms"] for m in self.frame_metrics])),2),
                 "p95_frame_ms":round(float(np.percentile([m["total_ms"] for m in self.frame_metrics],95)),2),
                 "p95_local_cue_ms":round(float(np.percentile([m["cue_ms"] for m in self.frame_metrics],95)),2),
                 "peak_process_rss_mb":max(m["rss_mb"] for m in self.frame_metrics),
                 "source":self.latest_frame.source,
                 "note":"Host measurements; not Jetson benchmarks. Simulator labels are fixtures."}
        if ground_truth is not None:
            estimated=[self.slam.graph.keyframes[a].pose @ local for a,local in self.trajectory]
            gt=[p for p,m in zip(ground_truth,self.frame_metrics) if m["tracking"]!="lost"]
            if len(gt)==len(estimated) and gt:
                errors=[np.linalg.norm(a[:3,3]-b[:3,3]) for a,b in zip(estimated,gt)]
                metrics["synthetic_trajectory_rmse_m"]=round(float(np.sqrt(np.mean(np.square(errors)))),4)
        (self.directory/"metrics.json").write_text(json.dumps(metrics,indent=2))
        (self.directory/"frames.jsonl").write_text("".join(json.dumps(m)+"\n" for m in self.frame_metrics))
        with self.lock:
            self.latest_state["finished"]=True
            self.latest_state["run_metrics"]=metrics
        (self.directory/"replay.json").write_text(json.dumps({"frames":self.timeline,"final":self.state()},allow_nan=False))
        return metrics

    def close(self):
        if self.closed:
            return
        self.closed=True
        self.stop.set()
        self.watcher.join(timeout=2)
        self.conversation.close()
        self.outputs.close()
