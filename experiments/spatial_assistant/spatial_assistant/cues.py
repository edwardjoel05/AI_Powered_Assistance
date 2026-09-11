"""Local geometry-based warning policy. No VLM output controls this policy."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np

from .geometry import project_depth
from .types import Frame, Tracking


@dataclass(frozen=True)
class Cue:
    text: str
    priority: int  # 100 stop; 90 sensor failure; 60 caution; 10 conversation
    direction: str
    reason: str
    timestamp: float
    ttl: float = 1.0
    distance_m: float | None = None
    intensity: float = 0
    pattern: str = "off"

    def as_dict(self):
        return asdict(self)


class CuePolicy:
    def __init__(self, camera_height=1.4, camera_pitch=0.0, body_half_width=.45):
        self.height, self.pitch, self.half_width = camera_height,camera_pitch,body_half_width
        self.last_range = None
        self.last_time = None
        self.last_direction = "center"
        self.confirmations = 0

    def evaluate(self, frame:Frame, tracking:Tracking):
        points,u,v = project_depth(frame.depth,frame.K,stride=3)
        # Pitch is the camera-to-body rotation about optical x, in radians.
        c,s = np.cos(self.pitch),np.sin(self.pitch)
        R = np.array([[1,0,0],[0,c,-s],[0,s,c]])
        points = points @ R.T
        h,w = frame.depth.shape
        core = frame.depth[h//4:3*h//4,w//3:2*w//3]
        coverage = float(np.mean(np.isfinite(core)&(core>.15)&(core<10)))
        # Body envelope from 20cm above the camera to 15cm above the floor.
        corridor = (np.abs(points[:,0])<self.half_width)&(points[:,2]>.15)&(points[:,2]<3)
        corridor &= (points[:,1]>-.35)&(points[:,1]<self.height-.15)
        obstacles = points[corridor]
        cue = None
        if len(obstacles)>=8:
            nearest = float(np.percentile(obstacles[:,2],10))
            near = obstacles[obstacles[:,2]<nearest+.18]
            x = float(np.median(near[:,0]))
            # Direction describes the hazard, never an unverified escape route.
            direction = "left" if x<-.18 else "right" if x>.18 else "center"
            if abs(x)<.23 and self.last_direction=="center":
                direction="center"
            dt = frame.timestamp-self.last_time if self.last_time is not None else 0
            closing = max(0,(self.last_range-nearest)/dt) if 0<dt<.5 and self.last_range else 0
            self.last_range,self.last_time = nearest,frame.timestamp
            self.last_direction=direction
            self.confirmations += 1
            urgent = nearest<.85 or (closing>.25 and nearest/closing<1.2)
            if urgent or (nearest<1.8 and self.confirmations>=2):
                text = "Stop. Obstacle ahead." if urgent else f"Obstacle {direction if direction!='center' else 'ahead'}, about {nearest:.1f} metres."
                cue = Cue(text,100 if urgent else 60,direction,"obstacle",frame.timestamp,
                          distance_m=round(nearest,2),intensity=min(1,max(.25,1-nearest/3)),
                          pattern="stop" if urgent else "pulse")
        else:
            self.confirmations=0
            self.last_range=None
        if cue and cue.priority==100:
            return cue
        if coverage<.35:
            return Cue("Depth view unreliable. Pause and check.",90,"both","depth_unknown",
                       frame.timestamp,pattern="fault",intensity=.6)
        if tracking.pose is None:
            return Cue("Position tracking lost. Map directions paused.",90,"both","tracking_lost",
                       frame.timestamp,pattern="fault",intensity=.6)
        return cue


class Arbiter:
    """Deduplication, priority hold, interruption, and bounded cue expiry."""
    def __init__(self, outputs, cooldown=2.0):
        self.outputs = outputs
        self.cooldown = cooldown
        self.last_key = None
        self.last_spoken = -float("inf")
        self.active = None
        self.block_until = -float("inf")

    def submit(self,cue:Cue,now:float):
        if now-cue.timestamp>cue.ttl or cue.timestamp-now>.05:
            return False
        if self.active and self.active.priority>cue.priority and now<self.block_until:
            return False
        key = (cue.reason,cue.direction,cue.priority)
        repeat = .8 if cue.priority>=90 else self.cooldown
        # Refresh the hazard hold even when suppressing duplicate speech.
        if cue.priority>=60:
            self.block_until=now+cue.ttl
        if key==self.last_key and now-self.last_spoken<repeat:
            return False
        interrupt = cue.priority>=60
        self.outputs.emit(cue,interrupt=interrupt)
        self.active=cue
        self.last_key,self.last_spoken=key,now
        return True

    def conversation_allowed(self,now):
        return not self.active or self.active.priority<60 or now>=self.block_until
