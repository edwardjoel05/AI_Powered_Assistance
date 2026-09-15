from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    dynamic: bool = False
    # A door is not an exit unless its role was independently established.
    verified_exit: bool = False
    mask: np.ndarray | None = field(default=None,repr=False,compare=False)


@dataclass
class Frame:
    timestamp: float
    rgb: np.ndarray  # uint8 RGB, rectified
    depth: np.ndarray  # float32 optical z in metres, aligned to rgb; 0/NaN unknown
    K: np.ndarray
    detections: list[Detection] = field(default_factory=list)
    source: str = "recording"
    metric: bool = True

    def validate(self):
        if not np.isfinite(self.timestamp):
            raise ValueError("Frame timestamp must be finite")
        if self.rgb.dtype != np.uint8 or self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError("Expected uint8 RGB image")
        if self.depth.shape != self.rgb.shape[:2]:
            raise ValueError("Depth must be registered to the RGB image")
        if self.K.shape != (3, 3) or not np.all(np.isfinite(self.K)):
            raise ValueError("Expected finite 3x3 camera intrinsics")
        if self.K[0, 0] <= 0 or self.K[1, 1] <= 0:
            raise ValueError("Focal lengths must be positive")
        if not self.metric:
            raise ValueError("This experiment requires measured/calibrated metric depth")


@dataclass
class Tracking:
    status: str
    pose: np.ndarray | None
    inliers: int = 0
    matches: int = 0
    keyframe_id: int | None = None
    new_keyframe: bool = False
    loop_closed: bool = False
    reprojection_error: float | None = None
