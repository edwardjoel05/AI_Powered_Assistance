"""Sensor-independent synchronized RGB-D inputs and a rendered test room."""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np

from .geometry import vector_pose
from .types import Detection, Frame


class SyntheticRoom:
    """Raycast textured surfaces. Only RGB, depth and fixture labels reach SLAM.

    Known poses are retained separately for evaluation. Labels are oracle fixture
    annotations, not claims about detector accuracy. Room geometry is not passed
    to mapping or cues.
    """
    def __init__(self, frames=100, width=320, height=240):
        self.frames, self.width, self.height = frames, width, height
        self.K = np.array([[260*width/320, 0, width/2], [0, 260*width/320, height/2], [0,0,1.]], float)
        self.ground_truth = []
        self.surfaces = []
        self._box([-3, -1.8, -1.5], [3, 1.4, 6], None, interior=True)
        self._box([-.9, .35, 2.4], [-.25, 1.4, 3.05], "chair")
        self._box([.2, .05, 2.8], [.85, 1.4, 3.35], "table")
        self._box([1.0, -.9, 5.95], [2.0, 1.4, 6.0], "door")
        rng = np.random.default_rng(20260910)
        self.textures = []
        for _ in self.surfaces:
            tex = rng.integers(60, 190, (512,512,3), dtype=np.uint8)
            tex = cv2.GaussianBlur(tex, (5,5), 0)
            for _ in range(260):
                a = rng.integers(0, 500, 2)
                b = a + rng.integers(3, 16, 2)
                color = tuple(int(x) for x in rng.integers(0,255,3))
                cv2.rectangle(tex, tuple(a), tuple(b), color, -1)
            self.textures.append(tex)

    def _box(self, lo, hi, label, interior=False):
        for axis in range(3):
            for value in (lo[axis], hi[axis]):
                self.surfaces.append((axis, value, np.array(lo), np.array(hi), label))

    def render(self, T):
        v, u = np.mgrid[:self.height, :self.width]
        rays = np.stack(((u-self.K[0,2])/self.K[0,0],
                         (v-self.K[1,2])/self.K[1,1], np.ones_like(u)), -1)
        rays = rays @ T[:3,:3].T
        origin = T[:3,3]
        depth = np.full((self.height,self.width), np.inf)
        rgb = np.zeros((self.height,self.width,3), np.uint8)
        ids = np.full((self.height,self.width), -1)
        for i, (axis,value,lo,hi,label) in enumerate(self.surfaces):
            denom = rays[:,:,axis]
            t = np.divide(value-origin[axis], denom,
                          out=np.full_like(denom, np.inf), where=np.abs(denom)>1e-8)
            with np.errstate(invalid="ignore"):
                p = origin + rays*t[:,:,None]
            axes = [a for a in range(3) if a != axis]
            valid = (t > .1) & (t < depth)
            for a in axes:
                valid &= (p[:,:,a] >= lo[a]) & (p[:,:,a] <= hi[a])
            if not valid.any():
                continue
            # Fixed world-space texture, reprojected correctly as the camera moves.
            tx = np.floor(p[:,:,axes[0]][valid]*180).astype(int) % 512
            ty = np.floor(p[:,:,axes[1]][valid]*180).astype(int) % 512
            rgb[valid] = self.textures[i][ty,tx]
            depth[valid] = t[valid]
            ids[valid] = i
        detections = []
        for label in ("chair", "table", "door"):
            indices = [i for i,s in enumerate(self.surfaces) if s[4] == label]
            yy, xx = np.where(np.isin(ids, indices))
            if len(xx) > 60:
                detections.append(Detection(label, .99, (int(xx.min()),int(yy.min()),
                                                          int(xx.max()+1),int(yy.max()+1)),
                                              mask=np.isin(ids,indices)))
        depth[~np.isfinite(depth)] = 0
        return rgb, depth.astype(np.float32), detections

    def __iter__(self):
        self.ground_truth = []
        for i in range(self.frames):
            f = i/max(1,self.frames-1)
            # Out and back with lateral motion and changing viewpoint.
            T = vector_pose(np.array([.25*np.sin(2*np.pi*f), 0,
                                      1.8*np.sin(np.pi*f)**2, 0, .16*np.sin(2*np.pi*f), 0]))
            self.ground_truth.append(T)
            rgb, depth, detections = self.render(T)
            yield Frame(i*.1, rgb, depth, self.K, detections, source="synthetic RGB-D / fixture labels")


class Recording:
    """JSON manifest with synchronized RGB + depth OR rectified stereo frames.

    Paths are relative to the manifest. Metric depth is optical z, not range.
    Stereo must already be rectified with the provided intrinsics and baseline.
    """
    def __init__(self, manifest):
        self.path = Path(manifest)
        self.data = json.loads(self.path.read_text())
        if self.data.get("metric") is not True:
            raise ValueError("Manifest must explicitly declare metric: true")
        if self.data.get("rectified") is not True:
            raise ValueError("Images must be rectified before ingestion")
        self.K = np.asarray(self.data["K"], float)
        self.scale = float(self.data.get("depth_scale", 1))
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("depth_scale must be finite and positive")
        self.stereo = cv2.StereoSGBM_create(minDisparity=0, numDisparities=96, blockSize=5,
                                          P1=8*25, P2=32*25, uniquenessRatio=12,
                                          speckleWindowSize=80, speckleRange=2,
                                          disp12MaxDiff=1)

    def __iter__(self):
        for item in self.data["frames"]:
            color = cv2.imread(str(self.path.parent/item["rgb"]))
            if color is None:
                raise ValueError(f"Cannot read RGB frame {item['rgb']}")
            if "depth" in item:
                path = self.path.parent/item["depth"]
                raw = np.load(path, allow_pickle=False) if path.suffix == ".npy" else cv2.imread(str(path), -1)
                if raw is None:
                    raise ValueError(f"Cannot read depth {path}")
                depth = raw.astype(np.float32)*self.scale
            else:
                baseline = float(self.data.get("baseline_m", 0))
                if not np.isfinite(baseline) or baseline <= 0:
                    raise ValueError("Rectified stereo requires baseline_m > 0")
                right = cv2.imread(str(self.path.parent/item["right"]), 0)
                if right is None or right.shape != color.shape[:2]:
                    raise ValueError("Stereo images must exist and have matching shapes")
                disparity = self.stereo.compute(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), right)/16.
                depth = np.divide(self.K[0,0]*baseline, disparity,
                                  out=np.zeros_like(disparity), where=disparity>1).astype(np.float32)
            detections = [Detection(d["label"], float(d["confidence"]), tuple(d["bbox"]),
                                    d.get("dynamic", False), d.get("verified_exit", False))
                          for d in item.get("detections", [])]
            yield Frame(float(item["timestamp"]), cv2.cvtColor(color, cv2.COLOR_BGR2RGB),
                        depth, self.K, detections, source="recorded RGB-D/stereo")


class TUMRecording:
    """TUM RGB-D benchmark files. Nearest unique association within 20 ms."""
    def __init__(self, directory, K, max_frames=None, depth_scale=1/5000, distortion=None):
        self.root, self.K = Path(directory), np.asarray(K, float)
        self.max_frames, self.depth_scale = max_frames, depth_scale
        self.distortion=np.asarray(distortion if distortion is not None else [0]*5,float)
        if np.any(self.distortion):
            raise ValueError("TUM preregistered depth uses the recommended zero-distortion ROS intrinsics; do not remap depth naively")

    def __iter__(self):
        def read(name):
            return [(float(p[0]), p[1]) for line in (self.root/name).read_text().splitlines()
                    if (p := line.split()) and not line.startswith("#")]
        colors, depths = read("rgb.txt"), read("depth.txt")
        j, count = 0, 0
        for timestamp, name in colors:
            while j+1 < len(depths) and abs(depths[j+1][0]-timestamp) < abs(depths[j][0]-timestamp):
                j += 1
            if j >= len(depths):
                break
            dt, dn = depths[j]
            if abs(dt-timestamp) > .02:
                continue
            rgb = cv2.imread(str(self.root/name))
            depth = cv2.imread(str(self.root/dn), -1)
            if rgb is None or depth is None:
                raise ValueError("Missing TUM image")
            yield Frame(timestamp, cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB),
                        depth.astype(np.float32)*self.depth_scale, self.K, source="TUM RGB-D")
            j += 1
            count += 1
            if self.max_frames and count >= self.max_frames:
                break


class YOLODetector:
    def __init__(self, weights):
        if not Path(weights).is_file():
            raise ValueError("Supply an existing detector weights file; no automatic model download")
        from ultralytics import YOLO
        self.model = YOLO(weights)

    def detect(self, frame):
        result = self.model.predict(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), verbose=False)[0]
        detections = []
        for index,box in enumerate(result.boxes):
            label = str(result.names[int(box.cls.item())])
            confidence = float(box.conf.item())
            if confidence >= .5:
                mask=None
                if result.masks is not None:
                    mask=cv2.resize(result.masks.data[index].cpu().numpy(),
                                    (frame.rgb.shape[1],frame.rgb.shape[0]),interpolation=cv2.INTER_NEAREST)>.5
                detections.append(Detection(label, confidence, tuple(int(v) for v in box.xyxy[0].tolist()),
                                            label in {"person", "car", "bicycle", "dog", "bus"},mask=mask))
        return detections
