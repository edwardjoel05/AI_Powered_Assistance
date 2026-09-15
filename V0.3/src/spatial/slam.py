"""Small RGB-D keyframe SLAM: ORB, metric PnP, verified loops, SE(3) pose graph.

This is an inspectable research backend, not an ORB-SLAM3 wrapper or a claim of
equivalent robustness. Sensor poses and simulator ground truth are never inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .geometry import inverse, pose_vector, vector_pose, project_depth, transform
from .types import Frame, Tracking


@dataclass
class Features:
    pixels: np.ndarray
    descriptors: np.ndarray | None
    points: np.ndarray


@dataclass
class Keyframe:
    id: int
    timestamp: float
    pose: np.ndarray
    features: Features
    cloud: np.ndarray
    colors: np.ndarray


@dataclass
class Edge:
    a: int
    b: int
    relative: np.ndarray  # T_a_b
    loop: bool = False


class PoseGraph:
    def __init__(self):
        self.keyframes: list[Keyframe] = []
        self.edges: list[Edge] = []
        self.last_optimization = {}

    def optimize(self):
        if len(self.keyframes) < 3:
            return
        fixed = self.keyframes[0].pose.copy()
        initial = np.concatenate([pose_vector(k.pose) for k in self.keyframes[1:]])

        def unpack(x):
            return [fixed] + [vector_pose(v) for v in x.reshape(-1, 6)]

        def residual(x):
            poses = unpack(x)
            errors = []
            for e in self.edges:
                error = inverse(e.relative) @ inverse(poses[e.a]) @ poses[e.b]
                # 10 cm and 0.1 rad residual scales; robust loss handles outliers.
                errors.extend(pose_vector(error) / 0.1)
            return np.array(errors)

        sparsity = lil_matrix((6*len(self.edges), len(initial)), dtype=int)
        for i, e in enumerate(self.edges):
            for node in (e.a, e.b):
                if node:
                    sparsity[6*i:6*i+6, 6*(node-1):6*node] = 1
        fit = least_squares(residual, initial, jac_sparsity=sparsity.tocsr(),
                            loss="soft_l1", max_nfev=35)
        before = float(np.linalg.norm(residual(initial)))
        after = float(np.linalg.norm(residual(fit.x)))
        # Never publish a nonfinite or clearly worse graph.
        accepted = np.all(np.isfinite(fit.x)) and after <= before + 1e-8
        if accepted:
            for key, pose in zip(self.keyframes, unpack(fit.x)):
                key.pose = pose
        self.last_optimization = {"before": before, "after": after, "accepted": bool(accepted)}


class RGBDSLAM:
    def __init__(self, max_keyframes=180, min_inliers=18):
        self.graph = PoseGraph()
        self.orb = cv2.ORB_create(nfeatures=1600, fastThreshold=10, edgeThreshold=15)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.max_keyframes = max_keyframes
        self.min_inliers = min_inliers
        self.last_timestamp = -float("inf")
        self.last_pose = None
        self.loop_count = 0
        self.last_loop_id = -10

    def extract(self, frame: Frame) -> Features:
        mask = np.full(frame.depth.shape, 255, np.uint8)
        for d in frame.detections:
            if d.dynamic:
                x1, y1, x2, y2 = d.bbox
                mask[max(0,y1):max(0,y2), max(0,x1):max(0,x2)] = 0
        keys, desc = self.orb.detectAndCompute(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), mask)
        pixels = np.array([k.pt for k in keys], dtype=np.float32).reshape(-1, 2)
        if not len(pixels):
            return Features(pixels, None, np.empty((0, 3)))
        u, v = np.rint(pixels).astype(int).T
        h, w = frame.depth.shape
        # Round can land on H/W; drop OOB keypoints instead of IndexError.
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not np.all(inside):
            pixels = pixels[inside]
            u, v = u[inside], v[inside]
            if desc is not None:
                desc = desc[inside]
            if not len(pixels):
                return Features(pixels, None, np.empty((0, 3)))
        z = frame.depth[v, u]
        points = np.c_[(pixels[:, 0]-frame.K[0, 2])*z/frame.K[0, 0],
                       (pixels[:, 1]-frame.K[1, 2])*z/frame.K[1, 1], z]
        return Features(pixels, desc, points)

    def estimate(self, ref: Features, cur: Features, K: np.ndarray, strict=False):
        if ref.descriptors is None or cur.descriptors is None or len(cur.pixels) < 2:
            return None
        pairs = self.matcher.knnMatch(ref.descriptors, cur.descriptors, k=2)
        good = [a for pair in pairs if len(pair) == 2 for a, b in [pair]
                if a.distance < 0.72*b.distance and a.distance < 65]
        # Enforce unique target correspondences.
        unique = {}
        for m in sorted(good, key=lambda m: m.distance):
            unique.setdefault(m.trainIdx, m)
        good = [m for m in unique.values() if np.isfinite(ref.points[m.queryIdx]).all()
                and 0.2 < ref.points[m.queryIdx, 2] < 10]
        minimum = max(28, self.min_inliers) if strict else self.min_inliers
        if len(good) < minimum:
            return None
        xyz = np.array([ref.points[m.queryIdx] for m in good], np.float32)
        uv = np.array([cur.pixels[m.trainIdx] for m in good], np.float32)
        ok, r, t, inliers = cv2.solvePnPRansac(xyz, uv, K, None, iterationsCount=150,
                                             reprojectionError=2.5, confidence=0.999,
                                             flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < minimum:
            return None
        idx = inliers[:, 0]
        if len(idx)/len(good) < (0.4 if strict else 0.3):
            return None
        r, t = cv2.solvePnPRefineLM(xyz[idx], uv[idx], K, None, r, t)
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(r)[0]
        T[:3, 3] = t[:, 0]
        predicted = transform(T, xyz[idx])
        measured = np.array([cur.points[good[i].trainIdx] for i in idx])
        valid = np.isfinite(measured).all(axis=1) & (measured[:, 2] > 0.2)
        if np.count_nonzero(valid) < minimum//2:
            return None
        # Reject lookalike/repetitive textures inconsistent with measured 3D.
        consistent = np.linalg.norm(predicted[valid]-measured[valid], axis=1) < 0.15
        if np.mean(consistent) < (0.75 if strict else 0.60):
            return None
        reproj = cv2.projectPoints(xyz[idx], r, t, K, None)[0][:, 0]
        error = float(np.median(np.linalg.norm(reproj-uv[idx], axis=1)))
        if not np.isfinite(T).all() or np.mean(predicted[:, 2] > 0) < .95:
            return None
        return inverse(T), len(idx), len(good), error

    def _add(self, frame, features, pose, ref_id=None, relative=None):
        points, u, v = project_depth(frame.depth, frame.K, stride=5)
        keep = np.ones(len(points), bool)
        for d in frame.detections:
            if d.dynamic:
                x1, y1, x2, y2 = d.bbox
                keep &= ~((u >= x1) & (u < x2) & (v >= y1) & (v < y2))
        key = Keyframe(len(self.graph.keyframes), frame.timestamp, pose, features,
                       points[keep], frame.rgb[v[keep], u[keep]])
        self.graph.keyframes.append(key)
        if ref_id is not None:
            self.graph.edges.append(Edge(ref_id, key.id, relative))
        return key

    def process(self, frame: Frame) -> Tracking:
        frame.validate()
        if frame.timestamp <= self.last_timestamp:
            raise ValueError("Frame timestamps must be strictly increasing")
        self.last_timestamp = frame.timestamp
        cur = self.extract(frame)
        if len(cur.pixels) < self.min_inliers:
            return Tracking("lost", None)
        if not self.graph.keyframes:
            valid = np.isfinite(cur.points).all(axis=1) & (cur.points[:, 2] > .2)
            if np.count_nonzero(valid) < self.min_inliers:
                return Tracking("lost", None)
            key = self._add(frame, cur, np.eye(4))
            self.last_pose = key.pose.copy()
            return Tracking("tracking", key.pose.copy(), keyframe_id=0, new_keyframe=True)

        keys = self.graph.keyframes
        candidates = keys[-3:][::-1]
        result = None
        reference = None
        for ref in candidates:
            result = self.estimate(ref.features, cur, frame.K)
            if result is not None:
                reference = ref
                break
        relocated = False
        if result is None:
            # Bounded search through the existing map; never invent a new origin.
            for ref in keys[:-3][::-1]:
                result = self.estimate(ref.features, cur, frame.K, strict=True)
                if result is not None:
                    reference, relocated = ref, True
                    break
        if result is None:
            return Tracking("lost", None)

        relative, inliers, matches, error = result
        pose = reference.pose @ relative
        delta = pose_vector(inverse(keys[-1].pose) @ pose)
        needs_key = np.linalg.norm(delta[:3]) > .18 or np.linalg.norm(delta[3:]) > .12
        needs_key |= frame.timestamp-keys[-1].timestamp > 1.0 or relocated
        added, loop = False, False
        anchor = reference.id
        if needs_key and len(keys) < self.max_keyframes:
            key = self._add(frame, cur, pose, reference.id, relative)
            anchor, added = key.id, True
            # Spatial proximity nominates a candidate; strict PnP verifies it.
            if key.id-self.last_loop_id >= 4:
                old = [k for k in keys[:-7] if k.id != reference.id
                       and frame.timestamp-k.timestamp>3
                       and np.linalg.norm(k.pose[:3,3]-pose[:3,3]) < .8]
                old.sort(key=lambda k: np.linalg.norm(k.pose[:3,3]-pose[:3,3]))
                for other in old[:8]:
                    match = self.estimate(other.features, cur, frame.K, strict=True)
                    if match is None:
                        continue
                    measured, _, _, _ = match
                    discrepancy = pose_vector(inverse(pose) @ other.pose @ measured)
                    if np.linalg.norm(discrepancy[:3]) > .8 or np.linalg.norm(discrepancy[3:]) > .4:
                        continue
                    self.graph.edges.append(Edge(other.id, key.id, measured, loop=True))
                    self.graph.optimize()
                    pose = key.pose.copy()
                    self.loop_count += 1
                    self.last_loop_id = key.id
                    loop = True
                    break
        self.last_pose = pose.copy()
        status = "relocalized" if relocated else "tracking"
        return Tracking(status, pose, inliers, matches, anchor, added, loop, error)
