"""Keyframe-anchored semantic memory and bounded voxel occupancy export."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import numpy as np

from .geometry import inverse, transform, bearing_name
from .slam import Edge, Features, Keyframe
from .types import Frame, Tracking


@dataclass
class Observation:
    keyframe: int
    point: np.ndarray
    timestamp: float
    confidence: float


@dataclass
class ObjectNode:
    id: int
    label: str
    dynamic: bool
    verified_exit: bool = False
    observations: list[Observation] = field(default_factory=list)

    def position(self, graph):
        points = [transform(graph.keyframes[o.keyframe].pose, o.point) for o in self.observations]
        return np.average(points, axis=0, weights=[o.confidence for o in self.observations])

    @property
    def last_seen(self):
        return self.observations[-1].timestamp


class WorldMap:
    def __init__(self, graph, voxel_size=.10, max_objects=500, min_confidence=.25):
        self.graph = graph
        self.voxel_size = voxel_size
        self.max_objects = max_objects
        self.min_confidence = float(min_confidence)
        self.objects: list[ObjectNode] = []
        self.next_id = 1

    def observe(self, frame: Frame, tracking: Tracking):
        if tracking.pose is None or tracking.keyframe_id is None:
            return
        # Dynamic observations expire instead of becoming permanent obstacles.
        self.objects = [o for o in self.objects if not o.dynamic or frame.timestamp-o.last_seen < 2]
        used = set()
        h, w = frame.depth.shape
        anchor = tracking.keyframe_id
        T_anchor_camera = inverse(self.graph.keyframes[anchor].pose) @ tracking.pose
        for d in frame.detections:
            if not np.isfinite(d.confidence) or not self.min_confidence <= d.confidence <= 1:
                continue
            x1, y1, x2, y2 = d.bbox
            x1, x2 = max(0,x1), min(w,x2)
            y1, y2 = max(0,y1), min(h,y2)
            if x2-x1 < 4 or y2-y1 < 4:
                continue
            # Central patch limits background leakage; mask-based association is
            # a later improvement. Robust median beats a single centre pixel.
            dx, dy = (x2-x1)//4, (y2-y1)//4
            v, u = np.mgrid[y1+dy:y2-dy:2, x1+dx:x2-dx:2]
            z = frame.depth[v,u]
            valid = np.isfinite(z) & (z>.2) & (z<8)
            if d.mask is not None:
                if d.mask.shape != frame.depth.shape:
                    raise ValueError("Detection mask must match aligned depth dimensions")
                valid &= d.mask[v,u]
            if np.count_nonzero(valid) < 6:
                continue
            median = np.median(z[valid])
            valid &= np.abs(z-median) < max(.15, median*.12)
            if np.count_nonzero(valid) < 6:
                continue
            xyz = np.c_[(u[valid]-frame.K[0,2])*z[valid]/frame.K[0,0],
                         (v[valid]-frame.K[1,2])*z[valid]/frame.K[1,1], z[valid]]
            p_camera = np.median(xyz, axis=0)
            p_world = transform(tracking.pose, p_camera)
            candidates = [(np.linalg.norm(o.position(self.graph)-p_world),o)
                          for o in self.objects if o.label == d.label and o.dynamic == d.dynamic
                          and o.id not in used]
            candidates.sort(key=lambda pair: pair[0])
            if candidates and candidates[0][0] < (.8 if d.dynamic else .6):
                node = candidates[0][1]
            elif len(self.objects) < self.max_objects:
                node = ObjectNode(self.next_id,d.label,d.dynamic,d.verified_exit)
                self.next_id += 1
                self.objects.append(node)
            else:
                continue
            used.add(node.id)
            observation = Observation(anchor,transform(T_anchor_camera,p_camera),frame.timestamp,d.confidence)
            # Bound memory and avoid bias from many almost-identical frames.
            if node.dynamic:
                node.observations = [observation]
            elif node.observations and node.observations[-1].keyframe == anchor:
                node.observations[-1] = observation
            else:
                node.observations.append(observation)
                node.observations = node.observations[-30:]

    def summary(self, pose, timestamp, tracking_status, limit=12):
        result = {"timestamp":timestamp, "tracking":tracking_status,
                  "coordinate_frame":"camera: x right, y down, z forward; distances metres",
                  "route_verified":False, "objects":[]}
        if pose is None:
            result["notice"] = "Localization unavailable; relative map directions withheld."
            return result
        for node in self.objects:
            age = max(0, timestamp-node.last_seen)
            if node.dynamic and age>2:
                continue
            world = node.position(self.graph)
            relative = transform(inverse(pose), world)
            distance = float(np.linalg.norm(relative[[0,2]]))
            if distance > 10:
                continue
            result["objects"].append({"id":node.id,"label":node.label,
                "position_world_m":np.round(world,3).tolist(),
                "relative_m":np.round(relative,3).tolist(),"distance_m":round(distance,2),
                "bearing_deg":round(float(np.degrees(np.arctan2(relative[0],relative[2]))),1),
                "direction":bearing_name(relative),"age_s":round(age,2),
                "status":"recent" if age<1 else "remembered", "dynamic":node.dynamic,
                "verified_exit":node.verified_exit,"observations":len(node.observations),
                "confidence":round(float(np.mean([o.confidence for o in node.observations])),2)})
        result["objects"].sort(key=lambda obj:obj["distance_m"])
        result["objects"] = result["objects"][:limit]
        return result

    def cloud(self, limit=40000):
        # Rebuild from anchor-relative points after optimization; old world-space
        # coordinates are never left behind when loop closure moves keyframes.
        if not self.graph.keyframes:
            return np.empty((0,3)), np.empty((0,3),np.uint8)
        xyz = np.concatenate([transform(k.pose,k.cloud) for k in self.graph.keyframes])
        rgb = np.concatenate([k.colors for k in self.graph.keyframes])
        if not len(xyz):
            return xyz,rgb
        _, index = np.unique(np.floor(xyz/self.voxel_size).astype(np.int32),axis=0,return_index=True)
        if len(index)>limit:
            index = index[np.linspace(0,len(index)-1,limit,dtype=int)]
        return xyz[index],rgb[index]

    def occupancy(self, timestamp, resolution=.15):
        # Occupied cells only. Unobserved/empty cells are UNKNOWN, never a route.
        cells = {}
        for key in self.graph.keyframes:
            points = transform(key.pose,key.cloud)
            # Initial camera must be level at known 1.4m mounting height.
            # This visualization filter is not the local hazard detector.
            keep = (points[:,1]>-.6) & (points[:,1]<1.2)
            for x,z in np.unique(np.floor(points[keep][:,[0,2]]/resolution).astype(int),axis=0):
                cells[(int(x),int(z))] = max(cells.get((int(x),int(z)),-1),key.timestamp)
        return {"resolution_m":resolution,"default":"unknown","frame":"initial_camera_xz",
                "cells":[{"x":x,"z":z,"last_seen":t,"age_s":round(max(0,timestamp-t),2)}
                         for (x,z),t in cells.items()]}

    def export(self, directory, pose, timestamp, status):
        path = Path(directory)
        path.mkdir(parents=True,exist_ok=True)
        objects = [{"id":o.id,"label":o.label,"dynamic":o.dynamic,"verified_exit":o.verified_exit,
                    "position_world_m":o.position(self.graph).tolist(),"last_seen":o.last_seen,
                    "observations":[{"keyframe":v.keyframe,"point":v.point.tolist(),
                                     "timestamp":v.timestamp,"confidence":v.confidence} for v in o.observations]}
                   for o in self.objects if not o.dynamic or timestamp-o.last_seen<2]
        graph = {"version":1,"frame":"initial_camera_optical", "metric":True,
                 "keyframes":[{"id":k.id,"timestamp":k.timestamp,"pose":k.pose.tolist()} for k in self.graph.keyframes],
                 "edges":[{"a":e.a,"b":e.b,"relative":e.relative.tolist(),"loop":e.loop} for e in self.graph.edges],
                 "objects":objects,"last_summary":self.summary(pose,timestamp,status),
                 "occupancy":self.occupancy(timestamp)}
        (path/"map.json").write_text(json.dumps(graph,indent=2,allow_nan=False))
        # Relocalization data is separate from the human-readable map.
        arrays = {}
        for k in self.graph.keyframes:
            for field,value in (("pixels",k.features.pixels),("descriptors",k.features.descriptors),
                                ("points",k.features.points),("cloud",k.cloud),("colors",k.colors)):
                arrays[f"k{k.id}_{field}"] = value
        np.savez_compressed(path/"keyframes.npz",**arrays)
        xyz,rgb = self.cloud()
        with (path/"cloud.ply").open("w") as f:
            f.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            for p,c in zip(xyz,rgb):
                f.write("%.4f %.4f %.4f %d %d %d\n" % (*p,*c))

    @classmethod
    def load(cls,directory,graph):
        path = Path(directory)
        data = json.loads((path/"map.json").read_text())
        if data.get("version") != 1 or not data.get("metric"):
            raise ValueError("Unsupported map schema")
        with np.load(path/"keyframes.npz",allow_pickle=False) as arrays:
            for k in data["keyframes"]:
                i = k["id"]
                if i != len(graph.keyframes):
                    raise ValueError("Map IDs must be contiguous")
                features = Features(arrays[f"k{i}_pixels"],arrays[f"k{i}_descriptors"],arrays[f"k{i}_points"])
                graph.keyframes.append(Keyframe(i,k["timestamp"],np.array(k["pose"]),features,
                                               arrays[f"k{i}_cloud"],arrays[f"k{i}_colors"]))
        graph.edges = [Edge(e["a"],e["b"],np.array(e["relative"]),e["loop"]) for e in data["edges"]]
        world = cls(graph)
        for item in data["objects"]:
            if item["dynamic"]:
                continue
            # Stored session timestamps are not comparable to a new recording.
            observations = [Observation(o["keyframe"],np.array(o["point"]),-1e6,o["confidence"])
                            for o in item["observations"]]
            world.objects.append(ObjectNode(item["id"],item["label"],False,item["verified_exit"],observations))
        world.next_id = max([o.id for o in world.objects],default=0)+1
        return world
