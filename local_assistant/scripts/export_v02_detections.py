"""Save what V0.2's detector (YOLO-World + Depth Anything) finds on each test photo, so the
assistant can be tested with V0.2's boxes instead of its own:

    # on the Jetson, in V0.2's environment (V0.1/.venv), from local_assistant/:
    YOLO_OFFLINE=1 HF_HUB_OFFLINE=1 python scripts/export_v02_detections.py general_1 general_2 general_3
    # then, in the assistant's environment:
    python -m apa_local test general_1 --detections data/v02_detections/general_1 --clock "2026-10-31 15:00"

Uses V0.2's own code and V0.2/config.yaml (model, classes, thresholds, depth settings), and
writes one file per photo, data/v02_detections/<set as typed>/<photo>.json, in the format V0.2 shares
on the vest (apa_local/detection_share.py), with each box's distance in metres from depth.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # local_assistant/
REPO = HERE.parent
V02 = REPO / "V0.2"
sys.path[:0] = [str(V02), str(REPO)]
sys.path.append(str(HERE))

import cv2  # noqa: E402
import yaml  # noqa: E402
from shared.depth_estimate import DepthEstimator  # noqa: E402
from src.detector import YoloDetector  # noqa: E402  (V0.2's re-export of V0.1's detector)
from apa_local.test_sets import set_folder  # noqa: E402


def main() -> None:
    sets = [a for a in sys.argv[1:] if not a.startswith("-")] or ["general_1", "general_2", "general_3"]
    cfg = yaml.safe_load((V02 / "config.yaml").read_text())
    m, d = cfg["model"], cfg["depth"]
    world = (REPO / "V0.1" / "models" / Path(m["world_model"]).name).resolve()
    detector = YoloDetector(
        engine_path="", fallback_path=str(world), image_size=int(m["image_size"]),
        conf_threshold=float(m["conf_threshold"]), iou_threshold=float(m["iou_threshold"]),
        device="cuda", backend="world", classes=m.get("classes"), model_path_override=str(world))
    depth = DepthEstimator(model_name=d["model"], device="cuda", image_size=int(d["image_size"]),
                           box_percentile=float(d["box_percentile"]),
                           frame_percentile=float(d["frame_percentile"]))
    for name in sets:
        out = HERE / "data" / "v02_detections" / name
        out.mkdir(parents=True, exist_ok=True)
        photos = sorted(set_folder(name).glob("*.jpg"))
        for photo in photos:
            frame = cv2.imread(str(photo))
            dets = detector.detect(frame)["detections"]
            meters = depth.estimate(frame, dets)["per_detection_meters"] if dets else []
            items = []
            for det, dist in zip(dets, meters or [None] * len(dets)):
                item = det.as_dict()
                if dist is not None:
                    item["distance_m"] = round(float(dist), 2)
                items.append(item)
            payload = {"time": time.time(), "width": frame.shape[1], "height": frame.shape[0],
                       "detections": items}
            (out / f"{photo.stem}.json").write_text(json.dumps(payload))
        print(f"{name}: {len(photos)} photos -> {out}")


if __name__ == "__main__":
    main()
