"""Run V0.2 unchanged, but share its detections with the assistant (RESULTS section 29).

V0.2 is Anthony's code and isn't edited from this branch. This wraps its detector from the
outside with the 3 lines from apa_local/detection_share.py, so the "assistant reads V0.2's
hazard boxes" setup can be measured before An adopts it. Run in V0.2's environment:

    cd ~/AI_Powered_Assistance/V0.2
    YOLO_OFFLINE=1 HF_HUB_OFFLINE=1 ../V0.1/.venv/bin/python \\
        ../local_assistant/scripts/run_v02_with_sharing.py --tuned-vocab \\
        --source photo.jpg --no-display --tts-backend log

--tuned-vocab  use vocab/v02-model-classes.yaml (the assistant's tuned words) instead of V0.2's
               own class list, through V0.2's --config option with a copy written to
               local_assistant/data/ (V0.2/config.yaml itself is not changed).
Other arguments go to V0.2's main.py.
"""

import sys
from pathlib import Path

import yaml

LA = Path(__file__).resolve().parents[1]
REPO = LA.parent
V02 = REPO / "V0.2"
sys.path[:0] = [str(V02), str(REPO), str(LA)]

from apa_local.detection_share import DetectionSharer  # noqa: E402
import src.main as v02  # noqa: E402  (V0.2's entry point, imported, not modified)


def main() -> int:
    args = sys.argv[1:]
    if "--tuned-vocab" in args:
        args.remove("--tuned-vocab")
        cfg = yaml.safe_load((V02 / "config.yaml").read_text())
        cfg["model"].update(yaml.safe_load((LA / "vocab" / "v02-model-classes.yaml").read_text())["model"])
        out = LA / "data" / "v02-config-tuned.yaml"
        out.parent.mkdir(exist_ok=True)
        out.write_text(yaml.safe_dump(cfg, sort_keys=False))
        args = ["--config", str(out)] + args

    sharer = DetectionSharer()
    original = v02.YoloDetector.detect

    def detect_and_share(self, frame):
        result = original(self, frame)
        sharer.offer(result.get("detections"), frame.shape[1], frame.shape[0])  # no depth
        return result

    v02.YoloDetector.detect = detect_and_share
    return v02.run_loop(v02.build_parser().parse_args(args))


if __name__ == "__main__":
    raise SystemExit(main())
