"""Convert a YOLO detector to ONNX so the Jetson can run it with OpenCV (no PyTorch).

Run on a Mac that has `pip install -r requirements-detector.txt` done (weights download on
first use, so it needs internet; the Jetson then only needs the .onnx file):

    python scripts/export_detector.py                 # models/yolo11s.onnx (~38 MB)
    python scripts/export_detector.py yolo26s         # models/yolo26s.onnx, same (1, 84, 8400) output
    python scripts/export_detector.py yolo26s --e2e   # models/yolo26s-e2e.onnx, NMS-free (1, 300, 6)
    python scripts/export_detector.py --yoloe         # models/yoloe-11s-hazards.onnx: open-vocabulary,
                                                      # only the HAZARD_WORDS below
    python scripts/export_detector.py --yoloe yoloe-11l-seg      # the large YOLOE
    python scripts/export_detector.py --world         # models/yolov8s-worldv2-hazards.onnx (V0.2's
                                                      # YOLO-World, same words, for comparison)

A model with its own class list (YOLOE) gets a `<name>.names.txt` next to it, one class per
line; OnnxDetector reads it automatically.

Then copy to the Jetson and set `detection.source: onnx` in config.yaml there:

    scp models/yolo11s.onnx ted@192.168.55.1:~/AI_Powered_Assistance/local_assistant/models/
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apa_local.detections import HAZARD_WORDS  # noqa: E402

MODELS = Path(__file__).resolve().parents[1] / "models"


def export(model, out: Path, **kw) -> None:
    # nms=False is what ultralytics calls the NMS-free (end-to-end) output; nms=None (default
    # for ONNX) keeps the classic (1, 4 + classes, 8400) layout our reader has always used.
    # Ultralytics always writes <weights>.onnx, so an existing file of that name is set aside
    # first (else exporting yolo26s-e2e would overwrite yolo26s.onnx).
    default = Path(model.ckpt_path).with_suffix(".onnx")
    aside = default.with_suffix(".onnx.keep") if default.resolve() != out.resolve() and default.exists() else None
    if aside:
        default.rename(aside)
    try:
        made = Path(model.export(format="onnx", imgsz=640, opset=12, simplify=False, **kw))
        if made.resolve() != out.resolve():
            shutil.move(made, out)
    finally:
        if aside:
            aside.rename(default)
    print(f"ONNX model ready: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", default="yolo11s", help="yolo11s, yolo26s, ... (default yolo11s)")
    p.add_argument("--e2e", action="store_true", help="NMS-free output (YOLO26): <model>-e2e.onnx")
    p.add_argument("--yoloe", nargs="?", const="yoloe-11s-seg", metavar="WEIGHTS",
                   help="open-vocabulary YOLOE with HAZARD_WORDS baked in (default yoloe-11s-seg)")
    p.add_argument("--world", nargs="?", const="yolov8s-worldv2", metavar="WEIGHTS",
                   help="YOLO-World with HAZARD_WORDS baked in (default yolov8s-worldv2)")
    a = p.parse_args()
    MODELS.mkdir(exist_ok=True)

    if a.world:
        import os

        from ultralytics import YOLOWorld
        os.chdir(MODELS)  # its CLIP text encoder downloads here
        weights = a.world.removesuffix(".pt")
        model = YOLOWorld(str(MODELS / f"{weights}.pt"))
        model.set_classes(HAZARD_WORDS)
        export(model, MODELS / f"{weights}-hazards.onnx")
        (MODELS / f"{weights}-hazards.names.txt").write_text("\n".join(HAZARD_WORDS) + "\n")
        return

    if a.yoloe:
        import os

        from ultralytics import YOLOE
        os.chdir(MODELS)  # the text encoder (mobileclip_blt.ts) downloads to / is read from here
        weights = a.yoloe.removesuffix(".pt")
        model = YOLOE(str(MODELS / f"{weights}.pt"))
        model.set_classes(HAZARD_WORDS, model.get_text_pe(HAZARD_WORDS))
        stem = weights.removesuffix("-seg") + "-hazards"
        export(model, MODELS / f"{stem}.onnx")
        (MODELS / f"{stem}.names.txt").write_text("\n".join(HAZARD_WORDS) + "\n")
        return

    from ultralytics import YOLO
    model = YOLO(str(MODELS / f"{a.model}.pt"))
    if a.e2e:
        export(model, MODELS / f"{a.model}-e2e.onnx", nms=False)
    else:
        export(model, MODELS / f"{a.model}.onnx")


if __name__ == "__main__":
    main()
