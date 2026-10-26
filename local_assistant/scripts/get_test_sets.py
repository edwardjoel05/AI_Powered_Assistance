"""Download the test photos for test_sets/set1 and test_sets/set2, at most 1280 px wide.

    python scripts/get_test_sets.py              # both sets
    python scripts/get_test_sets.py set2         # one set
    python scripts/get_test_sets.py --force      # download again

All are example images that public GitHub projects ship with their code (sources in
test_sets/README.md), so this works on the Jetson too. The photos aren't committed to our
repo; each set's questions.csv is.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

RAW = "https://raw.githubusercontent.com/"
ICDAR = RAW + "open-mmlab/mmocr/main/tests/data/det_toy_dataset/imgs/test/"  # ICDAR 2015, head-worn camera
EAST = RAW + "argman/EAST/master/demo_images/"  # ICDAR 2015 too, with text boxes drawn on
QWEN = RAW + "QwenLM/Qwen2.5-VL/main/cookbooks/assets/"
DA1 = RAW + "LiheYoung/Depth-Anything/main/assets/examples/"
DA2 = RAW + "DepthAnything/Depth-Anything-V2/main/assets/examples/"
SETS = {
    "set1": {
        "01_hallway_glass_doors.jpg": ICDAR + "img_2.jpg",
        "02_subway_platform_doors.jpg": ICDAR + "img_10.jpg",
        "03_station_walkway.jpg": ICDAR + "img_9.jpg",
        "04_busy_concourse.jpg": ICDAR + "img_7.jpg",
        "05_train_doors.jpg": ICDAR + "img_6.jpg",
        "06_classroom_chairs.jpg": RAW + "open-mmlab/mmsegmentation/main/demo/classroom__rgb_00283.jpg",
        "07_office_chairs.jpg": QWEN + "spatial_understanding/office.jpg",
        "08_staircase.jpg": DA2 + "demo15.jpg",
        "09_room_glass_door.jpg": DA2 + "demo10.jpg",
        "10_street_bus.jpg": DA2 + "demo01.jpg",
        "11_road_sidewalk.jpg": QWEN + "spatial_understanding/autonomous_driving.jpg",
        "12_pub_sign.jpg": QWEN + "qwenagent/hopinn.jpg",
        "13_blue_plaque.jpg": RAW + "open-mmlab/mmocr/main/demo/demo_text_det.jpg",
        "14_receipt.jpg": QWEN + "ocr/ocr_example2.jpg",
        "15_bridge_walkway.jpg": DA2 + "demo06.jpg",
    },
    "set2": {
        "01_ramp_walkway.jpg": EAST + "img_10.jpg",
        "02_glass_office_doors.jpg": EAST + "img_14.jpg",
        "03_bus_stop.jpg": EAST + "img_2.jpg",
        "04_bus_boarding.jpg": EAST + "img_26.jpg",
        "05_mall_corridor.jpg": EAST + "img_75.jpg",
        "06_bus_and_people.jpg": RAW + "ultralytics/ultralytics/main/ultralytics/assets/bus.jpg",
        "07_mall_person_ahead.jpg": RAW + "open-mmlab/mmocr/main/demo/demo_text_ocr.jpg",
        "08_park_bench.jpg": RAW + "open-mmlab/mmdetection/main/demo/demo.jpg",
        "09_car_trunk_groceries.jpg": RAW + "facebookresearch/segment-anything/main/notebooks/images/groceries.jpg",
        "10_no_parking_sign.jpg": QWEN + "ocr/ocr_example6.jpg",
        "11_pier_over_water.jpg": RAW + "haotian-liu/LLaVA/main/llava/serve/examples/waterview.jpg",
        "12_bedroom_floor.jpg": QWEN + "spatial_understanding/spatio_case2_aff.png",
        "13_elevator.jpg": ICDAR + "img_1.jpg",
        "14_train_platform.jpg": ICDAR + "img_5.jpg",
        "15_sidewalk_vendor.jpg": DA1 + "demo3.png",
    },
}
WIDTH = 1280


def download_set(name: str, force: bool) -> None:
    out = Path(__file__).resolve().parents[1] / "test_sets" / name
    out.mkdir(parents=True, exist_ok=True)
    for photo, url in SETS[name].items():
        dest = out / photo
        if dest.exists() and not force:
            continue
        try:
            data = urllib.request.urlopen(url, timeout=30).read()
        except OSError as e:
            sys.exit(f"couldn't download {url}: {e}")
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        if w > WIDTH:  # keep the shape, average pixels
            img = cv2.resize(img, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"saved {name}/{photo}")
    print(f"{name}: {len(SETS[name])} photos in {out}")


def main() -> None:
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SETS)
    for n in names:
        if n not in SETS:
            sys.exit(f"unknown set {n!r}; choose from {', '.join(SETS)}")
        download_set(n, "--force" in sys.argv)


if __name__ == "__main__":
    main()
