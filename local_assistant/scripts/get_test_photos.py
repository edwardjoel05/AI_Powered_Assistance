"""Download the 15 test photos listed in test_photos/questions.csv, at most 1280 px wide
(like the camera's full frame; `replay` shrinks them to 640 px except for text questions).

    python scripts/get_test_photos.py           # add --force to download again

All are example images that public GitHub projects ship with their code (sources below), so
this works on the Jetson too. The photos themselves aren't committed to our repo.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

RAW = "https://raw.githubusercontent.com/"
ICDAR = RAW + "open-mmlab/mmocr/main/tests/data/det_toy_dataset/imgs/test/"  # ICDAR 2015, wearable camera
QWEN = RAW + "QwenLM/Qwen2.5-VL/main/cookbooks/assets/"
DA2 = RAW + "DepthAnything/Depth-Anything-V2/main/assets/examples/"
PHOTOS = {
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
}
WIDTH = 1280


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "test_photos"
    out.mkdir(exist_ok=True)
    for name, url in PHOTOS.items():
        dest = out / name
        if dest.exists() and "--force" not in sys.argv:
            print(f"have  {name}")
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
        print(f"saved {name}")
    print(f"\n{len(PHOTOS)} photos in {out}")


if __name__ == "__main__":
    main()
