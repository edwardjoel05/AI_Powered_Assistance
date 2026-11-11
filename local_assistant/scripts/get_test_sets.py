"""Download the test photos into test_sets/, at most 1280 px wide.

    python scripts/get_test_sets.py                   # every set
    python scripts/get_test_sets.py dev/general_2     # one set (general_2 or old name set2 work too)
    python scripts/get_test_sets.py --force           # download again

dev/general_1-3 are example images that public GitHub projects ship with their code (sources in
each folder's README.md). test/heldout_nov9 and detector/hazards come from Wikimedia Commons;
their URLs, licenses and authors are in each folder's sources.csv. The photos aren't committed
to our repo; each set's questions.csv is.
"""

from __future__ import annotations

import csv
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apa_local.test_sets import ROOT as TEST_SETS, set_name  # noqa: E402

RAW = "https://raw.githubusercontent.com/"
ICDAR = RAW + "open-mmlab/mmocr/main/tests/data/det_toy_dataset/imgs/test/"  # ICDAR 2015, head-worn camera
EAST = RAW + "argman/EAST/master/demo_images/"  # ICDAR 2015 too, with text boxes drawn on
QWEN = RAW + "QwenLM/Qwen2.5-VL/main/cookbooks/assets/"
DA1 = RAW + "LiheYoung/Depth-Anything/main/assets/examples/"
DA2 = RAW + "DepthAnything/Depth-Anything-V2/main/assets/examples/"
JI = RAW + "dusty-nv/jetson-inference/master/data/images/"  # NVIDIA's Jetson test photos
SETS = {
    "dev/general_1": {  # was set1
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
    "dev/general_2": {  # was set2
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
    # Was "unseen", held out until Oct 31 2026 (dev/general_3/README.md). 01-15 written Oct 29
    # 2026 and 16-74 on Oct 31 2026, each before any model saw them. ("url", 0.72) keeps only the top
    # fraction of the photo; ("url", (left, top, right, bottom)) crops to that box (fractions).
    "dev/general_3": {  # was unseen
        "01_boardwalk_path.jpg": RAW + "THUDM/CogVLM/main/openai_demo/demo.jpg",
        "02_people_walking_toward.jpg": RAW + "pytorch/vision/main/gallery/assets/FudanPed00054.png",
        "03_highway.jpg": RAW + "IDEA-Research/Grounded-Segment-Anything/main/assets/car/frame_0001.png",
        "04_seafront_street_car.jpg": RAW + "nianticlabs/monodepth2/master/assets/test_image.jpg",
        "05_parked_classic_cars.jpg": RAW + "facebookresearch/sam2/main/notebooks/images/cars.jpg",
        "06_skateboarder_ahead.jpg": RAW + "pytorch/vision/main/gallery/assets/person1.jpg",
        "07_living_room.jpg": RAW + "IDEA-Research/Grounded-Segment-Anything/main/assets/demo9.jpg",
        "08_colorful_stools.jpg": RAW + "IDEA-Research/Grounded-Segment-Anything/main/assets/demo3.jpg",
        "09_lobby_reception.jpg": ICDAR + "img_3.jpg",
        "10_sidewalk_bikes_dusk.jpg": DA2 + "demo16.jpg",
        "11_market_and_speed_signs.jpg": (RAW + "JaidedAI/EasyOCR/master/examples/example3.png", 0.72),
        "12_boarding_pass.jpg": RAW + "PaddlePaddle/PaddleOCR/main/deploy/ios_demo/PaddleOCRDemo/Resources/SampleImages/general_ocr_002.jpg",
        "13_restaurant_receipt.jpg": RAW + "open-mmlab/mmocr/main/demo/demo_kie.jpeg",
        "14_drink_bottle.jpg": QWEN + "ocr/ocr_example1.jpg",
        "15_parked_pickup_truck.jpg": RAW + "facebookresearch/segment-anything/main/notebooks/images/truck.jpg",
        "16_crossing_pedestrians.jpg": JI + "city_1.jpg",
        "17_roadworks_crossing.jpg": JI + "city_4.jpg",
        "18_roadworks_barriers_bus.jpg": JI + "city_5.jpg",
        "19_bus_lane.jpg": JI + "city_0.jpg",
        "20_residential_street.jpg": JI + "city_3.jpg",
        "21_street_cyclists.jpg": RAW + "open-mmlab/mmsegmentation/main/demo/demo.png",
        "22_people_crossing_toward.jpg": JI + "peds_0.jpg",
        "23_man_by_car.jpg": JI + "peds_1.jpg",
        "24_street_parked_cars.jpg": RAW + "hustvl/YOLOP/main/inference/images/0ace96c3-48481887.jpg",
        "25_snowy_street.jpg": RAW + "hustvl/YOLOP/main/inference/images/7dd9ef45-f197db95.jpg",
        "26_road_tram_tracks.jpg": RAW + "YvanYin/Metric3D/main/data/kitti_demo/rgb/0000000050.png",
        "27_parking_driveway.jpg": RAW + "IDEA-Research/Grounded-Segment-Anything/main/assets/n015-2018-08-02-17-16-37+0800__CAM_BACK_LEFT__1533201470447423.jpg",
        "28_neon_street.jpg": RAW + "OpenBMB/MiniCPM-V/main/assets/hk_OCR.jpg",
        "29_motorcycle_sidewalk.jpg": JI + "object_6.jpg",
        "30_trail_fork.jpg": JI + "trail_3.jpg",
        "31_trail_bench.jpg": JI + "trail_4.jpg",
        "32_trail_rocks.jpg": JI + "trail_0.jpg",
        "33_mountain_path_lake.jpg": RAW + "xinyu1205/recognize-anything/main/images/1641173_2291260800.jpg",
        "34_hikers_stream.jpg": JI + "humans_2.jpg",
        "35_fountain_edge.jpg": JI + "humans_9.jpg",
        "36_dog_on_path.jpg": RAW + "pytorch/vision/main/gallery/assets/dog1.jpg",
        "37_dog_lying.jpg": RAW + "pytorch/vision/main/gallery/assets/dog2.jpg",
        "38_dog_on_bench.jpg": RAW + "IDEA-Research/Grounded-Segment-Anything/main/assets/inpaint_demo.jpg",
        "39_child_on_slide.jpg": RAW + "apple/ml-depth-pro/main/data/example.jpg",
        "40_trail_fork_dark.jpg": JI + "trail_6.jpg",
        "41_long_hallway.jpg": JI + "room_3.jpg",
        "42_hotel_room.jpg": JI + "room_0.jpg",
        "43_sofa.jpg": JI + "room_1.jpg",
        "44_lounge_chairs.jpg": JI + "room_2.jpg",
        "45_table_laptop.jpg": JI + "room_4.jpg",
        "46_bedroom.jpg": JI + "room_5.jpg",
        "47_office_chairs.jpg": JI + "room_7.jpg",
        "48_rows_of_chairs.jpg": JI + "room_8.jpg",
        "49_computer_desk.jpg": JI + "desk.jpg",
        "50_office_lounge.jpg": QWEN + "spatial_understanding/lounge.jpg",
        "51_room_tv_desk.jpg": QWEN + "spatial_understanding/spatio_case1.jpg",
        "52_guitar_room.jpg": QWEN + "spatial_understanding/spatio_case2_aff2.png",
        "53_living_room_sofas.jpg": RAW + "lpiccinelli-eth/UniDepth/main/assets/demo/rgb.png",
        "54_basement_storage.jpg": RAW + "YvanYin/Metric3D/main/data/nyu_demo/rgb/rgb_00000.jpg",
        "55_basement_workshop.jpg": RAW + "YvanYin/Metric3D/main/data/nyu_demo/rgb/rgb_00050.jpg",
        "56_bedroom_desk.jpg": RAW + "lllyasviel/ControlNet/main/test_imgs/room.png",
        "57_wall_dispenser.jpg": ICDAR + "img_4.jpg",
        "58_train_window.jpg": ICDAR + "img_8.jpg",
        "59_airport_travellers.jpg": JI + "peds_3.jpg",
        "60_bread_shelves.jpg": RAW + "LiheYoung/Depth-Anything/main/assets/examples/demo16.png",
        "61_modern_house.jpg": RAW + "LiheYoung/Depth-Anything/main/assets/examples/demo11.png",
        "62_house_front_steps.jpg": RAW + "lllyasviel/ControlNet/main/test_imgs/building2.png",
        "63_esplanade_sign.jpg": (RAW + "argman/EAST/master/demo_images/web-demo.png", (0.045, 0.105, 0.972, 0.958)),
        "64_street_sign_chinese.jpg": RAW + "JaidedAI/EasyOCR/master/examples/chinese.jpg",
        "65_signpost_paris.jpg": RAW + "JaidedAI/EasyOCR/master/examples/french.jpg",
        "66_no_litter_sign.jpg": RAW + "JaidedAI/EasyOCR/master/examples/japanese.jpg",
        "67_road_sign_korean.jpg": RAW + "JaidedAI/EasyOCR/master/examples/korean.png",
        "68_road_sign_thai.jpg": RAW + "JaidedAI/EasyOCR/master/examples/thai.jpg",
        "69_health_poster.jpg": RAW + "JaidedAI/EasyOCR/master/examples/english.png",
        "70_receipt_long.jpg": QWEN + "ocr/ocr_example3.jpg",
        "71_bus_ticket.jpg": QWEN + "ocr/ocr_example4.jpg",
        "72_candy_wrapper.jpg": QWEN + "ocr/ocr_example5.jpg",
        "73_star_sign.jpg": RAW + "open-mmlab/mmocr/main/demo/demo_text_recog.jpg",
        "74_dinner_table.jpg": QWEN + "spatial_understanding/dining_table.png",
    },
}
WIDTH = 1280


# Wikimedia refuses requests without a User-Agent that says who is asking.
HEADERS = {"User-Agent": "APA-local-assistant-test-sets/1.0 (Villanova student project)"}
# Sets listed in their own sources.csv (photo_file,url,...) instead of SETS above.
for _name in ("test/heldout_nov9", "detector/hazards"):
    SETS[_name] = {r["photo_file"]: r["url"]
                   for r in csv.DictReader(open(TEST_SETS / _name / "sources.csv"))}


def fetch(url: str) -> bytes:
    """Download, waiting and retrying when the server says "too many requests" (Wikimedia)."""
    for wait in (5, 15, 45, None):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30).read()
            time.sleep(0.3)  # stay polite: about 3 photos a second at most
            return data
        except urllib.error.HTTPError as e:
            if e.code != 429 or wait is None:
                sys.exit(f"couldn't download {url}: {e}")
            time.sleep(wait)
        except OSError as e:
            sys.exit(f"couldn't download {url}: {e}")
    raise AssertionError("unreachable")


def download_set(name: str, force: bool) -> None:
    out = TEST_SETS / name
    out.mkdir(parents=True, exist_ok=True)
    for photo, source in SETS[name].items():
        url, crop = source if isinstance(source, tuple) else (source, None)
        dest = out / photo
        if dest.exists() and not force:
            continue
        data = fetch(url)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if isinstance(crop, float):  # e.g. drop the OCR results printed under a sample photo
            img = img[: int(img.shape[0] * crop)]
        elif crop:  # (left, top, right, bottom) as fractions, e.g. a photo inside a screenshot
            ch, cw = img.shape[:2]
            x0, y0, x1, y1 = crop
            img = img[int(ch * y0):int(ch * y1), int(cw * x0):int(cw * x1)]
        h, w = img.shape[:2]
        if w > WIDTH:  # keep the shape, average pixels
            img = cv2.resize(img, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"saved {name}/{photo}")
    print(f"{name}: {len(SETS[name])} photos in {out}")


def main() -> None:
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SETS)
    for n in map(set_name, names):
        if n not in SETS:
            sys.exit(f"unknown set {n!r}; choose from {', '.join(SETS)}")
        download_set(n, "--force" in sys.argv)


if __name__ == "__main__":
    main()
