# dev/general_2 (was `set2`)

**Dev set: tune on it freely.** 15 photos, 17 questions, written Oct 2026.

Ramp, glass office doors, bus stop and boarding a bus, mall, people by a bus, park bench,
car trunk, NO PARKING sign, pier over water, cluttered bedroom floor, elevator, train
platform, sidewalk vendor.

**Photos:** example images shipped with open-source projects on GitHub. They're used for
testing only, not redistributed. The URLs are in `scripts/get_test_sets.py`.
- **ICDAR 2015 via argman/EAST:** these have thin text-detection boxes drawn on, so those
  five photos are asked about the scene, not the text.
- **ICDAR 2015 via open-mmlab/mmocr.**
- **Demo images** from ultralytics, open-mmlab mmocr and mmdetection,
  facebookresearch/segment-anything, haotian-liu/LLaVA, the QwenLM/Qwen2.5-VL cookbooks
  and LiheYoung/Depth-Anything.

    python scripts/get_test_sets.py general_2
    python -m apa_local test general_2
