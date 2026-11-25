# dev/general_1 (was `set1`)

**Dev set: tune on it freely.** 15 photos, 18 questions, written Oct 2026.

Hallway exit, subway platform and train, busy station, classroom and office chairs,
staircase, glass door, street with a bus, road lane, pub sign, plaque, receipt, bridge.

**Photos:** example images shipped with open-source projects on GitHub. They're used for
testing only, not redistributed. The URLs are in `scripts/get_test_sets.py`.
- **ICDAR 2015** (via open-mmlab/mmocr): shot with a head-worn camera, so they look like
  what the vest sees.
- **NYU Depth** classroom (open-mmlab/mmsegmentation).
- **QwenLM/Qwen2.5-VL** cookbooks.
- **DepthAnything/Depth-Anything-V2**.

    python scripts/get_test_sets.py general_1
    python -m apa_local test general_1
