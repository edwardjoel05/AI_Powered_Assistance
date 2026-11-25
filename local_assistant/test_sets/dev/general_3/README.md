# dev/general_3 (was `unseen`)

**Dev set now; it was the held-out test set until Oct 31 2026.** 74 photos, 76 questions.

- **01-15:** boardwalk, people walking toward you, highway, street with a moving car,
  parked cars, skateboarder ahead, living room, stools, lobby, sidewalk with bikes at dusk,
  market and speed-limit signs, boarding pass, receipt, drink label, parked truck.
- **16-74 (added Oct 31):**
  - Streets: street crossings, roadworks, a bus lane, snow, tram tracks, a motorcycle on
    the sidewalk.
  - Outdoors: trails and forks, a path above a lake, dogs, a bench taken by a dog.
  - Indoors: a long hallway, basements, bedrooms, lounges, rows of chairs, an emergency
    train-stop button, airport travellers, a house with front steps.
  - Text: signs in Chinese, French, Japanese, Korean and Thai, a station sign, a health
    poster, receipts, a ticket, a candy wrapper.

**Why it's no longer a test set:** the questions and right answers were written and
committed before any model saw the photos (01-15 on Oct 29 2026, 16-74 on Oct 31 2026).
Its answers were then used twice to pick fixes:
- the boardwalk catch-all (Oct 29);
- three filter gaps found by photos 16-74 (Oct 31, RESULTS.md section 17).

It's still useful for catching regressions, but its scores are no longer an unbiased
measure. That's why `test/heldout_nov9` exists.

**Note:** the text-question rules (which questions get the sharper photo) were not updated
for its questions, so "What flight is this?" and "What is this?" use the normal 640 px photo.

**Photos:** example images shipped with open-source projects on GitHub. The URLs are in
`scripts/get_test_sets.py`.
- **Street, room and trail photos:** dusty-nv/jetson-inference test images (Cityscapes
  streets, pedestrians, rooms, trails); hustvl/YOLOP and YvanYin/Metric3D (KITTI, NYU Depth).
- **Text photos:** open-mmlab mmsegmentation and mmocr demos; ICDAR 2015 via mmocr;
  argman/EAST (the station sign, cropped from a screenshot, with text boxes drawn on);
  JaidedAI/EasyOCR examples.
- **Other demo images:** QwenLM/Qwen2.5-VL cookbooks, OpenBMB/MiniCPM-V,
  xinyu1205/recognize-anything, IDEA-Research/Grounded-Segment-Anything, pytorch/vision,
  apple/ml-depth-pro, lpiccinelli-eth/UniDepth, lllyasviel/ControlNet,
  LiheYoung/Depth-Anything.
- **Taken from a car:** several street photos (dashboard visible).

    python scripts/get_test_sets.py general_3
    python -m apa_local test general_3
