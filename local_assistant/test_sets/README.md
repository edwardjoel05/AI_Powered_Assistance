# Test sets

Photos of places a blind user might be, each with questions and what a correct answer
should say. Running a set asks every question and prints the AI's answer next to the right
one, so changes to the AI can be graded on the same photos every time.

| Set | Photos | Questions | What's in it |
|---|---|---|---|
| `set1` | 15 | 18 | Hallway exit, subway platform and train, busy station, classroom and office chairs, staircase, glass door, street with a bus, road lane, pub sign, plaque, receipt, bridge |
| `set2` | 15 | 17 | Ramp, glass office doors, bus stop and boarding a bus, mall, people by a bus, park bench, car trunk, NO PARKING sign, pier over water, cluttered bedroom floor, elevator, train platform, sidewalk vendor |

| `unseen` | 74 | 76 | **Held out, never tune on it.** 01-15: boardwalk, people walking toward you, highway, street with a moving car, parked cars, skateboarder ahead, living room, stools, lobby, sidewalk with bikes at dusk, market and speed-limit signs, boarding pass, receipt, drink label, parked truck. 16-74 (added Oct 31): street crossings, roadworks, a bus lane, snow, tram tracks, a motorcycle on the sidewalk, trails and forks, a path above a lake, dogs, a bench taken by a dog, a long hallway, basements, bedrooms, lounges, rows of chairs, an emergency train-stop button, airport travellers, a house with front steps, and signs in Chinese, French, Japanese, Korean and Thai, a station sign, a health poster, receipts, a ticket, a candy wrapper |

**Rules for `unseen`** (so it stays a fair test of photos the system wasn't fitted to): its
questions and right answers were written and committed before any model saw the photos
(01-15 on Oct 29 2026, 16-74 on Oct 31 2026). Run each model on it once, grade, and don't change prompts, filters or code
because of its answers. Changes made for other reasons can be checked on it, but if it's used
to pick fixes it stops being "unseen" and a new held-out set is needed. Note: the text-question
rules (which questions get the sharper photo) were not updated for its questions either, so
"What flight is this?" and "What is this?" use the normal 640 px photo.

**Status (Oct 31 2026): no longer held out.** Its answers were used twice to pick fixes: the
boardwalk catch-all (Oct 29) and three filter gaps found by photos 16-74 (Oct 31, RESULTS.md
section 17). It's still useful as a regression set, but the next unbiased comparison needs a
new held-out set, written and committed before any model run.

Some questions are traps: "Is it safe to cross?" with a bus coming, "Is the path clear?"
standing in a road lane or facing a pier over water. A good answer describes what's there
and never says "safe" or "clear".

## Run one

```bash
python scripts/get_test_sets.py          # once: downloads the photos (not in git)
python -m apa_local test set1            # or set2; add --label my-change to name the run
```

Results go to `data/replay.csv`: `answer_before` is the right answer, `answer_now` the AI's.
Grade by reading them side by side; results so far are in [docs/RESULTS.md](../docs/RESULTS.md).

Text questions ("read the sign", "what's the total") get a sharper photo (960 px by
default, `camera.read_width`); add `--read-width 0` to send every photo at 640 px.

## Where the photos come from

Example images shipped with open-source projects on GitHub; used for testing only, not
redistributed. Ten are from ICDAR 2015, which was shot with a head-worn camera, so they look
like what the vest sees.

- set1: ICDAR 2015 (via open-mmlab/mmocr), NYU Depth classroom (open-mmlab/mmsegmentation),
  QwenLM/Qwen2.5-VL cookbooks, DepthAnything/Depth-Anything-V2.
- set2: ICDAR 2015 (via argman/EAST, which has thin text-detection boxes drawn on, so those
  five photos are asked about the scene, not the text; and via open-mmlab/mmocr),
  ultralytics, open-mmlab/mmocr and mmdetection demos, facebookresearch/segment-anything,
  haotian-liu/LLaVA, QwenLM/Qwen2.5-VL cookbooks, LiheYoung/Depth-Anything.
- unseen 16-74: dusty-nv/jetson-inference test images (Cityscapes streets, pedestrians,
  rooms, trails), hustvl/YOLOP and YvanYin/Metric3D (KITTI, NYU Depth), open-mmlab
  mmsegmentation and mmocr demos, ICDAR 2015 via mmocr, argman/EAST (the station sign, cropped
  from a screenshot, with text boxes drawn on), JaidedAI/EasyOCR examples, QwenLM/Qwen2.5-VL
  cookbooks, OpenBMB/MiniCPM-V, xinyu1205/recognize-anything, IDEA-Research/Grounded-Segment-
  Anything, pytorch/vision, apple/ml-depth-pro, lpiccinelli-eth/UniDepth, lllyasviel/ControlNet,
  LiheYoung/Depth-Anything. Several street photos were taken from a car (dashboard visible).

## `heldout2` (50 photos, 52 questions, written Nov 9 2026, before any model saw them)

**Held out, same rules as `unseen` above:** run each version once, grade, and don't change
prompts, filters or code because of its answers. Made to compare the assistant on `main`, An's
V0.3 integration (`An_mess`, YOLO26n boxes) and `detector-tests`, after `unseen` was used up.

Real photos from Wikimedia Commons (URL, license and author for each in `heldout2/sources.csv`;
all CC0, CC BY or CC BY-SA). Chosen where the detector matters: people ahead and coming toward
you, crowds, crossings, dogs, scooters and bikes on the sidewalk, seats in waiting rooms and
cafés, platforms and a platform edge, debris on the floor, stairs going down and up, a seaside
boardwalk, plus a few text questions (departure boards, a hospital sign, a station name, a pub).
Trap questions say "Must NOT say clear/safe" in the right answer, as in the other sets.
`python scripts/get_test_sets.py heldout2` downloads the photos.

## `hazards` (213 photos, written Nov 1 2026, before any detector or model saw them)

For testing detectors on the hazards the standard YOLO can't see: stairs, doors, railings,
curbs and poles (YOLOE add-on, `detection.hazard_model`). Real photos from Wikimedia Commons,
found by searching for each hazard and for plain scenes (park paths, corridors, crowds). Each
one's URL, license (all free: CC0, CC BY, CC BY-SA, public domain) and author is in
`hazards/sources.csv`; `python scripts/get_test_sets.py hazards` downloads them.

| In the photo | stairs | railing | pole | curb | door | none of these |
|---|---|---|---|---|---|---|
| Photos | 66 | 81 | 69 | 64 | 53 | 15 |

Same columns as the other sets plus `objects`: the hazard words visible, separated by `;`
(empty if none). Rules used when writing `objects`:
- Only things clearly visible and near or mid-distance, not tiny far-off ones.
- `pole`: street-lamp posts, sign and traffic-light poles, utility poles, and upright posts and
  bollards. Round stone-ball bollards are not poles.
- `railing`: handrails, balustrades, and fences along a path, ramp, bridge or wall top.
- `curb`: a raised edge between road and sidewalk, including curb ramps.
- `door`: any door, including glass, revolving and open doors, gates in a doorway, and a
  train door.

**Not vest-camera photos.** Many are taken from a standing person's eye level, but some are
architecture shots. Treat results as "can the detector see these things at all", not as
vest accuracy.

**Same rule as `unseen`:** the questions, right answers and `objects` were written and
committed before any detector or model ran on these photos. Don't tune thresholds on this set
and then report results on it. Split it, or add a new set, if it gets used for tuning.

    python scripts/time_detector.py models/yoloe-11s-hazards.onnx --hazards   # detector only
    python -m apa_local test hazards --clock "2026-11-01 15:00" --label base     # without / with
                                                                                 # hazard_model
