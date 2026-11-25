# detector/hazards (was `hazards`)

**For detectors: stairs, doors, railings, curbs and poles,** which the standard YOLO can't
see. 213 photos, written and committed Nov 1 2026, before any detector or model saw them.

| In the photo | stairs | railing | pole | curb | door | none of these |
|---|---|---|---|---|---|---|
| Photos | 66 | 81 | 69 | 64 | 53 | 15 |

**Dev and test halves:** the `split` column is `dev` (106 photos) or `test` (107).
- Tune thresholds and prompts on `dev` only, then report on `test`. This is how
  `scripts/tune_open_vocab.py`, `tune_hazard_warnings.py` and `HAZARD_WARN` were made.
- `--split dev|test` runs one half.

**Columns:** the usual three, plus:
- `split`: `dev` or `test`, as above.
- `objects`: the hazard words visible, separated by `;` (empty if none).

**Rules used when writing `objects`:**
- Only things clearly visible and near or mid-distance, not tiny far-off ones.
- `pole`: street-lamp posts, sign and traffic-light poles, utility poles, and upright posts
  and bollards. Round stone-ball bollards are not poles.
- `railing`: handrails, balustrades, and fences along a path, ramp, bridge or wall top.
- `curb`: a raised edge between road and sidewalk, including curb ramps.
- `door`: any door, including glass, revolving and open doors, gates in a doorway, and a
  train door.

**Not vest-camera photos.** Many are taken from a standing person's eye level, but some are
architecture shots. Treat results as "can the detector see these things at all", not as
vest accuracy.

**Photos:** real photos from Wikimedia Commons, found by searching for each hazard and for
plain scenes (park paths, corridors, crowds). All are free (CC0, CC BY, CC BY-SA, public
domain); `sources.csv` gives the URL, license and author of each.

    python scripts/get_test_sets.py hazards
    python scripts/time_detector.py models/yoloe-11s-hazards.onnx --hazards --split test
    python -m apa_local test hazards --split test --clock "2026-11-01 15:00"
