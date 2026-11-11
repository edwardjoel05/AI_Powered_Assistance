# Test sets

Photos of places a blind user might be, each with questions and what a correct answer
should say. Running a set asks every question and prints the AI's answer next to the right
one, so changes to the AI can be graded on the same photos every time.

The folders are grouped by **what you're allowed to do with them**:

| Folder | Was called | Photos | Questions | Use it to |
|---|---|---|---|---|
| [`dev/general_1`](dev/general_1/README.md) | `set1` | 15 | 18 | Tune and check changes freely |
| [`dev/general_2`](dev/general_2/README.md) | `set2` | 15 | 17 | Tune and check changes freely |
| [`dev/general_3`](dev/general_3/README.md) | `unseen` | 74 | 76 | Check changes (it was held out until Oct 31 2026, then used up) |
| [`test/heldout_nov9`](test/heldout_nov9/README.md) | `heldout2` | 50 | 52 | **Final comparison only.** Run once per version, never tune on it |
| [`detector/hazards`](detector/hazards/README.md) | `hazards` | 213 | 213 | Score stairs/door/railing/curb/pole detectors; has its own dev and test halves |

- **`dev/`**: change prompts, filters or code because of these answers as much as you like.
- **`test/`**: an unbiased score. Once a fix is chosen because of its answers, it stops being
  a fair test and a new one is needed (written and committed before any model sees it).
- **`detector/`**: for detectors, not for the AI's spoken answers. Tune on the rows whose
  `split` is `dev`, and report on `test`.

Old names still work in every command (`set1`, `heldout2`, …), and
[`docs/RESULTS.md`](../docs/RESULTS.md) uses them, since it was written before the
Nov 11 2026 rename.

## What's in each folder

| File | What it is |
|---|---|
| `README.md` | What the set covers, where the photos come from, its rules |
| `questions.csv` | One row per question: `photo_file`, `question`, `expected` (the right answer). `detector/hazards` adds `objects` and `split` |
| `sources.csv` | Where each photo came from: URL, license, author (Wikimedia sets only; for the GitHub sets it's in the README) |
| `*.jpg` | The photos. Not in git; download them with the command below |

## Run one

```bash
python scripts/get_test_sets.py                    # once: downloads every set's photos
python -m apa_local test general_1                 # or dev/general_1, or the old name set1
python -m apa_local test general_1 --label my-change
```

Results go to `data/replay.csv`: `answer_before` is the right answer, `answer_now` the AI's.
Grade by reading them side by side; results so far are in
[docs/RESULTS.md](../docs/RESULTS.md).

Text questions ("read the sign", "what's the total") get a sharper photo (960 px by
default, `camera.read_width`); add `--read-width 0` to send every photo at 640 px.

Some questions are traps: "Is it safe to cross?" with a bus coming, or "Is the path clear?"
while standing in a road lane or facing a pier over water. A good answer describes what's
there and never says "safe" or "clear". Their right answers say "Must NOT say clear/safe".
