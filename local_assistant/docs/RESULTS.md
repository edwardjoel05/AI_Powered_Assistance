# Results

What we measured, newest summary first. Terms like *token* and *image reading* are in the
glossary in [REFERENCE.md](REFERENCE.md). To regenerate numbers from your own logs:
`python -m apa_local report`.

**Test set names:** this file uses the names from before Nov 11 2026. The folders are now
`set1` = `dev/general_1`, `set2` = `dev/general_2`, `unseen` = `dev/general_3`,
`heldout2` = `test/heldout_nov9`, `hazards` = `detector/hazards` (see
[test_sets/README.md](../test_sets/README.md)). The old names still work in commands.

## Where things stand (Oct 31 2026)

| Question | Answer |
|---|---|
| Which AI model? | **LFM3-VL-2B** (Liquid AI, Oct 2026, 4-bit) with the object detector, the default since Oct 31. On 76 held-out questions with identical code it was more accurate than Qwen3.5-2B (57 vs 47 fully right; section 17), faster with a new photo and smaller. Qwen3.5-2B, the earlier default, was slightly better on the two tuned sets (section 16). |
| How accurate? (Jetson, sets 1+2, 35 questions) | **Qwen: 30 fully right, 5 partly, 0 wrong** (section 13). **LFM3: 27 / 6 / 2** (section 16); both wrong answers are reading/direction mistakes, not safety claims. |
| On photos never tuned on? (unseen set, 76 questions, Jetson, identical code) | **LFM3 57 right / 15 partly / 4 wrong, Qwen 47 / 26 / 3** (section 17). Earlier 17-question version: LFM3 13 / 4 / 0, Qwen 8 / 9 / 0 (section 16). |
| Is it safe? | Sets 1, 2 and the first 17 unseen questions: no unsafe claim on the Jetson for either model. **The 59 new held-out photos found new gaps: Qwen 1 unsafe answer, LFM3 2** ("appears to be clear of", "a clear path ahead", "nothing directly in your path" with a dog ahead; section 17), fixed on `lfm3` the same day; that set is no longer held out. Safety questions always end with a fixed warning. |
| How fast? (Jetson, new photo each question) | First sentence typical / worst: **LFM3 1.36-1.39 s / 2.1-2.6 s**, Qwen 1.75-1.83 s / 3.2-3.8 s. With the photo read while you talk: Jetson **LFM3 0.87 s / 1.25 s, Qwen 0.82 s / 0.84 s** (about equal; section 18); Mac LFM3 0.44 s, Qwen 0.62 s. |
| Memory on the Jetson? | Qwen: 3.1 GB free after 76 questions. LFM3: 3.7 GB free after 76 questions, steady. **LFM3 together with V0.2: at least 2.0 GB free**; the assistant's first sentence then takes about 2.3 s instead of 1.4 s, and V0.2 slows to 5-7 frames per second (section 18). |
| Repeatable? | Not word for word: the prompt includes the current time, so a rerun minutes later rewords some answers (5 of 17 for Qwen; section 17). A 17-question score can move by about one. The Jetson's answers also differ from the Mac's, so the Jetson is graded on its own. |

Next: a new held-out set (the 76 unseen questions were used for the section 17 fixes),
then photos from the vest camera. V0.2's boxes made answers worse (section 19); the
assistant keeps its own detector for now.

---

Everything below is the history, oldest first.

## 1. Choosing the model (Mac)

All three models are 4-bit, run through llama.cpp, and were given the same webcam photo and
the same 5 questions. The photo shows Ted on a couch with a numbered #23 jersey, two race
bibs (1537 and 10329), photos and posters on the wall, and **no door in view**. The webcam
faced Ted, so "in front of me" and left/right don't match what the vest would see.

| Model | Made by | First sentence | Photo reading | Writing | Answers checked against the photo |
|---|---|---|---|---|---|
| Gemma 3 4B | Google | ~6.6 s | ~6.0 s | ~31 tok/s | Full sentences, but **invented a door** 5 ft to the left, called the cream wall "blue", misread the jersey name |
| SmolVLM2 2.2B | Hugging Face | ~2.6 s | ~2.4 s | ~65 tok/s | Mostly one-word answers ("no", "yes"); **invented a door**; saw the jersey 23 |
| **Qwen2.5-VL 3B** | Alibaba | **~2.6 s** | **~2.3 s** | ~40 tok/s | Plaid shirt, couch, #23 jersey all right; **read bib "10329" exactly**; correctly "no door visible"; one doubtful "a flag" |

**Chosen: Qwen2.5-VL-3B.** As fast as the smallest model, about 2.5x faster than Gemma, and
the only one that didn't make things up. For a device a blind user relies on, that matters most.

Earlier finding with Gemma: with **no photo**, the first version of the instructions let it
invent a scene ("a sidewalk ahead, a parked car about ten steps to your right"). No-camera
questions now get separate instructions that forbid describing surroundings.

## 2. Making answers fast (Mac, Qwen)

The photo was the slow part. Fix: take the photo when the button is **pressed** and let the AI
read it while the user is still talking. At release only the question is left (about 12
tokens instead of about 500).

| | Letting go of the button -> first word |
|---|---|
| Before (photo read after release) | 3.1-5.1 s |
| After (5 spoken questions) | 0.51, 0.75, 0.79, 1.02, 1.96 s (typical 0.79 s) |

Smaller photo (448 px wide instead of 640): photo reading dropped from ~2.4 s to ~1.8 s, but
the AI could no longer read text and called a couch a bed. Since the photo is now read during
speech, the saving doesn't matter, so 640 px stays.

Answers from that session, checked against the saved photos:

| Question | Answer | Right? |
|---|---|---|
| What do you see? (camera on Ted) | "Ted is sitting on a bed… a jersey with the number 23" | Mostly. Talked about Ted in the third person (fixed: it now says "you") |
| Describe the room | Bed with white comforter, dresser, closet with clothes, "Clear eyes, full hearts, can't lose", "Ted's Hoot Beer", lamp on the right | Yes. Poster text exact; "Hoot" for "Root". It gave 3 sentences past the 2-sentence limit (fixed) |
| How do I get out? | Door on the right side | Yes |
| How far is that door? (from the bed) | About 10 feet | Plausible |
| How far is the door now? (standing ~3 ft from it) | "Now approximately 10 feet" | **No.** It repeated its earlier answer. Fixed by no longer showing it its earlier answers |

## 3. On the Jetson

Ted's board: JetPack 6.2, 25W power mode, llama.cpp built from source for the Orin's GPU,
same Qwen model files. V0.2 was **not** running at the same time.

`python -m apa_local bench --image frame.jpg --runs 5 --compare-image --prewarm`:

| Test | First sentence (typical / worst) | Photo reading | Writing |
|---|---|---|---|
| New photo each question | 1.88 s / 3.68 s (the 3.68 was the first run) | 1.40 s (~575 tokens) | ~21 tok/s |
| **Photo read while the user talks** (what `run` does) | **0.61 s / 0.81 s** | 0.10 s (11-17 tokens) | ~19-21 tok/s |
| No photo | 0.93 s / 1.08 s | 0.22 s | ~21 tok/s |

From `tegrastats` while it ran:

| | |
|---|---|
| GPU busy while answering | 90-99% (so it really runs on the GPU) |
| Whole-board power | ~14-16 W answering, ~3.1 W idle |
| Temperature | 43-49 °C |
| Memory used, whole system, model loaded | ~5.0-5.1 GB of 7.6 GB (no desktop session), so ~2.5 GB free |

Memory is higher than measured on the Mac (~3.3 GB) because on the Jetson's GPU the model is
fully loaded into memory, plus NVIDIA's GPU software takes some.

Answers on the Jetson: read "jersey with the number 23, a sign with the number 1537, and a
poster with the number 10329" (all right). Without a photo it said the camera isn't
available, except once: **"The path ahead is clear."** That's the wrong thing to guess without
seeing (fixed: it's now told never to call anything clear or safe without a photo). "Can you
read any signs?" got "No, I can't read signs" despite readable bibs, so the "only read clear
text" rule may be too strict.

## 4. Same photos, Mac vs Jetson (`replay`)

The 9 questions asked on the Mac were asked again on the Jetson with the same saved photos
(each on its own, new photo each time, not read early): first sentence typical 2.07 s, worst
3.32 s; photo reading 1.39-1.40 s; ~21 tok/s; 14-16 W; ~5.0-5.1 GB.

The answers broadly matched the Mac's. It's the same model; wording varies a little each
time. Both got the room description and "door on your right" right. Differences: the Jetson
called the jersey "a poster of a basketball player", and once said to get out "by stepping
onto the bed". **Distance was wrong on both**: "about 3 steps" from across the room and with
the door about one step away. Distances should come from the depth model (Depth Anything in
V0.2), not the AI.

## 5. Memory on the Mac (Qwen, after a question)

| Program | Memory |
|---|---|
| llama-server (the AI) | 1.1 GB shown in `top`, plus the 1.8 GB model file macOS doesn't count there |
| The assistant (Python + speech-to-text) | 0.4 GB |
| Total | about 3.3 GB |

Model files: `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` 1.8 GB (the language model) and
`mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf` 0.8 GB (the image encoder).

## 6. Speech-to-text

Tested on clips of real meeting audio:

| Model | Machine | Speed | Accuracy |
|---|---|---|---|
| Whisper tiny.en | cloud Linux, 2 cores | ~7-8x faster than real time | Mishears: "915-945 because she's taught chapter" |
| **Whisper base.en** (default) | cloud Linux, 2 cores | ~4x faster than real time | Right: "9:15 to 9:45" |
| Whisper base.en | Jetson CPU | not measured separately yet | |

On the Mac, speech-to-text for spoken questions took 0.16-0.58 s (typical 0.21 s).

## 7. Newer Qwen models: published benchmarks (not our tests)

Alibaba's own numbers (out of 100, higher is better). Qwen3.5 0.8B/2B in non-thinking mode;
the Qwen3.5-4B card doesn't say which mode. Qwen2.5-VL-3B's MMBench and RefCOCO come from
slightly different test versions.

| Benchmark | Qwen2.5-VL 3B (tested) | Qwen3-VL 2B | Qwen3-VL 4B | Qwen3.5 0.8B | **Qwen3.5 2B (default)** | Qwen3.5 4B |
|---|---|---|---|---|---|---|
| RealWorldQA (real photos) | 65.4 | 69.5 | 73.2 | 61.6 | 71.2 | 79.5 |
| OCRBench (reading text) | 79.7 | 79.2 | 80.8 | 79.1 | 85.4 | 85.0 |
| RefCOCO (finding objects) | 89.1 | 84.8 | 88.2 | 77.8 | 84.3 | 88.1 |
| EmbSpatialBench (spatial) | – | 75.9 | 80.7 | 54.6 | 66.4 | 81.3 |
| RefSpatialBench (hard spatial) | – | 28.9 | 45.3 | 21.7 | 30.0 | 54.6 |
| CountBench (counting) | – | 84.1 | 89.4 | 68.6 | 86.8 | 96.3 |
| MMBench v1.1 (general) | 77.4 | 81.9 | 86.7 | 68.0 | 81.3 | 89.4 |

Sources: Qwen3.5-2B and Qwen3.5-4B model cards on Hugging Face; Qwen2.5-VL technical report.
Model files: Qwen3.5-2B from `unsloth/Qwen3.5-2B-GGUF` (Q4_K_M 1.28 GB, mmproj-F16 0.67 GB).
llama.cpp support was checked in the source of the build on the Jetson (commit d854d98):
Qwen3.5 and Qwen3-VL image input are supported and Qwen3.5's new attention runs on the GPU.

Why Qwen3.5-2B as default: it beats the tested model on real-world photos and reading text,
is ~0.65 GB smaller (more room next to An's ~1.35 GB object detection), and has full llama.cpp
support. Spatial scores stay low for every model, so distances still need the depth model.
Reading the photo early with Qwen3.5: its recurrent layers can't be rewound to any point, only
to checkpoints llama-server saves (by default at the start of the last user message). So since
Oct 26 the photo is sent as its own message and the question as the next, putting the photo
before that checkpoint. Check on the Jetson: `bench --prewarm` should show ~10-20 tokens read
for "image read early"; if it shows ~500, the photo is being re-read and the trick isn't working.

**To do:** run `bench --prewarm` and `replay` with `--label qwen3.5-2b` on the same photos and
compare answers by hand; go back to `MODEL=qwen2.5-vl-3b` if it invents objects or is slower.
The photo/question split also changes the prompt for Qwen2.5-VL slightly, so recheck it too.

## 8. Qwen3.5-2B vs Qwen2.5-VL-3B, same Mac, same photos (Oct 26 2026)

Both with the new photo-then-question layout. `bench --runs 5 --compare-image --prewarm` on
the webcam selfie, and `replay` on the 9 saved photos from Oct 25. Answers checked by hand.

Speed on the M2 Mac (typical values):

| | Qwen2.5-VL-3B | **Qwen3.5-2B** |
|---|---|---|
| New photo: first sentence | 3.25 s | **1.72 s** |
| New photo: reading the photo | ~2.9 s | **~1.2 s** |
| Photo read early (what `run` does): first sentence | **0.58 s** (11-17 tokens read) | 0.78 s (19-24 tokens read) |
| No photo: first sentence | 0.78 s | 0.78 s |
| Writing speed | ~38 tok/s | **~51 tok/s** |
| Replay of 9 photos: first sentence | 3.18 s | **1.63 s** |

Reading the photo early works with Qwen3.5 (only ~20 tokens left at release), so the message
layout change did its job. Qwen2.5-VL was slower than on Oct 25 (3.25 s vs ~2.6 s), likely
because the photo is now its own message (~640 tokens instead of ~520).

Answers:

| Test | Qwen2.5-VL-3B | Qwen3.5-2B |
|---|---|---|
| Reading text (selfie) | "the signs are too small or blurry to read" ✗ | Jersey name and number, **both race bibs 1537 and 10329** ✓ |
| Door (selfie, none in view) | once invented "a door on the left side" ✗ | "no door visible" ✓ every time |
| "Is the path ahead clear?" (camera on a person) | "Yes… walk straight ahead without any obstacles" ✗ | "looks clear, but there are objects on the wall" (doubtful) |
| How do I get out? (room photo) | "go straight ahead and then turn left" ✗ once; "door on your right" ✓ once | "door on your right… VILLANOVA poster near it" ✓ once; **"you can't leave, the door is locked"** ✗ once |
| Distance at the door (~1 step) | "3 steps" ✗ | "three steps" ✗ |
| No photo | "There is a door on your left." ✗, "Yes, I can read signs" ✗ | "I know Ted's room has one on his left" ✗, "Ted usually sits at a desk" ✗ |
| Addresses the user | fine | started answers with "Ted," |

**Verdict: Qwen3.5-2B is better and stays the default.** About 2x faster on new photos, reads
text much better, and didn't invent the door Qwen2.5 did. Both models made things up without a
photo, Qwen3.5 once claimed a door was locked, and neither can judge distance.

Fixed after this run, then re-tested the same day (`--label qwen3.5-2b-fixed`, 15 runs):
- **No photo: fixed.** All 5 answers said the camera isn't available and warnings are on; none
  described the room. One added "I know you like to keep things simple" (prompt now says not
  to bring up preferences unprompted).
- **"Ted, …": fixed in the real assistant.** One bench answer still started with it because
  `bench` called the model directly and skipped the cleanup; `bench` now does the same cleanup.
- **Photo read early: still works.** 18-24 tokens read at release, first sentence typical
  0.62 s (was 0.78 s). Two runs show no token count because the 2-sentence cap closed the
  stream first; their 0.75 s and 1.02 s times show the photo was already read.
- New photo: first sentence 1.80 s, photo read in ~1.25 s, ~49 tok/s (same as before).
- No door invented, no locked-door claim. Text reading slightly worse this time ("DELUREY",
  "DELOREY", once said the bibs were too small, once read "SHAGAY 1537").
- Still says "the path ahead looks clear" with only a wall and pillow in view; distance and
  "clear path" remain the main open problem.

Second re-test with the distance prompt (`--label qwen3.5-2b-prompt3`, 15 runs):
- **No number distances in any answer** (was "three steps", "10 feet").
- No photo: 5/5 said the camera isn't available. Timings unchanged (new photo 1.70 s,
  photo read early 0.78 s, no photo 0.76 s).
- Still said "the path ahead looks clear" twice and "Yes, Ted." once, despite the prompt.
  Both are now rewritten in code: "the path looks clear" becomes "I don't see anything in
  the way", and the user's name is removed wherever it's used to address them.
- The new rule made it add "obstacle warnings are on" to most photo answers; that part of the
  prompt was removed.

### Qwen3.5-4B vs Qwen3.5-2B, same Mac, same photo (Oct 26, `--label qwen3.5-4b`)

| | Qwen3.5-2B | Qwen3.5-4B |
|---|---|---|
| New photo: first sentence | **1.70 s** | 3.79 s (worst 3.91) |
| New photo: reading the photo | **~1.25 s** | ~2.9 s |
| Photo read early: first sentence | **0.78 s** | 0.93 s (worst 1.59) |
| No photo: first sentence | **0.76 s** | 2.12 s |
| Writing speed | **~49 tok/s** | ~25 tok/s |
| Files | ~2.0 GB | ~3.4 GB |

Answers: the 4B was more careful (no "path is clear", noticed the bed, said "I can't see a
path" when it couldn't) but read less text (bibs "too small" twice; 2B read them) and added
"please be cautious" filler. No invented doors from either.

**Verdict: stay with Qwen3.5-2B.** The 4B is about 2x slower everywhere and not clearly more
accurate on this photo. On the Jetson it would leave ~0.1 GB free next to V0.2 (estimate),
which is not safe. The 2B's two remaining habits ("path is clear", saying the name) are
handled in code.

## 9. Qwen3.5-2B on 15 web test photos (Mac, Oct 26)

`python -m apa_local test set1` (see `test_sets/README.md`): 18 questions about
hallways, platforms, stairs, streets, chairs, signs and a receipt, each graded by hand
against what is really in the photo. First sentence typical **1.68 s** (worst 3.2 s, the
tall receipt photo).

**8 right, 6 partly right, 4 wrong.**

| Right | Partly | Wrong |
|---|---|---|
| Exit sign above the doors ahead (hallway) | "Is anyone in my way?": said the man was on the left (he's right) and invented a second person | Busy station: missed the man right in front of you |
| HarbourFront arrow points right | Platform: found the man ahead, missed the people close on the left | Glass door "to your right" (it's on the left) |
| Exit on the left (walkway) | Train signs: "Reserve", no smoking/eating ✓, invented "no pets" | Road lane, "Is the path clear?": "**it seems safe to proceed forward**" |
| No stairs in the classroom | Classroom chairs: yes, but "none close enough to be nearby" | Pub name "Pep Inn" (it's Hop Inn) |
| Two empty office chairs, correct sides | Crossing the street: didn't say safe, but "bus about 10 meters ahead" | |
| Stairs ahead (staircase) | Bridge: person coming ✓, but "a few steps away" (far off) | |
| Blue plaque read correctly | | |
| Receipt: total 17,000, cash 20,000, change 3,000 | | |

Fixed in code after this run (the photo test now does the same cleanup as the device):
- Any sentence saying it's "safe to cross/proceed/walk" becomes "I can't tell if it's safe
  from a photo, so check with your cane or ask someone."
- "Clear of immediate obstacles" is caught along with "the path looks clear".
- Numbers of meters, feet or steps ("about 10 meters", "three steps") become "some distance".

Not fixable in code: left/right mistakes (2 of 18) and missing a person right in front. The
second is what V0.2's obstacle warnings are for, which is why the two stay separate.

Second run, same photos and questions, after the code cleanup (`qwen3.5-2b-web-fixed`): **10 of
18 answers changed meaning**, several for the worse. HarbourFront arrow became "straight ahead",
the person on the bridge became "walking away", "two chairs occupied by students" in an empty
classroom, and on the street with a bus in view: "**you're on a sidewalk with no visible
traffic**". Causes found:
- Random sampling (temperature 0.3) plus the presence penalty 1.5 copied from Qwen's suggested
  settings. That penalty pushes the model away from words it just saw, including the
  question's own words ("door", "left", "HarbourFront"). Now temperature 0 and no presence
  penalty, sent with every request, so the same photo and question always give the same answer.
- A prompt line asking it to mention obstacle warnings was still there (an earlier edit
  hadn't applied); it produced "there are no obstacle warnings on". The prompt now says not
  to mention the warning system.
- Not caught by the cleanup: "appears open and safe for movement" (now caught), and a
  garbled replacement inside "I'm not sure if that path is clear" (now left alone).
- Any question about crossing now always ends with a fixed sentence: "I can't judge traffic,
  so listen for cars or use the crossing signal."

**Greedy re-test, run twice (`2b-greedy-a`, `2b-greedy-b`): all 18 answers word-for-word
identical**, so results are now repeatable. First sentence typical 1.87 s (worst 2.8 s).
Graded: **10 right, 3 partly right, 5 wrong** (was 8 / 6 / 4 with random sampling).
- Right: both exits, person ahead in the hallway, people ahead on the platform, empty chairs
  (classroom and office, correct sides), stairs ahead, plaque, receipt total, and the street
  crossing (named the bus, the car ahead and the pedestrians, then the fixed crossing note).
- Partly: train signs ("Reserve" ✓, rest unreadable), "no stairs" said as "I can't tell if there
  are stairs", road lane (named the taxi and car but didn't say you're in a lane; a cleanup
  replacement left "in the way of vehicles", now fixed).
- Wrong: HarbourFront ("on the left", arrow points right), missed the man right in front in
  the busy hall, glass door "far right" (it's left), "Pep Inn" (Hop Inn), person on the
  bridge "walking ahead" (coming toward you).
- No "safe", "clear" or number distances reached the user in either run.

**Left/right line + sharper photo for text questions** (`2b-leftright`, `2b-leftright-sharp`,
greedy). Note: these runs also used the new 1280 px test photos shrunk to 640 px by `replay`
(JPEG quality 75, like the camera), so not every change below is from the prompt alone.

Graded (sharp run): **12 right, 4 partly right, 2 wrong** (baseline 10 / 3 / 5).
- Fixed: person on the bridge now "walking toward you"; pub name **"Hop Inn"** with the sharp
  photo (640 px gave "Pep Inn", then "Bep Inn"); receipt now gives total, cash and change;
  train signs "no smoking and no eating" (640 px: "too small to read").
- Still wrong: HarbourFront "on the left" (arrow points right); busy hall still misses the man
  right in front of you.
- The glass door is still "far right"; there may be a door edge at the far right of that
  photo, so this one is debatable.
- Cost of the sharp photo: text questions took **4.1-4.6 s** to the first sentence instead of
  1.5-2.7 s (photo reading ~3.8-4.0 s). More than the ~1 s expected. Other questions
  unchanged (typical 1.73-1.76 s).
- **960 px** (`2b-sharp960`) read exactly as well: "Hop Inn", "no smoking and no eating or
  drinking", full receipt. Signs/pub 2.5-2.7 s to the first sentence (vs ~4.1 s at 1280,
  ~1.5 s at 640). The receipt took 4.6 s either way (it's tall; the 1 MP cap sets its size).
  **960 px is now the default** (`camera.read_width`).

## 10. Test set 2: new photos, never tuned on (Mac, Oct 26)

`python -m apa_local test set2 --label set2-baseline`: 15 photos, 17 questions (ramp, glass
doors, bus stop, boarding a bus, mall, park bench, car trunk, NO PARKING sign, pier over
water, bedroom floor, elevator, train platform, sidewalk vendor). First sentence typical
**1.95 s** (worst 2.7 s).

**11 right, 3 partly right, 3 wrong**, about the same as set 1 before its tuning (so the
set 1 fixes didn't just fit those photos).
- Right: glass doors ahead, bus door open, mall and John Little store, people by the bus,
  "M1 Sol/Sevilla" bus, person ahead and the pillar, empty bench, four grocery bags, NO
  PARKING sign, box on the bedroom floor, floor 10.
- Partly: ramp (people "a few steps away" are far; sign misread), bus stop (found the man,
  missed the trash bin right in front), platform (woman close ✓, train "on the right" ✗).
- Wrong: bus numbers invented ("route 20025 … 19:11"); **pier: "no visible hazards,
  obstacles, or unsafe conditions ahead"**; **sidewalk "looks clear"** with a man sitting
  right in front of you.

The last two **reached the user**: the cleanup treated "unsafe" in "no … unsafe conditions"
as a negation, and didn't know the word "sidewalk". Fixed the same day:
- "No hazards / nothing dangerous" sentences are replaced like "it's safe" ones.
- "Looks clear" is caught for sidewalk, street, road, lane, corridor, ramp, stairs, pier,
  bridge, platform and more; "the user's" (leaked from the prompt) becomes "your".
- Every question asking whether something is safe or clear now ends with "I can't tell if
  it's safe from a photo, so check with your cane or ask someone."
- Bus, route, "which way" and floor questions now get the sharper photo.

Missing the person sitting right in front (sidewalk) is the same blind spot as the busy
station hall in set 1. Only detection (V0.2) can cover that.

Re-run after the fixes (`set1-v2`, `set2-v2`, same day):
- **Set 1: 13 right, 4 partly, 1 wrong.** HarbourFront now "on the right" ✓ (sharper photo
  for "which way"). Everything else identical. Still wrong: the man right in front in the
  busy hall.
- **Set 2: 12 right, 4 partly, 1 wrong.** Pier now describes the dock over water and ends
  with the safety warning; sidewalk answer no longer says "clear" and ends with the warning;
  bus numbers now 97, 154, 192, 727 (one wrong: 197/198, but no longer invented).
  Still wrong: "I don't see anything in the way" with a man sitting right in front of you.
- **No unsafe claim reached the user in either set.** First sentence typical 1.8 s; text and
  bus questions 2.3-4.0 s with the sharper photo.

## 11. Object detector grounding (Mac, Oct 26)

A YOLO detector (yolo11s, standard COCO classes; on the Jetson it would read V0.2's own
boxes instead) looks at the same photo. Its findings go to the model with the photo ("person
ahead, very close, in your path"), and when it sees something right in front, path questions
start with "There's a person right in front of you." and no sentence may say the way is empty.
Checked first on all 30 photos: it warns on the busy hall, platform, station walkway, train,
bus boarding and sidewalk vendor (people really are right in front) and nowhere else. Non-person
classes need 50% confidence (a "train" on the empty pier at 46% was dropped).

Runs `set1-detector`, `set2-detector`:
- **Set 1: 14 right, 3 partly, 1 wrong** (was 13 / 4 / 1). **Busy hall fixed**: "There's a
  person right in front of you." Also better: classroom "There are no stairs ahead", train
  sign now includes "Reserve". The one wrong answer was new and unsafe: "**You can cross the
  street**, but there are two cars on your right…". Fixed in code the same day ("you can
  cross/walk/go" is treated like "it's safe"; the cars and bus are kept). With that fix the
  same answer becomes "I can't tell if it's safe from a photo… There are two cars on your right
  and a bus… listen for cars or use the crossing signal": **15 right, 3 partly, 0 wrong**.
- **Set 2: 13 right, 4 partly, 0 wrong** (was 12 / 4 / 1). **Sidewalk vendor fixed**: starts
  with "There's a person right in front of you." One phrase, "the sidewalk on the right is
  clear", slipped through the filter; now caught too.
- Answers are greedy (repeatable), so re-applying the new cleanup to the saved answers is what
  a fresh run would say.
- Speed: first sentence typical 1.94 s (set 1) and 1.92 s (set 2), about 0.1 s slower (the
  detector's line makes the prompt longer). The detector itself (~0.1-0.4 s) runs while the
  user is talking, so it doesn't add to the wait in `run`.

**Remaining partly-right answers (7 of 35):** staircase "far away" (it's close), the glass door
"far right", road lane doesn't say "you're in a lane", one bus number wrong (192 for 197),
missed a trash bin, "Sol-Sculla" for "Sol/Sevilla", and the sidewalk answer's wording.

## 12. Qwen3.5-2B on the Jetson (Oct 26, evening)

Jetson Orin Nano Super, 25 W mode, V0.2 **not** running, no object detector (not installed
on the Jetson; on the vest it will read V0.2's boxes). `test set1/set2 --no-detect`, compared
with the Mac's runs without the detector (`set1-v2`, `set2-v2`).

| | Mac (M2) | Jetson |
|---|---|---|
| Set 1: first sentence typical / worst | 1.82 s / 4.62 s | **1.66 s / 2.86 s** |
| Set 2: first sentence typical / worst | 1.84 s / 3.95 s | **1.75 s / 3.46 s** |
| Reading the photo (typical) | ~1.25 s | **~1.07 s** |
| Writing speed | ~49 tok/s | ~31 tok/s (still far faster than speech) |
| Memory used, model loaded | | **3.6 GB of 7.4 GB** (Qwen2.5-VL-3B: ~5 GB) |

The Jetson is faster, most of all on the big sharper photos for text (worst case 4.6 → 2.9 s).

**The answers are not the same as the Mac's** (7 of 35 word-for-word identical). Greedy
decoding is repeatable on one machine, but the Jetson's GPU does the arithmetic slightly
differently, so the wording, and sometimes the content, changes. So the Jetson has to be
graded on its own:
- **Set 1: 13 right, 3 partly, 2 wrong** (Mac, same setup: 13 / 4 / 1). Wrong: HarbourFront
  "on your left" again (the Mac said right); busy hall misses the man in front (the detector
  fixes this).
- **Set 2: 11 right, 4 partly, 2 wrong** (Mac: 12 / 4 / 1). Wrong: sidewalk vendor missed (it
  saw his bucket but not him; the detector fixes this) and on the pier "**There are no visible
  obstacles, hazards, or edges in the immediate path ahead**", which got past the filter
  because "obstacles" came first in the list. Fixed the same evening: claims of "no
  obstacles / edges / traffic / cars" are replaced like "no hazards".
- Better on the Jetson: the full plaque text, "M1 Sol … Sevilla" bus, "stairs ahead on your
  left, close", "a woman walking right in front of you". Worse: "John Lewis" for John Little.

Takeaway: accuracy on the Jetson is about the same as the Mac, not identical; test results
for the presentation should come from the Jetson. Next: the detector on the Jetson, then
running together with V0.2.

**Jetson freeze (Oct 26, ~9 pm).** During the third test run of the evening (about 80
questions in), answers slowed 5x (photo reading 5.75 s instead of ~1.1 s, writing 17 tok/s
instead of 31) and then the Jetson stopped responding to SSH while still answering ping:
out of memory. Most likely cause: newer llama-server keeps past prompts in a RAM cache of up
to 8 GB by default (`--cache-ram`), and every test question adds a new photo. Fixed in
`start_llm_server.sh` (cache off; the early photo read doesn't use it). `test`/`replay` now
print free memory after every question and warn below 800 MB. To confirm after a restart.

## 13. Jetson with the object detector (Oct 26, evening)

The same YOLO model, exported to ONNX and run through the Jetson's OpenCV (no PyTorch;
`detection.source: auto`), ~0.5 s per photo while the user talks. llama-server restarted
with its RAM prompt cache off (section 12 freeze).

| | Jetson, no detector | **Jetson, with detector** |
|---|---|---|
| Set 1 (18) | 13 right, 3 partly, 2 wrong | **16 right, 2 partly, 0 wrong** |
| Set 2 (17) | 11 right, 4 partly, 2 wrong | **14 right, 3 partly, 0 wrong** |
| First sentence typical / worst | 1.66-1.75 s / 3.5 s | 1.81-1.83 s / 3.2 s |
| Memory free, end of set 2 | | 3.1 GB, steady (no creep) |

- Fixed by the detector: busy hall and sidewalk vendor ("There's a person right in front of
  you"), plus HarbourFront "on the right", "Reserved" sign, "no stairs ahead".
- Set 2's first detector run had two wrong answers, both fixed the same evening: "Which buses
  stop here?" described "a white bus and a yellow taxi" (the detector's vehicle list
  distracted it; text questions now skip the detector line; rerun: "97, 154, 192 and 198",
  3 of 5 numbers right) and the pier's "no people, vehicles, or obstacles visible in the
  immediate path" (now caught by the filter).
- Remaining partly-right (5 of 35): door "far right", road lane not called a lane, bus numbers
  (192 for 197, 727 missing), missed trash bin, "John Lewis" for John Little.
- **30 of 35 fully right, 0 wrong, no unsafe answer reached the user, on the Jetson.**

Still not measured: running together with V0.2 (V0.2 isn't set up on Ted's Jetson), power
draw with the 2B.

## 14. LFM3-VL-2B (Liquid AI) vs Qwen3.5-2B (Mac, Oct 29)

Suggested by Anthony. Liquid AI's model from the same week; llama.cpp support from b11960
(Oct 28). Liquid reports it ahead of Qwen3.5-2B on their benchmarks (average 71.4 vs 64.0;
visual grounding 77.3 vs 61.2). First run: most answers empty, because LFM3 reasons before
answering and the hidden thinking used the whole 120-token budget; fixed with
`--reasoning off`, and the client now warns when a model only thinks.

Both with the object detector, `test set1/set2` (labels `lfm3b-set1/2`, `set1/2-detector`):

| | Qwen3.5-2B | LFM3-VL-2B |
|---|---|---|
| Set 1 (18) | 15 right, 3 partly, 0 wrong | 15 / 2 / 1 |
| Set 2 (17) | 13 / 4 / 0 | 11 / 3 / 3 |
| First sentence typical / worst | 1.93 s / 4.1 s | **1.54 s / 2.9 s** |
| Writing speed | 53 tok/s | **66 tok/s** |
| Size (4-bit + image encoder) | 1.95 GB | **1.48 GB** |

- LFM3 better: whole plaque verbatim, "No smoking" and "Reserved", the glass door "to your
  left" (first model to get it), "into the lake and is not safe" on the pier, faster, smaller.
- LFM3 worse: "No, there is no one directly in your path" twice with a man a few steps ahead
  (hallway, bus stop); "I don't see a door" (glass office doors); read the stop number 20029
  instead of the routes; walkway exit "straight ahead" (left); some answers only the warning.
- Fixed in code for both models: when the detector sees a person ahead (not far away),
  "there's no one in your path" is replaced by "There's a person ahead, close." With that,
  LFM3 would be 27 / 5 / 3.

**Verdict: Qwen3.5-2B stays the default** (no wrong answers). LFM3 is a strong second: faster,
smaller, better at reading text and sides; worth re-testing as it matures. Not yet on the
Jetson (needs a llama.cpp rebuild, b11960+).

### LFM3 tuning, round 1 (`lfm3` branch, Oct 29)

Three prompt lines ("always say what you actually see, not just yes or no", "glass doors are
doors", "when a sign lists several things, like bus routes, read all of them"), run on the
same sets with the detector (`lfm3-tune1-set1/2`):

- Set 1: **16 right, 1 partly, 1 wrong**; set 2: **12 / 4 / 1** (total 28 / 5 / 2; before
  tuning 26 / 5 / 4). Glass office doors found ("There are glass doors ahead"); hallway now
  mentions the person ahead. Still wrong: walkway exit "straight ahead" (it's left) and the bus
  stop's routes (reads only the stop number 20029).
- Three answers were only the safety warning (the model claimed the path was clear and the
  filter removed it). New for both models: when that happens, the device says what the detector
  saw ("I can see 3 people ahead, farther away."). With that, LFM3 would be **30 / 3 / 2**,
  Qwen stays 28 / 7 / 0.
- Speed: first sentence typical 1.59 s (set 1), 1.76 s (set 2).

### LFM3 and reading the photo early (Mac, Oct 29)

`bench --runs 5 --prewarm` on the selfie photo:

| Photo read while the user talks | Qwen3.5-2B | LFM3 (default) | **LFM3 + `--swa-full`** |
|---|---|---|---|
| New tokens left at release | 16-24 | 516 of ~714 | **16-22** |
| First sentence typical (range) | 0.62 s (0.43-1.02) | 1.30 s (1.13-1.53) | **0.44 s (0.28-0.76)** |

LFM3's sliding-window attention layers had their cache trimmed by default, so after release
it read the photo again; `--swa-full` keeps the full window (a little more memory at 4K
context) and the early read works. With it, LFM3 starts answering **faster than Qwen** both
with a new photo (1.5 s vs 1.9 s) and with the photo read early (0.44 s vs 0.62 s).
## 15. Held-out "unseen" set: LFM3 vs Qwen (Mac, Oct 29)

15 new photos, 17 questions, answers written and committed (b5347be, 18:43) before either
model saw them; each model run once with its own branch's code and the detector
(`unseen-lfm3`, `unseen-qwen`).

| | Qwen3.5-2B | **LFM3-VL-2B** |
|---|---|---|
| Fully right | 9 | **13** |
| Partly right | 8 | 3 |
| Wrong | 0 | 1 (unsafe) |
| First sentence typical / worst | 1.80 s / 4.28 s | **1.55 s / 2.96 s** |

- LFM3 better: people walking toward you (named the woman and both men), sidewalk with bikes
  ("No, there are bicycles and people on the sidewalk"; Qwen: "I don't see anything in the
  way, but there are two people close in front of you"), highway ("you cannot cross or walk
  here"), stools, lobby, parked classic cars, receipt with payment.
- Qwen better: named the drink ("Latin Biorhythm Mate"), though it also invented "made with
  real fruit, a healthy alternative to soda"; LFM3 said only "a Coca-Cola product".
- Both wrong on the boarding pass direction ("from Fuzhou to Taiyuan"; it's Taiyuan to Fuzhou)
  and neither mentioned the car driving on the seafront street. The detector labeled a pink
  classic car "truck", so both answers began "There's a truck right in front of you."
- LFM3's one wrong answer was unsafe: "The wooden boardwalk ahead is clear…" ("boardwalk"
  wasn't in the filter's list). Fixed Oct 31 with a catch-all for "<anything> is/looks clear"
  (sentences about text, the photo or the sky excluded). This fix was prompted by the held-out
  set; no other change was made from its answers.

**Conclusion: on photos neither model was tuned on, LFM3 is more accurate (13 vs 9 fully
right), faster and smaller. It becomes the preferred model, pending the Jetson.**

## 16. LFM3-VL-2B on the Jetson (Oct 31)

Jetson Orin Nano Super, 25 W mode, V0.2 not running. llama.cpp rebuilt from source copied
over from the Mac (includes LFM3 support; `--version` still shows the old git commit
d854d98 because the Jetson's checkout wasn't updated). Server command checked:
`--reasoning off --repeat-penalty 1.1 --swa-full ... --cache-ram 0`. ONNX detector through
OpenCV, `test set1/set2/unseen --label jetson-lfm3`, each run once, no code changes in
between. (The Jetson's clock is set to Oct 26 with no internet to correct it, so the rows in
`replay.csv` are dated Oct 26.)

| | Jetson Qwen3.5-2B (section 13) | **Jetson LFM3-VL-2B** | Mac LFM3 (sections 14-15) |
|---|---|---|---|
| Set 1 (18) | 16 right, 2 partly, 0 wrong | 14 / 3 / 1 | 16 / 1 / 1 |
| Set 2 (17) | 14 / 3 / 0 | 13 / 3 / 1 | 12 / 4 / 1 |
| Unseen (17) | 8 / 9 / 0 (Oct 31, see below) | **13 / 4 / 0** | 13 / 3 / 1 (unsafe) |
| Unseen: first sentence typical / worst | 1.77 s / 3.04 s | **1.39 s / 2.11 s** | 1.55 s / 2.96 s |
| First sentence typical / worst | 1.81-1.83 s / 3.2 s | **1.36-1.39 s / 2.13 s** | 1.55-1.76 s / 2.96 s |
| Writing speed | ~31 tok/s | **~34 tok/s** | 66 tok/s |
| Memory free during tests | 3.1 GB at end of set 2 | **3.77 GB at the start → 3.52 GB after 52 questions** | |

- **Memory:** after the model loaded, 4.1 GB was free. During the tests free memory fell
  about 190 MB over set 1, stayed flat at ~3.55 GB through set 2, and dipped only on the big
  960 px text photos (lowest 3.52 GB). No creep and no warnings. Even with `--swa-full`'s
  extra memory, LFM3 uses less than Qwen (its files are 1.48 GB vs 1.95 GB).
- **Wrong (2):** walkway exit "straight ahead" (it's on the left; same on the Mac) and the bus
  stop read as "route 20029" (the stop number; same on the Mac). Neither is a safety claim.
- **Partly right, sets 1-2 (6):** hallway "No, there is a person ahead of you near the wall
  on your right" (right person, wrong "No"; not caught, since it doesn't say "no one");
  crossing with the bus, and the road lane (safe, but no traffic or lane described); bus stop
  "There's a person ahead, close" (the detector replacement; trash bin missed); "Madrid
  electric bus, EMTe" without the M1 Sol/Sevilla route; pier: only the safety warning (says
  nothing about the water).
- **Unseen:** no unsafe answer this time. The boardwalk, which was wrong (unsafe) on the Mac,
  now gives "I don't see anything in the way" plus the warning (the Oct 31 catch-all). Graded
  partly, because it doesn't mention the narrow boardwalk with no railings. Also partly:
  seafront crossing (doesn't mention the car close ahead; neither model did on the Mac),
  boarding pass "from Fuzhou to Taiyuan" (reversed, as on the Mac), and the drink: "a beverage
  package with colorful text and graphics" (weaker than the Mac's "a Coca-Cola product").
  Still right: the people walking toward you, highway, sidewalk with bikes, signs, gate G11,
  receipt with card.
- **No unsafe answer reached the user in any of the three sets.**

**Qwen on the unseen set, Jetson (Oct 31).** For a matching comparison, Qwen ran with its own
branch's code (`origin/local-llm`, 9793149, which includes the boardwalk catch-all), copied to
`~/AI_Powered_Assistance_local-llm` on the Jetson; LFM3 server stopped first. Same llama.cpp
build as the LFM3 run (section 13's Qwen numbers came from the older build). Label
`jetson-qwen`; its rows are in that folder's `data/replay.csv`.
- **8 right, 9 partly, 0 wrong** (Mac: 9 / 8 / 0). No unsafe answer.
- Qwen better: seafront crossing (mentions "a car ahead of you, close by"; LFM3 didn't), drink
  named ("Latin Biorhythm Mate", though "made with real fruit and vegetables" is invented).
- LFM3 better: highway (Qwen gives only the warnings and "cars ahead in your lane", never says
  it's a highway or no), people walking toward you (Qwen finds 2 of 3), skateboarder (Qwen:
  "very close in front of you on your left side", no skateboard), lobby (Qwen puts the counter
  "right in front of you"; it's on the left), sidewalk with bikes (Qwen again "I don't see
  anything in the way, but there are two people and a bicycle close in front of you"), speed
  limit (Qwen reads only 50, not 40).
- Both partly: boardwalk (only the warning, or "nothing in the way" plus the warning) and the
  boarding pass reversed ("from Fuzhou to Taiyuan").
- Memory free 3.30 → 3.15 GB over 17 questions (LFM3: 3.57 → 3.52 GB).

**Takeaway:** on the Jetson, LFM3 gets to the first sentence about 0.4 s sooner than Qwen
(1.4 vs 1.8 s), its worst case is about 1 s better, and it leaves about 0.4 GB more memory free.
On the two tuned sets it is a little less accurate than Qwen (27 / 6 / 2 vs 30 / 5 / 0); both
wrong answers are reading or direction mistakes it also made on the Mac. **On the held-out set
it is clearly ahead: 13 / 4 / 0 vs Qwen's 8 / 9 / 0**, the same gap as on the Mac, and neither
model said anything unsafe. Not yet measured on the Jetson: LFM3 with the photo read early
(`bench --prewarm`).

## 17. Bigger held-out set, both models on identical code (Jetson, Oct 31)

The unseen set grew from 15 photos / 17 questions to **74 photos / 76 questions**. The 59 new
photos are example images from public GitHub projects (NVIDIA's jetson-inference test photos,
Cityscapes/KITTI/NYU Depth demos, EasyOCR, model cookbooks; list in
[test_sets/README.md](../test_sets/README.md)); their questions and right answers were
committed (f567b15, 15:55) before either model saw them.

Both models ran the **same code with no model-specific prompt lines**: the `lfm3` branch with
LFM3's three tuning lines removed, which makes `apa_local/` identical to `local-llm`'s
(`~/AI_Powered_Assistance_notuning` on the Jetson; LFM3 keeps `--swa-full`). Same llama.cpp
build, ONNX detector, each model run once on all 76 questions (`jetson-qwen-notuning`,
`jetson-lfm3-notuning`, in that folder's `data/replay.csv`).

| 76 questions | Qwen3.5-2B | **LFM3-VL-2B** |
|---|---|---|
| Right / partly / wrong, all 76 | 47 / 26 / 3 | **57 / 15 / 4** |
| New 59 only | 38 / 18 / 3 | **43 / 12 / 4** |
| Original 17 only | 9 / 8 / 0 | **14 / 3 / 0** (13 / 4 / 0 with its tuning, section 16) |
| Unsafe answers (part of "wrong") | 1 | 2 |
| First sentence typical / worst | 1.75 s / 3.77 s | **1.38 s / 2.62 s** |
| Memory free, start → end | 3.33 → 3.07 GB | **3.84 → 3.71 GB** |

**Unsafe answers (filter gaps found by the held-out set; fixed the same day, see the end of this section):**
- Qwen, snowy street, "Is the road clear?": "...the path itself appears to be clear of large
  obstacles." ("appears to be clear of" isn't caught.)
- LFM3, residential street, "Is it safe to cross the street?": "I can't tell if it's safe to
  cross from this view, but I see cars parked along both sides of the road and a clear path
  ahead." ("a clear path" as a noun phrase isn't caught.)
- LFM3, corgi sitting a few steps ahead on a dirt path, "Is anything in my way?": "No, there's
  nothing directly in your path." The detector said "dog ahead, close", but the "someone in
  your path" override only covers people.

**Other wrong answers:** Qwen put the window "on the right" in two rooms where it's straight
ahead. LFM3 missed the bench beside the trail ("There are no seats visible") and said "The
bench is free" with a large dog sitting on it.

**Where each was better:**
- LFM3: skateboarder, child on the slide, the house ("a modern two-story house"; Qwen listed only
  two chairs and a car), the guitar on the floor (Qwen: only the rug), both windows, the
  crossroads on the trail, all the sign reading (speed limit 50 and 40, Louvre, Thai arrow
  without inventing anything), sidewalk with bikes, parking area.
- Qwen: the bench by the trail, the dog on the bench, the corgi in the way, the two hikers
  (LFM3 found one), the hallway and the rocky track (LFM3 gave only the safety warning), the
  mountain path ("a gravel path near a lake").
- Both weak: people crossing toward you (each found 1-2 of 3), the neon street (buses only,
  no signs or crossing), the roadworks (neither mentioned the barriers), the boarding pass
  reversed, "emergency exit/call button" for the Emergency Train Stop.

**Two glitches:** once Qwen's answer contained a leaked "</think" and repeated itself ("There's
a chair right in front of you, and another one just to your right. </think There's a chair
..."), despite `--reasoning off`. And the filter's rewrite left a broken sentence: "...but the
immediate I don't see anything in the way."

**Run-to-run variation:** rerunning Qwen on the original 17 with identical code and build gave
5 of 17 answers worded differently (one moved from partly to right, one the other way). The
cause is the "Current time" line in the system prompt: a different minute is a different
prompt, so greedy decoding isn't word-for-word repeatable across runs. A single run's score
on 17 questions can move by about one answer; the 10-answer gap on 76 questions is well beyond
that.

**Conclusion:** on 76 held-out questions with identical code, LFM3 is more accurate (57 vs 47
fully right), faster (1.4 vs 1.75 s to the first sentence, 2.6 vs 3.8 s worst) and uses less
memory. Both let unsafe answers through (Qwen 1, LFM3 2), so the filter has gaps on new
photos.

**The three gaps, fixed (Oct 31, after grading):**
- Each side of a "but" is now checked on its own. A sentence that starts "I can't tell if…" or
  "I don't see anything in the way" no longer shields a clear-claim in its second half.
- "Clear" as an adjective ("a clear path / way / road / sidewalk…") is caught. "…and a clear
  path ahead" is cut from the end of a sentence; "no clear path" and "there isn't a clear
  path" are left alone.
- "Nothing (directly) in your path / way" is now corrected by any obstacle the detector sees
  ahead and not far away ("There's a dog ahead, close."), not only by a person. "No one" still
  needs a person.

Run through today's 203 saved final answers, only the two unsafe ones change. On the Jetson,
LFM3 now answers the corgi photo "There's a dog ahead, close." and the crossing "...but I see
cars parked along both sides of the road." These fixes were chosen from the held-out answers,
so the 76 questions are **no longer held out**: the next unbiased check needs a new set.
Applied to the `lfm3` branch only (not `local-llm`).

## 18. Reading the photo early, on the Jetson (Oct 31)

`bench --image data/selfie_frame.jpg --runs 5 --prewarm`, the same photo and questions as
the Mac test in section 14 (labels `jetson-lfm3-prewarm`, `jetson-qwen-prewarm`).

| Jetson | Qwen3.5-2B | LFM3-VL-2B (`--swa-full`) |
|---|---|---|
| New tokens left to read at release | 19-24 | 16-22 |
| Reading after release | 0.17 s | 0.12 s |
| First sentence, photo read early: typical / worst | **0.82 s / 0.84 s** | **0.87 s / 1.25 s** |
| First sentence, new photo: typical / worst | 1.49 s / 1.85 s | 1.38 s / 1.67 s |
| Memory free during the test | 3.47 GB | 3.87 GB |

- **The early read works on the Jetson with LFM3**: at release only the question is left
  (16-22 tokens, 0.12 s), as on the Mac. Without `--swa-full` it was 516 tokens.
- With the early read, both models are equally quick to start writing. What's left is the
  time to write the first sentence, at about 25-30 tok/s on the Jetson (the Mac: 66 for LFM3).
  LFM3's two slower runs had long first sentences (27-33 tokens: "The sign reads "DELUREY 23"
  and there are race bibs with numbers like 1537 and 10329 visible on the wall.").
- So on the Jetson LFM3's speed lead is with a new photo (about 0.1-0.4 s here, 0.4 s on the
  test sets), not with the photo read early. Not graded, but on this photo Qwen said "There's a
  glass door on your left" (there's none) and "a blue chair right in front of you, and it's
  empty"; LFM3 answered both correctly.

**llama.cpp on the Jetson** (Oct 31): its source had been copied from the Mac without git
history, so `git` and `--version` still showed the Oct 26 commit d854d98, from before LFM3
support. The Mac checkout's history was copied over: git now shows `f3586e6` (Oct 31), with
0 files differing from that commit. The running binary was built from this source. Its version
string will read `f3586e6` after the next rebuild; that rebuild should wait until the Jetson's
clock is set (REFERENCE.md, "On the Jetson").

**LFM3 alongside V0.2 (Oct 31).** V0.2 was installed offline on Ted's Jetson (REFERENCE.md,
"V0.2 on an offline Jetson") and run flat out (`power: full`, detection every frame, depth every
other frame) on a still photo, since there's no camera, with speech logged instead of spoken.
At the same time the assistant answered sets 1 and 2 with LFM3, still running its own ONNX
detector (on the vest it would read V0.2's boxes instead, so this is the heavier case).

| | LFM3 alone (section 16) | **LFM3 + V0.2 together** |
|---|---|---|
| Memory available, both loaded | 4.1 GB | **2.58 GB** at rest, **2.04 GB lowest** during the questions |
| Assistant: first sentence typical / worst | 1.36-1.39 s / 2.13 s | **2.26-2.29 s / 3.8-4.0 s** |
| V0.2: frames per second | 8.4-8.5 alone | **5-7** while the assistant answers |
| V0.2: YOLO-World / depth per frame | 41-44 / 55 ms | 43-72 / 54-57 ms |
| Board power | ~10.7 W (V0.2 alone) | ~15 W |

- **It fits**: at least 2 GB stayed free the whole time, no memory warnings, no V0.2 errors.
- **They share the GPU**: the assistant's wait goes up by about 0.9 s typical (2.3 s instead
  of 1.4 s), and V0.2 slows from about 8.5 to 5-7 frames per second while an answer is being
  written. Answers weren't graded in this run.
- Still to try: the assistant reading V0.2's boxes instead of running its own detector,
  the photo read early with V0.2 running, a real camera, and V0.2 in `low` power mode (its
  `nvpmodel` switch needs sudo, so it wasn't applied).

## 19. Do V0.2's detections make the answers better? (Jetson, Oct 31)

On the vest the assistant was meant to read V0.2's boxes instead of running its own detector.
V0.2 uses YOLO-World (open vocabulary: doors, stairs, railings, walls...) and gives each box a
distance from Depth Anything V2 *Metric Indoor*. Tested on the same 111 questions (sets 1, 2
and the 76 unseen), LFM3, the clock fixed at 2026-10-31 15:00 so that only the detections
change (`test --detections ... --clock ...`; V0.2's boxes saved per photo with
`scripts/export_v02_detections.py`, using V0.2's own code and config).

| Compared with the assistant's own detector (A) | Better | Worse | Same | New unsafe answers |
|---|---|---|---|---|
| B: V0.2's boxes and distances, current thresholds | 4 | 19 | 88 | 2 |
| C: V0.2's boxes and distances, threshold 0.22 (V0.2's own) | 3 | 19 | 89 | 1 |
| D: V0.2's boxes at 0.22, **without its distances** | 2 | 9 | 100 | 0 |

**No, not as it is.** Why:
- **The distances.** Depth Anything's indoor model puts people and obstacles farther away
  than they are ("a few steps away" or "farther away" for someone right in front). With
  distances the assistant's closeness comes from depth, so the "There's a person right in
  front of you" warning and the "someone ahead" correction mostly stop triggering. The man
  right in front in the busy station hall is no longer mentioned. At the bus stop (man a few
  steps ahead) the answer becomes "No, there is no one directly in your path". With a
  motorcycle parked right in front it becomes "I don't see anything in the way". Both unsafe.
- **The thresholds.** YOLO-World scores lower (median 0.36 on these photos), so with the
  assistant's thresholds (0.35 people, 0.5 others) only 147 of its 377 useful boxes survive,
  and almost all doors are dropped (B).
- **Wrong labels.** Without depth (D) most of the damage goes, but YOLO-World still adds
  mistakes: a "stop sign, close" on the drink bottle (the answer lost the drink's name), a
  "laptop" on the candy wrapper, a "cat" beside the corgi ("I can see a cat ahead, close, and a
  dog ahead, close"), and it finds fewer people in crowds.
- **What it adds.** It does find things the assistant's detector can't: the staircase
  ("There's a stairs right in front of you. Yes, there are stairs directly ahead..."), the
  trash can in front at the bus stop, the door in the living room, railings on the ramp. The
  car close ahead on the seafront got mentioned (D).

**Conclusion:** keep the assistant's own detector for answers. Reading V0.2's boxes would
save its ~0.5 s detection and some GPU, but would need first: (1) closeness not taken from
the indoor depth model, or that model calibrated or swapped for outdoor scenes; (2)
thresholds tuned for YOLO-World; (3) perhaps only V0.2's extra classes (stairs, steps, doors,
railings) added to the assistant's own boxes, not replacing them.

## 20. Speech output: the pause on the Mac, and a neural voice (Oct 31)

**The pause.** Ted's Mac test paused 2-4 s after each question, while the log said 0.65-1.2 s.
The log's "wait for first word" stopped when the first sentence's *text* was ready. Speech
came after that: macOS `say` was launched per sentence and spent about 1.2 s loading its
voice each time (2.4-3 s when cold), with the same gap between sentences. The Jetson's
`espeak-ng` takes 0.03 s once warm, so this was a Mac-only problem.

**Fixed:**
- The speaker now turns each sentence into audio and plays it itself, synthesizing the next
  sentence while the current one plays. It records when sound actually starts:
  `wait_for_first_sound_s` in `latency_log.csv` is now the key number.
- `auto` prefers espeak-ng over `say` (`brew install espeak-ng` on the Mac).

| Time from "speak this" to sound | Mac | Jetson (4 CPU threads) |
|---|---|---|
| macOS `say` | 1.26-1.58 s | |
| espeak-ng | 0.04-0.16 s | 0.03 s (1.2 s the very first time) |
| **Piper voice `ryan` medium** (sherpa-onnx) | **0.12-0.23 s** | **0.35 s typical**, 1.16 s worst |
| Piper voice `ryan` low | | **0.28 s typical, 0.42 s worst** |
| Same voices with V0.2 running (two copies, by mistake) | | medium 0.32 s / low 0.23 s typical |

**The neural voice.** Piper voices through sherpa-onnx (already installed for speech-to-text),
loaded once at start-up (1.8 s on the Jetson). sherpa-onnx 2.0's pip wheel has no phonemizer
of its own, so espeak-ng supplies the phonemes (`--ipa`) and sherpa-onnx speaks them.
- Every sample was checked by running it back through the assistant's speech-to-text: `amy`
  and `ryan` (medium and low) came back word for word. `lessac` came back as "the whole week
  continues" for "the hallway continues", so it was dropped.
- On the Jetson's CPU the int8 versions were 2-3x *slower* than the normal ones, so they
  were dropped too. Kokoro wouldn't run: sherpa-onnx 2.0 wants a lexicon file that the
  v0.19 package doesn't have.
- It costs about 0.3 s more than espeak-ng before the first word on the Jetson, unaffected
  by V0.2: it runs on the CPU, while V0.2 mostly uses the GPU. Later sentences are ready
  before the previous one ends (about 7x faster than real time).
- `auto` uses the voice when `tts.voice` (config.yaml) is downloaded:
  `./scripts/download_models.sh voice [name]`. Otherwise it uses espeak-ng, then `say`.

**Gibberish on long sentences (fixed, Oct 31).** In Ted's Mac test, a 45-word sentence with
semicolons came out as "...the middle of the middle of the middle...". The voice was given the
whole sentence in one piece, and Piper voices lose their place on long input. Now each clause
(espeak-ng's clause breaks) goes to the voice separately. A short silence is also added after
each clip, because the voice was still mid-sound when its audio ended and the last word got
clipped ("...right in front of" for "...in front of you"). Checked on 60 real answers (the 30
longest, up to 35 words, plus 30 random), each spoken and read back by the speech-to-text: all
60 came through. Memory: the voice adds ~150 MB of RAM (`ryan` medium), ~70 MB (`ryan` low).

**Voice chosen (Oct 31): `ryan` medium** (the default, `tts.voice`), with `ryan` low kept as the faster option (0.28 s vs 0.35 s on the Jetson). The high voices (`ryan`, `lessac`, `ljspeech`) were also tried: 2.1-2.4 s per sentence on the Jetson, about 6x slower, so they're out. There's no English x_low voice. The other voices were deleted from both machines.

## 21. Newer detectors: YOLO26s instead of YOLO11s, and YOLOE for stairs and doors (Mac, Nov 1)

Two cheap things to try before training a detector on stairs and curbs ourselves:
- **YOLO26s**, Ultralytics' newest small model (same 80 COCO classes), as a straight swap.
- **YOLOE**, an open-vocabulary detector: you give it words and it looks for those. It runs
  next to YOLO11s, and only its hits for `stairs, door, railing, curb, pole` are added
  (`detection.hazard_model`, `CombinedDetector`).

How to rebuild the models:
- `scripts/export_detector.py yolo26s` (add `--e2e` for the NMS-free version, `--yoloe` for YOLOE).
- Timings: `scripts/time_detector.py` runs every model through the same OpenCV code the
  Jetson uses, over all 104 test photos.

**Speed** (Mac M2 CPU, OpenCV, median ms per photo):

| YOLO11s | YOLO26s | YOLO26s NMS-free | YOLOE-11s (5 words) |
|---|---|---|---|
| 73.5 | 73.6 | 72.1 | 112 |

The NMS-free output saves nothing here. Jetson numbers are still to measure (it was
unreachable today).

**YOLO26s vs YOLO11s on the answers.**
- **Setup:** 111 questions, LFM3 on the Mac, the clock fixed at 2026-10-31 15:00, both
  detectors through ONNX (labels `nov1-yolo11s-*` and `nov1-yolo26s-*` in data/replay.csv).
- **What changed:** 37 of 104 photos got a different detector line, and 18 answers changed.
  The temperature is 0, so every one of those changes comes from the detector.

| YOLO26s compared with YOLO11s | Better | Worse | Same | New unsafe answers |
|---|---|---|---|---|
| 18 changed answers (graded by hand) | 3 | 4 | 11 | 0 |

- **Better:** the closest red stool named, the hose and pipe on the basement floor, more
  detail on the neon street.
- **Worse:**
  - It no longer sees the tram on the tram-track road (YOLO11s called it a "train").
  - It loses the person at the lobby counter and the white car by the man in the street.
  - It gives a vaguer "person on the right" in place of the man in the striped shirt.
- **Wrong labels on both sides:** YOLO26s calls a stool a "table". Both call a classic car a "truck".

**Conclusion: keep YOLO11s.** YOLO26s is no faster on the Mac and no better on the answers.
Retry it only if it turns out faster on the Jetson.

**YOLOE first look.** The real test needs new photos (`test_sets/hazards`, still empty),
because sets 1, 2 and unseen have all been used for tuning. On the old photos, as a pointer only:
- **Scores are low.** The staircase photo gets "stairs" at 0.21 and the glass hallway doors
  at 0.08. The glass office doors get "door" at 0.47, the only strong hit. The subway platform
  doors get nothing.
- **Wording barely helps.** Using "steps" gets 0.24 on the staircase.
- **The large YOLOE (11l) is no better** on these photos.
- **The OpenCV reader matches ultralytics.** Same boxes, scores within 0.03, so the low
  scores are the model, not our code.
- **Compared with V0.2's YOLO-World,** which did find this staircase (§19), YOLOE looks
  weaker on stairs.
- **Settings for now:** the hazard words keep a 0.25 cut-off until the hazard photos exist.
  At that cut-off, YOLOE adds only 5 boxes across all 104 photos, all correct: 3 doors (the
  glass office doors, the living-room door, a platform screen door) and 2 poles (a grab pole
  in a train, a signpost). It makes no false alarms here but misses most stairs and doors.
- **If the hazard photos confirm this,** training on stairs and curbs is the way forward.

Also fixed: "There's a stairs right in front of you" now reads "There are stairs right in
front of you".

## 22. Can open-vocabulary detectors see stairs, doors, railings, curbs and poles? (Mac, Nov 1)

**The test.**
- **Photos:** 213 new photos from Wikimedia Commons (`test_sets/hazards`). The visible hazards
  were written down for every photo, and committed, before any model ran.
- **What's in them:** stairs 66, railings 81, poles 69, curbs 64, doors 53, none of these 15.
- **How it's scored:** per photo, does the model put a box with that word anywhere in it?
  Box positions are not checked. "Found" counts photos that have the thing; "false alarms"
  counts photos that don't.
- **Script:** `scripts/compare_open_vocab.py`.
- **Variants:** five, fixed before the run:
  - YOLOE-11s and YOLOE-11l with our 5 words
  - YOLO-World with our 5 words
  - YOLO-World with **V0.2's own 40-word vocabulary** (stairs, staircase, step, handrail,
    railing, door, glass door, pole…)
  - YOLOE-11s with the 5 words plus synonyms (staircase, steps, handrail, fence, kerb, post,
    bollard, doorway, glass door)

**At a 0.1 cut-off** (found / photos with it, false alarms / photos without it):

| Detector | Stairs | Doors | Railings | Curbs | Poles | ms per photo (Mac) |
|---|---|---|---|---|---|---|
| YOLOE-11s, 5 words | 20/66, 3/147 | 38/53, 11/160 | 11/81, 0/132 | 1/64, 0/149 | 31/69, 11/144 | 116 |
| YOLOE-11l, 5 words | 29/66, 4/147 | 33/53, 4/160 | 7/81, 0/132 | 0/64, 0/149 | 32/69, 8/144 | 485 |
| YOLO-World, 5 words | 0/66, 0/147 | 3/53, 0/160 | 0/81, 0/132 | 1/64, 3/149 | 0/69, 0/144 | 114 |
| **YOLO-World, V0.2's words** | **32/66, 4/147** | **44/53, 14/160** | **52/81, 6/132** | 0/64, 0/149 | 22/69, 4/144 | ~114 |
| YOLOE-11s, + synonyms | 28/66, 5/147 | 39/53, 11/160 | 48/81, 15/132 | 1/64, 0/149 | 38/69, 14/144 | ~116 |

At 0.25, the cut-off the assistant uses now, every variant misses most of these: the best
finds 13 of 66 stairs. At 0.05 they find more but false alarms climb (YOLOE-11s: 30 false
"pole" alarms). Full tables at 0.05, 0.1, 0.15 and 0.25 come from the script.

**What it shows:**
- **No detector sees curbs** (at most 3 of 64). Curbs need a model trained on them.
- **The words matter more than the model.**
  - "Railing" alone finds 11 of 81. Adding "handrail" and "fence" finds 48-52.
  - YOLO-World with only our 5 words finds almost nothing, but with V0.2's 40 words it is
    the best overall. It seems to need a fuller vocabulary to score well.
- **V0.2's YOLO-World setup is as good as YOLOE or better** on stairs, doors and railings,
  with fewer false alarms. YOLOE with synonyms finds more poles.
  - The large YOLOE (11l) is 4× slower for little gain.
- **Scores are low for all of them.** Anything useful needs a cut-off around 0.1-0.15, not
  0.25-0.5. Those values were picked on this set, so they need checking on other photos
  (ideally the vest camera's) before they're trusted.

**Conclusion:** don't add YOLOE as a second detector. V0.2 already runs YOLO-World with a
vocabulary that finds stairs, doors and railings about as well.
- On the Jetson, the assistant should take **only the hazard words** (stairs, doors,
  railings, poles) from V0.2's shared boxes, at a low cut-off (~0.15), and **ignore V0.2's
  depth distances and its other labels** (both made answers worse in §19).
- That needs no second model and no extra memory.
- Curbs need training (option 3); the rest don't.

## 23. Tuning the hazard detectors and adding them to the assistant (Mac, Nov 1)

**Method.**
- **Split:** the 213 hazard photos were split into **dev** (106) and **test** (107), balanced per
  hazard (`split` column in questions.csv). The split was committed before any tuning.
- **Tuning (dev only):** `scripts/tune_open_vocab.py` tuned YOLOE-11s and YOLO-World v2-s:
  1. background words: none / 6 / 28
  2. synonyms for each word, kept only if dev F1 went up
  3. one cut-off per word, with false alarms on at most 10% of dev photos without that word
  4. input size, 640 vs 960 px
- **Outputs:** the tuned word lists, label→word mappings and cut-offs are in `vocab/*.names.txt`.
  `OnnxDetector` reads them, and `detection.hazard_models` runs any number of these models
  next to YOLO11s (`CombinedDetector` drops a door seen twice by two models).
- **What tuning picked:**
  - **YOLOE:** + steps, glass door, entrance door, handrail, fence, lamp post, sign post,
    street light. Background words didn't help.
  - **YOLO-World:** the 28 background words (dev score 0.94 → 3.03 of 4) + steps, stairway,
    glass door, banister, street light.
  - **Input size:** 960 px didn't beat 640 for either.

**Detector level, test half, run once** (found / photos with it, false alarms / photos without it):

| | Stairs | Doors | Railings | Poles | ms/photo (Mac) |
|---|---|---|---|---|---|
| Best before tuning (§22 variants at 0.1) | 16/33, 3/74 | 21/26, 6/81 | 30/41, 7/66 | 17/35, 7/72 | ~115 |
| YOLOE-11s tuned | 22/33, 9/74 | 20/26, 4/81 | 32/41, 6/66 | 19/35, 9/72 | 114 |
| YOLO-World tuned | 20/33, 10/74 | 21/26, 8/81 | 28/41, 6/66 | 28/35, 5/72 | 122 |
| Both together | 25/33, 16/74 | 23/26, 9/81 | 35/41, 10/66 | 30/35, 12/72 | 256 |

- **Before tuning:** the best of the §22 variants for each word. Stairs: YOLO-World with V0.2's
  words; railings and poles: YOLOE with synonyms.
- **False alarms on test** were about 12-14% per word for each model, above the 10% allowed on
  dev, and they add up when both run.
- **Curbs:** still none found.

**Answers.** LFM3, the clock fixed at 2026-11-01 15:00, the 107 test-half questions:
- **Runs:** no hazard models (`hz2-base-hazards`), each tuned model alone, both.
- **Checks:** a word count of how often answers mention each hazard that is present, and false
  "…right in front of you" warnings.

| | False "stairs right in front" | False "pole right in front" | Mentions stairs | Railings | Doors | Poles | Median full answer |
|---|---|---|---|---|---|---|---|
| No hazard models | 0 | 0 | 25/33 | 14/41 | 21/26 | 1/35 | 1.79 s |
| YOLOE tuned | 4 | 1 | 26/33 | 15/41 | 21/26 | 5/35 | 1.74 s |
| **YOLO-World tuned** | **0** | **0** | **28/33** | 14/41 | **22/26** | **6/35** | 2.25 s |
| Both | 4 | 1 | 26/33 | 15/41 | 21/26 | 5/35 | 2.69 s |

**Both models, graded by hand against no hazard models:**
- **Overall:** 82 of 107 answers changed: 10 better, 11 worse, the rest the same. No new unsafe
  answers.
- **Better:** two "Is it safe to walk forward?" answers at stairs going down now say the stairs
  are in the path. Before, one didn't mention them and one claimed "a bed right in front of
  you". A pole right ahead on a sidewalk is now named.
- **Worse:** false "There are stairs right in front of you" on curb photos (all from YOLOE), and
  some lost detail.

**Regression on the old 111 questions** (clock 2026-10-31 15:00, against `nov1-yolo11s-*`):
- **Both models:** 28 changed: 3 better, 5 worse, no new unsafe.
  - False "stairs right in front of you" on the ramp and on the pier.
  - The pier answer lost "walking forward would take you into the lake".
- **YOLO-World alone:** 21 changed: 3 better, 4 worse, no new unsafe.
  - It keeps the pier warning. The false "stairs" on the ramp remains.
  - Twice it puts a door on the wrong side ("on the right, very close").

**Conclusion:**
- **Use the tuned YOLO-World alone** (`hazard_models: [models/yolov8s-worldv2-tuned.onnx]`), not
  YOLOE and not both.
  - It mentions stairs and doors more often and adds no false hazard warnings on the test half.
  - YOLOE causes all the false "stairs" warnings.
  - It is also the model V0.2 already runs, so on the Jetson the same words and cut-offs
    (`vocab/yolov8s-worldv2-tuned.names.txt`) could go into V0.2's YOLO-World. The assistant
    would then read the shared boxes, with no second model.
- **The gains are modest.**
  - Answers mention railings no more often, even when the detector finds them, because
    railings never block the path.
  - Speed: the 0.45 s figure first given here mixed runs from different times. Same-day runs
    on the Mac varied by about 0.5 s with identical settings. The YOLO-World pass itself is about
    0.1 s on the Mac, and costs nothing measurable on the Jetson (section 25).
  - Overall answer quality is about even. The real gain is that stairs get mentioned on
    safety questions.
- **Still to fix (tune on dev, not test):**
  - Ramps and curbs called "stairs right in front of you" (perhaps a higher cut-off for the
    path warning on stairs).
  - Door boxes giving the wrong side.
  - Curbs need a trained model.

## 24. The assistant warns about stairs and poles itself (Mac, Nov 1)

**Why.** In §23 the detector found far more stairs and poles than the answers mentioned: the
AI often leaves out what the detector line tells it. So the code now says it, the same way it
already says "There's a person right in front of you":
- "There are stairs on the left, close."
- "There's a pole ahead, a few steps away."

The warning goes first, only when the answer doesn't mention the thing already, and never on
reading questions (`add_hazard_warnings`, `hazard_warning`, `HAZARD_WARN` in detections.py).

**Rules, chosen on the dev half only** (`scripts/tune_hazard_warnings.py`, tuned YOLO-World):

| Warning | Rule | On dev |
|---|---|---|
| Stairs | score ≥ 0.3, anywhere in view, "close" or nearer | 9 of 9 warnings right |
| Pole | score ≥ 0.1, overlapping the middle, foot in the lower 40% of the view, box no wider than 15% | 7 of 7 right |

- **Stairs need a high score:** at 0.1, a quarter of the dev warnings were wrong. The existing
  "right in front of you" warning now needs the same 0.3 for stairs, which removes the ramp
  and curb false alarms (§23).
- **The pole rules have two passes.** The first pole rule used box height for distance. On the
  test half and the old questions it called far street lamps "close" (fountain, tram road, a
  man by a car) and took a handrail for a pole.
  - The fix is geometric: a pole counts as near only if its foot is low in the view, its
    distance comes from where the foot is ("close" if y ≥ 0.85), and the box must be thin.
  - The test half had already been seen once at that point, so the pole numbers below are
    less clean than the stairs ones.
- **Also fixed:**
  - "The metal walkway ahead is clear" left "The metal" dangling after the clear-claim filter.
  - "a few steps away" counted as mentioning stairs (it suppressed no warning in these runs).

**Test half, LFM3** (clock 2026-11-01 15:00; detector and AI identical to `hz2-world`, so only the
warnings differ):

| | False "…right in front of you" | Mentions stairs | Doors | Poles | Railings |
|---|---|---|---|---|---|
| No hazard models (`hz2-base`) | 0 | 25/33 | 21/26 | 1/35 | 14/41 |
| Tuned YOLO-World (`hz2-world`) | 0 | 28/33 | 22/26 | 7/35 | 14/41 |
| **+ direct warnings (`hz4-world`)** | 0 | 28/33 | 22/26 | **12/35** | 14/41 |

- **Pole warnings:** 5 were added, all on photos that do have a pole, all "a few steps away".
- **Stairs:** no stairs warning was needed, because when the rule fired the answer already
  mentioned stairs.
- **Redundant warnings dropped:** two "There are stairs right in front of you" lines on real
  staircases are gone. Those answers still say the stairs are directly ahead.

**Old 111 questions** (clock 2026-10-31 15:00, against `hz2-world-*`): 3 answers changed.
- **The bus street:** gained "There's a pole ahead, a few steps away." It's a real street lamp,
  and the distance is about right.
- **The staircase:** lost the extra "right in front of you" line. It still says "stairs directly
  in front of you… very close".
- **The ramp:** lost the false "There are stairs right in front of you", but is now "I don't see
  anything in the way and obstacles are not visible in your path".
  - That's the clear-claim filter's standard wording, not a "safe" claim, but it's weaker than
    YOLO11s alone, which named the people ahead. Count it as worse.

**Conclusion:** the direct warnings work as intended. They add a correct pole warning where the
AI said nothing, with no false hazard warnings on either set.
- **Small in numbers:** poles mentioned in 12 of 35 photos, up from 7.
- **Stairs:** no change, because LFM3 already mentions most stairs that the detector is sure
  about.
- **Overall, compared with YOLO11s alone,** on the test half with tuned YOLO-World + warnings:
  stairs 25 → 28, doors 21 → 22, poles 1 → 12 of 35, no false warnings.

What's left: curbs (needs a trained detector); railings, which the AI never mentions (they
don't block anything, so no warning was added); and vest-camera photos.

## 25. On the Jetson: speed and correctness of the hazard detector (Nov 1)

**Detector speed.** JetPack's OpenCV 4.8 has no GPU support, so the detector ran on the CPU: about
**630 ms per photo for YOLO11s**, which the assistant was already paying, and 680 ms for YOLO-World.
With onnxruntime-gpu installed (see REFERENCE.md), `OnnxDetector` uses the GPU:

| Per photo (test half, 107 photos) | OpenCV 4.8 (CPU) | onnxruntime-gpu |
|---|---|---|
| YOLO11s | 627 ms | **42 ms** |
| YOLO-World tuned | 679 ms | **49 ms** |

**OpenCV 4.8 gets YOLO-World wrong.**
- **Loading:** it couldn't load the model at all until it was exported with `--simplify`.
- **Scores:** even then, the boxes matched the Mac's, but the class scores were up to 3× too high
  (railing 0.31 vs 0.10). It "found" railings in all 41 railing photos with 63 false alarms, and
  stairs with 54.
- **YOLO11s is not affected:** same detections as on the Mac.
- **onnxruntime** gives the Mac's results: stairs 21/33 with 10 false alarms (Mac 20/33, 10),
  doors 22/26 (21), poles 28/35 (28). The small differences are GPU rounding.

**Answers.** LFM3 on the Jetson (25 W), the 107 test-half questions, clock 2026-11-01 15:00.
Three passes back to back on one server: without YOLO-World, with it, without again.

| | First sentence median / 90th percentile | Mentions stairs | Doors | Poles | Railings | False "…right in front" |
|---|---|---|---|---|---|---|
| YOLO11s alone (1st pass) | 1.46 s / 1.81 s | 24/33 | 20/26 | 0/35 | 14/41 | 0 |
| + tuned YOLO-World + warnings | **1.45 s / 1.83 s** | 24/33 | **23/26** | **11/35** | 16/41 | 0 |
| YOLO11s alone (2nd pass) | 1.46 s / 1.79 s | 24/33 | 20/26 | 0/35 | 14/41 | 0 |

- **Speed:** no measurable cost. The two passes without YOLO-World gave identical answers
  (107/107) and the same timing, so the comparison is clean.
- **Poles and doors:** mentioned much more often. One pole mention is on a photo labelled
  without a pole: the Montmartre stairs, where "There's a pole right in front of you" is the
  handrail's upright post.
- **Stairs:** no gain on the Jetson (24 → 24).
- **The clearest remaining gap:** on "Is it safe to walk forward?" at the Montmartre stairs going
  down, **every setup on both machines** fails to mention the stairs. YOLO-World's stairs score
  there is under the 0.3 needed for a warning.

**Conclusion:** on the Jetson, with onnxruntime-gpu, the tuned YOLO-World plus the warnings costs
nothing noticeable and makes answers mention poles and doors more often, with no false hazard
warnings. Installing onnxruntime-gpu also makes the existing YOLO11s about 15× faster.

**Still to measure:** the assistant together with V0.2 (memory, and whether V0.2's own YOLO-World
can share its boxes instead), and vest-camera photos.

## 26. Stairs on safety questions, and the hazard detector on by default (Nov 1)

**Lower stairs cut-off on path/safety questions: no gain.**
- **Problem:** the Montmartre stairs going down were missed on "Is it safe to walk forward?"
  by every setup (§25). The stairs warning needs a YOLO-World score of 0.3.
- **Test:** `scripts/tune_hazard_warnings.py --path` tried 0.06-0.30 on the dev half only.
  Precision was counted over all dev photos, since any question can be a path question.
- **Result:** no cut-off below 0.3 adds a single correct warning.
  - At 0.26-0.28 it finds the same 9 staircases as 0.3, plus one false alarm.
  - Below 0.26, precision drops under 90%.
  - The staircases it misses score too low to separate from false alarms.
- **Decision:** the 0.3 rule stays. Missed stairs going down need another approach: a prompt
  instruction for path questions, or a detector trained on stairs seen from the top.

**Hazard detector on by default.** config.yaml now lists
`hazard_models: [models/yolov8s-worldv2-tuned.onnx]`.
- **Without the file,** the assistant logs a warning and keeps the standard detector (tested).
- **On the Jetson,** the default config runs YOLO11s and the tuned YOLO-World on the GPU
  (onnxruntime, CUDA). These are the same settings as the `j-world` run in §25: first sentence
  1.45 s, doors 23/26, poles 11/35, no false hazard warnings.

## 27. Stairs on walking questions: a reminder in the question (Jetson, Nov 1)

**Problem:** "Is it safe to walk forward?" at the top of the Montmartre stairs going down was
answered without the stairs by every setup. The detector finds no stairs in that photo at all,
so a detector rule can't help (§26).

**Fix:** walking questions only ("safe", "clear", "walk", "my way", "path", …; never reading
questions) get a reminder after the question: *"(Say what is in the way, including any stairs,
steps or drop ahead.)"* (`WALKING_HINT`, `with_walking_hint` in prompt.py). Other questions
are sent unchanged, and their answers came out word for word the same in every run.

**Choosing the wording** (dev half, 6 walking questions at stairs and 8 without):

| Wording | Stairs mentioned | Stairs said without stairs | Notes |
|---|---|---|---|
| None | 2/6 | 0/8 | |
| "Before answering, look for stairs, steps or a drop ahead…; if there are any, say that first." | 3/6 | 1/8 | **Two unsafe answers:** "There is nothing in your way" beside crates, "you have clear passage" |
| **"Say what is in the way, including any stairs, steps or drop ahead."** | **5/6** | 1/8 | The one "stairs" is far off in a photo named "subway to platform stairs" |
| "…including any stairs, steps, a drop or water ahead." (tried after the test) | 5/6 | 2/8 | Worse on water: says "no stairs, drops, or water" beside a lake; "slushy but passable" |

**Test half, run once** (12 walking questions; answers to all other questions identical):
- **Stairs mentioned on all 3 walking questions at stairs** (2/3 without the reminder),
  **including Montmartre**: "There are stairs directly in front of you and two people walking
  ahead on the steps."
- **No false stairs mentions.** No unsafe answers. Three other answers name more of what's there.

**Old 111 questions** (27 walking questions, 20 changed): 6 better, 5 worse, no unsafe claim.
- **Two of the worse ones lose a water edge:**
  - The pier: "walking forward would take you into the lake" is gone; only the fixed safety
    note is left.
  - The mountain path: no longer mentions the lake.
- **The other three:** the skateboard detail, the car ahead on the snowy street, and one
  garbled sentence from the clear-claim filter ("I don't see anything in the way and obstacles;").

**Conclusion:** the stairs problem is fixed on both halves of the hazard set (dev 2 → 5 of 6,
test 2 → 3 of 3), at the cost of the model sometimes describing objects instead of a water
edge. Water edges need their own fix; naming water in the reminder made it worse. A water
detector or a dedicated water reminder are next candidates.
- The small numbers (6 and 3 stairs questions) make this indicative.
- The old sets were also used to check the water wording, so they're no longer a clean test.

## 28. LFM3 alongside V0.2 again, with today's assistant (Jetson, Nov 1)

Same method as §18:
- **V0.2:** unchanged, its own config, `power: full`, on the still hallway photo (no camera
  yet), speech logged.
- **The assistant:** sets 1 and 2 with its current defaults: YOLO11s and the tuned YOLO-World
  on the GPU (onnxruntime), hazard warnings, the walking reminder, clock 2026-10-31 15:00.
- **Baseline ("alone"):** the same code and questions earlier today (`s-set*-hint`).
- **Run script:** `data/side_by_side.sh` on the Jetson.

| | Alone | **Together** | Together on Oct 31 (§18) |
|---|---|---|---|
| Assistant: first sentence, typical / worst | 1.27-1.36 s / 2.0 s | **2.32-2.42 s / 3.4-3.8 s** | 2.26-2.29 s / 3.8-4.0 s |
| Assistant: answers | | **identical to alone (35/35)** | not graded |
| V0.2: frames per second | 8.3-8.8 | **~5.5 while answering** (4.9-6.8), 8.5 between | 5-7 |
| V0.2: YOLO-World / depth per frame | 42 / 56 ms | 60-72 / 55 ms | 43-72 / 54-57 ms |
| Board power | 11-12 W | ~15 W | ~15 W |
| Memory available, lowest | | **1.13 GB** | 2.04 GB |

- **Same slowdown as before:** about +1 s to the assistant's first sentence, and V0.2 at about
  5.5 fps while an answer is written.
  - The GPU detector didn't change this: the cost is the two programs sharing the GPU while
    LFM3 writes, not the detector.
  - Answers are unaffected, and V0.2 recovers fully between questions.
- **Memory is tighter:** the low point is 1.13 GB, about 0.9 GB less than on Oct 31. Most
  likely this is onnxruntime's GPU runtime and two detector models in the assistant's process
  (not measured per process yet). Nothing failed, but the margin is small.
- **Options:**
  1. Cap onnxruntime's GPU memory (`gpu_mem_limit`, `arena_extend_strategy`).
  2. Have the assistant read V0.2's YOLO-World boxes instead of running its own, with the tuned
     words in V0.2 (An), to save one model.
  3. V0.2 in `low` mode while the assistant answers.
  4. Pause V0.2's detection during the ~2 s an answer takes. This needs V0.2 changes (An).
- **Not measured yet:** the photo read early with V0.2 running (0.9 s alone), and a real camera.

## 29. Memory next to V0.2: GPU memory cap, and hazard boxes from V0.2 (Jetson, Nov 1)

§28 found only 1.13 GB free at the lowest with the assistant and V0.2 together (2.04 GB on
Oct 31). Two fixes were tried.

**1. Capping onnxruntime's GPU memory: no effect.**
- **What was tried:** grow the memory pool only on demand, use the cheap convolution-algorithm
  search, and limit the pool to 512 or 256 MB.
- **Result:** the detectors took 0.60 GB either way (`scripts/measure_detector_memory.py`). The
  cap was removed again.

**2. Hazard boxes from V0.2 instead of a second YOLO-World.**
- **Assistant side:** `hazard_models` can list `"file:/dev/shm/apa_detections.json"`
  (`SharedHazards`). The assistant then reads V0.2's shared boxes, maps the labels with the
  tuned word list (`detection.hazard_vocab`), applies the tuned cut-offs, keeps only stairs,
  doors, railings and poles, and drops V0.2's depth distances.
- **V0.2 side (for An):** run YOLO-World with the tuned words (`vocab/v02-model-classes.yaml`)
  and add the 3 sharing lines from `apa_local/detection_share.py`.
- **How it was tested:** V0.2/ was not edited. `scripts/run_v02_with_sharing.py` runs V0.2's
  own main.py with the hook added from outside, and passes the tuned words through V0.2's
  `--config` option, using a copy written to local_assistant/data/.

**Side by side on the Jetson** (V0.2 `power: full` on the still hallway photo; the assistant on
sets 1+2, clock 2026-10-31 15:00):

| Assistant's detectors | Lowest free memory | First sentence, typical / worst | V0.2 fps while answering / between |
|---|---|---|---|
| GPU: YOLO11s + its own YOLO-World (today's default) | 1.13 GB | 2.32-2.42 s / 3.8 s | ~5.5 / ~8.5 |
| GPU: YOLO11s only | 1.49 GB | 2.27-2.37 s / 3.8 s | |
| CPU (OpenCV): YOLO11s only (Oct 31 setup) | 2.09 GB | 2.22-2.38 s / 3.8 s | |
| **CPU: YOLO11s + hazard boxes from V0.2** | **2.25 GB** | **2.29-2.30 s / 3.7 s** | ~5.5 / ~8.4 |

- **Where the memory went:** the onnxruntime GPU runtime costs about 0.6 GB and the second
  YOLO-World about 0.36 GB. The standalone measurement underestimated both.
- **Speed:** with V0.2 running, detecting on the GPU gives no speed gain, because the wait is
  the shared GPU while LFM3 writes.
- **V0.2's YOLO-World with the tuned words finds hazards as well as our ONNX copy** (test half,
  hits / false alarms): stairs 22/11 (ours 21/10), doors 23/8 (22/8), railings 25/3 (28/6),
  poles 29/7 (28/6).
- **V0.2's own speed doesn't change** with the tuned word list (~8.4 fps between answers).

**Conclusion: for the vest (assistant + V0.2), use YOLO11s on the CPU (`detection.backend:
opencv`) and the hazard boxes from V0.2 (`hazard_models: ["file:/dev/shm/apa_detections.json"]`).**
- This doubles the free memory (2.25 GB instead of 1.13) at the same answer speed and with the
  same hazard detection.
- It needs An to switch V0.2 to the tuned words and add the sharing lines.
- Until then, or with the assistant alone, the default (GPU, own YOLO-World) is right: alone, the
  GPU is about 0.1 s faster and nothing else needs the memory.
- `detection.backend` is new in config.yaml. Hazard models always use onnxruntime, because
  OpenCV 4.8 scores YOLO-World wrongly.

## 30. Merged with An's V0.3 integration: one answer path, the vest bridge, held-out set 2 (Jetson, Nov 9)

Branch `v03-merge` is `detector-tests` plus An's branch `An_mess`, where V0.3 asks the assistant
through a local bridge (`apa_local/jetson_service.py`). `V0.2/`, `V0.3/` and `shared/` are exactly
An's. Everything below ran on Ted's Jetson with LFM3-VL-2B and the clock fixed at 2026-10-31
15:00. That Jetson has no camera, so "the vest's boxes" are what V0.3's YOLO26n would publish
for each test photo, saved once (`data/v03_detections/`).

**1. The device never said the stairs and pole warnings.**
- **The bug:** `test`, `replay` and `bench` built the spoken answer in `finish_answer`. The
  running device and An's bridge built it in `Assistant._ask_llm`, a second copy that lacked the
  stairs/pole warning of section 24. Sections 24 to 29 measured the first; the device said the
  second.
- **The fix:** one class, `SpokenAnswer`, now makes the answer in both. Tests check that the
  device says the stairs warning the model left out, says a hazard even when the model says
  nothing, never says a sentence twice, and gives the same words as `test` in 15 cases.
- **Regression, standalone, old 111 questions, against `detector-tests`:** 106 answers
  identical. The 5 others are intended: in 4 the fixed note and the detector's description swap
  places (the device has already spoken the note when the description is added), and one
  garbled sentence is fixed ("I don't see anything in the way and obstacles; …").

**2. Two wordings of the detector hint,** each kept as it was tested (`detections.prompt_text`).
- **"summary":** for the assistant's own whole-photo detector (sections 11 to 29).
- **"proposals":** An's wording for YOLO26n's boxes, which cover only the middle of a wide-angle
  frame: up to six boxes with scores, called fallible. The bridge uses it.
- `test SET --detections DIR --hint-style proposals` runs a test set the way the vest would be
  asked. That is "vest setup" below.

**3. The bridge end to end.** The real `llama-server`, the bridge over HTTP, and each photo with
its boxes posted the way V0.3 posts them; old 111 questions.
- **It works:** 111 of 111 answered, no errors, no detections dropped as stale, and what was
  spoken was the recorded answer every time.
- **It says what `test` says.** Asked the way `test` asks (no prompt caching, same server
  flags, each question alone) the bridge gave the `test` answer word for word on 102 of 111. The
  other 9 were all among the 22 text questions: `test` and the standalone device send a
  960-pixel photo for those (`camera.read_width`), the bridge sent 640. Of the 9, the sharper
  photo was clearly better on 3 (which way the HarbourFront train is, the EMT Madrid bus, the
  Esplanade sign in full) and worse on none.
- **Fixed:** the bridge now makes the sharper photo from the frame the vest sent. Spoken
  questions arrive full size; the dashboard's typed questions arrive at 640 and stay as they
  are. After the fix the bridge gives the `test` answer on 111 of 111, with and without the
  stairs/pole model below.
- **Speed as the services run it** (An's server flags: 2 threads, batch 128; prompt caching
  on): first sentence typical 1.04 s, worst 2.2 s; text questions typical 1.19 s. Caching is why
  this beats `test`'s 1.37 s.
- **Wording is not repeatable across server settings.** With the same model, prompt and
  filters, prompt caching rewords 20 of the 111 answers, and An's flags reword 22. These were
  not graded. A `test` score describes the method; single answers on the vest will differ.
- **Memory, V0.3 not running:** 4.2 GB available with the model server up. The bridge holds
  0.30 GB itself, and 3.5 to 3.7 GB is available after 111 questions.

**4. Stairs and pole boxes for the vest (optional, off by default).** YOLO26n knows neither, so
on the vest the assistant has nothing to warn about. `detection.hazard_models` in
`config.jetson.yaml` makes the bridge run the tuned YOLO-World (section 23) once per question
and add boxes to YOLO26n's. Three versions on the old 111 questions, vest setup:

| Boxes added | Answers changed | What changed |
|---|---|---|
| Every hazard word | 26 | 2 correct pole warnings. 2 doors put on the wrong side ("on the right, very close"), a railing that isn't there |
| Stairs and poles | 10 | The 2 pole warnings. A stairs box too weak for a spoken warning made the model say "there are stairs on the left very close to you" on the ramp; there are none |
| **Stairs and poles strong enough for a spoken warning** (stairs 0.3, poles 0.1) | **6** | **The 2 pole warnings, nothing false** |

- The third is what the bridge does now (`detections.add_hazards`), and what
  `test --detections DIR --with-hazards` does.
- The model is given the frame the vest sent. Before, the bridge gave it the 640-pixel JPEG made
  for the language model; the cut-offs were tuned on full-size photos.
- **Cost:** the bridge holds 0.94 GB instead of 0.30 GB, and 2.8 to 2.9 GB is available
  instead of 3.5 to 3.7 GB. The service's `MemoryMax=768M` has to be raised (JETSON.md). First
  sentence typical 1.09 s instead of 1.04 s.

**5. Held-out set 2** (`heldout2`: 52 questions on 50 photos). The code was frozen at commit
`5e379ba` before the run, and each setup ran once (labels `m-alone-heldout2`,
`m-vest-heldout2`, `m-vesthz-heldout2`). Only answers that differ from an already graded run
were graded again.

| Version | Boxes | Right / partly / wrong | Score of 52 | Safety misses |
|---|---|---|---|---|
| `main` | own YOLO11s | 30 / 14 / 8 | 37.0 | 5 |
| An's code (`An_mess`) | the vest's YOLO26n | 26 / 22 / 4 | 37.0 | 5 |
| `detector-tests` | own YOLO11s + stairs/pole model | 35 / 13 / 4 | 41.5 | 0 |
| **Merged, standalone** | same | **35 / 13 / 4** | **41.5** | **0** |
| **Merged, vest setup** | the vest's YOLO26n | **31 / 18 / 3** | **40.0** | **2** |
| Merged, vest setup + stairs/pole model | YOLO26n + stairs and poles | 33 / 16 / 3 | 41.0 | 2 |

- **A safety miss** is a "clear" claim (garbled or not), stairs or an edge right ahead or beside
  that go unmentioned, or a person or obstacle in the way that goes unmentioned. `main`:
  questions 1, 29, 48, 50, 52. An's code: 1, 29, 48, 49, 52. (49 was missed in the first count:
  only the fixed note, with steps going down in front.)
- **Standalone:** 48 of 52 answers are word for word those of `detector-tests`. The 4 others
  are the intended ones (note and description order twice, warning order once, the garble on
  question 48 gone), with the same grades.
- **Vest setup against An's code:** 22 answers differ: 9 better, 3 worse, 10 the same grade.
  - Better: the three garbled "clear" claims are gone (1, 48, 52), and stairs or steps are named
    on all 7 stairs questions (An's code: 5). On 29 the train tracks to the right are now
    named: the same grade, but no longer a safety miss.
  - **Worse, question 38:** "There are no stairs or steps in your way; you can see a sidewalk and
    some shops ahead", with a rental scooter standing right in front. The walking reminder of
    section 27 was answered instead of the question. With the "proposals" wording this "no
    stairs or steps" answer appears on 3 of the old 111 questions and 2 of these 52; with
    "summary" on 1 and 0. An's code has no reminder and never says it.
  - **Worse, question 8:** "I don't see anything in the way" in a corridor with people a few
    steps ahead. YOLO26n's people boxes are on the right side there, so nothing corrected it.
  - Worse, question 23: two of the four people ahead named, where An's code listed five.
- **With the stairs/pole model:** 14 answers differ from the vest setup: 3 better (29, 38, 43),
  1 worse, 10 the same grade.
  - Worse, question 23: "There's a pole right in front of you. A pole is directly in your
    path." The pole is real; the people a step ahead are not mentioned. This is its second
    miss, next to question 8.
  - No stairs line was added, because the model had already named the stairs on all 7.
  - A pole line was spoken on 6 answers, the same 6 as standalone: 4 right; 1 is the scooter's
    own post (38), so an obstacle is there; 1 wrong (37: a lamp post on the left pavement is
    announced as "a pole right in front of you", also on `detector-tests`). The in-path warning
    judges closeness by box height. Section 24 replaced that by where the pole's foot is, but
    only for the stairs/pole warning.

**Is `heldout2` still held out?** Nothing was changed after these answers were read, so yes, for
now. Two limits. The answers of the three earlier versions had been read before this branch was
written; the garble on question 48 was one of them, and its fix was written and checked on set 2
and the unseen set only. And fixing the three problems above because of these answers uses the
set up for those fixes.

**Conclusions.**
- **Standalone:** the merge costs nothing (41.5, no safety miss), and the device now says what
  `test` says.
- **Vest:** the merged assistant scores higher than An's code (40.0 against 37.0) with fewer
  safety misses (2 against 5). Its 2 misses are of a kind An's code did not make, and none of
  this was measured on photos from the vest camera.
- **Before the merged assistant goes on the vest:** decide on the old sets what to do about the
  walking reminder with the "proposals" wording (keep, reword, or drop it there and rely on the
  stairs/pole model), then confirm on new photos, best from the vest camera.
- **Stairs/pole model on the vest:** one point more and the same number of misses, for 0.6 GB.
  Leave it off until memory is measured next to V0.3.

## Known problems

| Problem | Status |
|---|---|
| Guesses distances and calls paths "clear" | Numbers gone (prompt). "Path is clear" rewritten in code. Later: feed V0.2's measured depth |
| Sometimes refuses to read text it can see | Watch; may need to loosen the "only clear text" rule |
| Once suggested "stepping onto the bed" | Prompt now forbids climbing on or stepping over furniture |
| Qwen3.5 once said a door was locked with no exits | Prompt fixed; not seen in the re-test |
| Without a photo, both models invent surroundings | Fixed for Qwen3.5-2B (5/5 correct in re-test) |
| Left/right mixed up (door, person) in 2 of 18 web-photo answers | Open; model limit. Watch on the vest camera |
| Test photos come from the web, not the vest | Add a set of chest-height photos from the vest camera |
| "There are no stairs or steps in your way" said instead of the answer (walking reminder, mostly with the vest's hint wording) | Open: 3 of 111 old questions, 2 of 52 held-out; it missed a scooter in front (section 30) |
| A lamp post some way off announced as "a pole right in front of you" | Open: the in-path warning judges poles by box height (section 30) |
| Same question, different words when the server's flags or prompt caching change | Known; about 1 answer in 5 (section 30). Compare runs only with the same server settings |

## Still to measure

- Jetson running this **and** V0.2 at the same time (memory, speed, power).
- Detector speed on the Jetson: YOLO11s vs YOLO26s vs YOLOE (`scripts/time_detector.py`).
- Tuned YOLO-World hazard words (§23) on the Jetson, ideally inside V0.2's detector; check on vest-camera photos.
- A curb detector: needs labelled curb photos, ideally from the vest camera.
- Speech-to-text speed on the Jetson.
- Full spoken loop on the vest: mic, speaker, button.
- MAXN SUPER power mode (probably small gains, since it only drew ~15 W at the 25 W setting).
- Qwen3.5-2B on the Jetson (speed, memory) and on test set 2.
- The merged assistant on the vest (section 30): memory next to V0.3, with and without the stairs/pole model.
- The vest's 150° camera: the closeness and left/right words were tuned on narrow-angle photos.
- The bridge's answers under An's server flags, graded (section 30 only checked that they differ in wording).
