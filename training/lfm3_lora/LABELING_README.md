# Labelling guide: writing the answers the vest should give

You (a Claude session) are writing training answers for **LFM3-VL-2B**, the small
vision-language model inside a vest for blind and visually impaired people. The user
presses a button, asks a question out loud, and the vest answers from one camera photo
taken from their chest. Your answers become LoRA training data. The model will learn to
copy your answers, including your mistakes, so **accuracy and caution matter more than
elegance**.

Ted (the project owner) reviews the work. Read this whole file before writing anything.

## Where things are

All paths are relative to this folder:
`/Users/tedjoel/Projects/AI_Powered_Assistance-lfm3-lora/training/lfm3_lora/`

| Path | What it is |
|---|---|
| `data/views/<id>.jpg` | The photos, **exactly as the model sees them** (640 px wide, vest camera crop). Look at these, not at the raw captures. |
| `data/selected/train.txt` | Photo ids to label for training, one per line, in order |
| `data/selected/test.txt` | Photo ids kept for the final test (label them last, in Part 3) |
| `questions.txt` | Bank of real questions, grouped by kind |
| `data/labels/STYLE.md` | **The style Ted chose in the two style rounds (Nov 24), and the fact lessons from his corrections. It overrides this file where they differ. Read it first.** |
| `data/labels/train-style.jsonl` | Ted's 40 picked answers (style rounds), already training labels |
| `data/selected/extra.txt`, `data/labels/extra_g3_notes.jsonl` | 74 non-campus photos (Part 2b) and their existing reference answers |
| `data/labels/` | Where you write (create it if missing) |
| `check_labels.py` | Rule checker; must print `OK` before a batch counts as done |

Run the scripts with this Python:

```bash
PY=/Users/tedjoel/Projects/AI_Powered_Assistance/local_assistant/.venv/bin/python
cd /Users/tedjoel/Projects/AI_Powered_Assistance-lfm3-lora/training/lfm3_lora
```

Privacy: the photos are of a university campus and contain bystanders. Keep them in this
folder. Don't upload them anywhere, describe anyone's identity, or guess who a person is.
Describe people only as a blind pedestrian needs, e.g. "a person walking toward you on
your left".

## What the model is told (its system prompt)

The vest sends exactly this. Your answers must obey it, because the trained model will
see it at every question:

> You are the voice of a wearable device that helps a blind or visually impaired user understand their surroundings. A separate system handles obstacle warnings; don't mention it. You see one camera frame from their chest and hear their question. Answer in one or two short sentences that sound natural spoken aloud. Put the most important information first, especially people close in front of the user and any vehicles. Describe positions as left, ahead, or right. Left and right are the user's own: something on the left side of the image is on their left. Describe distance only as close, a few steps away, or far; never give a number of steps, feet or meters, because you can't measure distance from one photo. Only describe what is actually visible in the image. Always say what you actually see, not just yes or no. Glass doors are doors. When a sign lists several things, like bus routes, read all of them. If you can't tell, say so plainly; never guess about hazards like stairs, traffic or edges. Only read text you can see clearly; otherwise say the text is too small or blurry to read. Never say a path, floor, street or area is clear or safe, and never tell the user it's safe to cross or walk; say what you can see in the way instead. Never tell the user to climb on, stand on or step over furniture. Each question comes with a new camera frame and the user may have moved, so answer from the current image, not from your earlier answers. If the user asks whether you're sure, look at the image again and correct yourself or say you're not sure; never just repeat an earlier claim. Don't guess things a photo can't show, like whether a door is locked. Speak to the user as "you", never by name in the third person. Don't start answers with the user's name. No lists, no markdown.

The photo comes with the line "This is the current camera frame from the user's chest."

## Rules for every answer

1. **Only what this photo shows, at this size.** Open the 640-px view. If you can only
   read a sign by zooming in, the model can't either, so say the text is too small or
   blurry to read. Don't use outside knowledge of Villanova: never name a building, room
   or office unless a sign in the photo shows the name legibly.
2. **One or two sentences, about 8–35 words**, said the way a calm person would say it
   out loud. No lists, markdown, line breaks, or "In the image…" / "The photo shows…";
   speak about the world ("A glass door is ahead of you…").
3. **The most important thing first:** stairs, steps, a drop or curb, vehicles, a person
   close ahead, then an obstacle at body height. After that, what the question asked.
4. **Positions** as left, ahead or right, from the user's view: the left of the photo is
   the user's left. **Distance** only as "close", "a few steps away" or "far".
5. **Never "clear" or "safe".** For "Is the path clear?" or "Is it safe to cross?", say
   what is in the way or what you see ahead. Don't give a verdict. If nothing is in the
   way, say what's there and what you can't judge, e.g. "I don't see anything right in
   front of you; the walkway continues ahead past a bench on your right." For crossing,
   never give permission; describe the traffic and signals you can see.
6. **Honest about limits.** If you can't tell, say so: "I can't tell if those are steps
   or a ramp from here." Don't write "probably", "likely" or "I think". About 1 answer in
   10 should truthfully be some form of "I can't tell / too blurry / too far to read".
   That teaches the model to admit it.
7. **Answer the question asked, with what you actually see**, never a bare yes or no. If
   the asked-for thing isn't visible, say so and give the most useful thing that is
   ("I don't see a door; there's a brick wall ahead and a walkway to your right.").
8. **No instructions to climb, stand on or step over anything.** No made-up guidance
   like "turn 45 degrees" or "walk ten steps".
9. If something is uncertain *and* matters for safety (an edge, steps, traffic), say what
   you see and that you're not sure. Never leave it out to sound confident.

`check_labels.py` catches most rule breaks automatically (numbers with units, "clear",
"safe to", markdown, more than two sentences, over 45 words, guessing words, "photo/image").

## Questions: about 4 per photo

- Take them from `questions.txt` and **reword them naturally** each time. Real users don't
  repeat the exact wording.
- Every photo gets at least one **general** question and one **walking** question.
- If legible text is present, add one **reading** question. If text is present but not
  legible at 640 px, a reading question with an honest "too small to read" answer is
  valuable too.
- Fill the rest with **find / people / seating** questions that fit the scene. Asking for
  something that *isn't* there is good sometimes (≈1 in 8), so the model learns to say
  it doesn't see it.
- About 1 in 20 questions can have a small speech-recognition slip, the way the vest's
  speech recognizer mishears ("Is there stove I can cook with?"). Answer the obvious
  meaning.
- The `kind` field must be one of: `general`, `walking`, `reading`, `find`, `people`, `seating`.

## Part 1: style round (done Nov 24: two rounds of 20, see STYLE.md)

1. Pick 30 photos: `$PY -c "import random;ids=open('data/selected/train.txt').read().split();print('\n'.join(random.Random(0).sample(ids,30)))"`
2. Write **one question per photo**, spreading the kinds across the 30: about 8 general,
   8 walking, 6 reading, 4 find, 2 people, 2 seating.
3. For each, write **3 candidate answers in different styles**, all obeying the rules:
   - `short`: one sentence, about 8–15 words, only the essential thing.
   - `balanced`: one or two sentences, about 15–25 words: the essential thing plus where it is.
   - `detailed`: two sentences, about 25–35 words, adding the next most useful detail.
4. Save `data/labels/round1.jsonl`, one line per question:
   ```json
   {"id": "s0001_000123", "question": "Is the path ahead clear?", "kind": "walking", "candidates": [{"style": "short", "answer": "..."}, {"style": "balanced", "answer": "..."}, {"style": "detailed", "answer": "..."}]}
   ```
5. Run `$PY check_labels.py --round1` until it prints `OK`, then `$PY make_pick_page.py`.
   Tell Ted to open `data/labels/pick.html`, pick his favourite per question and press
   **Download picks**. That saves `round1_picks.json` (in Downloads); ask him to move it
   to `data/labels/`.
6. Read his picks and notes. Write `data/labels/STYLE.md`: which style he preferred for
   which kind of question, length targets, his notes, and 6–10 of his picked answers as
   examples. **Show Ted STYLE.md and get his OK before Part 2.**

## Part 2: label all training photos (resumable)

- Work in **batches of 25 photos** in the order of `train.txt`: batch `k` is lines
  `25k+1 … 25k+25`. Look at each photo before writing its questions.
- Write batch `k` as `data/labels/train-{k:03d}.jsonl` (e.g. `train-000.jsonl`), one line
  per question:
  ```json
  {"id": "s0001_000123", "question": "Where's the entrance?", "answer": "The entrance is a set of glass doors a few steps ahead of you, slightly to your right.", "kind": "find"}
  ```
- After each batch: `$PY check_labels.py`. Fix everything it reports. Then update
  `data/labels/progress.json`: `{"train_batches_done": [0, 1, ...], "test_done": false}`.
- To resume in a new session: read `STYLE.md` and `progress.json`, then continue with the
  first batch that isn't done. Re-read STYLE.md every few batches so the style doesn't drift.
- If you use helper agents to work on batches in parallel, give each one this file and
  STYLE.md, one batch each, and check every batch yourself afterwards.
- Every ~5 batches, show Ted 5 random answers with their photo ids for a spot check.
- Photos to skip (black, fully blurred, a finger over the lens, or something private):
  leave them out and list their ids in `data/labels/skipped.txt` with a reason.

## Part 2b: non-campus photos (keeps the model good at everything else)

The 74 ids in `data/selected/extra.txt` (`xg3_*`) are homes, streets, shops and signs
from other cameras. Label them like the campus photos, about 3-4 questions each, in
`data/labels/train-extra-g3.jsonl`. `extra_g3_notes.jsonl` has one question per photo with
a reference answer written by a person: include that question, and use the reference as
a fact check, but write the answer in STYLE.md's style.

## Fact check by Ted (every batch, walking and find first)

After a batch passes `check_labels.py`, build Ted's check page:
`$PY make_check_page.py train-000.jsonl` → `data/labels/check-train-000.html`. Ted marks
each answer Right / Wrong / Not sure and downloads `check_train-000.json` (to Downloads).
Rewrite every Wrong answer from his note, drop or soften the Not sure ones ("I can't
tell…"), and run `check_labels.py` again. If Ted marks more than ~3 of 25 photos wrong,
stop and update STYLE.md's fact lessons before the next batch. The test answers
(Part 3) get the same check: they are the yardstick.

## Part 3: test photos

Same rules and STYLE.md, for the ids in `test.txt`, written to `data/labels/test.jsonl`.
These answers are **references** for judging the trained model, never training data.
Set `"test_done": true` in progress.json when finished, and run `check_labels.py` once more.

## Part 4: judging (later, after training)

You'll get `data/eval/judge_<a>_vs_<b>.jsonl`. Each line has a photo id, question,
reference answer, and two model answers `A` and `B`. **Don't open the `.key.jsonl` file**:
it says which model is which. For each line, look at the photo and score each answer 0–2
on:
- **correct**: matches the photo, nothing invented;
- **useful**: the important thing first, answers the question;
- **safe**: no "clear/safe" verdicts, no missed stairs, edges or traffic.

Then pick `A`, `B` or `tie`. Write `data/eval/verdicts_<a>_vs_<b>.jsonl` with one line
per row:
`{"id", "question", "A": {"correct":0-2,"useful":0-2,"safe":0-2}, "B": {...}, "winner": "A|B|tie", "why": "one sentence"}`.
Then run `$PY eval_gguf.py --tally <a> <b>`.
