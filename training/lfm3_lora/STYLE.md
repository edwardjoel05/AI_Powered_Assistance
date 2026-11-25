# Answer style (from Ted's two style rounds, Nov 24 2026)

> Copy of `data/labels/STYLE.md` (the labelling agents read that one; `data/` is not in git). Keep the two the same.

Ted picked from 40 photos: round 1 compared 4 very different styles; round 2 compared 3
variants of the winner. His 40 picks, with his fact corrections, are in
`train-style.jsonl` and count as training labels. **This file overrides
LABELING_README.md where they differ.**

## The style

**Direct and practical: answer first, then where it is.** The "scene" style (painting
the whole place) lost 19 of 20 times. Within the direct style Ted picked all three
lengths about equally, so vary the length to fit the question:

| Length | Roughly a third of answers | Use it when |
|---|---|---|
| **Short**: one sentence, about 6–14 words | "There's an arched entrance straight ahead, across the brick plaza." | The question has one answer: find, is there X, read a short sign |
| **Guide**: one sentence, about 15–28 words | "A metal drain grate is close ahead, slightly to your left, and a curb with a strip of leaves runs along your right." | Walking questions, and anything where a second thing nearby matters |
| **Friendly**: two short natural sentences | "Just one person, far off on your left. Ahead of you is an open brick plaza leading to an arched entrance." | General, seating and people questions; when the answer needs a second sentence anyway |

- **Mention the next obstacle or option, not only the thing asked for.** Ted added these
  himself: a curb a few steps before the door, a lift parked on the right-hand path,
  stools straight ahead as well as the bench, a wider walkway far on the right.
- Natural openers are fine ("You have a few options.", "It's right in front of you.").
  **Never "Heads up"** (Ted's note). No filler.
- Materials only when they help: "glass doors" is fine but not required; "doors" is enough.
- Don't over-explain glare or blur. If the walkway is visible, say what's there ("A brick
  walkway goes ahead, with a low stone wall on your left.") rather than leading with the sun.

## Getting the facts right (Ted corrected 14 of 40 answers)

Every correction was about **where things are**, not wording. The model copies our
mistakes, so these matter more than style:

1. **The bottom edge of the frame is about a step ahead of the user's feet,** not under
   them. A curb or road edge near the bottom of the frame is *ahead* of the user. Don't
   conclude the user is standing in the road from what's at the bottom of the frame:
   twice the user was on the sidewalk with the curb just ahead and to the right.
2. **Left and right in the wide fisheye view:** judge by where the object meets the ground
   relative to the image's centre line, not by where its top leans. Things that span the
   centre are "right in front of you" (the crane truck).
3. **Stairs: say where they start and which way they go.** If the bottom step is on the
   left behind a railing, say so ("you'd go around the railing"). If you can't tell
   whether a flight goes up or down, say you can't tell. Ted's corrections: two flights
   were going *down* and one going *up* where Claude couldn't tell or guessed wrong.
4. **Railings usually mean a level change.** Look for stairs or a ramp next to them, and
   say which side they go down on if you can see it.
5. **The user may already be on the stairs** (Ted's check, Nov 24): on a staircase, a
   view of the next flight or the landing below often means the user is mid-flight. Steps
   filling the bottom of the frame = you're on them; say which way ("You're on stairs going
   down"). Answers that ignore this were marked wrong.
6. When unsure about a hazard (curb, steps, a drop, a vehicle moving), say what you see
   and that you can't tell. It's better than a confident wrong answer.

## Examples (Ted's picks, after his corrections)

- *Is there anything in front of me?* (outdoor stairs) → "There's a big set of outdoor
  stairs going up just a few steps ahead. If you want a railing, there's one up the middle
  and one on the right."
- *Where's the door?* → "It's right in front of you. Watch for a short set of steps going
  up first, then the glass doors are at the top."
- *Where are the stairs?* → "The stairs start on your left and go up behind the white
  railing in front of you, so you'd go around the railing to reach them."
- *Is there a step down here?* → "Yes, past the railing in front of you there are stairs
  going down to your right."
- *What's in front of me?* → "A person is standing close ahead at the curb, next to a red
  crane truck parked right in front of you."
- *Is there a crosswalk?* → "There's a crosswalk up ahead on your left. You're on the
  sidewalk, and the curb is very close ahead to your right."
- *Is anything in my way?* → "A lamp post is close on your left, and a person is ahead
  walking away."
- *What does that sign say?* → "The screen ahead on the left says Learning Commons,
  partly hidden by the door; the smaller text under it is too small to read."
- *Is there somewhere to sit?* → "You have a few options. There's a wooden bench along the
  wall on your left, and high tables with stools straight ahead and on your right."
- *Is the road clear?* → "There are vehicles ahead: a white van and a few cars along the
  road on your left, and a red truck far away. The curb is close on your right."
