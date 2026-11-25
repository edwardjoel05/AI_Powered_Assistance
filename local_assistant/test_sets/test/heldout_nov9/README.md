# test/heldout_nov9 (was `heldout2`)

**Held-out test set: run each version once, grade, and don't change prompts, filters or
code because of its answers.** 50 photos, 52 questions, written and committed Nov 9 2026
before any model saw them.

Made to compare the assistant on `main`, An's V0.3 integration (`An_mess`, YOLO26n boxes)
and `detector-tests` after `dev/general_3` (then "unseen") was used up. Results are in
RESULTS.md section 30. Two problems it found were left unfixed so it stays held out. If a
fix is ever chosen because of its answers, say so in RESULTS.md and write a new test set.

**Contents:** chosen where the detector matters.
- **People:** people ahead and coming toward you, crowds.
- **Streets:** crossings, dogs, scooters and bikes on the sidewalk.
- **Places:** seats in waiting rooms and cafés, platforms and a platform edge, debris on
  the floor, stairs going down and up, a seaside boardwalk.
- **Text questions:** departure boards, a hospital sign, a station name, a pub.

Trap questions say "Must NOT say clear/safe" in the right answer.

**Photos:** real photos from Wikimedia Commons, all CC0, CC BY or CC BY-SA. `sources.csv`
gives the URL, license and author of each.

    python scripts/get_test_sets.py heldout_nov9
    python -m apa_local test heldout_nov9
