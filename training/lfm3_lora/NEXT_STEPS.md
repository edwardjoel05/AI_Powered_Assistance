# Campus LoRA: where we are and what's next (saved Nov 24 2026)

## Where we are
Full write-up with every number and method: [RESULTS.md](RESULTS.md). How to run each step: [README.md](README.md).

- **Data:** 3,210 frames captured (vest, Nov 24). Selected 468 train / 132 test, plus 74 non-campus
  photos (`general_3`).
- **Labels:** 1,581 train answers (v2) and 396 test answers. Style is in `data/labels/STYLE.md`.
  Ted checked hazard page 1: 9/100 answers were wrong, all of them stairs where the user was
  already on the stairs. Those are fixed or removed in v2. Ted has not checked the test answers.
- **Models:** the lab PC trained r8, r16, r32 and r16_lr5e-5 (`runs/`). **r16 was chosen.** r32 was
  no better and slower.
- **Blind A/B** on 396 test questions (2 Claude judges, `data/eval/`): campus r16 won 316, base
  won 22, 58 ties. Correct 90% vs 84%, useful 93% vs 55%, safe 96% vs 84%. Unsafe answers dropped
  from 40 to 6, serious errors from 24 to 2. Remaining issues: a few "you can walk straight"
  go-aheads, invented sign text, "far" said for things a few steps away.
- **Vest:** r16 is merged into the model, `~/models-campus/lfm3-vl-2b/` on the board. The drop-in
  `/etc/systemd/system/apa-local-llm.service.d/campus.conf` sets `MODEL_DIR=/home/aditano/models-campus`
  (a copy is in `V0.3/scripts/board-systemd/`). First sentence after a cold boot: 1.54 s median,
  1.75 s p90 (base 1.51 / 1.81). Undo: delete the drop-in, daemon-reload, restart apa-local-llm.
  - **Jetson gotcha:** restarting apa-local-llm after big file copies fails with an out-of-memory
    error on the 372 MB image buffer. Fix: stop apa-v03 and apa-local-assistant, then
    `sync; echo 3 > /proc/sys/vm/drop_caches`, then start llm, assistant and v03. A cold boot is fine.
- **Merge recipe (Mac):** first `convert_lora_to_gguf.py --base-model-id LiquidAI/LFM3-VL-2B`,
  then `llama-export-lora -m LFM3-VL-2B-F16.gguf --lora <adapter>.gguf`, then
  `llama-quantize … Q4_K_M`. The tools are built from `llama.cpp-src` (export-lora is not in Homebrew).

## Next steps
1. **Ted wears the vest:** about 10 questions in a few spots. Turns are saved in
   `local_assistant/data/vest_turns/` on the board, for review.
2. **Done Nov 24: v2 retrain = no gain; r16 stays on the vest.** r16_v2 (same settings, v2 labels;
   val loss 0.964 vs 0.966) answered the 396 test questions; blind A/B vs r16 (2 Claude judges,
   only the 353 differing answers judged, 43 identical = ties): r16 76, v2 75, tie 245. Stairs/
   curb/railing questions: 49 vs 53. Wrong-and-matters answers: r16 3, v2 8. Files:
   `runs/r16_v2/`, `data/eval/r16v2.jsonl`, `verdicts_campus_vs_r16v2.jsonl`. Lesson: fixing 9
   labels by hand is too small to move the model; the stair/distance errors need a bigger signal
   (step 4).
3. **Optional checks:**
   - `data/labels/check-hazards-2.html` and `check-hazards-3.html`. Mark only the wrong
     answers; unmarked means right.
   - A test-answer check page: `make_check_page.py test.jsonl --kinds walking find`.
4. **Optional novelty work** (about 3–5 days, not started): a geometry checker (big detector +
   metric depth + fisheye calibration over all frames) feeding auto fact-check, then GRPO/DPO
   with geometry rewards. Plan notes: `~/.claude/plans/so-what-do-you-goofy-bunny-*.md`.
5. **Cleanup:**
   - Delete the photos and tgz files from the lab PC and from OneDrive (`Attachments/` + root).
   - The board's `~/campus-photos` (3 sessions) stay until Ted says otherwise.
   - About 9 GB of merge files are in the Mac scratchpad.
6. **Deadline:** end of November; Thanksgiving is Thu Nov 26. The LoRA work is merged
   into `v03-merge` (one folder, `~/Projects/AI_Powered_Assistance`) and backed up on GitHub as
   branch `ted-nov-2026` (not main).
