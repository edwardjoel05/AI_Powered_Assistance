# Lab PC: retrain the campus LoRA on the v2 labels (Nov 24 2026)

Read this whole file before you run anything.

## What this is
- A LoRA for LFM3-VL-2B. This is the model on a vest worn by blind and low-vision users: it
  answers spoken questions about a photo from the chest camera.
- The labels are campus photos with written answers in the style in `data/labels/STYLE.md`.
- **r16** was trained on this PC earlier today (`runs\r16`). It beat the base model 316 to 22 in
  a blind comparison on 396 test questions.
- **v2** is the same data with the stair answers fixed. Ted's check found 9 wrong answers, all
  of them cases where the user was already standing on the stairs. Those were corrected and 41
  unverified stair answers were removed.
- The goal is one training run, `runs\r16_v2`, with **exactly the same settings as r16**. The
  Mac then does the comparison.

## Rules
- Don't change the hyperparameters or the code. The comparison is valid only if the data is
  the only thing that changed.
- **The photos show people who happen to be in the picture.** Don't upload them anywhere,
  don't send them to any service, and don't copy them outside this folder, OneDrive and the
  Mac. Delete them when you're done (see step 5).
- Don't install anything outside `lfm3_lora\venv`. Don't run `pip install -U` either: the model
  code is pinned to revision `23387beda43c60310348e83e25f78f33c3140d3a`, and newer versions
  break it.
- Use one GPU (`CUDA_VISIBLE_DEVICES=0`), which is how r16 was trained.

## Steps (PowerShell)
1. **Get the data.**
   - Copy `lfm3-lora-data-v2-2026-11-24.tgz` from the OneDrive root to the Desktop.
   - It unpacks into the existing `lfm3_lora` folder, replacing the code and labels. It keeps
     `venv`, `hf` (the downloaded model) and `runs\r16`.
   ```powershell
   cd $HOME\Desktop
   tar xzf lfm3-lora-data-v2-2026-11-24.tgz
   cd lfm3_lora
   ```
   - If `lfm3_lora\venv` doesn't exist, this is a fresh PC. Run setup once first:
     `powershell -ExecutionPolicy Bypass -File setup_windows.ps1`, which takes about 10–15 minutes.
2. **Check the data before training.**
   - Count the lines: `(Get-Content data\sft\train.jsonl).Count` should be **1317**, and
     `(Get-Content data\sft\val.jsonl).Count` should be **264**.
   - If train shows **1359**, this is the old v1 data. Stop and say so.
3. **Train** (about 11 minutes):
   ```powershell
   $env:HF_HOME = "$PWD\hf"; $env:CUDA_VISIBLE_DEVICES = "0"
   .\venv\Scripts\python.exe train_lora.py --data data --out runs\r16_v2
   ```
   - It should print `1317 train / 264 validation examples`.
   - It should print a `loss is computed on:` line. That line must contain only the answer
     text, with no system prompt and no question.
   - It evaluates every 20 steps and stops early once validation loss stops improving for 3
     evaluations. It keeps the best checkpoint, and it ends with `adapter saved to ...`.
   - For reference, r16 is in `runs\r16\trainer_state.json`.
4. **Send the results to the Mac.**
   - Zip `runs\r16_v2` into the OneDrive root as `r16_v2.zip`.
   - Include `adapter\`, `train.log`, `trainer_state.json` and `train_args.json`.
   - Leave out the `checkpoint-*` folders; they're big and not needed.
5. **Clean up** once the zip has synced:
   - Delete `lfm3_lora\data\views` (the photos) and both `lfm3-lora-data*.tgz` files on the
     Desktop.
   - Keep `venv`, `hf` and `runs`.

## What happens next (on the Mac, not here)
The Mac does these steps:
1. Converts the adapter to GGUF.
2. Merges it into the Q4_K_M model.
3. Answers the 396 test questions.
4. Runs a blind comparison of r16_v2 against r16.

The better model goes on the vest.

## If something fails
- **Out of GPU memory:** shouldn't happen on an RTX Pro 6000. Check that another job isn't
  using GPU 0 (`nvidia-smi`), and pick a free GPU with `$env:CUDA_VISIBLE_DEVICES`.
- **`trust_remote_code` or model download errors:** set `HF_HOME` to `$PWD\hf`, which already
  has the model cached.
- **Anything else:** stop and report the error text. Don't work around it by changing settings.
