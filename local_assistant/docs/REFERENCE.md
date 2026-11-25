# Reference

Everything that doesn't need to be in the short [README](../README.md): all commands, the
Jetson setup, the AI models, what every results column means, a glossary and how the code
is laid out.

## All commands

Run from `local_assistant/` with the virtual environment active (`source .venv/bin/activate`).

| Command | What it does |
|---|---|
| `python -m apa_local check` | Shows what works on this machine (mic, camera, AI server, speech-to-text) |
| `python -m apa_local run` | The real thing: push to talk, spoken answers |
| `python -m apa_local text` | Type questions instead (`--speak` to hear answers, `--image x.jpg` to use a photo) |
| `python -m apa_local test general_1` | Grade the AI on a test set; prints each answer next to the right one (`--label name`, `--read-width 0`, `--clock "2026-10-31 15:00"` so two runs differ only by what you changed, `--detections DIR` to use saved boxes per photo, e.g. V0.2's from `scripts/export_v02_detections.py`) |
| `python -m apa_local bench --image x.jpg` | Speed test with one photo (`--runs 5 --compare-image --prewarm --label name`) |
| `python -m apa_local replay --log other/latency_log.csv` | Re-ask logged questions on their saved photos (e.g. Mac photos on the Jetson) |
| `python -m apa_local report` | Plain summary of all results; also saved as `data/summary.md` |
| `python -m apa_local transcribe x.wav` | Test speech-to-text on a recording |
| `./scripts/start_llm_server.sh` | Start the AI model server (`MODEL=qwen2.5-vl-3b ./scripts/...` for another model) |
| `./scripts/download_llm.sh [model]` | Download an AI model into the project's `models/` folder (`~/models/` on the Jetson) |
| `./scripts/download_models.sh` | Download the speech-to-text model into `models/` (`./scripts/download_models.sh voice [name]` for the neural voice, into `models/tts/`; needs espeak-ng) |
| `python scripts/get_test_sets.py [general_1 ...]` | Download the test photos (every set if none named) |

## On the Jetson

Tested on the Orin Nano Super (8 GB), JetPack 6.2, on Oct 25 2026.

1. **Build llama.cpp** (the program that runs the AI) with GPU support, about 45 minutes,
   once. The exact commands are at the top of `scripts/start_llm_server.sh`. Then download
   a model with `./scripts/download_llm.sh` (uses curl, since that build can't download).
   **LFM3 needs llama.cpp from Oct 28 2026 or newer** (b11960+). The Jetson has no internet,
   so update it from a Mac checkout, git history included, so the Jetson's `git` matches the
   source it builds:
   ```bash
   # Mac: a current checkout in the project folder, e.g. git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/Projects/AI_Powered_Assistance/llama.cpp-src
   rsync -a --exclude build ~/Projects/AI_Powered_Assistance/llama.cpp-src/ ted@192.168.55.1:llama.cpp/   # source and .git together
   # Jetson: check, then build (see the top of scripts/start_llm_server.sh)
   cd ~/llama.cpp && git log -1 --format='%h %cd' && git status --short --untracked-files=no
   ```
   Copying only the source files (not `.git`) leaves the Jetson's git at the old commit: the
   version shows the wrong commit, and `git checkout .` or a rebuild from that checkout would
   silently go back to a llama.cpp that can't load LFM3. Current Jetson build: `f3586e6`
   (Oct 31 2026); the old git metadata is kept in `~/llama.cpp/.git.old-d854d98`.
   **Set the Jetson's clock first** (`sudo date -s "2026-10-31 17:00"`, it has no internet
   time): with the clock behind, every copied file looks "from the future", `make` warns
   "Clock skew detected" and rebuilds everything every time.
2. **Copy the project** from a Mac if the Jetson can't log in to GitHub:
   `rsync -av --exclude '.venv' --exclude 'data' --exclude 'models' --exclude 'llama.cpp-src' ~/Projects/AI_Powered_Assistance/ ted@192.168.55.1:~/AI_Powered_Assistance/`
3. **Python:** in `local_assistant/`, run
   `python3 -m venv --system-site-packages .venv && source .venv/bin/activate && pip install numpy PyYAML sherpa-onnx sounddevice pytest`,
   then `./scripts/download_models.sh` and `python -m pytest -q`. Use JetPack's OpenCV;
   don't pip-install opencv-python.
4. **Start:** `./scripts/start_llm_server.sh` in one terminal, `python -m apa_local run` in another.

**V0.2 on an offline Jetson** (done on Ted's Jetson, Oct 31; JetPack 6.2, Python 3.10). On
a Mac, download into one folder: wheels for the Jetson (`pip download --platform
manylinux2014_aarch64 ... --python-version 3.10 --only-binary=:all:`), plus torch 2.8.0 and
torchvision 0.23.0 from `https://pypi.jetson-ai-lab.io/jp6/cu126/+simple/`, `clip-anytorch`
(a ready-built CLIP), the weights `yolov8s-worldv2.pt` and CLIP `ViT-B-32.pt`, ultralytics'
`Arial.ttf`, and `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` in Hugging Face
cache layout. Copy it to `~/v02_offline`, then on the Jetson:
```bash
cd ~/AI_Powered_Assistance/V0.1 && python3 -m venv --system-site-packages .venv && source .venv/bin/activate
W=~/v02_offline/wheels
pip install --no-index -f $W torch==2.8.0 torchvision==0.23.0
pip install --no-index -f $W -r ../local_assistant/scripts/v02-jetson-requirements.txt
pip install --no-index -f $W --no-deps ultralytics==8.4.190 clip-anytorch   # keeps JetPack's OpenCV
# weights: V0.1/models/yolov8s-worldv2.pt, ~/AI_Powered_Assistance/weights/clip/ViT-B-32.pt,
# ~/.config/Ultralytics/Arial.ttf, ~/.cache/huggingface/hub/models--depth-anything--...
cd ../V0.2 && YOLO_OFFLINE=1 HF_HUB_OFFLINE=1 python src/main.py --source photo.jpg --no-display --tts-backend log
```
Notes: keep numpy below 2 (1.26.4) for JetPack's OpenCV; install Pillow and matplotlib into
the venv explicitly, or Ubuntu's old ones (Pillow 9.0) get used and transformers fails with
"cannot import name 'AutoImageProcessor'". `pip check` still lists opencv-python as missing;
that's expected (JetPack's OpenCV 4.8 with GStreamer is used).

Still to set up on the vest:
- **Object detector on the Jetson (testing):** on a Mac run `python scripts/export_detector.py`,
  then `scp models/yolo11s.onnx ted@192.168.55.1:~/AI_Powered_Assistance/local_assistant/models/`.
  With `detection.source: auto` the Jetson then runs it through OpenCV (no PyTorch needed).
- **onnxruntime-gpu on the Jetson (installed Nov 1 2026):** the detector uses it when present.
  It runs YOLO11s in ~42 ms per photo instead of ~630 ms (JetPack's OpenCV 4.8 is CPU-only), and it is
  **required for YOLO-World**, whose class scores OpenCV 4.8 gets wrong (RESULTS section 25).
  The Jetson is offline, so download on a Mac and copy:
  `pip download onnxruntime-gpu --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 --extra-index-url https://pypi.org/simple --platform linux_aarch64 --python-version 3.10 --only-binary=:all: -d wheels`,
  copy `onnxruntime_gpu-*.whl` and `flatbuffers-*.whl`, then on the Jetson
  `.venv/bin/python -m pip install --no-index --no-deps <those two wheels>`. `--no-deps` keeps
  numpy at 1.x for JetPack's OpenCV. `APA_DETECTOR_BACKEND=opencv` forces the old path.
- **Hazard words (stairs, doors, railings, poles):** export the tuned YOLO-World on a Mac with
  `python scripts/export_detector.py --world --vocab vocab/yolov8s-worldv2-tuned.names.txt --simplify`,
  copy `models/yolov8s-worldv2-tuned.onnx` and `.names.txt`. `detection.hazard_models` lists it
  in config.yaml **by default** (since Nov 1); without the file the assistant logs a warning and
  uses the standard detector only (RESULTS sections 23-26).
- **Recommended on the vest (assistant + V0.2; RESULTS section 29):** in config.yaml set
  `detection.backend: opencv` and `detection.hazard_models: ["file:/dev/shm/apa_detections.json"]`.
  On V0.2's side (An): use the `model:` settings in `vocab/v02-model-classes.yaml` (the tuned
  words) and add the 3 lines from `apa_local/detection_share.py`. To try it without editing V0.2:
  `cd V0.2 && YOLO_OFFLINE=1 HF_HUB_OFFLINE=1 ../V0.1/.venv/bin/python ../local_assistant/scripts/run_v02_with_sharing.py --tuned-vocab --source <photo or camera> --no-display`.
- **Detections from V0.2 (the vest):** V0.2 already runs the object detector. Add the 3 lines shown in
  `apa_local/detection_share.py` to `V0.2/src/main.py` and set
  `detection.source: "file:/dev/shm/apa_detections.json"` in `config.yaml`, so the assistant
  uses V0.2's boxes (and depth, if passed) instead of running its own YOLO.
- **Camera:** V0.2 already uses the camera, so it has to share its frames. Add the 3 lines
  shown in `apa_local/frame_share.py` to `V0.2/src/main.py` and set
  `camera.source: "file:/dev/shm/apa_latest.jpg"` in `config.yaml`.
- **Button:** `trigger.kind: gpio`, `trigger.gpio_pin: 15` (button to GND, plus a 10 kΩ pull-up to 3.3 V).
- **Speaker volume:** if volume commands fail, run `amixer scontrols` and put the name it
  shows in `hardware.alsa_control`.

## AI models

| Name | What it is | Download | Size |
|---|---|---|---|
| `qwen3.5-2b` | Qwen3.5, Feb 2026, 2B. The default until Oct 31; less accurate than LFM3 on photos it wasn't tuned on (RESULTS.md section 17) | `./scripts/download_llm.sh` | 1.28 + 0.67 GB |
| `qwen3.5-4b` | Qwen3.5 4B. Tested Oct 26: ~2x slower, not more accurate; too big next to V0.2 | `./scripts/download_llm.sh qwen3.5-4b` | ~2.7 + 0.67 GB |
| `qwen2.5-vl-3b` | Qwen2.5-VL, Jan 2025, 3B. Tested Oct 25; the fallback | `./scripts/download_llm.sh qwen2.5-vl-3b` | 1.8 + 0.8 GB |
| `lfm3-vl-2b` (default) | Liquid AI LFM3-VL-2B, Oct 2026. The default since Oct 31: 57 of 76 held-out questions fully right (Qwen3.5-2B: 47), faster, smaller. Needs llama.cpp b11960+ (Oct 28 2026) and `--swa-full` (set by the preset) | `./scripts/download_llm.sh lfm3-vl-2b` | 1.10 + 0.38 GB |
| `qwen3-vl-2b` / `qwen3-vl-4b` | Qwen3-VL, Sep 2025 (official Qwen files). Not tested | `./scripts/download_llm.sh qwen3-vl-4b` | ~1.1 / ~2.5 GB + encoder |

Start a specific one with `MODEL=<name> ./scripts/start_llm_server.sh`. Thinking mode is off
for Qwen3.5 (it would add seconds). Answers use greedy decoding (temperature 0, no presence
penalty), so the same photo and question always give the same answer.

## Results files

Everything is logged automatically to `data/` (not uploaded to GitHub).

| File | One row per | Look at first |
|---|---|---|
| `data/latency_log.csv` | question you asked in `run` or `text` | `question`, `answer`, `wait_for_first_word_s`, `photo_file` |
| `data/frames/*.jpg` | photo the AI looked at | the file named in `photo_file`, to check the answer |
| `data/replay.csv` | answer from `test` or `replay` | `label`, `answer_before` (right answer) vs `answer_now` |
| `data/bench.csv` | speed-test question | `label`, `test_type`, `first_sentence_s`, `answer` |
| `data/profile.json` | your profile and notes | |
| `data/summary.md` | written by `report` | |
| `data/old/` | CSVs with older column names | still included in `report` |

Open a CSV in Numbers or Excel with `open data/replay.csv` and filter the `label` column to
compare runs.

### What each column means

<!-- generated from apa_local/report.py; keep them in sync -->
**`data/latency_log.csv`: every question asked in `run` or `text`**

| Column | Meaning |
|---|---|
| `time` | When the question was asked |
| `question` | What the speech-to-text heard (or what was typed) |
| `answer` | What the device said back |
| `handled_by` | llm = the AI model answered; command = a voice command like volume; onboarding = the setup questions; fallback = the AI was unavailable |
| `command` | Which voice command, if handled_by is command |
| `wait_for_first_sound_s` | THE KEY NUMBER: seconds from letting go of the button until the device starts speaking (empty when speech is off) |
| `wait_for_first_word_s` | Seconds from letting go of the button until the first sentence's text was ready; speech starts after this (before Oct 31 2026 this was the key number, and it hid the speech engine's own startup) |
| `wait_for_full_answer_s` | Seconds from letting go of the button until the whole answer was ready |
| `question_length_s` | How long the user spoke |
| `speech_to_text_s` | Seconds to turn the recording into text |
| `image_reading_s` | Seconds the AI model spent reading its input after release (mostly the photo; near 0.1 when the photo was already read while the user was talking) |
| `tokens_read` | How many new tokens (word pieces) the model had to read; ~12 = photo already read, ~500 = photo read after release |
| `writing_speed_tok_per_s` | How fast the model wrote the answer, in tokens per second |
| `model_first_sentence_s` | Seconds from sending the question to the model until its first sentence |
| `model_total_s` | Seconds from sending the question to the model until it finished |
| `image_read_early` | True if the photo was fully read while the user was still talking |
| `image_sent` | True if a camera photo went with the question |
| `photo_file` | The exact photo the model saw, in data/frames/ |

**`data/bench.csv`: speed tests**

| Column | Meaning |
|---|---|
| `time` | When the test ran |
| `machine` | Computer name (e.g. Mac, ted-desktop = the Jetson) |
| `label` | Name given with --label, e.g. the model and power mode |
| `test_type` | new image = a fresh photo every question; no image = text only; image read early = photo sent first, like pressing the button and talking |
| `image_width_px` | Photo width sent to the model |
| `question` | Test question |
| `answer` | Model's answer |
| `first_sentence_s` | Seconds until the first sentence (the wait the user would feel, minus speech-to-text) |
| `full_answer_s` | Seconds until the answer finished |
| `image_reading_s` | Seconds spent reading the prompt and photo |
| `tokens_read` | Tokens (word pieces) the model read; a photo is several hundred |
| `tokens_written` | Tokens in the answer |
| `writing_speed_tok_per_s` | Writing speed in tokens per second |
| `memory_total_mb` | Total RAM (Linux/Jetson only) |
| `memory_free_mb` | RAM still available during the test (Linux/Jetson only) |

**`data/replay.csv`: the same photos asked again**

| Column | Meaning |
|---|---|
| `time` | When the replay ran |
| `machine` | Computer that answered this time |
| `label` | Name given with --label |
| `photo_file` | The saved photo used |
| `question` | The original question |
| `answer_before` | Answer when the question was first asked (e.g. on the Mac); for a test set, what is really in the photo |
| `answer_now` | Answer this time (e.g. on the Jetson) |
| `first_sentence_s` | Seconds until the first sentence this time |
| `full_answer_s` | Seconds until the answer finished |
| `image_reading_s` | Seconds spent reading the photo |
| `writing_speed_tok_per_s` | Writing speed in tokens per second |


## Glossary

| Term | Meaning |
|---|---|
| **Model** | The AI's learned "brain": a file of numbers. Default: LFM3-VL-2B (about 2 billion numbers, 1.10 GB at 4-bit) plus its image encoder (0.38 GB). |
| **llama.cpp / llama-server** | The free program that runs the model on the Mac or Jetson. `llama-server` runs it as a local service on port 8080 that the assistant talks to (nothing leaves the device). |
| **Token** | A word piece; the AI reads and writes in tokens. Roughly 3/4 of a word. A photo is several hundred. |
| **Image reading** (`image_reading_s`) | Time the AI spends taking in the photo and question before it can answer. The slow part. |
| **Reading the photo early** | The photo is taken when you *press* the button and the AI reads it while you're still talking, so at release only your question is left. |
| **Sharper photo for text** | Questions about text ("read the sign") get a fresh 960 px photo instead of 640 px. Reads much better; costs about 1 s. |
| **Greedy decoding** | The AI always picks its most likely next word, so answers are repeatable. |
| **Writing speed** (`tok/s`) | How fast it produces the answer. Above ~5 tok/s is faster than speech. |
| **Typical / worst** | Median (half the times were faster) and slowest. |
| **4-bit, Q4_K_M, Q8_0, F16** | Compression levels for the model file. 4-bit keeps quality close to the original at a quarter of the size. |
| **GGUF** | The model file format llama.cpp uses. |
| **Speech-to-text (Whisper base.en)** | Turns your voice into text, on the CPU, in about 0.2 s. |
| **Context (4096 tokens)** | How much text plus photo the AI can consider at once. Kept small for speed and memory. |
| **tegrastats** | NVIDIA's tool for live Jetson memory, power and temperature (`tegrastats --interval 1000`). |
| **Power mode (25W, MAXN SUPER)** | The Jetson's power limit setting. We tested at 25W; it only drew ~15 W. |

## How it works

```
press button ─► photo taken ─► AI starts reading the photo
                                        │
speak ─► let go ─► speech-to-text ─► command? ─yes─► volume / battery / time / memory / power
                                        │no
                                        ▼
         text question? ─yes─► retake a sharper photo
         object detector (same photo) ─► "person ahead, very close, in your path" ─► into the prompt
                                        │
                     question (+ profile, earlier questions) ─► AI answers ─► safety cleanup
                                                                 (llama.cpp)   ─► speaker, one
                                                                                 sentence at a time
```

The photo goes to the AI as its own message and the question as the next one, so the photo
can be read before the question exists (Qwen3.5 needs this layout to reuse the pre-read
photo). The AI gets the user's earlier *questions* but not its own earlier answers; with its
answers it repeated old claims (a door "10 feet away" while standing at it). Answers are
capped at two sentences. Without a camera it's told it can't see.

Code (`apa_local/`):

| File | Job |
|---|---|
| `assistant.py` | Decides what to do with each question (confirmation, setup, command or AI) and the safety cleanup |
| `commands.py` | Voice-command phrases (no AI) |
| `profile.py` | Profile, notes, setup interview |
| `prompt.py` | Instructions given to the AI, the size budget, which questions are about text |
| `llm.py` | Talks to llama-server, speaks sentences as they arrive |
| `stt.py`, `tts.py`, `audio.py` | Speech-to-text, speech output, mic and button |
| `camera.py`, `frame_share.py` | Camera (without stretching) and frame sharing with V0.2 |
| `detections.py`, `detection_share.py` | Object detector results → words for the AI, the "right in front of you" check, sharing V0.2's boxes |
| `hardware.py` | Volume, battery, power |
| `report.py` | CSV columns, their meanings, and the `report` summary |
| `__main__.py` | The commands listed above |
