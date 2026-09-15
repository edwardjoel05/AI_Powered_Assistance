<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
# V0.3 — Headless spatial assistant

CSI camera → YOLO-World → metric depth → RGB-D SLAM + object memory → spoken
corridor/nav cues. GPIO push-to-talk drives local STT → map-grounded answer or
local VLM → TTS. No desktop UI (saves GPU/CPU). Always MAXN_SUPER.

Research software, **not a validated mobility aid**.

> **Agents:** [`../docs/HANDOFF.md`](../docs/HANDOFF.md),
> [`../docs/v0.3-overview.md`](../docs/v0.3-overview.md), and
> [`../docs/depth-model-research.md`](../docs/depth-model-research.md).

## Layout

```
V0.3/
  config.yaml
  requirements.txt
  scripts/
    run_live.sh            # Jetson launch, no X wait
    apa-v03.service         # systemd multi-user
    find_jetson.sh
  src/
    main.py
    gpio_button.py         # BOARD pin 18 PTT (stub on Mac)
    stt_engine.py
    tts_engine.py
    vlm_client.py
    run_logger.py
    depth_backend.py
    spatial/               # promoted SLAM / world / cues / conversation
  runs/<timestamp>/        # per-run jsonl + map export
  tests/
```

## Run

### Unit tests (Mac)

```bash
cd V0.3
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q
```

### Mac headless smoke (stub depth, no GPIO/STT/VLM)

```bash
python src/main.py \
  --source ../V0.1/tests/fixtures/bus.jpg \
  --tts-backend log --depth-backend stub \
  --no-stt --no-vlm --no-gpio --max-frames 10
```

Needs V0.1 detector weights (`python ../V0.1/scripts/download_test_model.py`).

### Jetson live

```bash
bash scripts/run_live.sh
tail -f ~/apa-v03.log
# latest structured run:
ls -lt ~/AI_Powered_Assistance/V0.3/runs | head
```

Autostart: install `scripts/apa-v03.service` (multi-user, not GNOME desktop).
Disable the V0.2 GNOME autostart if both would fight for the camera.

## Controls

| Input | Action |
|-------|--------|
| GPIO BOARD pin 18 (active-low) | Push-to-talk: hold to record USB mic, release to transcribe |
| SIGINT / SIGTERM | Flush logs and exit |

Change `gpio.board_pin` in `config.yaml` when the button is wired.

## Logging

Each launch writes `runs/<timestamp>/`:

- `run.json` — config snapshot, git, depth model, counts
- `metrics.jsonl` — fps, detect/depth/slam ms, tracking, nearest, temp, watts, battery, RSS
- `frames.jsonl` — subsampled detections
- `cues.jsonl` / `conversation.jsonl` / `events.jsonl`
- `map/` — periodic + final map export

Also tees to `~/apa-v03.log`.

## Depth model

Default: Depth Anything V2 Metric Indoor Small. Swap to Indoor Base via
`depth.model` in config. Reevaluate UniDepth V2 / Depth Pro / Metric3D v2 after
live combined-load logs — see `docs/depth-model-research.md`.
