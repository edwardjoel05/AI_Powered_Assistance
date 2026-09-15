<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
# Agent / session handoff — AI Powered Assistance

**Last updated:** 2026-09-15 (V0.3 headless on `anthony_dev`)  
**Primary author (code + Jetson):** **Anthony M. DiTano**
**Canonical git:** https://github.com/edwardjoel05/AI_Powered_Assistance (`main`)  
**Play branch:** `anthony_dev` (do not merge to `main` unless asked)  
**Local Mac path:** `/Users/anthonyditano/Documents/GitHub/AI Powered Assistance`  
**On-device path:** `aditano@<jetson>:~/AI_Powered_Assistance/` (rsync from Mac)

Read this first if you are **Grok Build, Codex, Claude Code, a teammate, or a new Hermes session**.

**Attribution:** Git history and source-file headers record implementation authorship. Add your name in commits for your changes.

---

## What the product is

Senior design assistive edge vision for people with visual impairment: camera → detect nav-relevant objects → metric depth → 3D map → spoken cues + on-demand local conversation. Captain: **Tone (Anthony DiTano)**. Teammates: Ted Joel, An Phan. Advisor: Maggie Wang.

Research software, not a validated mobility aid.

---

## Hardware (live + incoming)

| Item | Detail |
|------|--------|
| Board | **Jetson Orin Nano Super Dev Kit (P3766)** |
| OS | JetPack **6.2.1** / L4T **R36.4.x**, Ubuntu 22.04, aarch64 |
| Hostname / mDNS | `aditano-desktop` / **`aditano-desktop.local`** |
| User | `aditano` (passwordless sudo configured) |
| Ethernet MAC | `48:b0:2d:f7:4f:16` (`enP8p1s0`) |
| IP | **DHCP** — last seen `192.168.1.203`; **do not hardcode** |
| Rediscover | `docs/jetson-access.md` or `V0.3/scripts/find_jetson.sh` |
| Camera | CSI **IMX219 CAM0** via nvargus (`config` source `csi0`); FOV narrow — wider/stereo cam later |
| Display | **None** in V0.3 (headless; no X11 / OpenCV window) |
| Audio | USB microphone + USB speaker (ALSA/Pulse). TTS: `system` (espeak-ng) or `log` |
| Button | GPIO **BOARD pin 18**, active-low pull-up, **push-to-talk**. Change `gpio.board_pin` when wired. |
| Battery | Pack voltage via **INA219 I2C bus 7 @ 0x41** (~12.x V 3S-ish); % is voltage curve estimate |
| SSH host key ED25519 | `SHA256:EJIcbE6GL544HBcekT0aaZjffw5FSsz0hqzsKfBLGes` |

---

## Software status

### V0.3 (current on `anthony_dev`)

| Piece | Notes |
|-------|--------|
| Headless loop | `V0.3/src/main.py` — no HUD, no power UI, no desktop quit |
| Power | Always **MAXN_SUPER (`nvpmodel -m 2`)**; FULL/LOW removed |
| Detect | YOLO-World (same nav vocab as V0.2) |
| Depth | Depth Anything V2 Metric Indoor Small (pluggable; Base is config A/B) |
| SLAM / map | Promoted RGB-D SLAM + WorldMap; CSI RGB + metric depth Frames |
| Cues | Corridor obstacle distances + nav object phrases; arbiter can interrupt |
| Voice | GPIO PTT → faster-whisper STT → grounded map answer or loopback VLM → TTS |
| Logs | `V0.3/runs/<timestamp>/` jsonl + tee `~/apa-v03.log` |
| Launch | `V0.3/scripts/run_live.sh`, systemd `apa-v03.service` |

### Frozen

V0.1 and V0.2 remain in-tree as history. V0.2 GNOME autostart should be disabled if V0.3 owns the camera.

### Depth reevaluate (not a blocker)

After live combined-load logs (`depth_ms`, FPS, tracking, nearest jitter, thermals), revisit Indoor Base, UniDepth V2, Depth Pro, Metric3D v2. See `docs/depth-model-research.md`.

### Power caveats (still true)

- **7W = nvpmodel mode 3** requires reboot. Do not use.
- **15W = mode 0** broken on this Super image.
- Never `nvpmodel --force` from the app. V0.3 only applies mode 2.

---

## Repo map

```
AI Powered Assistance/
  README.md
  docs/HANDOFF.md
  docs/depth-model-research.md
  shared/
  V0.1/                     # capture, detector
  V0.2/                     # frozen HUD/TTS/power UI
  V0.3/                     # live headless spatial + voice
  local-model-prototype-1/
```

**Do not commit:** `.venv/`, `*.pt`, `*.engine`, `V0.3/runs/*` (see `.gitignore`).

---

## How to run (Jetson)

```bash
./V0.3/scripts/find_jetson.sh
ssh aditano@aditano-desktop.local
bash ~/AI_Powered_Assistance/V0.3/scripts/run_live.sh
tail -f ~/apa-v03.log
```

**Weights on device (not in git):**  
- `~/AI_Powered_Assistance/V0.1/models/yolov8s-worldv2.pt`  
- HF cache for Depth Anything under `~/.cache/huggingface`  
- faster-whisper directory in `stt.model_dir` if STT is enabled  
- local Ollama/llama.cpp loopback for VLM (`vlm.endpoint`)

**Venv:** prefer `V0.1/.venv` on Jetson.

---

## How to run (Mac smoke)

```bash
cd V0.3 && source .venv/bin/activate
pytest tests/ -q
python src/main.py --source ../V0.1/tests/fixtures/bus.jpg \
  --tts-backend log --depth-backend stub --no-stt --no-vlm --no-gpio --max-frames 10
```

---

## Config knobs (`V0.3/config.yaml`)

| Key | Meaning |
|-----|---------|
| `camera.source` | `csi0` on Jetson IMX219 |
| `gpio.board_pin` | **18** BOARD; change when the button is wired |
| `depth.backend` / `depth.model` | `depth_anything_v2` or `stub`; Indoor Small default |
| `power.nvpmodel_mode` | **2** MAXN_SUPER only |
| `audio.mic_device` / `speaker_device` | USB ALSA/Pulse names (`null` = default) |
| `stt.model_dir` | local faster-whisper folder; empty disables STT |
| `vlm.endpoint` | loopback only |
| `logging.*` | run artifacts + `~/apa-v03.log` |

---

## Deploy from Mac after code changes

```bash
git checkout anthony_dev
rsync -avz --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'V0.3/runs' \
  V0.1/src V0.3 shared \
  aditano@aditano-desktop.local:~/AI_Powered_Assistance/
ssh aditano@aditano-desktop.local 'pkill -f "V0.3/src/main.py" || true; rmdir ~/.cache/apa-v03.lock 2>/dev/null; bash ~/AI_Powered_Assistance/V0.3/scripts/run_live.sh &'
```

---

## Continuity rules for agents

1. Durable merges go to GitHub `main` only when Tone asks. V0.3 lives on `anthony_dev`.  
2. Update **this handoff** when behavior/hardware/power facts change.  
3. Never store Tone’s password in repo.  
4. CSI: **always keep reading frames**; never long-sleep the capture loop.  
5. nvpmodel: never auto-reboot; V0.3 always targets mode 2.  
6. Tone prefers direct answers; call him **Tone**; no em dashes in drafts to him.  

---

## Quick “is the board healthy?” checklist

```bash
ping -c1 aditano-desktop.local
ssh aditano@aditano-desktop.local 'sudo nvpmodel -q; pgrep -af "V0.3/src/main"; tail -20 ~/apa-v03.log'
```

Expected: nvpmodel MAXN_SUPER, python `V0.3/src/main.py`, log lines with fps / yolo_ms / depth_ms / track=.
