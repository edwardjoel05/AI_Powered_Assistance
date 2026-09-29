<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
# Agent / session handoff — AI Powered Assistance

**Last updated:** 2026-08-01 (Joy / Hermes + Tone)  
**Primary author (code + Jetson):** **Anthony M. DiTano** — see `AUTHORS.md`, `.github/CODEOWNERS`  
**Canonical git:** https://github.com/edwardjoel05/AI_Powered_Assistance (`main`)  
**Local Mac path:** `/Users/anthonyditano/Documents/GitHub/AI Powered Assistance`  
**On-device path:** `aditano@<jetson>:~/AI_Powered_Assistance/` (rsync from Mac)

## V0.3 update — 2026-09-29

V0.3 is the Waveshare-only production runtime in `V0.3/`. Its live camera layer accepts CSI sensor 0 and rejects ELP/USB camera paths. The default path is Waveshare capture, central forward ROI, YOLO11n TensorRT, optional display, and offline cues with learned depth disabled. A separate indoor depth-evaluation config remains available, and LiDAR integration is planned for safety-critical metric distance. The V0.3 Jetson test run passed 45 tests with 2 model-weight-dependent skips and completed a 120-frame live smoke test near 30 FPS after warm-up. The polished visual demo is deferred.

Read this first if you are **Grok Build, Codex, Claude Code, a teammate, or a new Hermes session**.

**Attribution:** Do not remove `Author: Anthony M. DiTano` headers from V0.1 / V0.2 / shared / Jetson docs when editing. Add your name in commits for your changes.

---

## What the product is

Senior design assistive edge vision for people with visual impairment: camera → detect nav-relevant objects → optional depth → spoken cues (+ later haptics). Captain: **Tone (Anthony DiTano)**. Teammates: Ted Joel, An Phan. Advisor: Maggie Wang.

---

## Hardware (live)

| Item | Detail |
|------|--------|
| Board | **Jetson Orin Nano Super Dev Kit (P3766)** |
| OS | JetPack **6.2.1** / L4T **R36.4.x**, Ubuntu 22.04, aarch64 |
| Hostname / mDNS | `aditano-desktop` / **`aditano-desktop.local`** |
| User | `aditano` (passwordless sudo configured) |
| Ethernet MAC | `48:b0:2d:f7:4f:16` (`enP8p1s0`) |
| IP | **DHCP** — last seen `192.168.1.203`; **do not hardcode** |
| Rediscover | `docs/jetson-access.md` or `V0.2/scripts/find_jetson.sh` |
| Camera | CSI **IMX219 CAM0** via nvargus (`config` source `csi0`); FOV narrow — wider cam planned |
| Display | DP fullscreen OpenCV UI |
| Audio | TTS code ready (`pyttsx3`/`espeak-ng`); **speaker not always hooked up** — use `--tts-backend log` |
| Battery | Pack voltage via **INA219 I2C bus 7 @ 0x41** (~12.x V 3S-ish); % is voltage curve estimate |
| SSH host key ED25519 | `SHA256:EJIcbE6GL544HBcekT0aaZjffw5FSsz0hqzsKfBLGes` |

---

## Software status (truth as of handoff)

### Done / live on Jetson

| Piece | Notes |
|-------|--------|
| **V0.1** | Camera → YOLO → overlay; TensorRT path; CSI + USB |
| **V0.2 core** | Cue policy + TTS worker + tests (28 pytest) |
| **Open-vocab detect** | `yolov8s-worldv2` backend (`model.backend: world`) with **door/stairs/hallway** etc. |
| **Depth HUD** | Depth Anything V2 Metric Indoor Small; nearest + per-box m/ft |
| **UI** | FPS, YOLO/Depth ms, Mode FULL/LOW, Batt%, Temp, Power W, nearest |
| **Controls** | SPACE pause · L power · Q desktop · S shutdown (2-tap) · on-screen buttons |
| **LOW power** | Infer every **0.5 s** (camera stays live — never long-sleep CSI). nvpmodel **25W (mode 1)** when switch applies without reboot |
| **FULL power** | Uncapped detect; depth every 2 frames; **MAXN_SUPER (mode 2)** |
| **Autostart** | GNOME `~/.config/autostart/apa-v02.desktop` + `/etc/xdg/autostart/`; system unit `apa-v02.service`; log `~/apa-autostart.log`; single-instance lock `~/.cache/apa-v02.lock` |
| **Launch** | `V0.2/scripts/run_live.sh` |

### Important power caveats

- **7W = nvpmodel mode 3** requires **reboot** to enter/leave (golden image). **Do not** use for live UI toggle.
- **15W = mode 0** broken/reboot on this Super image (EMC clk_cap errors).
- Live toggle uses **25W (mode 1)** + software throttle. Never `nvpmodel --force` from the app.

### Not done / next

1. Wider FOV / higher-res camera + always-on speaker  
2. Tighten nav whitelist / fewer false classes  
3. Formal **V0.3** packaging (depth is already partly in V0.2 HUD)  
4. Wearable power/mount (V0.5)  
5. Haptics (V0.6 path)  
6. Autostart reliability after every reboot — verify `~/apa-autostart.log` if UI missing  

---

## Repo map

```
AI Powered Assistance/
  README.md                 # entry
  docs/HANDOFF.md           # THIS FILE — agent continuity
  docs/jetson-access.md     # network rediscovery
  docs/roadmap.md
  docs/architecture.md
  docs/plans/               # design notes
  shared/
    detection_types.py
    depth_estimate.py
    battery_monitor.py
    jetson_telemetry.py
  V0.1/                     # capture, detector, overlay, display
  V0.2/                     # main loop, cues, TTS, config, scripts
  local-model-prototype-1/  # Mac browser prototype (historical)
```

**Git remote:** `origin` → `https://github.com/edwardjoel05/AI_Powered_Assistance`  
**Do not commit:** `.venv/`, `*.pt`, `*.engine`, logs (see `.gitignore`).

---

## How to run (Jetson)

```bash
# find board from Mac
./V0.2/scripts/find_jetson.sh
ssh aditano@aditano-desktop.local

# manual live (log TTS if no speaker)
bash ~/AI_Powered_Assistance/V0.2/scripts/run_live.sh --tts-backend log

# or
cd ~/AI_Powered_Assistance/V0.2
source ../V0.1/.venv/bin/activate
export PYTHONPATH=/usr/lib/python3.10/dist-packages:$PYTHONPATH
export DISPLAY=:0
python -u src/main.py --source csi0 --device cuda --tts-backend log
```

**Weights on device (not in git):**  
- `~/AI_Powered_Assistance/V0.1/models/yolov8s-worldv2.pt`  
- optional COCO `yolo11n.engine`  
- HF cache for Depth Anything under `~/.cache/huggingface`

**Venv:** prefer `V0.1/.venv` on Jetson (torch/ultralytics/TRT). Mac V0.2 `.venv` for pytest only.

---

## How to run (Mac smoke)

```bash
cd V0.2 && source .venv/bin/activate
pytest tests/ -q
python src/main.py --source ../V0.1/tests/fixtures/bus.jpg --no-display --tts-backend log --max-frames 10
```

---

## Config knobs (`V0.2/config.yaml`)

| Key | Meaning |
|-----|---------|
| `camera.source` | `csi0` on Jetson IMX219 |
| `model.backend` | `world` (open-vocab) or `coco` / TRT engine |
| `model.world_model` | `yolov8s-worldv2.pt` |
| `model.classes` | nav vocabulary list |
| `model.every_n_frames` | base detect stride (FULL uses power.full_*) |
| `depth.*` | Depth Anything settings |
| `power.low_frame_interval_s` | **0.5** — seconds between heavy infer in LOW |
| `power.nvpmodel_full` | **2** MAXN_SUPER |
| `power.nvpmodel_low` | **1** 25W |
| `battery.i2c_bus/addr` | **7 / 0x41** INA219 |
| `cues.priority_classes` | TTS ranking (stairs/doors high) |

---

## Deploy from Mac after code changes

```bash
# from repo root
git pull origin main
rsync -avz --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' \
  V0.1/src V0.2 shared \
  aditano@aditano-desktop.local:~/AI_Powered_Assistance/
# restart app
ssh aditano@aditano-desktop.local 'pkill -f "python3 -u src/main.py" || true; rmdir ~/.cache/apa-v02.lock 2>/dev/null; bash ~/AI_Powered_Assistance/V0.2/scripts/run_live.sh --tts-backend log &'
```

Prefer **hostname/mDNS** over last IP.

---

## Continuity rules for agents

1. **Push/pull** GitHub `edwardjoel05/AI_Powered_Assistance` `main` for all durable code.  
2. Update **this handoff** when behavior/hardware/power facts change.  
3. Never store Tone’s password in repo.  
4. CSI: **always keep reading frames** in LOW; only gate YOLO/depth.  
5. nvpmodel: never auto-reboot from app.  
6. Tone prefers direct answers; call him **Tone**; no em dashes in drafts to him.  

---

## Quick “is the board healthy?” checklist

```bash
ping -c1 aditano-desktop.local
ssh aditano@aditano-desktop.local 'sudo nvpmodel -q; pgrep -af "src/main"; tail -20 ~/apa-autostart.log'
```

Expected live UI: detections + `Batt: XX%` + `Temp:` + `Power: X.X W` + Mode FULL/LOW.
