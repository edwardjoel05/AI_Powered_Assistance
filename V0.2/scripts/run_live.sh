#!/usr/bin/env bash
# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance
# Launch APA V0.2 on Jetson — single instance, GUI-safe autostart.
# Log: ~/apa-autostart.log

LOG="${HOME}/apa-autostart.log"
exec >>"${LOG}" 2>&1
echo "======== $(date -Is) apa run_live start pid=$$ ========"

set -u

# --- Resolve display for GUI (systemd user often lacks these) ---
export DISPLAY="${DISPLAY:-:0}"
if [ -z "${XAUTHORITY:-}" ]; then
  if [ -f "${HOME}/.Xauthority" ]; then
    export XAUTHORITY="${HOME}/.Xauthority"
  elif [ -f "/run/user/$(id -u)/gdm/Xauthority" ]; then
    export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
  fi
fi
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export PYTHONPATH="/usr/lib/python3.10/dist-packages:${PYTHONPATH:-}"
# Prefer X11 backend for OpenCV windows
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export GDK_BACKEND="${GDK_BACKEND:-x11}"

ROOT="${HOME}/AI_Powered_Assistance"
V02="${ROOT}/V0.2"
CFG="${APA_CONFIG:-${V02}/config.fast-path.yaml}"
LOCKDIR="${HOME}/.cache/apa-v02.lock"
MAIN_PATTERN="AI_Powered_Assistance/V0[.]2/[.]venv/bin/python.*src/main[.]py"

mkdir -p "$(dirname "${LOCKDIR}")"

# Single instance via mkdir lock (atomic)
if ! mkdir "${LOCKDIR}" 2>/dev/null; then
  # If another live python is running, exit; else stale lock
  if pgrep -f "${MAIN_PATTERN}" >/dev/null 2>&1; then
    echo "already running (lock held) — exit"
    exit 0
  fi
  echo "stale lock — removing"
  rmdir "${LOCKDIR}" 2>/dev/null || true
  mkdir "${LOCKDIR}" 2>/dev/null || {
    echo "cannot acquire lock — exit"
    exit 0
  }
fi
trap 'rmdir "${LOCKDIR}" 2>/dev/null || true' EXIT

# Wait for graphical session / X (up to 90s)
for i in $(seq 1 90); do
  if xset q >/dev/null 2>&1; then
    echo "display ready after ${i}s DISPLAY=${DISPLAY} XAUTHORITY=${XAUTHORITY:-none}"
    break
  fi
  # try common fallbacks
  for d in :0 :1; do
    if DISPLAY=$d xset q >/dev/null 2>&1; then
      export DISPLAY=$d
      echo "display ready on ${d} after ${i}s"
      break 2
    fi
  done
  sleep 1
done
if ! xset q >/dev/null 2>&1; then
  echo "ERROR: no X display after wait — cannot show UI"
  exit 1
fi
xhost +SI:localuser:"${USER}" >/dev/null 2>&1 || true

# Extra settle time for nvargus + desktop compositor after login
sleep 5

# Prefer an attached USB speaker for spoken warnings. PulseAudio can reset the
# default sink to the Jetson analog output after a reboot, so select it each run.
if command -v pactl >/dev/null 2>&1; then
  APA_AUDIO_SINK=$(pactl list short sinks 2>/dev/null | awk '$2 ~ /^alsa_output\.usb-/ {print $2; exit}')
  if [ -n "${APA_AUDIO_SINK}" ]; then
    pactl set-default-sink "${APA_AUDIO_SINK}" >/dev/null 2>&1 || true
    pactl set-sink-volume "${APA_AUDIO_SINK}" 85% >/dev/null 2>&1 || true
    echo "audio output=${APA_AUDIO_SINK} volume=85%"
  else
    echo "no USB audio sink found; using current default"
  fi
fi

# Kill any orphaned main that isn't us (shouldn't happen with lock)
pgrep -af "${MAIN_PATTERN}" >/dev/null 2>&1 && {
  echo "cleaning leftover main.py"
  pkill -f "${MAIN_PATTERN}" || true
  sleep 2
  # restart nvargus if camera was stuck
  sudo -n systemctl restart nvargus-daemon >/dev/null 2>&1 || true
  sleep 2
}

# nvpmodel from config
MODE=2
if [ -f "${CFG}" ]; then
  MODE=$(
    "${V02}/.venv/bin/python" -c "
import yaml
cfg=yaml.safe_load(open('${CFG}', encoding='utf-8')) or {}
p=cfg.get('power') or {}
d=str(p.get('default_mode','full')).lower()
print(int(p.get('nvpmodel_low',0) if d=='low' else p.get('nvpmodel_full',2)))
" 2>/dev/null || echo 2
  )
fi
MODE=$(echo "${MODE}" | tr -cd '0-9' | head -c 1)
[ -n "${MODE}" ] || MODE=2
echo "nvpmodel target=${MODE}"
sudo -n nvpmodel -m "${MODE}" >/dev/null 2>&1 \
  || sudo nvpmodel -m "${MODE}" >/dev/null 2>&1 \
  || echo "nvpmodel failed (continuing)"
if [ -x "${HOME}/bin/jetson-normal" ]; then
  "${HOME}/bin/jetson-normal" >/dev/null 2>&1 || true
fi

if [ -x "${V02}/.venv/bin/python" ]; then
  PYBIN="${V02}/.venv/bin/python"
  echo "venv: V0.2 ${PYBIN}"
else
  echo "ERROR: V0.2 environment missing: ${V02}/.venv"
  exit 1
fi

mkdir -p "${V02}/models"
if [ ! -f "${V02}/models/yolov8s-worldv2.pt" ] && [ -f "${HOME}/yolov8s-worldv2.pt" ]; then
  cp -n "${HOME}/yolov8s-worldv2.pt" "${V02}/models/" || true
fi

cd "${V02}" || { echo "cd V0.2 failed"; exit 1; }
echo "exec ${PYBIN} src/main.py --config ${CFG} DISPLAY=${DISPLAY} ..."
# Keep lock until process exits: don't exec (trap would fire early with exec on some shells)
# Use exec and move trap cleanup into a wrapper — run without exec so EXIT cleans lock
"${PYBIN}" -u src/main.py --config "${CFG}" --device cuda "$@"
RC=$?
echo "main exited rc=${RC} at $(date -Is)"
exit "${RC}"
