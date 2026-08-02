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
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export PYTHONPATH="/usr/lib/python3.10/dist-packages:${PYTHONPATH:-}"
# Prefer X11 backend for OpenCV windows
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export GDK_BACKEND="${GDK_BACKEND:-x11}"

ROOT="${HOME}/AI_Powered_Assistance"
V02="${ROOT}/V0.2"
V01="${ROOT}/V0.1"
CFG="${V02}/config.yaml"
LOCKDIR="${HOME}/.cache/apa-v02.lock"

mkdir -p "$(dirname "${LOCKDIR}")"

# Single instance via mkdir lock (atomic)
if ! mkdir "${LOCKDIR}" 2>/dev/null; then
  # If another live python is running, exit; else stale lock
  if pgrep -f "AI_Powered_Assistance/V0.2/src/main.py" >/dev/null 2>&1; then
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

# Kill any orphaned main that isn't us (shouldn't happen with lock)
pgrep -af "AI_Powered_Assistance/V0.2/src/main.py" >/dev/null 2>&1 && {
  echo "cleaning leftover main.py"
  pkill -f "AI_Powered_Assistance/V0.2/src/main.py" || true
  sleep 2
  # restart nvargus if camera was stuck
  sudo -n systemctl restart nvargus-daemon >/dev/null 2>&1 || true
  sleep 2
}

# nvpmodel from config
MODE=2
if [ -f "${CFG}" ]; then
  MODE=$(
    "${V01}/.venv/bin/python" -c "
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

if [ -f "${V01}/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${V01}/.venv/bin/activate"
  echo "venv: V0.1 $(command -v python)"
elif [ -f "${V02}/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${V02}/.venv/bin/activate"
  echo "venv: V0.2 $(command -v python)"
else
  echo "WARNING: no venv"
fi

mkdir -p "${V01}/models"
if [ ! -f "${V01}/models/yolov8s-worldv2.pt" ] && [ -f "${HOME}/yolov8s-worldv2.pt" ]; then
  cp -n "${HOME}/yolov8s-worldv2.pt" "${V01}/models/" || true
fi

cd "${V02}" || { echo "cd V0.2 failed"; exit 1; }
PYBIN="$(command -v python3 || command -v python)"
echo "exec ${PYBIN} src/main.py DISPLAY=${DISPLAY} ..."
# Keep lock until process exits: don't exec (trap would fire early with exec on some shells)
# Use exec and move trap cleanup into a wrapper — run without exec so EXIT cleans lock
"${PYBIN}" -u src/main.py --source csi0 --device cuda "$@"
RC=$?
echo "main exited rc=${RC} at $(date -Is)"
exit "${RC}"
