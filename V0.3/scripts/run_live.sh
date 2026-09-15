#!/usr/bin/env bash
# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance
# Launch APA V0.3 headless on Jetson — single instance, no X11.
# Log: ~/apa-v03.log

LOG="${HOME}/apa-v03.log"
exec >>"${LOG}" 2>&1
echo "======== $(date -Is) apa v0.3 run_live start pid=$$ ========"

set -u

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export PYTHONPATH="/usr/lib/python3.10/dist-packages:${PYTHONPATH:-}"

ROOT="${HOME}/AI_Powered_Assistance"
V03="${ROOT}/V0.3"
V01="${ROOT}/V0.1"
CFG="${V03}/config.yaml"
LOCKDIR="${HOME}/.cache/apa-v03.lock"

mkdir -p "$(dirname "${LOCKDIR}")"

if ! mkdir "${LOCKDIR}" 2>/dev/null; then
  if pgrep -f "AI_Powered_Assistance/V0.3/src/main.py" >/dev/null 2>&1; then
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

pgrep -af "AI_Powered_Assistance/V0.3/src/main.py" >/dev/null 2>&1 && {
  echo "cleaning leftover V0.3 main.py"
  pkill -f "AI_Powered_Assistance/V0.3/src/main.py" || true
  sleep 2
  sudo -n systemctl restart nvargus-daemon >/dev/null 2>&1 || true
  sleep 2
}

MODE=2
if [ -f "${CFG}" ]; then
  MODE=$(
    "${V01}/.venv/bin/python" -c "
import yaml
cfg=yaml.safe_load(open('${CFG}', encoding='utf-8')) or {}
p=cfg.get('power') or {}
print(int(p.get('nvpmodel_mode', 2)))
" 2>/dev/null || echo 2
  )
fi
MODE=$(echo "${MODE}" | tr -cd '0-9' | head -c 1)
[ -n "${MODE}" ] || MODE=2
echo "nvpmodel target=${MODE} (MAXN_SUPER)"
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
elif [ -f "${V03}/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${V03}/.venv/bin/activate"
  echo "venv: V0.3 $(command -v python)"
else
  echo "WARNING: no venv"
fi

mkdir -p "${V01}/models"
if [ ! -f "${V01}/models/yolov8s-worldv2.pt" ] && [ -f "${HOME}/yolov8s-worldv2.pt" ]; then
  cp -n "${HOME}/yolov8s-worldv2.pt" "${V01}/models/" || true
fi

cd "${V03}" || { echo "cd V0.3 failed"; exit 1; }
PYBIN="$(command -v python3 || command -v python)"
echo "exec ${PYBIN} src/main.py (headless) ..."
"${PYBIN}" -u src/main.py --source csi0 --device cuda "$@"
RC=$?
echo "main exited rc=${RC} at $(date -Is)"
exit "${RC}"
