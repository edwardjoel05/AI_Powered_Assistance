#!/usr/bin/env bash
# Switch the vest board between the normal vest program and campus photo capture.
#
#   scripts/campus_mode.sh on      capture now and after every boot (vest services off)
#   scripts/campus_mode.sh arm     capture from the NEXT boot on; the vest keeps running now
#   scripts/campus_mode.sh off     back to the vest (capture off, vest services on)
#   scripts/campus_mode.sh status  what is running, photos so far, last log lines
#
# Photos: ~/campus-photos/sessionNNNN/ (a new session after each start or reboot).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
unit=apa-campus-capture.service
vest=(apa-v03.service apa-local-assistant.service apa-local-llm.service)

# Stopping apa-v03 can leave its python running, still holding the camera (Nov 23).
# "[s]rc" keeps pkill from matching this script's own command line.
free_camera() {
  pkill -f "[s]rc/main.py" || true
  for _ in 1 2 3 4 5 6 7 8; do pgrep -f "[s]rc/main.py" >/dev/null || break; sleep 1; done
  pkill -9 -f "[s]rc/main.py" || true
  sudo systemctl restart nvargus-daemon
  sleep 3
}

install_unit() {
  if ! cmp -s "$here/board-systemd/$unit" "/etc/systemd/system/$unit"; then
    sudo cp "$here/board-systemd/$unit" "/etc/systemd/system/$unit"
    sudo systemctl daemon-reload
  fi
}

case "${1:-status}" in
  on)
    install_unit
    sudo systemctl disable --now "${vest[@]}"
    free_camera
    sudo systemctl enable --now "$unit"
    echo "Campus capture ON (also after reboot). Two rising beeps in ~20 s = saving."
    ;;
  arm)
    install_unit
    sudo systemctl disable "${vest[@]}"
    sudo systemctl enable "$unit"
    echo "Armed: the next boot starts campus capture instead of the vest (two rising beeps ~40 s after power-on)."
    ;;
  off)
    sudo systemctl disable --now "$unit" || true
    sudo systemctl restart nvargus-daemon
    sudo systemctl enable "${vest[@]}"
    sudo systemctl start apa-local-llm.service apa-local-assistant.service apa-v03.service
    echo "Vest program back ON."
    ;;
  status)
    for s in "$unit" "${vest[@]}"; do
      printf '%-30s %-10s %s\n' "$s" "$(systemctl is-active "$s" || true)" "$(systemctl is-enabled "$s" 2>/dev/null || true)"
    done
    latest=$(ls -d "$HOME"/campus-photos/session* 2>/dev/null | tail -1 || true)
    if [ -n "$latest" ]; then
      echo "latest: $latest  ($(ls "$latest"/*.jpg 2>/dev/null | wc -l) photos, $(du -sh "$latest" | cut -f1))"
      echo "all sessions: $(ls "$HOME"/campus-photos/session*/*.jpg 2>/dev/null | wc -l) photos; free $(df -h "$HOME" | awk 'NR==2{print $4}')"
      tail -5 "$latest/capture.log" 2>/dev/null || true
    fi
    ;;
  *) echo "usage: $0 on|arm|off|status" >&2; exit 2 ;;
esac
