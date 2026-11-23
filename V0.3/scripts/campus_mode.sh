#!/usr/bin/env bash
# Switch the vest board between the normal vest program and campus photo capture.
#
#   scripts/campus_mode.sh on      capture now and after every boot (vest services off)
#   scripts/campus_mode.sh off     back to the vest (capture off, vest services on)
#   scripts/campus_mode.sh status  what is running, photos so far, last log lines
#
# Photos: ~/campus-photos/sessionNNNN/ (a new session after each start or reboot).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
unit=apa-campus-capture.service
vest=(apa-v03.service apa-local-assistant.service apa-local-llm.service)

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
    sudo systemctl enable --now "$unit"
    echo "Campus capture ON (also after reboot). Two rising beeps in ~20 s = saving."
    ;;
  off)
    sudo systemctl disable --now "$unit" || true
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
  *) echo "usage: $0 on|off|status" >&2; exit 2 ;;
esac
