#!/usr/bin/env bash
# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance
# Find APA Jetson on the LAN when DHCP IP may have changed.
set -u
HOST="${APA_JETSON_HOST:-aditano-desktop.local}"
ETH_MAC="${APA_JETSON_ETH_MAC:-48:b0:2d:f7:4f:16}"
USER_NAME="${APA_JETSON_USER:-aditano}"

echo "Looking for ${HOST} (eth MAC ${ETH_MAC})..."

if ping -c 1 -W 2 "${HOST}" >/dev/null 2>&1; then
  # Prefer getent/dscacheutil/dns-sd
  IP=""
  if command -v dscacheutil >/dev/null 2>&1; then
    IP=$(dscacheutil -q host -a name "${HOST}" 2>/dev/null | awk '/ip_address/{print $2; exit}')
  fi
  if [ -z "${IP}" ] && command -v dig >/dev/null 2>&1; then
    IP=$(dig +short "${HOST}" A 2>/dev/null | head -1)
  fi
  if [ -z "${IP}" ]; then
    IP=$(ping -c 1 "${HOST}" 2>/dev/null | sed -n 's/.*(\([0-9.]*\)).*/\1/p' | head -1)
  fi
  echo "mDNS OK → ${HOST} ${IP:-}"
  echo "ssh ${USER_NAME}@${HOST}"
  exit 0
fi

echo "mDNS failed — checking ARP for ${ETH_MAC}"
if arp -an 2>/dev/null | grep -i "${ETH_MAC}" ; then
  exit 0
fi

echo "Not found. Try: router DHCP list, or nmap -sn 192.168.1.0/24 then arp -an | grep -i ${ETH_MAC}"
exit 1
