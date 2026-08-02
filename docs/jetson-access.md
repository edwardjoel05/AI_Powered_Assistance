<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
# Jetson access & rediscovery (APA)

IP is **DHCP** — do not treat `192.168.1.203` as permanent.

## Stable identity

| Field | Value |
|-------|--------|
| Hostname | `aditano-desktop` |
| mDNS | `aditano-desktop.local` |
| User | `aditano` |
| Board | Jetson Orin Nano Super Dev Kit (P3766) |
| Ethernet iface | `enP8p1s0` |
| Ethernet MAC | `48:b0:2d:f7:4f:16` |
| Wi‑Fi iface | `wlP1p1s0` (often down) |
| Wi‑Fi MAC | `c0:bf:be:eb:4e:35` |
| Board serial | `1424924359032` |
| Machine ID | `5dbfb12414a3456d9014d88183e338b1` |
| LAN last seen | `192.168.1.203` (home `192.168.1.0/24`, gateway `.1`) |
| SSH ED25519 FP | `SHA256:EJIcbE6GL544HBcekT0aaZjffw5FSsz0hqzsKfBLGes` |

Password is Tone’s — not stored here.

## How to find it if IP changes

On the Mac (same LAN):

```bash
# 1) mDNS (best)
ping -c 2 aditano-desktop.local
dns-sd -G v4 aditano-desktop.local
ssh aditano@aditano-desktop.local

# 2) arp / neighbor by MAC (ethernet)
arp -a | grep -i "48:b0:2d:f7:4f:16"
# or scan subnet then match MAC:
# nmap -sn 192.168.1.0/24
# then: arp -an | grep -i 48:b0:2d

# 3) router DHCP client list — search MAC 48:B0:2D:F7:4F:16 or hostname aditano-desktop
```

SSH (after IP known):

```bash
ssh aditano@<ip-or-aditano-desktop.local>
# if host key warning after reflash, remove old key:
# ssh-keygen -R <old-ip>
```

## Optional: pin IP on router

Reserve DHCP for MAC `48:b0:2d:f7:4f:16` → e.g. `192.168.1.203` on the home gateway so the address stops drifting.

## Autostart / app paths

- Code: `~/AI_Powered_Assistance/V0.2`
- Launch log: `~/apa-autostart.log`
- Systemd: `apa-v02.service` (`graphical.target`)
- GNOME: `~/.config/autostart/apa-v02.desktop` and `/etc/xdg/autostart/apa-v02.desktop`

## Joy note

Prefer **hostname/mDNS/MAC** over a remembered IP. Update “last IP” here only after a successful SSH, not as the only key.
