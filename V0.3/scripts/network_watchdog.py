#!/usr/bin/env python3
# Author: Anthony M. DiTano (Villanova ECE) — APA captain / Jetson lead
"""Keep the Jetson online without disturbing its direct Ethernet link.

NetworkManager already reconnects known networks in the common case. This
watchdog handles the harder case: the selected access point disappears or has
no usable Internet route. It only brings up saved Wi-Fi profiles; it never
disconnects or changes Ethernet, and it never stores passwords.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
import urllib.error
import urllib.request

CHECK_URL = os.environ.get(
    "APA_CONNECTIVITY_URL", "https://generativelanguage.googleapis.com/"
)
CHECK_INTERVAL = max(10, int(os.environ.get("APA_NETWORK_CHECK_SECONDS", "30")))
CONNECT_TIMEOUT = max(5, int(os.environ.get("APA_NETWORK_CONNECT_TIMEOUT", "20")))
PROFILE_NAMES = tuple(
    name.strip()
    for name in os.environ.get(
        "APA_WIFI_PROFILES",
        "VUPlay,Anthony’s iPhone 17 Pro Max,An’s Phone,The LAN Before Time,VUGuest",
    ).split(",")
    if name.strip()
)


def run(*args: str, timeout: int = 15) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def internet_available() -> bool:
    request = urllib.request.Request(CHECK_URL, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=6):
            return True
    except urllib.error.HTTPError:
        # A provider error response still proves DNS, routing, and TLS work.
        return True
    except (OSError, urllib.error.URLError):
        return False


def saved_wifi_profiles() -> set[str]:
    result = run("nmcli", "-t", "-f", "NAME,TYPE", "connection", "show")
    profiles: set[str] = set()
    for line in result.stdout.splitlines():
        name, separator, network_type = line.rpartition(":")
        if separator and network_type in {"wifi", "802-11-wireless"}:
            profiles.add(name.replace(r"\:", ":").replace(r"\\", "\\"))
    return profiles


def visible_ssids() -> set[str]:
    run("nmcli", "radio", "wifi", "on")
    result = run(
        "nmcli", "-t", "-f", "SSID", "device", "wifi", "list", "--rescan", "yes",
        timeout=25,
    )
    return {
        line.replace(r"\:", ":").replace(r"\\", "\\")
        for line in result.stdout.splitlines()
        if line
    }


def try_saved_wifi() -> None:
    saved = saved_wifi_profiles()
    visible = visible_ssids()
    candidates = [name for name in PROFILE_NAMES if name in saved and name in visible]
    if not candidates:
        logging.warning("offline; no preferred saved Wi-Fi network is visible")
        return
    for profile in candidates:
        logging.info("offline; trying saved Wi-Fi profile %s", profile)
        result = run(
            "nmcli", "--wait", str(CONNECT_TIMEOUT), "connection", "up", "id", profile,
            timeout=CONNECT_TIMEOUT + 5,
        )
        if result.returncode == 0:
            time.sleep(3)
            if internet_available():
                logging.info("Internet restored through %s", profile)
                return
        else:
            detail = (result.stderr or result.stdout).strip().splitlines()
            logging.warning(
                "Wi-Fi profile %s failed: %s",
                profile,
                detail[-1] if detail else f"exit {result.returncode}",
            )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    failures = 0
    while True:
        if internet_available():
            if failures:
                logging.info("Internet connection is available")
            failures = 0
        else:
            failures += 1
            # Ignore one transient miss; recover on the second consecutive miss.
            if failures >= 2:
                try:
                    try_saved_wifi()
                except (OSError, subprocess.SubprocessError) as exc:
                    logging.warning("network recovery failed safely: %s", exc)
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    raise SystemExit(main())
