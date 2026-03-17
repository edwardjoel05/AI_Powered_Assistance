#!/usr/bin/env python3

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PORT = os.environ.get("PORT", "5000")
BROWSER_HOST = os.environ.get("BROWSER_HOST", "127.0.0.1")
APP_URL = f"http://{BROWSER_HOST}:{PORT}"
HEALTH_URL = f"{APP_URL}/health"


def server_is_ready() -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=1) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def wait_for_server(server_process: subprocess.Popen[str], timeout_seconds: int = 90) -> bool:
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        if server_process.poll() is not None:
            return False

        if server_is_ready():
            return True

        time.sleep(0.5)

    return False


def launch_server() -> int:
    print("Starting YOLO webcam server...")
    server_process = subprocess.Popen(
        [sys.executable, str(BASE_DIR / "app.py")],
        cwd=BASE_DIR,
    )

    try:
        if not wait_for_server(server_process):
            print("The server did not become ready in time.", file=sys.stderr)
            if server_process.poll() is None:
                server_process.terminate()
            return 1

        print(f"Opening {APP_URL}")
        webbrowser.open(APP_URL)
        return server_process.wait()
    except KeyboardInterrupt:
        print("\nStopping server...")
        if server_process.poll() is None:
            server_process.terminate()
            try:
                server_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_process.kill()
        return 130


def main() -> int:
    if server_is_ready():
        print(f"Server already running. Opening {APP_URL}")
        webbrowser.open(APP_URL)
        return 0

    return launch_server()


if __name__ == "__main__":
    raise SystemExit(main())
