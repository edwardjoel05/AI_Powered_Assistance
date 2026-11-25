#!/usr/bin/env python3
"""Record real local answers and camera/memory behavior on the deployed Jetson."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import re
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]


def get(url):
    with urllib.request.urlopen(url, timeout=3) as response:
        return json.load(response)


def sample():
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        fields = line.split()
        if fields[0] in {"MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:"}:
            memory[fields[0][:-1]] = int(fields[1]) / 1024
    with (Path.home() / "apa-autostart.log").open("rb") as log:
        log.seek(0, 2)
        log.seek(max(0, log.tell() - 8192))
        lines = log.read().decode(errors="replace")
    frames = re.findall(r"frame=(\d+) fps=([\d.]+).*?yolo_ms=([\d.]+)", lines)
    result = {"time": time.time(), "memory_mib": memory}
    if frames:
        f, fps, ms = frames[-1]
        result.update(frame=int(f), camera_fps=float(fps), detector_ms=float(ms))
    return result


def ask(payload):
    request = urllib.request.Request("http://127.0.0.1:8082/ask", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=90) as response:
        events = [json.loads(line) for line in response]
    if not events or events[-1]["type"] != "done":
        raise RuntimeError(str(events))
    return events[-1]


def dashboard_question(question):
    url = "http://192.168.137.2:8080"
    old = get(url + "/status.json").get("answer", "")
    request = urllib.request.Request(url + "/assistant/text", data=json.dumps({"text": question}).encode(),
                                     headers={"X-APA-Control": "1", "Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=3) as response:
        assert response.status == 202
    began, first = False, None
    while time.perf_counter() - start < 75:
        status = get(url + "/status.json")
        answer = status.get("answer", "")
        if status["state"] in {"WAITING", "SPEAKING", "INTERRUPTED"} or answer != old:
            began = True
        if began and answer and first is None:
            first = time.perf_counter() - start
        if began and first is not None and status["state"] == "READY":
            return {"question": question, "answer": answer, "first_visible_answer_s": first,
                    "total_s": time.perf_counter() - start}
        time.sleep(.05)
    raise TimeoutError("The dashboard did not finish the local answer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    samples, turns = [], []
    stop = threading.Event()

    def collect():
        while not stop.is_set():
            try:
                samples.append(sample())
            except OSError:
                pass
            stop.wait(.5)

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    result = {"phase": "baseline" if args.baseline else "concurrent", "turns": turns, "samples": samples}
    try:
        if args.baseline:
            time.sleep(10)
        else:
            assert get("http://127.0.0.1:8082/health")["ready"]
            import cv2
            photo = cv2.imread(str(ROOT / "V0.3/tests/fixtures/bus.jpg"))
            h, w = photo.shape[:2]
            scale = min(1.0, 640 / max(h, w))
            photo = cv2.resize(photo, (round(w * scale), round(h * scale)))
            ok, jpg = cv2.imencode(".jpg", photo)
            assert ok
            turn = ask({"text": "What large vehicle is visible in this photo?",
                        "image_b64": base64.b64encode(jpg).decode()})
            assert turn["source"] == "llm" and turn["image_sent"], turn
            turns.append(turn)
            print("PUBLIC_PHOTO_ANSWER", json.dumps(turn), flush=True)
            for question in ["Briefly describe the scene.", "What objects are directly ahead?",
                             "Is there a person in view?", "Describe what is on the left."]:
                deadline = time.monotonic() + 60
                while get("http://192.168.137.2:8080/status.json")["state"] != "READY":
                    if time.monotonic() > deadline:
                        raise TimeoutError("The assistant did not become ready for the next question")
                    time.sleep(.2)
                turn = dashboard_question(question)
                turns.append(turn)
                print("LIVE_DASHBOARD_ANSWER", json.dumps(turn), flush=True)
                time.sleep(1)
    finally:
        stop.set()
        thread.join(timeout=2)
        if samples:
            result["summary"] = {
                "min_available_memory_mib": min(s["memory_mib"]["MemAvailable"] for s in samples),
                "max_swap_used_mib": max(s["memory_mib"]["SwapTotal"] - s["memory_mib"]["SwapFree"] for s in samples),
                "camera_fps_min": min(s["camera_fps"] for s in samples if "camera_fps" in s),
                "camera_fps_mean": sum(s["camera_fps"] for s in samples if "camera_fps" in s) / len([s for s in samples if "camera_fps" in s]),
                "frame_start": samples[0].get("frame"), "frame_end": samples[-1].get("frame"),
            }
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
        print("MEASUREMENT_SUMMARY", json.dumps(result.get("summary", {})), flush=True)


if __name__ == "__main__":
    main()
