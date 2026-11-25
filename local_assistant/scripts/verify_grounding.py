#!/usr/bin/env python3
"""Verify real YOLO26n evidence reaches local photo questions through the dashboard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading
import time

from verify_jetson import dashboard_question, get, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    log = Path.home() / "apa-autostart.log"
    turns, samples = [], []
    stop = threading.Event()

    def collect():
        while not stop.is_set():
            samples.append(sample())
            stop.wait(.5)

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    result = {"turns": turns, "samples": samples}
    try:
        for question in ["What objects can you see?", "What is directly ahead?",
                         "Describe any people in view.", "What do you see on the left?"]:
            assert get("http://127.0.0.1:8082/health")["ready"]
            offset = log.stat().st_size
            turn = dashboard_question(question)
            with log.open("rb") as handle:
                handle.seek(offset)
                lines = handle.read().decode(errors="replace").splitlines()
            events = [json.loads(line.split("Local assistant result: ", 1)[1])
                      for line in lines if line.startswith("Local assistant result: ")]
            event = next(e for e in events if e["question"] == question)
            assert event["source"] == "llm" and event["image_sent"], event
            assert event["grounding"]["source"] == "yolo26n", event
            assert event["grounding"]["frame_id"], event
            turn["model_result"] = event
            turns.append(turn)
            print("MATCHED_PHOTO_TURN", json.dumps(turn), flush=True)
            time.sleep(1)
        assert any(t["model_result"]["grounding"]["used"] for t in turns), "No confident objects were in view"
    finally:
        stop.set()
        thread.join(timeout=2)
        if samples:
            result["summary"] = {
                "grounded_turns": sum(bool(t["model_result"]["grounding"]["used"]) for t in turns),
                "frame_start": samples[0].get("frame"), "frame_end": samples[-1].get("frame"),
                "camera_fps_min": min(s["camera_fps"] for s in samples if "camera_fps" in s),
                "camera_fps_mean": sum(s["camera_fps"] for s in samples) / len(samples),
                "min_available_memory_mib": min(s["memory_mib"]["MemAvailable"] for s in samples),
            }
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
        print("GROUNDING_SUMMARY", json.dumps(result.get("summary", {})), flush=True)


if __name__ == "__main__":
    main()
