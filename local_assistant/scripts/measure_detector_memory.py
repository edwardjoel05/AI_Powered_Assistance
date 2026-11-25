"""How much memory the assistant's detectors take (RESULTS section 29). On the Jetson the GPU
shares system memory, so MemAvailable before/after loading and running them is the cost.

    python scripts/measure_detector_memory.py            # the default config's detectors
    APA_ORT_GPU_MEM=default python scripts/measure_detector_memory.py   # onnxruntime defaults
    APA_DETECTOR_BACKEND=opencv python scripts/measure_detector_memory.py
    python scripts/measure_detector_memory.py data/config-nohazard.yaml   # another config
"""
import glob
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def avail_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576
    return float("nan")


def main() -> None:
    import cv2
    from apa_local.__main__ import make_detector
    from apa_local.config import load_config
    os.chdir(ROOT)
    before = avail_gb()
    det = make_detector(load_config(sys.argv[1] if len(sys.argv) > 1 else None))
    loaded = avail_gb()
    photos = sorted(glob.glob("test_sets/detector/hazards/*.jpg"))[:40]
    t = time.perf_counter()
    for f in photos:
        det.detect(cv2.imread(f))
    ms = (time.perf_counter() - t) / len(photos) * 1000
    after = avail_gb()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576
    print(f"{type(det).__name__}: memory used {before - after:.2f} GB "
          f"(loading {before - loaded:.2f}, running +{loaded - after:.2f}), "
          f"process peak RSS {rss:.2f} GB, {ms:.0f} ms per photo for all detectors")


if __name__ == "__main__":
    main()
