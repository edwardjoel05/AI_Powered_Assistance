# YOLO26n detector evaluation — 2026-11-04

YOLO26n reduced mean detector-call latency by **17.1%** and improved overall mAP50–95 by **1.70 percentage points** compared with the existing YOLO11n engine. The user selected it as the new production detector after this comparison.

| Measurement | YOLO11n | YOLO26n |
|---|---:|---:|
| Mean detector-call latency | 30.37 ms | 25.18 ms |
| Median detector-call latency | 29.42 ms | 25.01 ms |
| 95th-percentile detector-call latency | 36.36 ms | 31.99 ms |
| mAP50–95 | 41.11% | 42.80% |
| mAP50 | 57.29% | 58.79% |
| Validation precision | 60.36% | 66.50% |
| Validation recall | 53.70% | 53.65% |

Both engines used FP16, batch one and fixed 640 × 640 input on the same Orin Nano Super in its 25 W profile. The environment was Ultralytics 8.4.115, PyTorch 2.8.0, TensorRT 10.3.0, and NVIDIA OpenCV 4.8.0. The production detector was stopped during measurement.

Latency used the existing `YoloDetector.detect` call, CUDA synchronization, the same 50 preloaded images, 30 warm-up calls per block, and 300 timed calls per model in alternating ABBA blocks. Confidence was 0.30 and IoU 0.45. Camera, image decoding, display, speech, and network work were excluded. This is detector latency, not full-application FPS.

Accuracy used the same deterministic 500-image subset of official COCO val2017, seed 20261104, with 3,938 non-crowd annotations converted to YOLO labels. Validation used confidence 0.001, IoU 0.70, batch one and square preprocessing. The results are Ultralytics AP on this subset, not full official COCO evaluation. Precision and recall use the validator's reported operating point.

The validator measured about 15.01 versus 15.41 ms of neural inference and 5.81 versus 1.06 ms of post-processing. The practical latency gain primarily came from YOLO26n's end-to-end output head avoiding ordinary non-maximum suppression, rather than a faster neural forward pass.

Accuracy improvements were not uniform. Person AP fell from 48.54% to 47.80%, car from 38.22% to 35.98%, and chair from 33.41% to 30.75%; dog improved from 63.89% to 69.51% and suitcase from 23.75% to 31.44%. This generic dataset does not establish improved wearable collision recall or performance on stairs and drop-offs outside the pretrained labels.

The existing YOLO11n engine was reused rather than rebuilt and emitted its pre-existing TensorRT device-model compatibility warning. This compares the actual deployed baseline with the new candidate, rather than two freshly rebuilt engines with identical optimization histories.

YOLO26n also completed 120 live Waveshare frames and reached approximately 30 camera-loop FPS after warm-up in a detector-only integration check. That check emitted no speech and made no live accuracy comparison. An initial direct Python launch selected a different OpenCV installation without GStreamer; both comparison measurements and the successful camera check were rerun with the production launcher's NVIDIA OpenCV selection.

The [measurement summary](evaluations/yolo26n-20261104.json) includes per-class results, engine hashes, and raw benchmark settings. Engine artifacts remain on the Jetson and are rebuilt with `V0.3/scripts/export_detector.py` on another target device. The original YOLO11n engine is retained for explicit rollback.
