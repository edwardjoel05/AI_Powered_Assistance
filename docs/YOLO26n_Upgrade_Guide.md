# YOLO26n Production Upgrade Guide
YOLO26n shall be the default V0.3 object detector in config.yaml and in model-path defaults.
The production engine shall use batch one, fixed 640 by 640 input, FP16 optimization, and the YOLO26n end-to-end output head.
The runtime shall use the tested Ultralytics 8.4.115 version with the existing JetPack CUDA PyTorch and NVIDIA GStreamer-enabled OpenCV builds.
The model upgrade shall preserve the current camera, detection ROI, detection cadence, warning policy, display, audio, and cloud settings.
The model upgrade shall not introduce a local LLM, learned depth, tracking changes, or navigation-policy changes.
The normal production service shall be stopped and its camera owner released before model export or isolated camera testing.
The export utility shall build the engine on the target Jetson rather than copy an engine from unrelated hardware.
The previous YOLO11n engine shall remain available with config.yolo11n-rollback.yaml for explicit rollback.
Rollback shall select both the YOLO11n engine and its matching PyTorch fallback weights.
Model weights, TensorRT engines, credentials, and private camera recordings shall not be committed to Git.
The published release shall pass its existing test suite, and the live Jetson shall pass detector and camera tests plus a live integration check with the selected YOLO26n engine before publication.
The full startup service shall be verified loading YOLO26n and producing fresh camera performance records.
The measured 17.1-percent latency improvement and 1.70-point AP gain shall be described as results for the recorded comparison, with mixed per-class accuracy rather than a claim of validated navigation safety.
