# AI Powered Assistance Product Guide
The product shall be a wearable vest centered on an NVIDIA Jetson Orin Nano Super.
The local safety pipeline shall operate without a network connection.
The local assistant shall use main's LFM3-VL-2B Q4_K_M model for supplemental questions while YOLO26n remains the independent production detector.
Detailed local-assistant requirements shall be maintained in Local_Assistant_Guide.md.
The local safety pipeline shall start without a monitor or sighted assistance.
The local pipeline shall detect immediate indoor collision and fall hazards.
The local pipeline shall estimate distance to the detected hazard rather than only scene-wide depth.
The local pipeline shall communicate short object, distance, and direction warnings.
The local pipeline shall support haptic warnings as a peer output to spoken warnings.
Local hazard warnings shall preempt cloud speech.
Cloud assistance shall activate only through an explicit push-to-talk request.
The software shall keep cloud providers behind a replaceable interface.
The user-facing response latency shall remain below two seconds.
The wearable shall prioritize low weight, affordability, and battery life.
The wearable shall operate without a pre-mapped or geofenced environment.
V0.2 shall run without importing code, models, or environments from V0.1.
V0.2 shall use replaceable camera, detector, depth, decision, audio, and haptic components.
Jetson production inference shall prefer TensorRT while retaining PyTorch models for development.
CSI camera capture shall use NVIDIA Argus through GStreamer.
Optional hardware failures shall not stop unrelated safety functions.
The Jetson deployment shall use one V0.2-owned Python environment and model directory.
The Jetson deployment shall pin NumPy to the ABI supported by JetPack system OpenCV and PyTorch.
The camera layer shall support NVIDIA Argus CSI cameras and USB V4L2 cameras without changing detector logic.
The local detector shall support a configurable forward-path region of interest within a wide camera frame.
The fast object-detection path shall run entirely on the Jetson without a cloud API key.
The production fast object-detection path shall use the selected YOLO26n FP16 TensorRT engine at 640-pixel input.
The previous YOLO11n engine and explicit rollback configuration shall remain available during the YOLO26n upgrade.
The fast object-detection path shall remain operable without monocular depth estimation.
The stereo USB camera shall be captured as a side-by-side MJPEG stream with independently selectable left and right views.
The initial stereo-camera detector shall infer on one eye while preserving the option to add calibrated stereo depth later.
The direct development Ethernet connection shall use a persistent static IPv4 address rather than depend on DHCP or IPv6 link-local discovery.
Availability monitoring shall distinguish an SSH or Ethernet outage from a Jetson reboot by recording reachability, boot ID, and uptime.
The production startup service shall select its camera and model profile through a configurable file rather than a hard-coded CSI source.
The Waveshare wide-field-of-view mono camera shall be the current V0.2 primary camera.
The ELP stereo USB camera shall be retained only as a depth-evaluation device unless calibrated testing demonstrates a material product advantage.
The Waveshare camera shall remain the production choice when ELP stereo performance is merely comparable.
The CSI camera layer shall support configurable mounting-orientation correction without requiring detector changes.
The default USB camera shall be selected by a stable V4L device symlink rather than a reboot-dependent numeric video index.
The stereo USB camera shall be mounted upright and aimed at the forward walking path before model accuracy is evaluated.
CAM0 shall identify the new CSI camera and CAM1 shall identify the legacy CSI camera when the dual-IMX219 hardware profile is enabled.
The production launcher shall automatically route spoken warnings to an attached USB speaker after every reboot.
Camera comparisons shall use the same forward-path scene, lighting, resolution, detector settings, and representative obstacles.
The initial production detector shall run once on the stereo camera left eye rather than duplicate inference independently on both eyes.
Monocular and binocular distance estimation shall be compared using measured distance error, usable distance range, failure rate, processing latency, power demand, and hardware cost.
The camera selection decision shall explicitly weigh the ELP stereo camera's distance-estimation performance against the Waveshare camera's approximately 150-degree field of view and lower sensor count.
The ELP stereo camera shall replace the Waveshare only if controlled test data demonstrates a material product benefit over the Waveshare monocular configuration.
Outdoor monocular distance accuracy shall not be claimed from the cached indoor metric-depth model.
Learned monocular depth shall not be the sole source of safety-critical metric distance.
The production Waveshare configuration shall use a ranging sensor such as LiDAR for safety-critical metric distance.
Metric stereo distance results shall not be reported until the ELP lenses are calibrated and validated against measured ground truth.
The ELP shall return to production consideration only if it reduces distance error and invalid estimates by at least 50 percent, sustains at least 20 end-to-end FPS, and provides enough dense-depth value to eliminate the need for LiDAR.
V0.3 shall use the Waveshare CSI camera as its only live production camera.
V0.3 shall reject ELP and other USB camera paths at runtime.
V0.3 shall retain recorded video, still-image, and synthetic sources only for development and repeatable tests.
V0.3 shall use YOLO26n TensorRT with the central forward-path region of interest and no learned depth in the default safety loop.
V0.3 shall keep indoor monocular depth in a separate evaluation configuration.
The polished visual demonstration shall be planned separately from the V0.3 core runtime.
The detection region of interest shall prioritize the forward path but shall not be treated as a speed improvement when the TensorRT engine still receives the same fixed input size.
Any smaller-input or INT8 detector shall be accepted only after an on-Jetson latency and obstacle-recall comparison against the current YOLO26n FP16 TensorRT engine.
