# Detection Optimization Guide
The offline navigation pipeline shall prioritize collision-relevant obstacles rather than inventory every visible item.
The optimization shall preserve CPU, GPU, and shared-RAM headroom for a second local model running on the Jetson.
The initial motion-aware implementation shall target at most 2560 MiB of application RSS, including its observed startup peak, under the user's 2.5 GiB allowance.
The initial branch profile shall request 1280x720 capture at 30 FPS, cap normal neural detection at 15 Hz, and use 5 Hz detection in low-power mode.
The initial identity memory shall retain at most 64 tracks and process at most 32 detections per update using a 320-pixel-wide optical-flow working image.
The implementation branch shall be codex/motion-aware-detection based on An_mess, with the original Jetson checkout retained for rollback.
The deployed motion-aware checkout shall use the existing Jetson environment and model files without duplicating or retraining the TensorRT engine.
The service shall terminate and clean up its detector child before another camera owner starts.
The second local model and its peak inference memory requirement shall be identified before a final coexistence budget is accepted.
Resource evaluations shall distinguish total system memory, available memory, application RSS and PSS, GPU utilization, CPU utilization, swap activity, power, and startup peaks.
Application RSS, GPU allocations, and camera-daemon memory shall not be added together as independent physical-memory totals without accounting for shared mappings.
The combined detection and second-model workload shall be measured under simultaneous operation before claiming that both models run freely.
The current 1280x720 camera output shall remain the initial optimization baseline with its 16:9 output aspect ratio.
The camera sensor's native aspect ratio and each mode's field of view shall be distinguished from the output aspect ratio.
Camera mode changes shall be checked for cropping, distortion, motion blur, and loss of useful forward-path coverage.
Camera acquisition rate, neural-detector rate, tracking rate, dashboard rate, and alert rate shall be independently configurable.
The camera pipeline shall use bounded buffers and prefer the newest available frame rather than process an accumulating backlog.
Reduced neural-detector rates shall be evaluated against the current model using held-out motion and walking sequences before becoming production defaults.
Skipping detector frames shall not silently disable throttling whenever no relevant detections are present.
Tracks shall be updated or predicted between detector runs rather than presenting stale boxes as newly observed objects.
Motion estimates shall use elapsed time rather than assume that every processed frame represents an identical interval.
The tracker shall compensate for wearer-induced camera motion before identifying independent object motion.
People, animals, and vehicles shall not be classified as moving solely because their category is capable of movement.
Stationary obstacles shall remain eligible for warnings when the wearer approaches them on a collision path.
The system shall maintain stable object identities during continuous observation and short occlusions.
The system shall attempt to recover an object's prior identity when it leaves and re-enters the frame within a configurable memory window that defaults to approximately 30 seconds.
Re-identification shall use temporal, spatial, and appearance evidence and shall treat ambiguous matches as uncertain rather than force a match.
Identity memory shall have configurable time and object-count limits so RAM usage remains bounded.
Raw full-resolution image histories shall not be required for routine object memory.
Remembering an object shall not suppress an urgent warning if that same object later creates a new or more severe hazard.
Normal operation shall remain quiet unless a moving object threatens the forward path or the wearer approaches an obstruction.
Warnings shall be brief sounds or minimal spoken cues containing only information needed for immediate navigation.
Warnings shall be triggered by confirmed hazard events and material risk escalation rather than a repeating two-second timer.
Hazard entry and clearance shall use temporal confirmation and separate thresholds to avoid warning chatter near decision boundaries.
The alert queue shall be bounded and shall discard expired warnings before playback.
Uncertain class labels shall not prevent an otherwise supported generic obstacle warning.
Fine-tuning shall prioritize navigation hazards and hard negatives recorded with the actual wearable camera and mounting position.
Optimization acceptance shall measure hazard precision, hazard recall, false alerts per minute, missed collisions, warning latency, ID switches, and re-entry identity recovery.
Accuracy and identity comparisons shall use separately labeled held-out sequences rather than infer accuracy from live detection counts or confidence alone.
Efficiency acceptance shall include sustained simultaneous operation with the second model and shall not rely only on an idle-model memory measurement.
The optimized system shall start automatically, recover from optional component failures, and require minimal routine maintenance.
An evaluation shall retain and restore a known-working configuration and engine unless a validated production replacement is explicitly selected.
The YOLO26n comparison shall be limited to object detection and shall not add local-language-model, depth, speech, or navigation-policy changes.
The YOLO26n comparison shall measure the existing YOLO11n and candidate YOLO26n TensorRT engines at the same 640-pixel input size and FP16 precision on the Jetson.
The detector comparison shall use identical labeled images for accuracy and identical preloaded images for latency, with competing live detection stopped during measurement.
Detector comparisons and live camera checks shall use the production launcher's NVIDIA OpenCV selection so preprocessing and GStreamer support match the deployed runtime.
