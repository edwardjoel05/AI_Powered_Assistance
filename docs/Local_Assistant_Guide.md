# Jetson Local Assistant Guide
The local assistant shall use the local_assistant implementation imported from GitHub main at ebe1120.
The initial deployed vision-language model shall be main's selected LFM3-VL-2B Q4_K_M with its F16 image projector.
The model runtime shall use the main branch's tested llama.cpp revision f3586e66bc916d672773d4a6505513ba91a3595c, built for CUDA architecture 87 on this Jetson.
YOLO26n shall remain the production object detector and the existing process shall remain the only CSI camera and physical-button owner.
The assistant shall reuse the existing physical button, DisplayPort controls, and direct-Ethernet browser controls through the existing asynchronous controller interface.
The direct-Ethernet dashboard shall support typed local questions and show the returned answer when a microphone is unavailable.
The model server shall bind to loopback port 8081, the offline assistant bridge shall bind to loopback port 8082, and the existing dashboard shall keep its development-Ethernet port 8080.
The assistant shall use the existing YOLO26n detections rather than load a second detector.
Each question shall use a single matched photograph and its YOLO26n detections from the same capture, rather than independently sampled recent files.
Each queued typed question shall retain its own photograph and matching observations even as newer scenes are published.
The language-model prompt shall receive at most six confidence-filtered object proposals with labels, confidence scores, normalized boxes, and left/ahead/right positions.
Confident non-navigation objects such as bottles and keyboards shall also be available for general scene questions.
Detector proposals shall be presented as fallible evidence, with partial coverage and unmeasured distance made explicit, rather than guaranteed object facts.
Per-turn diagnostics shall record whether grounding was used, the detector source, the matching frame identifier, and the detector text supplied to the model.
YOLO26n shall continue producing independent local warnings; the language model shall not control the detector or certify that travel is safe.
Camera frame and detection publication shall run in a separate bounded worker at most four times per second with at most one pending frame and 32 detections.
Shared frames and detections shall preserve their capture timestamp rather than appear fresh merely because a delayed background write completed.
The camera appsink shall hold at most one frame and drop older frames so a busy language model cannot create a camera backlog.
An empty detector result from the central ROI shall not be presented to the language model as proof that the entire camera image contains no people or obstacles.
The assistant shall reject stale shared observations and shall not invent measured metric distance from boxes.
The language model shall use a 4096-token context, a single inference slot, disabled extra prompt RAM cache, and bounded short answers.
The initial Jetson model service shall use two CPU threads, 128-token logical and physical batches, a 4-GiB service memory limit, an 8-MiB stack limit, and a 1-GiB locked-memory limit as validated on this unit.
Speech recognition and assistant state shall run in a separate Python environment without replacing the detector's CUDA PyTorch, NumPy ABI, or NVIDIA OpenCV installation.
The assistant shall run locally without an API key or external image or audio transmission after model installation.
The assistant shall preserve main's personalization, command routing, prompt budgeting, and answer filters.
Hardware voice commands shall bypass language generation and remain available when the LLM is unavailable.
Immediate local warnings shall interrupt assistant playback and suppress the remainder of that spoken answer rather than replay a stale answer later.
The assistant shall select microphone and speaker by the existing stable USB device identity and shall report missing audio hardware without stopping detection.
No second GPIO listener shall be started using the standalone assistant's incompatible button-to-ground wiring assumption.
Voice power commands shall remain disabled unless explicitly configured and confirmed through the existing command router.
The assistant and language-model services shall start independently of detection and shall fail or restart without stopping the camera loop.
Startup ordering shall place the model after local filesystems and allow the assistant bridge and multi-user target to start without an ordering cycle.
Deployment acceptance shall include upstream and integration tests, a real local model answer, recorded-audio speech recognition, and simultaneous YOLO26n and assistant resource measurements.
Actual microphone capture and audible USB-speaker output shall be reported as unverified when the corresponding hardware is disconnected.
Typed questions shall be the initial supported interaction until the USB audio hardware is reconnected and tested.
