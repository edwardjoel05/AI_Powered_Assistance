# Local assistant deployment — 2026-11-04

LFM3-VL-2B is installed and answering typed questions on this Jetson alongside production YOLO26n. Open http://192.168.137.2:8080/ over the existing direct Ethernet connection and use **Ask locally**. The camera application and both local assistant services are active and enabled for startup. A complete reboot was not performed.

## Source and scope

- Imported `local_assistant/` from GitHub main `ebe1120bef631e23fe679e8fbe2e8a9b3a951fcb`.
- Model: LiquidAI LFM3-VL-2B Q4_K_M, 1,099,627,808 bytes, with F16 projector, 378,996,032 bytes.
- Runtime: llama.cpp `f3586e66bc916d672773d4a6505513ba91a3595c`, CUDA architecture 87, build version 0.8.0-dev.
- Local integration source is isolated in `tmp/jetson-local-assistant`, branch `codex/jetson-local-assistant`, based on the published An_mess detector release `77cf579`. Its V0.3 baseline was copied from the actual deployed Jetson because An_mess lacks several deployed hardware/dashboard modules. Existing unpublished motion-aware work in the primary checkout was preserved.
- The model service uses loopback 8081; the assistant bridge uses loopback 8082; the existing dashboard remains on Ethernet 8080. No external API key is required. Live questions and photos stay on the unit.
- The user selected typed questions for now. No separate camera or GPIO listener was started. YOLO26n remains the only detector; existing cues, camera, and button ownership remain in V0.3.
- No LLM integration commit or push to GitHub was made in this task.

## Changes

The dashboard accepts bounded typed questions and displays streamed answers. The existing controller captures the current raw photo and shares existing YOLO detections with main's assistant. A bounded background worker publishes at most four scene updates per second; capture timestamps survive asynchronous publication, and observations older than one second are ignored. No central-ROI detections is treated as unknown, rather than proof that the whole photograph is empty.

Speech recognition and assistant state use a separate Python environment. The detector's CUDA Torch and NVIDIA OpenCV were preserved. Command routing bypasses model generation. Optional Piper playback uses the existing USB speaker identity and interruption controls. USB microphone/speaker devices were absent during this session, so the live speech path remains unverified.

The camera appsink now holds at most one frame (`max-buffers=1 drop=true sync=false`), preventing a queue of delayed frames during processing stalls.

## Validation on this unit

| Check | Result |
| --- | --- |
| Assistant suite, including HTTP bridge | 256 passed |
| Selected controller, camera, detector, cloud compatibility, and dashboard tests | 21 passed; existing Matplotlib warning |
| Recorded synthesized speech, “What time is it?” | Correct ASR transcription in 0.780 s; command answered locally |
| Live camera checks during installation | 240 frames and 180 frames completed |
| Public bus photograph | Correctly identified a bus through the real vision model |
| Repeated concurrent check after model restart | 20 successful turns: 4 public-photo turns and 16 dashboard turns over 54.0 s |
| Dashboard answer completion, repeated check | 1.32–2.17 s, median 1.60 s |
| Concurrent camera log samples | Mean 25.51 FPS, minimum 22.4 FPS; counter advanced from 2383 to 3774 |
| Available memory during repeated check | At least 1876 MiB, approximately 1.83 GiB |
| Maximum swap used during repeated check | 143.25 MiB |
| Detector + bridge baseline with model stopped | Mean sampled 24.3 FPS, minimum 23.4 FPS, at least 3503 MiB available |
| Model stopped, dashboard command | “What time is it?” still answered; camera continued |
| Model restart with detector already running | Successful; 20-turn repeated check completed; no automatic model restarts afterward |
| Browser inspection | Dashboard loaded with READY, typed question field, Ask locally, and prior answer visible |

The first concurrent five-turn check also passed, with dashboard answers completing in 1.32–1.79 s. The repeated check above is the more useful final restart evidence. Some detector warnings appeared in roughly 0.055 s before model text; those are not claimed as LLM latency. FPS figures are samples of the existing log's recent FPS estimate, not a controlled throughput comparison. The baseline and concurrent scenes/power conditions were not controlled, so they do not establish a speed improvement. Live descriptive answers were not independently labeled for correctness.

The full deployed V0.3 suite still has the pre-existing `test_overlay.py` collection problem (`draw_speaker_indicator` is absent from its deployed display module), previously reproduced before this integration. The focused relevant tests above passed. These functional and short concurrency checks do not establish long-duration stability or navigation accuracy. Live microphone capture, button-triggered spoken questions, audible USB output, and cold-boot startup remain untested.

## Runtime failure and fix

Initial model launches failed allocating the 361-MiB projector, and a subsequent image request crashed. An early failed attempt also exhausted an Argus buffer and ended camera capture; the camera service was restored. Increasing `MemoryMax` from 4 to 5 GiB and lifting only the locked-memory limit did not solve the failure. The same runtime answered the photo correctly from a normal login/debug launch.

The final model service matches the finite login-shell stack (`LimitSTACK=8M`) and allows `LimitMEMLOCK=1G`, with 128-token logical/physical batches, two CPU threads, context 4096, one slot, extra prompt RAM cache disabled, and `MemoryMax=4G`. This combination passed real-image requests and a model restart while detection was already running. No llama.cpp source patch or additional rebuild was needed. The precise contribution of each resource setting was not isolated; preserve the validated combination.

Final services: `apa-v03`, `apa-local-llm`, and `apa-local-assistant` active and enabled. Final model health: ready, STT ready, idle. The model reported zero restarts since its final start. The startup ordering was not cold-boot tested.

## Recovery and evidence

See `local_assistant/JETSON.md` for setup, service commands, and restoration instructions. The five production-file backups are under `/home/aditano/AI_Powered_Assistance/V0.3/backups/local-assistant-20261104/V0.3/`. The selected detector engine and the old engine are unchanged:

- YOLO26n: `4b556ed9ba9cdb34e38cc020f058429ba904dd7b3d1ba4b15086615582ac8fc6`
- YOLO11n: `34b27cfa3f1b99db3f1ebbf612d6518dfdbaa3af54c71a6ec8f64fb7f4f52ab8`

Raw measurements are retained locally in `tmp/jetson-local-assistant-evidence/` (`baseline.json`, `concurrent.json`, and `restart-round-1.json` through `restart-round-4.json`) and on the Jetson under `local_assistant/data/jetson-20261104/`. Test logs are `/home/aditano/local-assistant-final-tests.log` and `/home/aditano/local-controller-final-tests.log`. Model build/startup details are in `/home/aditano/llama-build.log` and the systemd journal. Generated models, private profiles, and scene files are ignored by Git.
