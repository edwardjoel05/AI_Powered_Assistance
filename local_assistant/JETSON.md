# APA Jetson integration

The installed model is **LFM3-VL-2B Q4_K_M with the F16 projector**, imported from GitHub main `ebe1120bef631e23fe679e8fbe2e8a9b3a951fcb`. The existing V0.3 application owns the Waveshare camera, YOLO26n, buttons, dashboard, and speaker arbitration. Do not launch the standalone assistant alongside it: that would add another camera/button owner.

On the direct Ethernet connection, open **http://192.168.137.2:8080/**, type a question in **Ask locally**, and submit it. The answer describes the photograph captured when the question was submitted. USB audio is currently disconnected; the initial deployment uses typed questions.

## Installed components

| Component | Location or port |
| --- | --- |
| Existing application | `/home/aditano/AI_Powered_Assistance/V0.3`, dashboard 8080 |
| Local assistant bridge | `local_assistant/.venv`, loopback 8082 |
| llama.cpp model server | `/home/aditano/llama.cpp/build/bin/llama-server`, loopback 8081 |
| Model files | `/home/aditano/models/lfm3-vl-2b/` |
| ASR | `local_assistant/models/sherpa-onnx-whisper-base.en/` |
| Ephemeral scene | `/dev/shm/apa_latest.jpg` and `/dev/shm/apa_detections.json` |
| Local profile/history | `local_assistant/data/profile.json` and bounded in-memory history |

`config.jetson.yaml` controls the local assistant. `V0.3/config.yaml` selects `cloud.provider: local` and the loopback bridge. The historical `cloud` key is retained for compatibility with the existing button controller; the local provider does not require a cloud key.

The detector never waits for language generation. Scene publication has one pending frame, runs at most 4 Hz, and expires after one second. Detection hints supplement the photograph; no detections from the central ROI cannot prove the entire photograph is empty. Local warnings interrupt spoken assistant playback. Hardware command routing works while the model server is offline.

Each question now takes a matched photo/detection snapshot from that publisher. Its frame identifier and observations stay with the queued question while the camera continues. Up to six proposals include labels, confidence, normalized boxes, and image-relative position; navigation-relevant detections are prioritized, and other confident objects can help general questions too. The prompt calls these fallible proposals and never treats box size as measured distance. For text-reading questions, the existing OCR-oriented prompt still omits detector hints to avoid distracting the model from signs or route numbers.

For questions about text ("What does the sign say?") the bridge sends the model a sharper photo, `camera.read_width: 960` instead of 640, as the assistant does on its own. It can only do so when the vest sent a frame that large, which it does for spoken questions; the dashboard's typed questions arrive at 640. On the old test questions the sharper photo gave a clearly better answer on 3 of 9 text questions and a worse one on none (`docs/RESULTS.md` section 30). `read_width: 0` switches it off.

The per-turn `grounding` diagnostic in the application log records the source, frame identifier, actual detector context, and whether it was used for model generation. It stays out of the everyday dashboard controls. Independent obstacle warnings remain authoritative to the existing application; the LLM cannot change detector behavior.

## Reproducing the runtime

Use the pinned revision, CUDA architecture 87, and the system NVIDIA OpenCV. Install `requirements-jetson.txt` into a separate system-site-packages virtual environment; do not replace the detector's Torch/OpenCV packages.

```bash
cd ~/llama.cpp
git checkout f3586e66bc916d672773d4a6505513ba91a3595c
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF
cmake --build build -j 4 --target llama-server
cd ~/AI_Powered_Assistance/local_assistant
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements-jetson.txt
bash scripts/download_llm.sh lfm3-vl-2b
bash scripts/download_models.sh base.en
```

The tested model service uses context 4096, one slot, two CPU threads, batch/microbatch 128, no extra prompt RAM cache, `MemoryMax=4G`, `LimitSTACK=8M`, and `LimitMEMLOCK=1G`. Keep these finite limits: the initial service inherited an unlimited stack and failed GPU allocations/image requests; the final configuration passed restart and concurrent checks. Increasing only the service memory cap did not resolve the failure.

After installing the application changes and model files, install the two units from `deploy/` and enable them:

```bash
sudo cp deploy/apa-local-{llm,assistant}.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now apa-local-llm.service apa-local-assistant.service
curl http://127.0.0.1:8082/health
```

Wait for `ready: true`; the HTTP bridge may be available while the model is still loading. The services do not restart or replace `apa-v03.service`.

The model unit uses `After=local-fs.target`, with both local units wanted by `multi-user.target`. Keep this ordering: the initial `After=multi-user.target` combined with the bridge following the model created a boot ordering cycle and caused systemd to drop the bridge's startup job. This was found and corrected on November 9; starting a service manually alone does not validate automatic startup.
The November 9 software-reboot check verified automatic startup of the detector, model, and bridge, followed by a real typed photo answer and command answer. See `docs/Local_Assistant_Startup_2026-11-09.md` in the repository for evidence. A complete power-off/on cycle remains untested.

## Stairs and poles (optional, off by default)

YOLO26n only knows everyday objects, so on the vest the assistant has no stairs or pole boxes to warn about. Setting `detection.hazard_models: [models/yolov8s-worldv2-tuned.onnx]` in `config.jetson.yaml` makes the bridge run the tuned YOLO-World model once per question, on the question's photo, and add its stairs and pole boxes to YOLO26n's. Only boxes strong enough for the assistant's own spoken warning are added (stairs scored 0.3 or more, poles 0.1 or more). Its door and railing boxes and weaker stairs boxes are left out: with V0.3's boxes on the old 111 test questions they put two doors on the wrong side and made the model call a ramp stairs (`docs/RESULTS.md` section 30).

Before turning it on:

- Install onnxruntime-gpu into `local_assistant/.venv` (see `docs/REFERENCE.md`). Without it the bridge leaves the model out, because JetPack's OpenCV 4.8 scores YOLO-World wrongly.
- Copy `models/yolov8s-worldv2-tuned.onnx` and its `.names.txt`.
- Raise `MemoryMax` in `apa-local-assistant.service` from 768M to about 1536M: with the model the bridge grows past the current limit. On Ted's Jetson, without V0.3 running, the bridge itself held 0.30 GB without the model and 0.94 GB with it after 111 questions, and the Jetson had about 0.8 GB less memory available (2.9 GB instead of 3.7 GB, with the language model loaded). This has not been measured next to V0.3.

Not yet tested on the vest or with its camera. On the old 111 test questions with V0.3's boxes it changed 6 answers and added two pole warnings, both correct. `python -m apa_local test SET --detections DIR --hint-style proposals --with-hazards` runs a test set the same way.

## Verification and recovery

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/verify_jetson.py --output data/concurrent.json
.venv/bin/python scripts/verify_grounding.py --output data/grounding.json
systemctl is-active apa-v03 apa-local-llm apa-local-assistant
journalctl -u apa-local-llm -u apa-local-assistant -n 50 --no-pager
```

The repeatable check asks about the committed public bus fixture and then sends four live typed questions through the dashboard, recording camera counters, response times, and available memory. These are functional/concurrency checks, not an accuracy benchmark or a long-duration endurance test. Recorded synthesized speech was recognized successfully; live USB microphone capture, button-triggered speech, and audible USB output await connected hardware.

On this Jetson, the five modified production files were backed up under `/home/aditano/AI_Powered_Assistance/V0.3/backups/local-assistant-20261104/V0.3/`. To restore the pre-LLM runtime, stop the two local services, stop `apa-v03`, restore `config.yaml` plus `src/main.py`, `src/web_dashboard.py`, `src/display.py`, and `src/camera.py` from that backup, then start `apa-v03`. Disabling the local services alone leaves typed hardware commands available and the model reported offline. Both YOLO26n and YOLO11n engines are preserved.
