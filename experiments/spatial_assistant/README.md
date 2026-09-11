# Spatial assistant experiment

An executable, hardware-independent prototype of **RGB-D visual SLAM + persistent
object memory + local speech/haptic cues + on-demand local conversation**.

Based on the user's *Senior_Project_Architecture_Chat.pdf* (10 September 2026),
treated as design discussion rather than a specification or verified benchmark.
Implementation assisted by Codex. V0.1, V0.2 and existing plans are untouched.

## Run it

Python 3.10+ on macOS or Linux. From this directory:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m spatial_assistant.cli demo --serve --port 8876 --realtime
```

Open **http://127.0.0.1:8876**. The generated room feeds actual RGB images and
metric depth into SLAM. Inspect the rotating 3D point cloud, camera trajectory,
objects, cue outputs and questions. The renderer's known camera poses are used
only for evaluation, never by SLAM. Synthetic semantic labels/masks are fixture
annotations, **not neural detector results**.

The viewer stays open after the replay for questions about its final snapshot.
Press Ctrl-C in the terminal to stop. No webcam/mic is accessed by this command.
The default speech/haptic outputs are logged; they do not play audio or vibrate.

```bash
# Headless, with a map question after the run
.venv/bin/python -m spatial_assistant.cli demo --ask 'Where is the chair?'

# Audible offline speech: macOS say, or Linux espeak-ng/espeak
.venv/bin/python -m spatial_assistant.cli demo --realtime --speech system

# Repeatable checks
.venv/bin/python -m pytest -q
```

An isolated `.venv` is already installed on the development Mac. Runtime
artifacts, downloaded models, test datasets and binaries are ignored by Git.

## What actually runs

| Component | Implementation |
|---|---|
| Metric motion | ORB feature matching, ratio/uniqueness filtering, RGB-D PnP-RANSAC and refinement |
| Tracking checks | Inlier fraction, cheirality, measured-depth agreement; failed tracking has no fabricated pose |
| SLAM | Motion/time keyframes, non-adjacent candidate matching, geometrically verified loop edges, robust SE(3) pose graph optimization |
| Recovery | Search saved keyframes to relocalize; persist descriptors, local point clouds and graph to disk |
| 3D map | Voxel-downsampled RGB-D clouds anchored to keyframes and rebuilt after graph correction |
| Obstacle map | Timestamped occupied X/Z cells; everything else remains **unknown**, not verified free space |
| Object memory | Depth/mask projection, label + 3D association, keyframe-relative observations; dynamic objects expire |
| Immediate cues | Current-frame depth in a body-width corridor, distance/closing-rate priority, repetition control |
| Output | Interruptible offline speech; versioned haptic commands to log or optional serial device |
| Questions | Deterministic nearest-object answers or local llama.cpp/Ollama VLM, with map-computed distance/bearing/age |
| Diagnostics | Local HTTP viewer, per-frame latency/RAM logs, trajectories, maps, point clouds, cue and conversation logs |

This is a compact custom SLAM research backend. It is **not ORB-SLAM3/RTAB-Map**
and does not claim their robustness, full bundle adjustment, IMU fusion or large
environment scalability. No GPU inference is required for the basic demo.

## Data flow

```mermaid
flowchart LR
  input[Registered RGB and metric depth] --> fast[Local obstacle warning]
  input --> features[ORB and metric PnP]
  features --> graph[Keyframes and loop closure]
  graph --> map[Anchored geometry and object memory]
  input --> labels[Optional detector or recording labels]
  labels --> map
  map --> facts[Geometric query: distance, bearing, age]
  question[Explicit user question] --> language[Local VLM or deterministic answer]
  facts --> language
  fast --> arbiter[Priority and expiration arbiter]
  language --> arbiter
  arbiter --> output[Speech and haptic adapters]
```

Language inference uses a single background worker. Immediate local depth checks
run before SLAM and mapping on each ingested frame. A wall-clock watchdog emits
a fault when processing/ingestion stalls. The current replay runner is sequential;
it is not a hard real-time live capture implementation. GPU scheduling/resource
isolation must be profiled when a detector and VLM share the Jetson.

## Saved outputs

Every run creates a new `runs/<timestamp>/` directory; `--out` selects an empty
directory explicitly. Existing results are not overwritten.

- `map.json`: keyframe poses, constraints, semantic observations, occupied cells.
- `keyframes.npz`: numeric feature/point-cloud data for map reload; no pickle.
- `cloud.ply`: inspectable colored 3D point cloud.
- `trajectory.tum`: optimized camera poses with timestamps and quaternions.
- `metrics.json`, `frames.jsonl`: latency, tracking, memory and counts.
- `cues.jsonl`: speech decisions, priorities, and exact haptic packets.
- `conversation.jsonl`: question snapshots, answers, backend, stale/suppressed status.
- `replay.json`: recorded diagnostic frames and final viewer state.

Maps contain environmental imagery/geometry and can be sensitive. All processing
and storage here are local; the code provides no cloud upload path. `.npz` files
retain features rather than original full-resolution photos, but the diagnostic
replay includes camera thumbnails. No raw audio is stored by the voice adapter.

To relocalize against a saved map:

```bash
.venv/bin/python -m spatial_assistant.cli demo --load-map runs/PRIOR_RUN --serve --port 8876
```

Reloaded static objects are marked as old observations until seen again. Dynamic
objects are not reloaded. There is no global GPS alignment or automatic room ID.

## Recorded hardware inputs

The common `Frame` contract requires synchronized, rectified RGB plus registered
**metric optical-Z depth**, intrinsics, a strictly increasing timestamp and
optional detections. Coordinates: X right, Y down, Z forward; `T_world_camera`
maps camera points into the initial camera's coordinate frame.

Example `manifest.json` (paths relative to this file):

```json
{
  "metric": true,
  "rectified": true,
  "K": [[260, 0, 160], [0, 260, 120], [0, 0, 1]],
  "depth_scale": 0.001,
  "frames": [
    {"timestamp": 0.0, "rgb": "rgb/000.png", "depth": "depth/000.png",
     "detections": [{"label": "chair", "confidence": 0.9, "bbox": [80, 60, 150, 210]}]},
    {"timestamp": 0.1, "rgb": "rgb/001.png", "depth": "depth/001.png"}
  ]
}
```

PNG depth can be uint16 millimetres (`depth_scale: 0.001`); float `.npy` depth can
be metres (`depth_scale: 1`). Zero/NaN is missing depth. A single uncalibrated
webcam plus arbitrary monocular depth cannot satisfy this contract.

```bash
.venv/bin/python -m spatial_assistant.cli replay --input datasets/my-run/manifest.json --frames 500 --serve --port 8876
```

For rectified stereo recordings, replace each `depth` with `right` and set
`baseline_m` at the top level. The left `rgb` image defines the coordinate frame.
OpenCV SGBM computes disparity and `Z = fx * baseline / disparity`. Calibration,
rectification, synchronization and invalid-disparity handling are essential;
this adapter does not calibrate a stereo rig for you.

For live hardware later, implement an iterator yielding `Frame`, using a bounded
newest-frame buffer and measured RGB/depth timestamp synchronization. Keep camera
drivers out of the map, cue and conversation modules. A body/IMU transform is
needed before field use. Do not substitute a learned depth map without testing
its scale, drift and uncertainty.

## Real RGB-D benchmark

TUM's dataset page: <https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download>.
Download/extract `freiburg1_xyz` into ignored `datasets/`.

```bash
.venv/bin/python -m spatial_assistant.cli tum \
  --input datasets/rgbd_dataset_freiburg1_xyz \
  --intrinsics configs/tum_ros_default.json --frames 300 --out runs/tum-example
.venv/bin/python scripts/evaluate_trajectory.py \
  runs/tum-example/trajectory.tum datasets/rgbd_dataset_freiburg1_xyz/groundtruth.txt \
  --out runs/tum-example/accuracy.json
```

The adapter uniquely associates RGB/depth within 20 ms and uses TUM's recommended
ROS-default intrinsics, without naively undistorting preregistered depth.
Trajectory evaluation fits a rigid transform only, **never a scale factor**.
See [VALIDATION.md](VALIDATION.md) for actual development-host results and limits.

## Optional detector

```bash
.venv/bin/python -m pip install -e '.[detector]'
.venv/bin/python -m spatial_assistant.cli replay --input datasets/my-run/manifest.json \
  --detector /absolute/path/to/existing-model.pt --serve --port 8876
```

The adapter supports Ultralytics detector/segmentation outputs. Only labels the
selected weights were trained to recognize exist. Generic COCO weights do not
magically add doors, stairs or curbs. Segmentation masks improve depth association;
box-only mode can confuse foreground/background surfaces and is provisional.
Person/car/bicycle/dog/bus detections are treated as dynamic and masked out of
SLAM feature extraction/keyframe clouds. Unrecognized moving objects can still
contaminate the static map.

## Optional local VLM

The local map already answers basic spatial questions without a model. A VLM is
optional language/scene interpretation. It gets a compact JSON summary of nearby
objects, relative positions, confidence and observation ages. Add an image only
for explicit scene questions. It cannot modify poses, objects, routes or haptics.

Location/route questions (where, nearest, find, distance, exit, walk, etc.) always
use deterministic map answers, even with a VLM enabled. This was added after the
small model's measured map-answer failures. Scene descriptions can use the VLM;
the viewer displays their computed map facts alongside the generated prose.
Repetitive model output is rejected and falls back to computed facts; accepted
prose is capped at two sentences/60 words in addition to the generation token cap.

On the development Mac, the actual 256M Q8 model and projector were loaded and
queried. The measured server RSS was about 428 MB, with subsecond short responses,
but its image and structured-map comprehension was poor. It is a **memory/transport
probe**, not the selected navigation conversation model. See validation details.

Start small on the 8 GB Jetson. SmolVLM-256M/500M offers a practical memory probe;
Qwen2.5-VL 3B is a larger comparison. Neither model's weight-file size proves that
the complete stack fits: projector, KV cache, activations, CUDA runtime, detector,
SLAM and OS all consume the same memory. Sleeping inference still occupies RAM.

**llama.cpp**, installed separately from its official release:

```bash
llama-server -hf ggml-org/SmolVLM-256M-Instruct-GGUF:Q8_0 \
  --host 127.0.0.1 --port 8080 -c 2048 --parallel 1
.venv/bin/python -m spatial_assistant.cli demo --serve --port 8876 \
  --vlm llamacpp --model smolvlm --endpoint http://127.0.0.1:8080
```

Use a matching multimodal projector with local GGUF files (`-m` and `--mmproj`).
The external llama.cpp server stays resident until stopped; the client does not
pretend that inactivity unloads its weights.

**Ollama**, if already installed and configured locally:

```bash
ollama pull qwen2.5vl:3b
.venv/bin/python -m spatial_assistant.cli demo --serve --port 8876 \
  --vlm ollama --model qwen2.5vl:3b
```

Ollama requests use `keep_alive: 0` to request unloading after completion. Both
backends cap output at 96 tokens, have a 20-second request timeout and enforce a
1.5 GiB available-memory admission reserve. This reserve is not a guarantee
against allocation spikes/OOM. Only loopback HTTP endpoints are accepted, system
proxies and redirects are disabled, and failed requests fall back to map facts.

Measure an already-running model against a saved map (optionally add `--image`
and `--server-pid` for image input and server RSS sampling):

```bash
.venv/bin/python -m scripts.benchmark_vlm runs/PRIOR_RUN/map.json \
  --endpoint http://127.0.0.1:8080 --model smolvlm --out runs/PRIOR_RUN/vlm-benchmark.json
```

Movement of more than 30 cm or roughly 14 degrees, tracking failure, a stale
sensor stream, or an answer taking over 15 seconds suppresses automatic speech.
An active local warning blocks conversation output. A VLM can still hallucinate;
prompt rules are not a correctness proof. Keep it advisory and evaluate its
responses separately from the deterministic map query.

Primary implementation references:
- [llama.cpp multimodal support](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
- [SmolVLM-256M GGUF and projector](https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF)
- [Qwen2.5-VL 3B Ollama package](https://ollama.com/library/qwen2.5vl:3b)
- [Ollama chat API](https://docs.ollama.com/api/chat)
- [OpenCV PnP conventions](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)
- [TUM RGB-D formats and calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)

## Speech, microphone and haptics

`--speech system` sends text through stdin to local macOS `say` or Linux
`espeak-ng`/`espeak`. The speech worker has a one-item queue and urgent cues terminate
ongoing speech. No cloud speech API is used. Piper can be added behind the same
output interface if a particular voice is selected later.

Optional local microphone input is explicit Enter-to-record, not always listening:

```bash
.venv/bin/python -m pip install -e '.[voice]'
.venv/bin/python -m spatial_assistant.cli demo --speech system \
  --voice-model /absolute/path/to/local-faster-whisper-model
```

This records five seconds, transcribes on CPU, then submits a question while the
conversation worker runs separately. Live echo cancellation and physical button
integration are not implemented. The dependency extra does not download a model.

For a future microcontroller, `--haptic-port /dev/ttyACM0` enables newline-delimited
JSON at 115200 baud. Install `.[serial]` first. Example packet:

```json
{"version":1,"seq":42,"pattern":"pulse","left":0.7,"right":0,"duration_ms":500,"watchdog_ms":600}
```

Direction describes **where the hazard is**, not where to turn. `stop` and `fault`
activate both sides. The receiver must clamp intensity/duration, reject old
sequence IDs within a connection, stop on `off`, and turn all actuators off
after at most 600 ms without a valid packet. The host sends `off` on orderly
shutdown. Actual actuator pins, drivers, firmware and feel are hardware-dependent
and have not been tested. `haptics.packet()` provides the software contract now.

## Known boundaries and next engineering work

- No validated drop-off/stair detector, traversability planner, collision-free
  route, street-crossing decision, GPS routing or multi-floor semantic map.
- The cue geometry assumes a level chest camera at 1.4 m with a 0.9 m corridor.
  `CuePolicy` exposes height/pitch/width parameters; field hardware needs IMU/body
  calibration and proper floor estimation. The point map has full SE(3) geometry;
  the illustrative X/Z occupancy slice assumes the initial camera is level.
- Walls/glass/textureless surfaces, sunlight, motion blur, missing depth and
  unmasked moving objects can break tracking or geometry. Losing pose suspends
  map directions; fresh local depth may still emit an urgent obstacle cue.
- Keyframes are capped at 180, objects at 500, observations at 30 per object.
  When keyframe capacity is reached, tracking continues against existing frames
  but no new geometry is added. This needs submaps/culling for longer sessions.
  Diagnostic frame history grows with the replay length; this is a finite replay
  tool, not an indefinitely running wearable service.
- Objects are associated by label and spatial proximity, without learned re-ID.
  Similar nearby chairs can merge and moving furniture can leave old geometry.
  Persistence means “last observed here,” not “still here.” No free-space clearing
  of stale occupied cells is implemented yet.
- Loop candidates use proximity plus ORB geometry; no vocabulary place-recognition
  database, robust multi-session map merge or global bundle adjustment.
- The development-host benchmark excludes real detector inference, hardware I/O,
  speaker latency and haptic actuation. Jetson memory, thermals and deadline tests
  with the complete selected hardware/model stack remain required.

Next useful experiments are a masked indoor detector, a difficult real RGB-D
sequence, moving-object memory clearing, floor/drop-off geometry, then a Jetson
combined-load benchmark. Keep the current software as the reproducible baseline.
