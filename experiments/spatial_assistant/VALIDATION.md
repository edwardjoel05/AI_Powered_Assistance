# Validation record

Executed locally on the development Mac, 10 September 2026 (EDT). Python 3.11,
macOS ARM64. These are experiment results, not Jetson/hardware/user-study results.
Exact Python package versions are in `validation/dependencies.json`.

## Automated checks

**30 tests passed** (`.venv/bin/python -m pytest -q`, about 6 seconds).

Tests exercise real rendered-image pose estimation, geometric loop closure,
pose graph drift correction, lost tracking and recovery, invalid scale/timestamps,
map export/reload and relocalization, object/cloud movement after graph corrections,
dynamic-object expiry, mask-aware depth association, unlabeled obstacles, missing
depth, warning priority/expiry, haptic packet semantics, asynchronous conversation,
movement-based answer suppression, VLM memory admission/fallback, local-only
transport, both inference request formats, and sensor watchdog failure behavior.

The local Python wheel built successfully, includes the viewer HTML, and excludes
models/datasets/runtime artifacts. `git diff --check` passed. Existing V0.1/V0.2
code was not modified.

## Synthetic RGB-D room

Final reference: `validation/synthetic.json`, full local run `runs/review-ready/`.

| Measurement | Result |
|---|---:|
| Frames tracked | 100 / 100 |
| Keyframes | 19 |
| Verified loop closures | 2 |
| Persistent object nodes | 3 |
| Exported cloud points | 9,050 |
| Camera translation RMSE vs renderer | 0.0466 m |
| Median frame processing | 11.40 ms |
| 95th percentile frame processing | 33.87 ms |
| 95th percentile local cue computation | 1.09 ms |
| Peak sampled Python process RSS | 188.2 MB |

The raycast scene supplies RGB, registered metric depth, and oracle object masks
and labels. SLAM receives **no ground-truth pose or world geometry**. The trajectory
is compared to the renderer only after processing. This tests mapping mechanics;
it does not test detector quality, sensor noise, difficult materials, or real
obstacle-warning reliability. Local cue timing is CPU computation, not physical
speaker/motor actuation. Frame timing excludes input rendering/decoding.

An initial bounding-box-only run misanchored a door to an occluding table. The
final implementation uses available masks, and a regression test requires the
door observation to remain on its surface beyond 5.8 m. Box-only real detector
integration remains less reliable and is documented as provisional.

## Real TUM RGB-D data

Sequence: **freiburg1_xyz**, first 300 associated frames. This is a short desk
sequence, deliberately chosen as an initial debugging dataset. It does not
represent a walking vest, outdoors, rapid turns, stairs or a full building.

Artifacts: `validation/tum-300.json`, `validation/tum-accuracy.json`.
Full local run: `runs/tum-evaluated/`.

| Measurement | Result |
|---|---:|
| Frames tracked | 300 / 300 |
| Keyframes | 23 |
| Verified loop closures | 4 |
| Matched ground-truth poses | 298 / 300 |
| Translational ATE RMSE | 0.01837 m |
| Median translational ATE | 0.01391 m |
| Maximum translational ATE | 0.05206 m |
| Median frame processing | 21.56 ms |
| 95th percentile frame processing | 60.53 ms |
| Peak sampled Python process RSS | 251.8 MB |

Evaluation uniquely associates timestamps within 20 ms and uses rigid SE(3)
alignment with **no scale fitting**. Ground truth is never given to SLAM.
No semantic detector was enabled on this sequence: there are zero labeled object
nodes, while geometric obstacle cells and the point cloud are present.

TUM recommends ROS-default intrinsics for the preregistered RGB/depth images.
The adapter rejects naive nonzero-distortion remapping, uses depth scale 1/5000,
and does not apply a second depth correction factor.

Sources: [dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download),
[format/calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).

## Actual local VLM probe

Downloaded official llama.cpp **b10809** macOS ARM64 binaries into ignored
`tools/` and **SmolVLM-256M-Instruct Q8_0** plus matching Q8 projector into ignored
`models/smolvlm/`. The host and model server ran together with the map viewer.
Model server: context 2048, one slot, loopback port 8877; output capped at 96 tokens.

| Probe | Latency | Peak sampled server RSS | Result |
|---|---:|---:|---|
| Synthetic image + original map summary | 628 ms | 426.0 MB | Incorrectly described a sidewalk |
| Original verbose map summary | 734 ms | 427.6 MB | Confused timestamps, bearings and coordinate fields |
| Simplified map summary | 190 ms | 416.7 MB | Named chair/table/door but hallucinated a duplicate door |

Raw responses are preserved in `validation/vlm-*.json`. These few probes are not
a general model evaluation. RSS does not necessarily capture all shared GPU
allocations. The Mac was not artificially restricted to 8 GB, and a detector was
not loaded: these figures **do not establish combined Jetson fit**.

The small model fits comfortably in the measured host process but is not reliable
enough to compute spatial answers. The implementation now routes spatial/route
questions to deterministic geometry. Optional VLM scene responses are labeled as
model-generated and accompanied by computed facts. A failed/offline model falls
back to deterministic answers. The next model experiment should compare a larger
small VLM on a fixed set of map/image questions while measuring the complete
Jetson workload, latency tails, RAM, power and temperatures.

Official sources: [llama.cpp](https://github.com/ggml-org/llama.cpp),
[SmolVLM model/projector](https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF).

## Interactive checks and remaining limits

The local browser viewer was exercised with live API state: reconstructed point
cloud, camera image, object rows, replay status, and an exit query. The exit query
returned “I have not verified an exit” through the deterministic backend even
with the VLM connected. A browser-discovered JavaScript `top` naming collision
was repaired and the viewer rechecked.
An actual VLM scene question also produced repetitive text. Repetition detection
now rejects that output and falls back to computed map facts; accepted prose is
limited to two sentences/60 words. This guard is covered by a regression test.

Not validated: chosen vest hardware, Jetson runtime, real detector inference in
this new stack, stereo camera calibration, microphone device capture, audible
speech quality/interruption timing, serial motors, navigation user studies,
drop-offs, reliable floor estimation, transparent obstacles, moving furniture
clearing, or verified walking routes. Software adapters/logs are not hardware
validation. The public real-data test and synthetic regression suite should be
expanded before any wearer trial.
