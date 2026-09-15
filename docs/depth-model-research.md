<!-- Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead -->
# Depth model research (V0.3)

Indoor assistive navigation on **Jetson Orin Nano Super**, sharing the GPU with
YOLO-World, RGB-D SLAM, and a local VLM. Metric depth (metres) is required for
corridor cues and the map. Current live path is monocular (CSI IMX219), not stereo.

Default in [`V0.3/config.yaml`](../V0.3/config.yaml):
`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` via
[`shared/depth_estimate.py`](../shared/depth_estimate.py).

## Candidates

| Candidate | Metric? | Fit for this stack | Verdict |
|-----------|---------|--------------------|---------|
| **DA-V2 Metric Indoor Small** | Yes (Hypersim) | ~25M params; already wired; TensorRT community exporters exist | **Default live** |
| **DA-V2 Metric Indoor Base** | Yes | Same Hugging Face API, ~97M; better detail if Small is noisy and latency still fits | **Config A/B** |
| **UniDepth V2** | Yes, camera-aware | Strong AbsRel / video consistency in recent ADAS comparisons; more integration work | Follow-up spike |
| **Depth Pro** | Yes, sharp boundaries | High quality (~0.3s/V100 at high res); too heavy with detector+VLM+SLAM | Skip for now |
| **Metric3D v2** | Yes | Good structure; slower and crop-size sensitive | Skip for now |
| **ZoeDepth** | Yes | Older; weaker in several recent outdoor/in-the-wild comparisons | Non-candidate |

Sources reviewed for V0.3 planning: Depth Anything V2 paper/repo and metric HF
cards; Apple Depth Pro; UniDepth V2 / UniK3D ADAS study (nuScenes, A40 timings);
wildlife MDE benchmark (DA-V2 vs Depth Pro / ZoeDepth / Metric3D).

## Reevaluate after the stack is running

Do **not** swap the default until Jetson logs show real combined load. After a
few live sessions, inspect `V0.3/runs/<timestamp>/metrics.jsonl` for `depth_ms`,
`fps`, `tracking`, `nearest_m` jitter, `temp_c`, and `board_w`, then:

1. **Indoor Base** — first A/B if Small is noisy but latency budget remains.
2. **UniDepth V2** — if map/tracking consistency is the bottleneck.
3. **Depth Pro / Metric3D v2** — only if quality must beat latency and something
   else can be throttled; unlikely as default with this full stack.
4. Leave ZoeDepth unless new evidence appears.

The depth backend is pluggable (`depth.backend: depth_anything_v2 | stub`) so
Small vs Base is a config change, not a rewrite.
