# Jetson integration release — 2026-11-09

This release packages the completed production integration for the user's GitHub `An_mess` branch, based on its YOLO26n release `77cf579`. It includes the V0.3 hardware/dashboard source present on the Jetson, the offline assistant imported from GitHub main `ebe1120`, the matched-photo YOLO26n-to-LFM3 bridge, and the November 9 startup-order correction.

## Included

- YOLO26n production defaults and the existing detector export/comparison tools.
- Deployed Waveshare camera handling, navigation relevance, Piper warning support, USB audio monitoring, physical-button controls, and Ethernet dashboard.
- LFM3-VL-2B Q4_K_M/F16-projector presets and download scripts, isolated Jetson requirements, loopback model/assistant service files, and typed questions.
- Matched photo/detection snapshots, bounded confidence-filtered object evidence, stale/mismatched observation rejection, per-turn grounding diagnostics, and independent local warnings.
- Automated tests and repeatable live verification scripts, Guides, research/solutioning notes, and dated deployment and reboot reports.
- Aggregate machine-readable evidence in `docs/evaluations/local-assistant-20261104.json` and `docs/evaluations/local-assistant-startup-20261109.json`. These omit private photos, local profiles, and raw scene answers.

The release source follows the deployed runtime. The separate motion-aware development checkout and its local changes are preserved. Optimization Guides include target requirements and future acceptance criteria; they are not claims that every proposed optimization is deployed.

## Validation

The published integration source was previously exercised on the Jetson: 260 assistant tests and 23 selected integration tests passed, four real object-grounded questions completed with approximately 24 FPS camera processing, and a supervised November 9 software reboot verified automatic startup plus real typed photo/command turns. The six integration source/helper files matched the tested copies before that reboot. See the dated reports for measurement limits and the distinction between startup warm-up and steady operation.

Publication checks include Python syntax validation, shell syntax validation, staged-file credential scanning, generated/private-file exclusions, and verification of the pushed branch reference. No fresh GPU or live-camera tests were run for publication: the Jetson was shut down at the user's request. The previously documented full V0.3 test-suite collection mismatch around the older speaker-indicator test remains a known baseline issue; the selected integration suite is the verified set.

Model weights, TensorRT engines, speech models, virtual environments, credentials, local profiles, device backups, and private scene captures remain outside Git. The download/build commands are in `local_assistant/JETSON.md` and the detector upgrade Guide. Live USB microphone/speaker behavior, a physical power-off/on cycle, labeled navigation accuracy, and long-duration endurance remain unverified.
