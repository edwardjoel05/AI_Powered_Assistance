# YOLO26n production deployment — 2026-11-04

The user selected YOLO26n after the detector comparison and authorized replacing YOLO11n and publishing the upgrade to GitHub branch `An_mess`.

The Jetson's production `V0.3/config.yaml` now selects `models/yolo26n.engine` and `models/yolo26n.pt`. Its existing camera, ROI, cadence, dashboard, audio, warning, GPIO, and cloud settings were preserved. The normal `apa-v03.service` was restarted, verified active and enabled, and its fresh startup log confirmed the YOLO26n engine and advancing camera frames. The full dashboard application was observed around 23–24 FPS after warm-up; this is not a controlled full-application speed comparison.

Validation completed before publication:

- **47 release tests passed** on the Jetson using the source prepared from GitHub's current `An_mess` branch, including real YOLO26n PyTorch inference on the bus fixture.
- **11 detector and camera tests passed** against the actual deployed Jetson source after the model change.
- The existing application completed **180 live Waveshare frames** using YOLO26n, reaching approximately 30 FPS after warm-up in its headless check. Its existing cue policy ran with the logging voice backend during this isolated check.
- The normal DisplayPort and Ethernet dashboard service then started with Piper configured and the new engine loaded. Fresh frame records verified continued operation.
- The existing YOLO26n engine was reused through the new export utility; no model rebuild, training, package installation, or new model family was required during promotion.

The deployed Jetson's full test directory has a pre-existing collection failure: `tests/test_overlay.py` imports `draw_speaker_indicator`, which is absent from its deployed `src/display.py`. An initial full-test attempt rolled the promotion back; the same collection failure was then reproduced with the original configuration and unchanged original source. The published release's full suite passed, and the deployed detector/camera tests and live integration passed. The unrelated display-test mismatch was not changed as part of this detector upgrade.

Rollback remains available through `V0.3/config.yolo11n-rollback.yaml`, which on the Jetson is a copy of its original device configuration. Original configuration and changed source files were also backed up under `V0.3/backups/yolo26n-promotion-20261104/`. The original YOLO11n engine hash is unchanged.

```text
YOLO11n engine SHA-256: 34b27cfa3f1b99db3f1ebbf612d6518dfdbaa3af54c71a6ec8f64fb7f4f52ab8
YOLO26n engine SHA-256: 4b556ed9ba9cdb34e38cc020f058429ba904dd7b3d1ba4b15086615582ac8fc6
```

Model files remain local to the Jetson. GitHub contains the default configuration, matching model-path defaults, tested Ultralytics version, on-device export utility, rollback configuration, and evaluation evidence. The separate depth-evaluation profile remains unchanged.
