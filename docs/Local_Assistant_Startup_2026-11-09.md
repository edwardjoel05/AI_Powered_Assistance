# Local assistant startup verification — 2026-11-09

The YOLO26n-to-LFM3 integration is deployed. A startup dependency cycle discovered during the resumed session has been corrected, and all three production services now start automatically after a software reboot.

## Problem and fix

The initial check found `apa-v03` and `apa-local-llm` running, but the enabled `apa-local-assistant` bridge was inactive. The current boot journal explicitly recorded an ordering cycle and said the bridge's startup job was deleted to break it.

The model unit was both wanted by `multi-user.target` and ordered after that target, while the bridge was wanted by the same target and ordered after the model. Target units normally order themselves after their wanted services ([systemd target documentation](https://www.freedesktop.org/software/systemd/man/latest/systemd.target.html)), producing the observed loop through the bridge.

Changed only the model unit's startup ordering from `After=multi-user.target` to `After=local-fs.target`. Model selection, GPU/runtime settings, detector code, camera settings, and the grounding bridge implementation were preserved. The six integration source/helper files checked on the Jetson matched their tested local copies byte for byte before this change.

The corrected unit was saved in `local_assistant/deploy/apa-local-llm.service` and installed into `/etc/systemd/system/apa-local-llm.service`. `systemd-analyze verify` returned exit code 0; unrelated existing vendor-unit warnings remain. The prior unit is backed up under `/home/aditano/AI_Powered_Assistance/V0.3/backups/yolo-llm-startup-20261109/apa-local-llm.service`.

## Reboot acceptance

The Jetson was restarted once. Its boot identifier changed, and no manual service starts were issued after the reboot. All three services (`apa-v03`, `apa-local-llm`, and `apa-local-assistant`) were active and enabled. The model and bridge reported ready, with offline speech recognition loaded. The new boot journal showed no startup ordering-cycle messages.

| Post-reboot check | Result |
| --- | --- |
| Typed photo question, “What objects can you see?” | Real LFM3 answer, current photo submitted, YOLO26n snapshot frame identifier present |
| Photo question completion | 3.58 s, first question during startup warm-up |
| Typed local command, “What time is it?” | Local command router answered in 0.11 s |
| Camera counter during question/command check | Advanced from 1 to 115 |
| Minimum available memory during that check | 2399 MiB |
| Later warmed camera log | Approximately 27 FPS |

The post-reboot scene had no confident detector objects, so `grounding.used` correctly remained false and no unrelated boxes were supplied. This test establishes automatic startup, matched snapshot handling, photo inference, and command routing. It is not a new object-grounding accuracy test. The four real object-grounded questions, 260 assistant tests, and 23 selected integration tests from November 4 remain the earlier communication evidence; see `YOLO26n_LLM_Communication_2026-11-04.md`.

The short startup check included first-frame warm-up, so its sampled FPS minimum/mean are not steady-state performance measurements. The visual answer was not independently labeled for correctness. This was a software reboot; a complete power-off/on cycle and live USB microphone/speaker interaction remain untested.

## Evidence and project state

The post-reboot result is stored on the Jetson at `local_assistant/data/jetson-20261109/boot-verification.json`; its runner log is `/home/aditano/grounding-boot-verification.log`. Local copies and the unit-verification log are retained under `tmp/jetson-local-assistant-evidence/startup-20261109/`. The one-off acceptance runner is `tmp/verify_jetson_startup.py` locally and `/home/aditano/verify_jetson_startup.py` on the Jetson.

The Guides and operating notes were synchronized to the Jetson and the primary project's documentation. Runtime source remains isolated in `tmp/jetson-local-assistant` on `codex/jetson-local-assistant`, preserving the primary checkout's other unpublished changes. No LLM integration changes were pushed to GitHub.
