# YOLO26n → local LLM communication — 2026-11-04

Follow-up: a boot ordering issue was corrected and automatic startup verified on November 9; see [the startup report](Local_Assistant_Startup_2026-11-09.md).

The deployed Jetson now gives LFM3-VL-2B fresh YOLO26n evidence tied to the exact photograph used for each question. This extends the initial same-day integration, which already shared recent boxes but sampled them independently from the typed question's photograph.

YOLO's labels, boxes, and confidence scores provide useful structured evidence for scene questions ([Ultralytics detection documentation](https://docs.ultralytics.com/tasks/detect/)). Whether this improves accuracy for this wearable still requires labeled comparison; the tests below establish correct communication and continued operation.

## Implemented behavior

- The existing background publisher retains one matched photo/detection snapshot, updated at most four times per second and expiring after one second. It adds a per-frame identifier and YOLO26n provenance. It reuses the existing frame copy and detector output.
- Typed questions retain that photograph and its matching observations while newer frames continue. Button release uses the same snapshot provider. A question without a matched snapshot sends its own photo without unrelated boxes.
- File-based fallback accepts observations only when their capture timestamp matches the photograph, even when both independently sampled files are still fresh.
- The LLM receives up to six confidence-filtered proposals: labels, confidence, left/ahead/right, and normalized boxes. Navigation-relevant objects receive priority; other confident objects such as bottles can also help general questions.
- Invalid, nonfinite, reversed, and zero-area boxes are filtered. Empty or weak detection results do not become claims that the scene is empty. Detector coverage is partial, and boxes do not provide measured distance.
- The prompt treats detections as fallible proposals rather than unquestionable facts. Existing answer filtering and independent local warnings remain active. Text-reading questions retain main's existing policy of omitting detection hints to avoid distracting OCR answers.
- A per-turn `grounding` record contains whether the detector context was used, the detector source, frame identifier, and exact detector text supplied to the LLM. This diagnostic stays in the local application log.
- No additional detector, camera owner, or model server was added. The LLM cannot control YOLO26n or suspend local warnings. Typed questions remain the current interaction; disconnected USB audio was not tested.

## Verified on the Jetson

The assistant suite passed **260 tests**. The selected controller, dashboard, camera, detector, and cloud compatibility tests passed **23 tests**, with the existing harmless Matplotlib warning. Tests cover matching photo/box retention across publication changes, stale scene rejection, mismatched fallback files, malformed boxes, confidence filtering, non-navigation objects, and verification that the detector context actually appears in the assistant's model request. The previously documented unrelated full-suite overlay collection problem remains outside this change.

Four real dashboard questions completed successfully with `grounding.used=true`, `source=yolo26n`, and a distinct matching frame identifier on every turn. The first question returned “You can see two chairs ahead, close,” with two matching chair detections in the model context. This is a functional example, not an independently labeled accuracy result.

| Measurement during the four-question check | Result |
| --- | --- |
| Completed dashboard answers | 1.32–1.80 s, median 1.51 s |
| Mean sampled camera FPS | 24.37 |
| Minimum sampled camera FPS | 22.0 |
| Camera counter | 631 → 877 |
| Minimum available system memory | 2046 MiB |

FPS values are samples of the existing application's recent-FPS log, not a controlled throughput benchmark. Answer content was not independently labeled. This short check establishes that YOLO26n evidence reached real local model turns while camera processing continued; it does not establish navigation accuracy or long-duration stability.

## Source, evidence, and recovery

Source remains in the isolated local `tmp/jetson-local-assistant` checkout on `codex/jetson-local-assistant`, preserving the primary checkout's unpublished work. The deployed changes are in V0.3's `scene_share.py`, `local_assistant.py`, and one provider hookup in `main.py`; the local assistant changes are in `detections.py`, `jetson_service.py`, and their tests. `local_assistant/scripts/verify_grounding.py` repeats the four-question check and records actual per-turn provenance.

Settled requirements are in `Local_Assistant_Guide.md`; operation and verification commands are in `local_assistant/JETSON.md`. The camera application, model server, and assistant bridge remain active and enabled. No new GitHub push was made.

The pre-change versions of the eight replaced source/test files are backed up under `/home/aditano/AI_Powered_Assistance/V0.3/backups/yolo-llm-grounding-20261104/`, retaining repository-relative paths. To undo only this communication upgrade, stop `apa-v03` and `apa-local-assistant`, restore those files from that backup, and start those services again. The LLM model service and detector engines need no change.

Raw evidence is on the Jetson at `local_assistant/data/jetson-20261104/grounding.json`, with test logs `/home/aditano/grounding-assistant-final-tests.log` and `/home/aditano/grounding-controller-final-tests.log`. Local copies are in `tmp/jetson-local-assistant-evidence/grounding/` as `live.json`, `assistant-tests.log`, and `controller-tests.log`.
