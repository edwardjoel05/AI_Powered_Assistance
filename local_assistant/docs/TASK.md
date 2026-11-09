# Task: offline voice assistant (branch `local-llm`)

Read this before working on this folder (people and AI agents alike).

## Why

After the midterm demo, Dr. Wang's feedback was that the demo worked but the project
adds little of its own: it plugs off-the-shelf models together, and the Jetson is
expensive hardware for what it currently does. The team's answer (meeting, Oct 22 2026):

- Run the language model **on the Jetson**. No internet needed for any feature.
- Add **personalization / memory** (onboarding: name, occupation, usual places).
- Let the user control the hardware **by voice alone** (volume, battery, power).
- Keep the object-detection path **separate** from the LLM, so hazard warnings keep
  working if the LLM is slow or crashes.

Deadline: essentially done by the end of November; final presentation early December.

## Scope of this folder

`local_assistant/` is the push-to-talk side only:

    button -> mic -> offline speech-to-text -> command router -> local LLM -> speech out

Not in scope here: the object-detection / depth stack (`V0.1/`, `V0.2/`), haptics, the vest.
Do **not** modify `V0.1/`, `V0.2/`, `shared/` or `push_to_talk/` from this branch;
`shared/battery_monitor.py` is imported read-only.

## Hard constraints

- **Memory:** Jetson Orin Nano Super, 8 GB shared between CPU and GPU. Detection, depth,
  the LLM and speech-to-text all share it. Prefer models of 4B parameters or less, 4-bit.
- **Context:** keep each request around 4K tokens or less (meeting target 4K-8K).
  The prompt builder enforces a budget; don't bypass it.
- **Latency:** voice commands (volume, battery) must not wait on the LLM.
- **Fail-safe:** if the LLM server is down, commands still work and the user is told
  that obstacle warnings are still running.
- **Power commands:** shutdown/reboot only when `hardware.allow_power_commands: true`
  and after a spoken confirmation. Never call `nvpmodel` from here (see docs/HANDOFF.md).
- **Portability:** must run on a Mac for development and on the Jetson
  (aarch64, Ubuntu 22.04, Python 3.10). No Mac-only or x86-only dependencies
  in the core; platform specifics live in `hardware.py`, `audio.py`, `tts.py`.
- **Privacy:** the profile and memory live in a local JSON file; nothing leaves the device.

## Definition of done

1. `pytest` passes in `local_assistant/` (no mic, camera, GPU or model needed).
2. `python -m apa_local text` works on a Mac with llama-server running.
3. `python -m apa_local run` works on the Jetson with mic + button, measured with
   `python -m apa_local bench` (tokens/s, time to first sentence, memory).
4. Bench numbers recorded in `local_assistant/docs/RESULTS.md` for the report.

## Status

See `docs/RESULTS.md` -> "Where things stand".
