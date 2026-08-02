# Authors & ownership — AI Powered Assistance

Villanova University · ECE senior design (ECE 4970)

## Primary author (this codebase / Jetson bring-up)

| Field | Value |
|-------|--------|
| **Name** | **Anthony Michael DiTano** |
| Preferred | Tone / Anthony |
| Role | Project **captain**; **hardware lead**; Jetson Orin Nano Super bring-up; V0.1/V0.2 edge stack |
| GitHub | [@aditano](https://github.com/aditano) |
| School email | aditano@villanova.edu |
| Git commits | `Anthony M. DiTano <ditano2545@icloud.com>` (also historical `aditano`) |

Workstreams clearly owned / led by Anthony DiTano (2026):

- Jetson Orin Nano Super (P3766) flash, JP 6.2.1, SSH, power modes  
- V0.1 camera (USB + CSI nvargus), detector, overlay, display  
- V0.2 live stack: YOLO-World nav classes, depth HUD, TTS cues, battery/temp/watt UI, FULL/LOW power, autostart  
- Shared modules: `depth_estimate`, `battery_monitor`, `jetson_telemetry`  
- Docs: `HANDOFF.md`, `jetson-access.md`, deploy/run scripts  

**Please do not remove author headers or reassign git history for these areas without coordinating with Anthony.**

## Team

| Name | Role (high level) |
|------|-------------------|
| **Anthony M. DiTano** | Captain, hardware / Jetson / edge software (this tree) |
| Ted Joel | Teammate (repo host: [edwardjoel05](https://github.com/edwardjoel05)) |
| An Phan | Teammate |
| Dr. Maggie Wang | Faculty advisor |

## GitHub

- Canonical remote: https://github.com/edwardjoel05/AI_Powered_Assistance  
- Code ownership rules: [`.github/CODEOWNERS`](.github/CODEOWNERS)

## Notice

Source files under `V0.1/`, `V0.2/`, `shared/`, and related `docs/` carry author attribution to **Anthony M. DiTano** where he is the implementing author. Collaborative edits by teammates should add their name to the changelog/commit; do not strip existing attribution.
