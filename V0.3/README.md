# AI Powered Assistance V0.3

V0.3 is the Waveshare-only production runtime for the Jetson Orin Nano Super.
It is deployed as part of the full repository and imports shared detection, depth, battery, and telemetry modules from `../shared/`.

## Scope

- Waveshare approximately 150-degree-FOV camera on Jetson CSI sensor 0.
- YOLO11n TensorRT object detection on the Jetson.
- Forward-path region of interest for warning relevance.
- Offline left, center, and right spoken warnings.
- Optional display, telemetry, battery status, and power controls.
- No ELP, USB camera, binocular, or stereo-depth production path.
- No learned depth in the default safety loop.
- Separate indoor monocular-depth evaluation profile only.
- LiDAR or another ranging sensor is planned for safety-critical metric distance.

## Production configuration

`config.yaml` is the only production camera profile. The camera source is `csi0` and the camera layer rejects live USB/V4L2 paths.

```bash
cd ~/AI_Powered_Assistance/V0.3
source .venv/bin/activate
python -u src/main.py --config config.yaml --device cuda
```

For headless testing:

```bash
python -u src/main.py --config config.yaml --device cuda --no-display --tts-backend log
```

## Indoor depth evaluation

`config.depth-eval.yaml` enables the cached Depth Anything V2 Metric Indoor Small model every second frame. It is for controlled indoor measurements only. It shall not be used to claim validated outdoor metric distance.

```bash
python -u src/main.py --config config.depth-eval.yaml --device cuda --no-display --no-tts
```

## Tests

```bash
pytest tests/ -q
python src/main.py --source tests/fixtures/bus.jpg --no-display --tts-backend log --max-frames 10
```

The camera tests explicitly confirm that `csi0` and `waveshare` are accepted while `/dev/video*` and the ELP stable USB path are rejected.

## Deployment

- `scripts/run_live.sh` launches only `V0.3/config.yaml` unless an explicit evaluation config is supplied.
- `scripts/apa-v03.service` is the system service definition.
- `scripts/apa-v03.desktop` is the GNOME autostart entry.
- `systemd/apa-v03-waveshare.conf` pins the service to the production configuration.

Do not install both the V0.2 and V0.3 autostart entries at the same time.
