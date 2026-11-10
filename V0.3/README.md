# AI Powered Assistance V0.3

V0.3 is the Waveshare-only production runtime for the Jetson Orin Nano Super.
It is deployed as part of the full repository and imports shared detection, depth, battery, and telemetry modules from `../shared/`.

## Scope

- Waveshare approximately 150-degree-FOV camera on Jetson CSI sensor 0.
- YOLO26n TensorRT FP16 object detection at 640-pixel input on the Jetson.
- Forward-path region of interest for warning relevance.
- Offline left, center, and right spoken warnings.
- Optional display, telemetry, battery status, and power controls.
- Local LFM3-VL-2B photo questions using the same YOLO26n detections and camera owner.
- Direct-Ethernet dashboard with typed questions, plus the existing push-to-talk controls when USB audio is connected.
- No ELP, USB camera, binocular, or stereo-depth production path.
- No learned depth in the default safety loop.
- Separate indoor monocular-depth evaluation profile only.
- LiDAR or another ranging sensor is planned for safety-critical metric distance.

## Production configuration

The published configuration includes the deployed offline assistant provider. Follow [the Jetson assistant instructions](../local_assistant/JETSON.md) to install its separate environment, download the model files, and enable the two local services. The [assistant Guide](../docs/Local_Assistant_Guide.md) records the matched-photo sharing and independent warning requirements. For the recorded boot validation, see [the startup report](../docs/Local_Assistant_Startup_2026-11-09.md).

`config.yaml` is the only production camera profile. The camera source is `csi0` and the camera layer rejects live USB/V4L2 paths.

YOLO26n is the default detector. Install the pinned runtime requirements into the existing JetPack-compatible environment, then build the engine on the Jetson before starting the service:

```bash
cd ~/AI_Powered_Assistance/V0.3
sudo systemctl stop apa-v03.service
PYTHONPATH=/usr/lib/python3.10/dist-packages .venv/bin/python scripts/export_detector.py
sudo systemctl start apa-v03.service
```

The exporter downloads the pretrained weights when needed and reuses an existing engine unless `--rebuild` is supplied. The first build can take several minutes. TensorRT engines are hardware-specific; weights and engines stay outside Git. Keep the previous YOLO11n engine for rollback.

On an already configured Jetson, preserve its device-specific settings and change only `model.engine_path` to `models/yolo26n.engine` and `model.fallback_path` to `models/yolo26n.pt`. Save its original configuration as `config.yolo11n-rollback.yaml` before changing it.

To restore YOLO11n using that saved configuration:

```bash
sudo systemctl stop apa-v03.service
cp config.yolo11n-rollback.yaml config.yaml
sudo systemctl start apa-v03.service
```

The [upgrade Guide](../docs/YOLO26n_Upgrade_Guide.md) describes deployment and rollback. The [measured comparison](../docs/YOLO26n_Evaluation_2026-11-04.md) found 17.1% lower detector-call latency and 1.70 points higher overall AP on 500 COCO validation images, with mixed per-class results.
The [deployment record](../docs/YOLO26n_Deployment_2026-11-04.md) records the release tests, live checks, and the pre-existing display-test mismatch on the deployed Jetson.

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
