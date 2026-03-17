# Jetson Nano YOLO Step-by-Step Guide

This is the **YOLO-specific** version of the guide.

It gets you to:

- Jetson Nano
- USB webcam
- HDMI display output
- **Ultralytics YOLO** object detection
- labeled bounding boxes for people and other objects
- a path to **TensorRT** for better speed on Nano

As of **March 14, 2026**, the official Ultralytics Jetson guide still shows **Jetson Nano as a JetPack 4-only device**, and its Docker quick start for JetPack 4 uses:

```bash
t=ultralytics/ultralytics:latest-jetson-jetpack4
sudo docker pull $t && sudo docker run -it --ipc=host --runtime=nvidia $t
```

That is the route this guide follows.

## What this guide builds

You will end up with a YOLO-based demo that:

- opens a USB webcam
- runs YOLO object detection live
- draws **green** boxes for `person`
- draws **blue** boxes for everything else
- shows labels and confidence scores
- runs on the Jetson Nano display

## Files to use

- [jetson-nano-yolo-step-by-step-guide.md](/Users/anthonyditano/Documents/AI Powered Assistance/jetson-nano-yolo-step-by-step-guide.md)
- [scripts/export_yolo26_tensorrt.py](/Users/anthonyditano/Documents/AI Powered Assistance/scripts/export_yolo26_tensorrt.py)
- [scripts/yolo26_webcam_demo.py](/Users/anthonyditano/Documents/AI Powered Assistance/scripts/yolo26_webcam_demo.py)
- [scripts/export_yolo26_engine_docker.sh](/Users/anthonyditano/Documents/AI Powered Assistance/scripts/export_yolo26_engine_docker.sh)
- [scripts/run_yolo26_webcam_docker.sh](/Users/anthonyditano/Documents/AI Powered Assistance/scripts/run_yolo26_webcam_docker.sh)

## Official references I used

- [Ultralytics Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/)
- [Ultralytics predict mode](https://docs.ultralytics.com/modes/predict/)
- [Ultralytics TensorRT export docs](https://docs.ultralytics.com/integrations/tensorrt/)
- [NVIDIA Jetson docs](https://docs.nvidia.com/jetson/)

## Important compatibility notes

The official Ultralytics Jetson guide says:

- Jetson Nano supports **JetPack 4**
- JetPack 4 has a prebuilt Ultralytics Jetson Docker image
- TensorRT is the recommended acceleration path on Jetson

Ultralytics also notes that its current Jetson guide was tested on a **Jetson Nano 4GB-based system running JP4.6.1**. That is close enough to the board class you described that this is the most practical official path.

## Hardware you need

- Jetson Nano
- microSD card with JetPack 4.x image
- USB webcam
- HDMI monitor
- keyboard and mouse
- internet connection on the Nano
- reliable power supply

## Step 1: Put JetPack 4.x on the Nano

Use the newest JetPack 4.x image available for your Nano board/carrier.

What matters here is:

- it must be a **JetPack 4.x** image
- it should include the usual Jetson software stack
- you should boot into the normal desktop session

Official references:

- [Jetson docs](https://docs.nvidia.com/jetson/)
- [Jetson Nano getting started](https://developer.nvidia.com/embedded/learn/get-started-jetson-nano-2gb-devkit)

## Step 2: Confirm the webcam exists

On the Nano:

```bash
ls /dev/video*
```

You want to see a device like:

```text
/dev/video0
```

If you do not see a webcam device:

- reconnect the webcam
- try another USB port
- try a different webcam if possible

Do not continue until the webcam appears.

## Step 3: Copy this folder to the Nano

Copy this workspace folder onto the Jetson Nano.

In the commands below, I will assume the folder lives at:

```bash
~/advisor-demo
```

If you choose a different location, substitute that path in the commands.

## Step 4: Install Docker basics on the Nano

Open a terminal on the Nano and run:

```bash
sudo apt-get update
sudo apt-get install -y docker.io x11-xserver-utils
sudo systemctl enable docker
sudo systemctl start docker
```

Why:

- `docker.io` is needed to run the Ultralytics Jetson container
- `x11-xserver-utils` gives you `xhost`, which is needed to show the YOLO window on the HDMI display from inside the container

Note:

JetPack 4.x includes NVIDIA's Jetson container runtime stack. The Ultralytics Jetson quick start specifically uses `--runtime=nvidia`.

## Step 5: Make the YOLO scripts executable

On the Nano:

```bash
cd ~/advisor-demo
chmod +x scripts/export_yolo26_engine_docker.sh
chmod +x scripts/run_yolo26_webcam_docker.sh
```

## Step 6: Pull the official Ultralytics JetPack 4 container

On the Nano:

```bash
cd ~/advisor-demo
./scripts/export_yolo26_engine_docker.sh --pull-only
```

This will pull:

```text
ultralytics/ultralytics:latest-jetson-jetpack4
```

## Step 7: Export the YOLO model to TensorRT

This step creates a TensorRT engine on the Nano itself.

Run:

```bash
cd ~/advisor-demo
./scripts/export_yolo26_engine_docker.sh
```

What this does:

- opens the official Ultralytics JetPack 4 container
- downloads `yolo26n.pt` if needed
- exports it to TensorRT
- stores the engine in:

```text
~/advisor-demo/models/yolo26n.engine
```

Why this matters:

- Jetson Nano is a legacy, lower-power Jetson
- TensorRT is the official acceleration path Ultralytics recommends on Jetson
- starting with the **nano** model keeps memory and compute demands lower

## Step 8: Run the live YOLO webcam demo

Run:

```bash
cd ~/advisor-demo
./scripts/run_yolo26_webcam_docker.sh
```

Expected result:

- a window opens on the HDMI display
- the webcam feed appears
- `person` detections show up in **green**
- other object detections show up in **blue**
- labels and confidence scores appear on screen
- the terminal prints a short detection summary every few seconds

## Step 9: How to stop it

Use either:

- `q` in the display window
- or `Ctrl+C` in the terminal

## Useful variations

### Lower the confidence threshold

```bash
./scripts/run_yolo26_webcam_docker.sh --conf 0.30
```

### Use a smaller image size if Nano struggles

```bash
./scripts/run_yolo26_webcam_docker.sh --imgsz 512
```

If you change the inference image size, it is best to export the engine again with the same size:

```bash
./scripts/export_yolo26_engine_docker.sh --imgsz 512
```

### Use a different USB camera device

If your webcam is `/dev/video1` instead of `/dev/video0`:

```bash
CAMERA_DEVICE=/dev/video1 ./scripts/run_yolo26_webcam_docker.sh
```

## What the scripts do

### `export_yolo26_engine_docker.sh`

- pulls the official Ultralytics JetPack 4 container if needed
- mounts your workspace into the container at `/workspace`
- runs the TensorRT export helper

### `run_yolo26_webcam_docker.sh`

- grants the container access to your desktop display
- passes the webcam device into the container
- starts the YOLO webcam app inside the official Jetson container

### `yolo26_webcam_demo.py`

- loads a YOLO model or TensorRT engine
- opens the webcam with OpenCV
- runs frame-by-frame inference
- draws your color-coded boxes and labels
- overlays a live FPS estimate

## Troubleshooting

### Problem: `docker: command not found`

Run:

```bash
sudo apt-get update
sudo apt-get install -y docker.io
sudo systemctl start docker
```

### Problem: `unknown runtime nvidia`

This usually means the Jetson NVIDIA container runtime pieces are not available in the current image.

What to do:

- make sure you are on a normal JetPack 4.x Jetson image, not a stripped-down custom image
- reboot after JetPack install if you just flashed the board
- if needed, reinstall or reflash using the full JetPack image for Nano

The official Ultralytics Jetson Docker path requires:

```text
--runtime=nvidia
```

### Problem: the display window does not appear

Make sure:

- you are logged into the desktop on the Nano
- HDMI is connected before launching
- `xhost` is installed

### Problem: TensorRT export runs out of memory or fails

Try a smaller export:

```bash
./scripts/export_yolo26_engine_docker.sh --imgsz 512 --workspace 1
```

That reduces memory pressure on the Nano during export.

### Problem: webcam will not open

Check:

```bash
ls /dev/video*
```

Then confirm you are passing the correct device:

```bash
CAMERA_DEVICE=/dev/video0 ./scripts/run_yolo26_webcam_docker.sh
```

### Problem: FPS is lower than expected

This is normal on Nano compared with newer Jetson boards.

Things that help:

- use the TensorRT engine, not just the `.pt` model
- keep `imgsz` at `640` or lower
- try `512`
- use the `n` model, not a larger model
- keep cooling and power stable

## What to tell your advisor

You can describe it like this:

> This Jetson Nano demo runs Ultralytics YOLO on live webcam video, performs on-device object detection, and overlays labeled bounding boxes in real time. We export the model to TensorRT on the Jetson to improve inference speed on the Nano hardware.

## Why I chose this exact YOLO path

Because it is the cleanest official route that matches your request:

- it is **YOLO**
- it is based on the **official Ultralytics Jetson guide**
- it respects the Nano's **JetPack 4-only** constraint
- it uses **TensorRT**, which is the right acceleration path on Jetson
- it gives you a concrete demo with labels and boxes on a webcam feed
