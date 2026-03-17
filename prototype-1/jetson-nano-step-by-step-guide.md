# Jetson Nano Live Object Detection Step-by-Step Guide

If you specifically want **YOLO** on the Jetson Nano, use [jetson-nano-yolo-step-by-step-guide.md](/Users/anthonyditano/Documents/AI Powered Assistance/jetson-nano-yolo-step-by-step-guide.md) instead of this guide.

This guide gets you to a working proof of concept on a Jetson Nano:

- live webcam video
- real-time object detection
- bounding boxes
- labels like `person`, `bottle`, `chair`, and other common classes
- display output on a monitor

This setup uses **NVIDIA Hello AI World / jetson-inference**, not YOLO, for the first version because it is the fastest, lowest-risk way to get a demo running on Nano.

As of **March 13, 2026**, Jetson Nano remains a **JetPack 4.x** device. If your exact board/carrier supports the newest Nano image from NVIDIA, use the latest **JetPack 4.6.x** release available for it.

## What you are building

You will end up with:

- Jetson Nano running JetPack 4.x
- a USB webcam feeding live video into the Nano
- a Python app using `jetson-inference`
- boxes + labels shown on the HDMI-connected display
- a simple console summary printed every few seconds

## Files in this workspace

Use these files together:

- [jetson-nano-step-by-step-guide.md](/Users/anthonyditano/Documents/AI Powered Assistance/jetson-nano-step-by-step-guide.md)
- [scripts/install_jetson_inference.sh](/Users/anthonyditano/Documents/AI Powered Assistance/scripts/install_jetson_inference.sh)
- [scripts/jetson_nano_detectnet_demo.py](/Users/anthonyditano/Documents/AI Powered Assistance/scripts/jetson_nano_detectnet_demo.py)
- [scripts/run_jetson_nano_demo.sh](/Users/anthonyditano/Documents/AI Powered Assistance/scripts/run_jetson_nano_demo.sh)

## Hardware you need

- Jetson Nano dev kit
- microSD card
- USB webcam
- HDMI monitor
- keyboard and mouse
- stable power supply for the Nano
- internet connection on the Nano for installation

## Step 1: Flash the Jetson Nano

1. Download the latest JetPack 4.x image available for Jetson Nano from NVIDIA's Jetson downloads / archive pages.
2. Flash that image to the microSD card.
3. Insert the microSD card into the Nano.
4. Connect the HDMI monitor, keyboard, mouse, power, and USB webcam.
5. Boot the Nano and complete first-boot setup.

Official references:

- [Jetson documentation hub](https://docs.nvidia.com/jetson/)
- [Jetson Nano getting started](https://developer.nvidia.com/embedded/learn/get-started-jetson-nano-2gb-devkit)

## Step 2: Update the Nano and install basic tools

Open a terminal on the Nano and run:

```bash
sudo apt-get update
sudo apt-get upgrade -y
sudo apt-get install -y git cmake libpython3-dev python3-numpy python3-pip v4l-utils
```

What this does:

- updates package lists
- installs build tools
- installs Python headers used by `jetson-inference`
- installs `v4l-utils` so you can inspect the webcam

## Step 3: Confirm the webcam is visible

Run:

```bash
ls /dev/video*
v4l2-ctl --list-devices
```

If the webcam is detected, you should see something like `/dev/video0`.

If you do **not** see a camera device:

- unplug and reconnect the webcam
- try a different USB port
- check power
- try a different webcam if available

Do not continue until the camera shows up as a video device.

## Step 4: Copy this project onto the Nano

Put the files from this workspace onto the Nano.

The simplest approach is to copy this whole folder to the Nano and place it in:

```bash
~/advisor-demo
```

From this point on, I will assume your files are in:

```bash
~/advisor-demo
```

If you choose a different folder, just substitute that path in the commands below.

## Step 5: Install NVIDIA Hello AI World / jetson-inference

From the Nano terminal:

```bash
cd ~/advisor-demo
chmod +x scripts/install_jetson_inference.sh
./scripts/install_jetson_inference.sh
```

What the installer script does:

- installs required packages
- clones `jetson-inference`
- builds it
- runs `sudo make install`
- runs `sudo ldconfig`

Important:

- During the build, `cmake` may prompt to download models. Choose `Yes`.
- The first build can take a while.

If you prefer to do that install manually, the script is just automating these kinds of official steps:

```bash
sudo apt-get install -y git cmake libpython3-dev python3-numpy
git clone --recursive --depth=1 https://github.com/dusty-nv/jetson-inference
cd jetson-inference
mkdir build
cd build
cmake ../
make -j$(nproc)
sudo make install
sudo ldconfig
```

Official references:

- [Hello AI World](https://developer.nvidia.com/embedded/community/jetson-projects/hello_ai_world)
- [jetson-inference repository](https://github.com/dusty-nv/jetson-inference)

## Step 6: Verify the Python modules installed correctly

Run:

```bash
python3 -c "import jetson.inference, jetson.utils; print('jetson-inference Python modules are installed')"
```

If that prints the message without an import error, you are ready to run the demo.

## Step 7: Make the demo scripts executable

Run:

```bash
cd ~/advisor-demo
chmod +x scripts/run_jetson_nano_demo.sh
chmod +x scripts/jetson_nano_detectnet_demo.py
```

## Step 8: Run the live object detection demo

For a normal USB webcam:

```bash
cd ~/advisor-demo
./scripts/run_jetson_nano_demo.sh
```

Expected result:

- a window opens on the monitor
- you see the webcam feed
- detected objects get boxes and labels
- the terminal prints a short summary every few seconds

## Step 9: What the demo is doing

The Python app:

- opens the camera
- loads a pre-trained detection network
- runs inference frame by frame
- draws overlays for boxes, labels, and confidence
- shows the output on the display
- prints detection summaries to the terminal

This is enough for a clean proof-of-concept demonstration.

## Step 10: Useful run variations

### Use a CSI camera instead of a USB webcam

```bash
./scripts/run_jetson_nano_demo.sh --input csi://0
```

### Save output to a video file instead of only showing it on screen

```bash
./scripts/run_jetson_nano_demo.sh --output file://output.mp4
```

### Lower the confidence threshold

If detections seem too strict:

```bash
./scripts/run_jetson_nano_demo.sh --threshold 0.35
```

### Try a different built-in network

```bash
./scripts/run_jetson_nano_demo.sh --network ssd-inception-v2
```

### Try to improve performance with lower input resolution

`jetson-utils` supports additional stream arguments. One common tuning approach is:

```bash
./scripts/run_jetson_nano_demo.sh --input-width=640 --input-height=480
```

## Step 11: How to stop the demo

Use either:

- `Ctrl+C` in the terminal
- or close the display window

## Troubleshooting

### Problem: `jetson.inference` will not import

Try:

```bash
cd ~/jetson-inference/build
make -j$(nproc)
sudo make install
sudo ldconfig
```

### Problem: no webcam feed appears

Check:

```bash
ls /dev/video*
v4l2-ctl --list-devices
```

If needed, try another camera or another USB port.

### Problem: the build complains about missing packages

Run:

```bash
sudo apt-get update
sudo apt-get install -y git cmake libpython3-dev python3-numpy python3-pip v4l-utils
```

Then rerun the installer.

### Problem: the model runs slowly

Try:

- lowering webcam resolution
- using the default `ssd-mobilenet-v2`
- keeping only the display window open
- making sure the Nano has good cooling

### Problem: no window appears on the monitor

Make sure:

- you are logged into the desktop session
- the Nano is not running headless
- HDMI is connected before launching the app

## What to say in the demo

This is a good simple description:

> This Jetson Nano proof of concept takes live webcam video, runs on-device object detection in real time, and overlays labeled bounding boxes for people and common objects on the local display.

## What this does not do yet

This first version does **not** yet include:

- push-to-talk audio
- LLM or cloud API calls
- distance sensing
- stair detection
- custom YOLO deployment

That is intentional. This version is focused on getting a stable, visible success first.

## Next step after this works

Once this baseline is working, the next logical step is:

1. keep the same camera + display flow
2. swap the detector backend to YOLO
3. export to TensorRT
4. compare speed and accuracy against this baseline

## Sources

- [Jetson documentation hub](https://docs.nvidia.com/jetson/)
- [Jetson Nano getting started](https://developer.nvidia.com/embedded/learn/get-started-jetson-nano-2gb-devkit)
- [Hello AI World](https://developer.nvidia.com/embedded/community/jetson-projects/hello_ai_world)
- [jetson-inference live camera detection docs](https://github.com/dusty-nv/jetson-inference/blob/master/docs/detectnet-camera-2.md)
- [Ultralytics Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/)
