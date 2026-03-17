# Jetson Nano Vision Proof of Concept

## What you want to prove

You want a simple demo that does this:

1. Jetson Nano boots up.
2. A webcam shows live video on a display.
3. An AI model processes frames multiple times per second.
4. People and common objects get bounding boxes and labels.
5. You can show it to an advisor and say, "this works."

That is a very reasonable proof of concept for a Jetson Nano.

## Short answer

Yes, the Jetson Nano can do this.

The safest path is **not** to start with a full custom YOLO build. The safest path is:

- **Phase 1:** get a working live object-detection demo using NVIDIA's Jetson `detectNet` / Hello AI World stack.
- **Phase 2:** if you specifically need the demo to say "YOLO", move to a small YOLO model running through TensorRT, ideally in Docker on JetPack 4.

That gives you the fastest path to a visible success while keeping the door open for YOLO afterward.

## My recommendation

For an early advisor demo, I would recommend:

- Use a **USB UVC webcam**.
- Use the Jetson Nano's **HDMI output** to a monitor.
- Run **NVIDIA Hello AI World / jetson-inference** first.
- Use the built-in live camera demo with boxes + labels.
- Keep the model small and the input resolution modest.

Why I recommend this:

- It is the **lowest-friction** way to get a demo on Nano.
- It is already built around **live camera feeds** and **real-time inference** on Jetson.
- It avoids getting stuck on ARM package issues before you have anything to show.
- The Nano is older hardware, and its software path is much easier when you stay close to NVIDIA's Jetson examples.

## Why YOLO is possible but not the easiest first move

YOLO absolutely fits your long-term direction, but Jetson Nano has an important constraint:

- **Jetson Nano is a JetPack 4 device**, not JetPack 5/6/7.

That matters because the modern YOLO-on-Jetson ecosystem is smoother on newer Jetson boards. Current Ultralytics Jetson docs still account for Nano, but the clean native install flows are documented for newer JetPack lines, while Nano is mainly the older JetPack 4 path.

So the practical takeaway is:

- **YOLO on Nano:** possible
- **YOLO on Nano with minimal setup pain:** not always the fastest route
- **NVIDIA detectNet / SSD demo on Nano:** much better for a first success

## What the working demo should look like

Your proof of concept should aim for this exact behavior:

- Plug in the Jetson Nano.
- Plug in a USB webcam.
- Plug in HDMI to a display.
- Launch one command.
- See the camera feed.
- See colored boxes around detected objects.
- See labels like `person`, `bottle`, `chair`, or other trained categories.
- Optionally show confidence scores.

That is already enough to demonstrate:

- live camera ingestion
- on-device inference
- object detection
- visual overlay / UX
- feasibility for future assistive features

## Recommended implementation path

### Option A: Best demo path for right now

Use **NVIDIA Hello AI World / jetson-inference** with `detectNet`.

This is the option I would choose first.

What it gives you:

- Live camera input
- Bounding boxes
- Labels
- Confidence scores
- OpenGL display output
- USB webcam support via `/dev/video0`
- CSI camera support via `csi://0`

The official live camera demo supports:

- MIPI CSI cameras
- V4L2 cameras such as `/dev/video0`
- RTSP / RTP / WebRTC streams

Typical launch commands from the project docs:

```bash
./detectnet.py /dev/video0
./detectnet.py csi://0
./detectnet.py /dev/video0 output.mp4
```

The default overlay includes:

- boxes
- labels
- confidence

This is very close to exactly what you described.

### Why Option A is the right first prototype

- It is designed for Jetson.
- It is already optimized around TensorRT-backed inference.
- It is good enough to prove the core concept immediately.
- If the demo works, you can later swap the detector backend without changing the story.

If the goal is "show something working soon," this is the best fit.

## Option B: YOLO-specific path after the baseline works

If you specifically want the system to use YOLO, I would do it as the second step.

Recommended approach:

1. Keep the Jetson Nano on **JetPack 4**.
2. Use the **Ultralytics Jetson Docker image for JetPack 4** instead of fighting a native install first.
3. Start with a **small model**.
4. Export to **TensorRT engine**.
5. Run webcam inference at a modest resolution.

The current Ultralytics Jetson guide explicitly provides a JetPack 4 Docker path:

```bash
t=ultralytics/ultralytics:latest-jetson-jetpack4
sudo docker pull $t
sudo docker run -it --ipc=host --runtime=nvidia $t
```

Ultralytics also documents TensorRT export, for example:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.export(format="engine")
```

For Nano, the practical rule is:

- use the **smallest model family member**
- prefer **FP16 TensorRT**
- keep input size conservative

If we go down this path later, I would start with something in the **nano / small** class, not a medium or large model.

## Performance expectations

You asked whether the hardware can handle "multiple times a second" without being overloaded.

Short answer:

- **Yes**, that is realistic.

Based on NVIDIA's published DeepStream numbers for Jetson Nano:

- **PeopleNet-ResNet34:** about **10 FPS**
- **PeopleNet-ResNet18:** about **14 FPS**
- **YOLOv3-ResNet18:** about **11 FPS**
- **DetectNetV2-ResNet10:** much higher in benchmark conditions, about **92 FPS** at **480x272**

Important note:

Those published benchmark numbers are not the same as your final displayed demo. NVIDIA notes that rendering, on-screen display, and tiling reduce performance, and the peak numbers are achieved when those are turned off.

So the real-world interpretation is:

- A **simple live demo with boxes and labels** is feasible on Nano.
- A **small YOLO-style detector** should still run multiple times per second.
- The exact FPS will depend on:
  - model size
  - input resolution
  - whether you are rendering the output
  - whether you are saving video
  - thermals / cooling

For advisor-demo purposes, a believable expectation is:

- **smooth-enough visible detection** with `detectNet`
- **usable low-double-digit or high-single-digit FPS** for lightweight object detection

That is enough for a proof of concept.

## Hardware and setup choices I would make

To reduce risk, I would use:

- **Jetson Nano 4GB** if that is the board you have
- **USB UVC webcam**
- **HDMI monitor**
- **good 5V power supply**
- **active cooling if available**
- **microSD card with enough free space**

Why USB webcam first:

- It is usually simpler than tuning a CSI camera setup.
- NVIDIA documents V4L2 camera support.
- A UVC webcam is the most demo-friendly option.

## Software path I would follow

### Stage 0: board setup

- Flash the Jetson with a current sustaining **JetPack 4.x / Jetson Linux r32.x** image for Nano.
- Boot with display, keyboard, and mouse attached.
- Confirm the webcam is recognized.
- Confirm live video works before touching AI.

### Stage 1: first successful demo

- Install or run **Hello AI World / jetson-inference**
- Run the live detection example on `/dev/video0`
- Use default overlay
- Tune threshold only if needed

Success criteria:

- camera feed visible
- labels visible
- boxes visible
- stable demo loop

### Stage 2: YOLO path

- Move into the Ultralytics JetPack 4 Docker container
- Run a very small YOLO model
- Export it to TensorRT
- Compare it against the `detectNet` baseline

Success criteria:

- YOLO is actually running on Nano
- boxes + labels are visible
- FPS is still acceptable for a live demo

## What I would tell your advisor

If you want a clean one-paragraph summary for the demo, I would say:

> We built a proof-of-concept edge vision system on a Jetson Nano that ingests live webcam video, runs on-device object detection multiple times per second, and overlays labeled bounding boxes for people and common objects in real time. The first milestone uses NVIDIA's optimized Jetson inference stack for reliability, with a YOLO/TensorRT path identified as the next step.

That is honest and technically solid.

## Good follow-up ideas after the first demo

Once the object-detection baseline is working, your future ideas break down nicely:

### 1. Push-to-talk assistant

Very feasible as a next milestone:

- press a physical button
- capture current image frame
- capture microphone audio
- send both to an external multimodal model / API
- receive text response
- optionally speak it back with TTS

This is a strong follow-up because the object-detection demo already proves:

- camera input
- local compute
- device UX

### 2. Distance / wall / stair awareness

This is possible, but for safety-related behavior I would be careful about relying on plain monocular object detection alone.

For that future direction, I would strongly consider:

- stereo depth
- depth camera
- time-of-flight sensor
- ultrasonic sensor fusion

Reason:

- "there is a person" is easier than "there is a drop-off three feet ahead"
- stair and obstacle safety usually wants actual depth cues, not just class labels

So I would treat distance detection as a **separate sensing milestone**, not just "object detection but more."

## Recommendation summary

If you want the shortest path to a successful prototype:

1. Start with **Jetson Nano + USB webcam + HDMI display**
2. Use **Hello AI World / jetson-inference**
3. Run **live object detection with boxes and labels**
4. Demo that first
5. Only then move to **YOLO + TensorRT** on Nano

If you want the shortest path to a working advisor demo, this is the route I would choose.

## Sources

- NVIDIA Jetson getting started and current documentation hub:
  - https://developer.nvidia.com/embedded/learn/get-started-jetson-nano-2gb-devkit
  - https://docs.nvidia.com/jetson/
- NVIDIA Hello AI World:
  - https://developer.nvidia.com/embedded/community/jetson-projects/hello_ai_world
- `jetson-inference` live camera detection docs:
  - https://github.com/dusty-nv/jetson-inference/blob/master/docs/detectnet-camera-2.md
- Ultralytics Jetson guide:
  - https://docs.ultralytics.com/guides/nvidia-jetson/
- Ultralytics TensorRT export docs:
  - https://docs.ultralytics.com/integrations/tensorrt/
  - https://docs.ultralytics.com/modes/export/
- NVIDIA Jetson camera API / USB camera docs:
  - https://docs.nvidia.com/jetson/l4t/Tegra%20Linux%20Driver%20Package%20Development%20Guide/jetson_xavier_camera_soft_archi.html
  - https://docs.nvidia.com/jetson/l4t/Tegra%20Linux%20Driver%20Package%20Development%20Guide/accelerated_gstreamer.html
- NVIDIA DeepStream performance tables for Jetson Nano:
  - https://docs.nvidia.com/metropolis/deepstream/5.0.1/dev-guide/text/DS_Performance.html

## Assumptions

I assumed:

- you have a standard Jetson Nano dev kit
- you are using a normal USB webcam
- this is a proof of concept, not a production deployment
- your main goal is a convincing live demo, not final model accuracy

If we keep those assumptions, the recommendation above is the most practical path.
