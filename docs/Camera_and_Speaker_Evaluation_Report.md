# Camera and Speaker Evaluation Report

Report date: 2026-09-28

Decision update: 2026-09-29

Test data was collected on the NVIDIA Jetson Orin Nano Super on 2026-09-27. The Jetson was shut down cleanly after testing and is not currently running.

## Executive decision

Use the Waveshare approximately 150-degree-FOV mono camera as the current primary camera. Retain the ELP dual-lens USB stereo camera only for calibrated depth evaluation unless it later demonstrates enough product benefit to justify its second image sensor and higher hardware cost.

Prepare the Waveshare camera, YOLO11n TensorRT application, mounted unit, and representative video captures for the 2026-10-01 working session. Keep the ELP available for a controlled monocular-versus-binocular distance comparison rather than treating it as the selected production camera.

The ELP delivered approximately 50-56 capture FPS per eye and supports synchronized left/right images, but calibrated stereo distance was not implemented or measured in the reported tests. Capture speed and theoretical stereo capability alone do not justify the cost and review burden of two sensors. The Waveshare's approximately 150-degree field of view and simpler single-sensor architecture provide a clearer immediate rationale, so the ELP remains a candidate only until comparative distance data is available.

## Tested hardware

| Project name | Linux identity | Interface | Tested role |
|---|---|---|---|
| CAM0 new | `imx219 9-0010` | CSI/Argus | Capture-session label; procurement-module mapping remains to be confirmed |
| CAM1 old | `imx219 10-0010` | CSI/Argus | Capture-session label; procurement-module mapping remains to be confirmed |
| ELP dual-lens USB stereo | USB `32e4:9750`, stable V4L by-id index 0 | USB/V4L2 MJPEG | Wide primary candidate |
| USB speaker | USB PnP Audio Device | USB/PulseAudio | Offline spoken warnings |

### Camera procurement inventory

| Device | Recorded detail |
|---|---|
| Waveshare CSI-class mono | Approximately 150-degree field of view; Ethink listing; $31.90; personal order dated 9/13 |
| Arducam IMX219 CSI | Two modules from the spring BOM; $15.99 each |
| ELP dual-lens USB camera module | $66.15; included on the 9/13 cart |

Earlier labels describing which camera was the worn or midterm path were an old working theory and are not treated as the current selection. The recommendation in this report remains based on measured camera performance and the planned controlled comparison. CAM0 and CAM1 are connector/session labels until the physical modules are conclusively mapped by serial number or a deliberate disconnect test.

The dual-IMX219 Jetson hardware profile exposes both CSI cameras. Their reported modes are identical: 3280x2464 at 20 FPS, 3280x1848 at 28 FPS, 1920x1080 at 29 FPS, 1640x1232 at 29 FPS, and 1280x720 at 59 FPS.

The stereo device supports combined side-by-side modes including 2560x960, 2560x720, 1280x480, and 640x240 at requested rates of 30 or 60 FPS. A 2560x720 frame contains two 1280x720 eye images.

## Measured performance

### Camera capture and detection

| Test | Measured FPS | Detector latency | Approximate update interval | Interpretation |
|---|---:|---:|---:|---|
| USB stereo capture while CSI application was also active | 45.49 FPS | Not applicable | 22.0 ms | Capture remained fast under concurrent load |
| USB stereo left-eye capture | 55.76 FPS | Not applicable | 17.9 ms | Near the requested 60 FPS |
| USB stereo right-eye capture | 54.07 FPS | Not applicable | 18.5 ms | Left/right rates were closely matched |
| USB stereo capture after dual-CSI reboot | Approximately 50 FPS per eye | Not applicable | Approximately 20 ms | Repeat result on a later boot |
| USB left eye plus YOLO11n TensorRT, headless, 300 frames | Approximately 28 FPS | Commonly 12-24 ms | 35.7 ms | Best measured complete detection path |
| USB left eye plus YOLO11n TensorRT, graphical service | Approximately 15 FPS | Approximately 30 ms | 66.7 ms | Display and application overhead reduced throughput |
| USB left eye plus YOLO11n TensorRT, fresh 240-frame run | Approximately 20 FPS | 27-28 ms | 50.0 ms | Representative warm live result |
| Waveshare mono plus YOLO11n TensorRT, outdoor 300-frame run | Approximately 30 FPS | Approximately 29 ms | 33.3 ms | Current production camera and fastest measured live application path |
| ELP left eye plus YOLO11n TensorRT, outdoor 300-frame run | Approximately 17-18 FPS | Approximately 29-32 ms | 56-59 ms | Similar detector cost but lower complete throughput from USB side-by-side capture and splitting |
| Waveshare mono plus YOLO11n TensorRT plus monocular depth every second frame | Approximately 10-11.5 FPS | Approximately 16-19 ms | 87-100 ms | Depth stage was approximately 57 ms; outdoor distances are not accuracy-valid because the cached model is indoor-trained |
| Legacy CSI plus YOLO-World and monocular depth | 8.6-8.9 FPS | Detector approximately 34 ms; depth approximately 45 ms | 112-116 ms | Historical heavy pipeline, not a fair camera-only comparison |

FPS and latency describe different measurements. Detector latency is only the neural-network stage. Complete FPS also includes camera acquisition, image splitting or cropping, preprocessing, overlays, display, decision logic, and scheduling. The cold TensorRT engine load took roughly 3.2 seconds during still-image evaluation, but this is startup time and is not steady per-frame latency.

No sustained CAM0-versus-CAM1 YOLO11n live benchmark was completed after the dual-camera profile was enabled. Their 59 FPS camera mode is a supported maximum, not a measured end-to-end detection result. The 8.6-8.9 FPS historical CSI number used a substantially heavier model and software-depth path and must not be interpreted as proof that CSI capture itself is slow.

### Power and thermals during the selected fast path

The USB stereo plus YOLO11n TensorRT headless run used approximately 11-12 W, with reported temperatures near 55-58 C. The earlier CSI plus YOLO-World plus monocular-depth pipeline was near 12 W with temperatures around 56-59 C. These are complete-pipeline observations rather than isolated camera power measurements.

## Image and detection observations

All comparison stills were 1280x720 and processed with the same YOLO11n TensorRT engine.

| Camera | Visual observation | Detection observation |
|---|---|---|
| CAM0 new | Darker image with a noticeable magenta/pink cast | False `toilet` detection at 37% confidence |
| CAM1 old | More neutral color and slightly stronger measured edge sharpness in this sample | False `chair` detection at 43% confidence |
| USB stereo left eye | Widest view, brighter exposure, visible wide-angle distortion, lower per-pixel sharpness | No detection in the final comparison frame; an earlier poorly framed test falsely labeled hair as `cat` at 54% |

The measured Laplacian edge variances were approximately 158 for CAM0, 164 for CAM1, and 23 for the USB frame. These values are not a controlled sensor ranking because each camera was aimed at a different part of the room, the USB view was much wider, and the cameras were facing the ceiling or sideways. Wider-angle optics naturally spread the scene across fewer pixels per object.

The current stills prove that all three cameras work and can feed the detector. They do not establish real navigation accuracy. A valid comparison still requires upright forward mounting, identical lighting, the same walking-path scene, and representative obstacles at known distances.

### Captured detection frames

CAM0 new:

![CAM0 new detection frame](../../images/detected-cam0-new.jpg)

CAM1 old:

![CAM1 old detection frame](../../images/detected-cam1-old.jpg)

USB stereo left eye:

![USB stereo left-eye detection frame](../../images/detected-usb-stereo-left.jpg)

## Camera-by-camera assessment

### ELP dual-lens USB stereo camera

Strengths:

- Highest measured capture rate: approximately 50-56 FPS per eye.
- Widest observed field of view.
- Synchronized left and right images enable calibrated stereo distance.
- Stable V4L by-id device path prevents camera-number changes after reboot from breaking startup.
- Worked with the existing local YOLO11n TensorRT engine without Wi-Fi or an API key.
- Fast path approximately doubled the graphical application rate and more than tripled the best headless rate compared with the former full depth pipeline.

Weaknesses:

- Wide-angle distortion and lower pixels per object can hurt small or distant-object recognition.
- Stereo calibration and disparity-based distance are not implemented yet.
- USB bandwidth, cabling, and physical mounting must be made wearable and strain-relieved.
- Running detection independently on both eyes would waste compute; only one eye should feed YOLO initially.

Verdict: comparison candidate; retain only if measured binocular distance performance justifies the added sensor and cost.

### CAM0 new CSI camera

Strengths:

- Direct CSI/Argus path with modes up to 3280x2464.
- Potentially useful as a narrow secondary view or fallback.
- Successfully captured after the dual-camera overlay was enabled, showing that the ribbon replacement did not destroy the camera path.

Weaknesses:

- The available frame was darker and had a magenta cast.
- It is still an IMX219 and exposes the same capture modes as CAM1.
- It does not provide stereo distance by itself.
- No controlled evidence currently shows it outperforming CAM1 or the USB stereo camera for path detection.

Verdict: secondary experiment or fallback, not the primary camera yet.

### CAM1 old CSI camera

Strengths:

- Most neutral-looking CSI image in the available comparison.
- Slightly higher edge-sharpness measurement than CAM0 in that frame.
- Same high-resolution IMX219 modes as CAM0.

Weaknesses:

- Narrower practical scene coverage than the stereo USB view.
- No stereo distance.
- Historical use with the heavier YOLO-World plus monocular-depth pipeline produced only 8.6-8.9 FPS, although that is mainly a pipeline limitation rather than a camera limitation.

Verdict: spare, fallback, or future side/rear camera.

## Model and processing recommendation

Keep YOLO11n TensorRT for the immediate version. It is already installed, operates entirely offline, and achieved 12-24 ms detector execution in the best headless test. Do not restore YOLO-World and monocular depth to the always-on safety loop; that combination reduced throughput and is unnecessary for basic object detection.

Use this configuration for the ELP comparison path only:

- USB stereo stable by-id source.
- 2560x720 MJPEG capture at a requested 60 FPS.
- Left 1280x720 eye for detection.
- YOLO11n TensorRT on the Jetson.
- Central 70% horizontal region of interest for warning relevance.
- No software monocular-depth model.
- Non-blocking offline TTS through the USB speaker.

The current region of interest improves relevance and makes forward objects occupy more of the detector input, but it does not reduce neural-network compute when the TensorRT engine still receives a fixed 640-pixel input. Real speed experiments should compare a 512-pixel engine or calibrated INT8 engine against the current engine using both latency and missed-obstacle rate.

YOLO26n TensorRT is a reasonable later A/B candidate, but it should not replace the proven YOLO11n engine solely because it is newer. It must be exported on the exact Jetson and tested against the same recorded path dataset. The larger long-term gain will likely come from project-specific training for navigation hazards such as stairs, curbs, drop-offs, doors, low obstacles, and overhanging objects, since a generic COCO detector does not cover every safety hazard.

## Speaker assessment

The USB speaker appeared as a PulseAudio output and completed three pyttsx3 execution tests without a software error. The last spoken test was `USB speaker confirmed. Camera detection is running.` The actual acoustic sound pressure and time from detection to the beginning of speech were not instrumented, so software success should not be treated as a complete intelligibility or latency test.

After a reboot, PulseAudio initially returned to the Jetson analog output. The production launcher was changed to select the first attached USB audio output and set it to 85% volume each time the application starts. The selected USB output was verified after the change.

TTS runs in a background worker with a one-item queue, so stale speech is discarded and speech synthesis does not intentionally block camera detection. A future validation should measure detection-to-speech-start latency, warning intelligibility in hallway noise, maximum safe volume, and behavior when the speaker is disconnected.

## Final recommendation

Proceed with the Waveshare camera as the immediate primary integration path and YOLO11n TensorRT as the detector. Mount it upright at chest level with a slight downward angle, load the current application, and collect the required path videos during the 2026-10-01 session. The goal is to enter the 2026-10-06 review with only small adjustments remaining.

In parallel, compare monocular and binocular distance estimation against tape-measured ground truth. Replace the Waveshare with the ELP only if the ELP demonstrates a material improvement in distance error, usable range, or failure rate after accounting for latency, power, hardware cost, and the complexity of a second sensor.

The current decision is Waveshare mono plus a ranging sensor such as LiDAR for safety-critical metric distance. Learned monocular depth is useful for relative scene understanding and evaluation, but the cached indoor model is not accepted as the sole outdoor ranging source. The ELP returns to production consideration only if calibrated testing shows at least 50-percent lower distance error and invalid-estimate rate, at least 20 end-to-end FPS, and enough dense-depth value to remove the need for LiDAR.

The measured ELP detection-path visual update interval of approximately 36-67 ms is comfortably below the product's two-second response requirement, but equivalent end-to-end performance has not yet been measured with the Waveshare. Full detection-to-audible-warning latency also remains unverified.

## Required next validation

1. Mount the Waveshare camera upright and aim it at the forward walking path.
2. Load the current code onto the wearable unit and verify camera, detection, warning, and speaker operation.
3. Record representative videos with a person, chair, backpack, doorway, stairs, curb or drop-off surrogate, and low obstacle at known distances.
4. Run matched monocular and binocular distance tests at 1, 2, 3, and 5 meters and report absolute error, relative error, usable-frame rate, failure rate, processing latency, power demand, and hardware cost.
5. Calibrate the ELP stereo pair before using its results in the camera decision.
6. Measure raw capture FPS, detector latency, complete loop FPS, missed detections, false detections, and detection-to-speech-start time.
7. Make the ELP-versus-Waveshare decision before the 2026-10-06 review, leaving only small implementation tweaks afterward.

## Evidence files

- CAM0 detection frame: `../../images/detected-cam0-new.jpg`
- CAM1 detection frame: `../../images/detected-cam1-old.jpg`
- USB stereo detection frame: `../../images/detected-usb-stereo-left.jpg`
- Requirements: `Guide.md`
- Test log and observations: `Codex_Solutioning_Notes.md`
