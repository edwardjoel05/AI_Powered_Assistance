# Detection Accuracy and Training Guide

## Current production baseline

The selected production detector is YOLO26n FP16 TensorRT at 640-pixel model input with the 1280×720 Waveshare camera feed.
The user selected YOLO26n after the 2026-11-04 comparison recorded in YOLO26n_Evaluation_2026-11-04.md; higher overall COCO subset AP does not establish improved navigation-hazard recall.
The current optimization requirements are maintained in Detection_Optimization_Guide.md; the 2026-10-26 resource evaluation is maintained separately from historical benchmarks.

On the current Jetson it normally sustains approximately 24–25 FPS with approximately 25–28 ms YOLO inference time.

The generic YOLO26n model uses COCO labels and does not include a `shirt` class, so clothing can still be incorrectly labeled as `backpack` or `suitcase`.

A live comparison showed that the cached YOLO-World model recognized the shirt at 60–63 percent confidence, but its warm inference took approximately 46–61 ms and its first inference took approximately 1.5 seconds, compared with approximately 27 ms for the TensorRT production model.

The production path uses YOLO26n TensorRT and applies navigation-relevance filtering instead of attempting to inventory every visible object.

## Production relevance policy

Always retain people, bicycles, vehicles, dogs, and cats because they can move even when momentarily stationary.

Retain other detected objects only when they are sufficiently large, extend into the lower part of the frame, and occupy the central walking path.

Suppress small static detections such as clothing, bottles, posters, and wall-mounted items from the display and spoken cues.

Require at least 80 percent detector confidence before speaking `backpack` or `suitcase`; lower-confidence luggage boxes may remain visible only when they pass the forward-path relevance filter.

Do not use a higher global confidence threshold as the only solution because it can remove real hazards along with false detections.

## Best route to higher accuracy

Fine-tune a small YOLO detector on project-specific Waveshare footage, including difficult negative examples, then export and validate it on the exact Jetson.

### 1. Define useful labels

Use navigation labels rather than attempting to identify every household item.

Recommended initial labels include `person`, `bicycle`, `car`, `bus`, `truck`, `motorcycle`, `dog`, `chair`, `bench`, `couch`, `stairs`, `curb`, `drop_off`, `door`, `pole`, and `large_obstacle`.

Only include `backpack` or `suitcase` if identifying those objects provides navigation value.

Motion itself is temporal behavior and should be calculated across frames; it should not be treated as a single-image object class.

### 2. Collect representative data

Record the actual Waveshare mounting position at 1280×720 while walking indoors and outdoors.

Include different lighting, distances, viewing angles, motion blur, partial objects, crowded scenes, and empty paths.

Include many hard-negative scenes containing shirts, hanging clothes, bags on walls, posters, shadows, and reflections.

For a shirt that is not a backpack, do not draw a backpack box; leaving it as background teaches the model that the visual pattern is not a backpack.

Capture real backpacks and suitcases separately if those classes remain in the label set.

Avoid extracting many nearly identical neighboring video frames because they inflate the dataset without adding useful variation.

### 3. Label and split carefully

Draw tight boxes around every instance of each selected class.

Keep unlabeled target objects out of the training images because an unlabeled real target is incorrectly treated as background.

Split the data by recording session, room, route, and person rather than randomly splitting neighboring frames.

Use separate training, validation, and final test sets; do not tune settings against the final test set.

### 4. Fine-tune on a workstation GPU

The current Jetson environment uses Ultralytics 8.4.115, but training is better performed on a workstation GPU.

Example training command:

```bash
yolo detect train model=yolo11n.pt data=dataset.yaml imgsz=640 epochs=100 batch=-1 patience=20
```

Start from YOLO11n weights so the model retains useful pretrained visual features.

Review per-class precision, recall, confusion matrix, and example predictions after every training run.

Add the most common false positives and missed hazards back into the next dataset revision.

### 5. Export on the Jetson

Copy the selected `best.pt` checkpoint to the Jetson, stop the live service, and export TensorRT on that exact device:

```bash
sudo systemctl stop apa-v02.service
cd ~/AI_Powered_Assistance/V0.2
source .venv/bin/activate
yolo export model=models/best.pt format=engine imgsz=640 half=True device=0
```

TensorRT engines are device-specific and should not be exported on another computer for production use on this Jetson.

### 6. Validate before replacing production

Evaluate the old and new engines on the same held-out walking videos.

Report per-class precision, recall, false alarms per minute, missed hazards, end-to-end FPS, inference time, power, and temperature.

Test shirts and hanging clothes explicitly and count every backpack or suitcase false alarm.

Do not replace the production engine unless obstacle recall is maintained or improved, false alarms materially decrease, the camera/tracking pipeline sustains at least 20 FPS, and spoken-warning latency remains below two seconds.
Neural-detector frequency may be lower than camera/tracking frequency only after held-out motion tests demonstrate acceptable hazard recall and warning latency at the proposed rate.

Keep the previous engine available for immediate rollback.

## Improving moving-object awareness

People, animals, and vehicles should remain visible even when they pause.

Actual motion estimation should compare tracked objects across frames after compensating for camera motion caused by the wearer.

Useful later signals include object-track velocity, optical-flow residual after global motion compensation, box expansion rate, and time-to-collision.

Do not classify every pixel change as object motion because normal walking moves the entire camera image.
