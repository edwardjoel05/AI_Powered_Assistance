# Object detection and local language-model research
Research date: 2026-11-02.
Status on 2026-11-02: Research recommendations and proposed evaluation; no model installation, live-device measurement, production change, or replacement selection was performed during that research.
2026-11-04 follow-up: The user subsequently authorized a detector-only implementation and comparison; YOLO26n is now installed as an opt-in candidate, with measured results in YOLO26n_Evaluation_2026-11-04.md. No local LLM was installed or selected.
2026-11-04 later selection: The user then selected YOLO26n for production and publication to An_mess; it replaced YOLO11n in the normal Jetson startup profile. The LLM remains unselected and outside this upgrade.
User clarification: The local language model should improve answers and provide additional help with navigation.
The confirmed product purpose is recorded in Guide.md; the candidate choices and integration details below remain proposals.

## Recommendation
Keep the existing YOLO11n FP16 TensorRT engine as the working baseline and benchmark YOLO26n first as a possible replacement.
Start the language integration with compact structured observations and a small quantized text model; introduce image understanding only if the desired questions need information absent from detections.
No detector has an inherent conversational connection to a language model: the integration supplies object observations in a consistent format, and the language model interprets those observations alongside the user's question.
For this wearable, preserving detection availability while the language model generates a response matters more than selecting a detector by model-file size alone.

## Candidate comparison
The following numbers are publisher-reported COCO AP50:95 and parameter counts, not measured wearable hazard recall, Jetson latency, or application RAM.
Different input resolutions, training procedures, and evaluation implementations prevent treating the rows as a controlled comparison.
| Candidate | Published parameters | Published input | Published COCO AP50:95 | Research assessment |
|---|---:|---:|---:|---|
| YOLO11n | 2.6M | 640 | 39.5 | Existing working baseline and lowest integration uncertainty |
| YOLO26n | 2.4M fused deployment model | 640 | 40.9 conventional / 40.1 end-to-end | First replacement candidate; test both accuracy and deployment behavior |
| NanoDet-Plus-m-416 | 1.17M | 416 | 30.4 | Smaller-weight alternative if measured total resource use justifies lower published AP |
| RF-DETR Nano | 30.5M | 384 | 48.4 | Accuracy-oriented comparator; substantially larger parameter count makes it a lower priority for coexistence |
YOLO11n and YOLO26n publisher T4 TensorRT10 timings are 1.5 ms and 1.7 ms respectively; these do not establish a YOLO26n GPU speed improvement and are not Orin Nano results.
YOLO26n's published CPU ONNX timing is better, but the project uses NVIDIA TensorRT, so the CPU result alone should not determine selection.
YOLO26 supports an optional NMS-free prediction head; validate the same head and precision used by the deployed engine rather than combining one head's accuracy with another head's latency.
Sources: [YOLO11](https://docs.ultralytics.com/models/yolo11/), [YOLO26](https://docs.ultralytics.com/models/yolo26/), [NanoDet model zoo](https://github.com/RangiLyu/nanodet), [RF-DETR model table](https://github.com/roboflow/rf-detr).
Ultralytics identifies AGPL-3.0 and Enterprise licensing; NanoDet and RF-DETR Nano identify Apache-2.0. These are repository descriptions rather than an assessment of the project's distribution obligations.

## Existing project evidence
Detection_Optimization_Evaluation_2026-10-26.md reports approximately 1.35 GiB warm application RSS for the existing full application, not just the YOLO weights.
The later Motion_Tracking_Implementation_Report.md records an experimental 15 Hz detector profile with a 23.13 FPS camera/application loop, 1.37 GiB sampled peak application RSS, 19.25 percent sampled GPU busy time, and approximately 4.35 GiB available system RAM.
The motion-aware branch was not promoted to boot-time production; these measurements do not describe a currently verified deployed configuration or concurrent LLM performance.
Some optional audio sources were unavailable in that run, and the trial did not establish a worst-case peak with all optional features active.
The 2.5 GiB allowance applies to the detection application in the existing Guide; it must not be treated as an already accepted combined detector-plus-LLM allowance.
Reducing detector frequency can free GPU time but did not materially reduce application RAM in the prior short evaluation.
The complete runtime, camera, display, speech, model workspaces, language-model weights, and context cache must be considered when measuring coexistence.

## Proposed connection to the local language model
Proposed data flow: one camera owner -> detector -> tracker and hazard/ranging logic -> latest scene summary -> local text model -> answer speech.
Immediate warnings continue through the existing hazard and speech-priority path without waiting for language generation.
The detector supplies labels, confidence, and boxes; tracking supplies identities and observation age; independently evaluated motion, ranging, and hazard logic supply their own fields.
Ultralytics already exposes summarized dictionaries and JSON conversion in its [Results API](https://docs.ultralytics.com/reference/engine/results/), though a lean direct TensorRT runtime can construct the same application schema without that wrapper.
Illustrative observation, not an actual camera result:
```json
{
  "schema_version": 1,
  "observation_age_ms": 80,
  "objects": [
    {
      "track_id": 12,
      "label": "chair",
      "confidence": 0.91,
      "direction": "ahead-right",
      "in_forward_path": true,
      "distance_m": null,
      "distance_source": "unavailable",
      "motion": "unknown"
    }
  ]
}
```
The language model could answer, "A chair is ahead and slightly to your right. I don't have a reliable distance."
Metric distance must come from validated ranging, not a language-model guess or an ordinary bounding box.
Movement claims require temporal evidence; a person label alone does not establish movement.
A bounded latest-summary channel avoids accumulating video prompts; invoke language generation on a question or selected scene change rather than on every detector frame.
Reject expired observations and cancel or suppress outdated answers when the scene changes or an urgent warning takes priority.
The assistant should describe supported observations, express uncertainty, and avoid inferring a clear route from an empty detection list.
Valid JSON constrains structure but does not establish factual accuracy; output still needs grounding checks against the current scene summary.

## Initial language-model candidate
[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) in a supported four-bit format is a reasonable initial experiment for short answers from structured scene facts, rather than a claim that it is the best current model.
Its documented non-thinking mode is a useful option for short responses with less generation overhead.
[llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) supports quantized inference and schema-constrained JSON responses, making it a candidate local runtime.
Actual loaded and peak memory depend on the quantization, context length, cache precision, backend, and concurrency; no combined memory fit or response-latency promise has been established.
Start evaluation with a short bounded context and one generation request at a time, then measure first audible response and detector latency during generation.
For questions involving colors, text, signs, or scene details absent from the detector's labels, a text-only LLM cannot recover the missing visual evidence; consider separate OCR or occasional local vision-language inference if those capabilities are selected.

## Optional open-vocabulary direction
[YOLOE](https://docs.ultralytics.com/models/yoloe/) supports text and visual prompts for object detection, which could support requests to look for named items beyond a fixed detector label list.
This is a distinct capability from summarizing ordinary detections and would require separate accuracy, export, and concurrent-resource evaluation.
It is not the first recommended replacement for the fixed-label immediate hazard loop; the project's existing YOLO-World comparison also showed more inference cost than the working TensorRT baseline.

## Proposed acceptance work
Compare YOLO11n and YOLO26n on the same labeled Waveshare walking recordings, measuring hazard recall, false warnings, missed obstacles, and audible-warning delay.
Use the same resolution, precision, detector cadence, and applicable output-head settings when attributing differences to the detector model.
Measure detector latency distributions and actual update rates while the LLM is actively processing prompts and generating responses.
Measure total available memory, application RSS/PSS, startup peaks, swap activity, CPU/GPU demand, power, and temperature during sustained simultaneous operation.
Measure answer grounding, unsupported object/distance/motion claims, stale-scene responses, and usefulness for the user's navigation questions.
Preserve the known-working engine and production profile until the combined system passes the existing Guide acceptance criteria.
Still unresolved: final detector, final LLM, exact question types, text-only versus occasional image input, interaction trigger, acceptable first-answer latency, and final combined resource budget.
