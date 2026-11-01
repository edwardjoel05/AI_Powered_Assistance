"""Settings for the offline assistant, loaded from config.yaml with safe defaults."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent  # local_assistant/
REPO_DIR = PROJECT_DIR.parent


@dataclass
class LlmConfig:
    # llama.cpp `llama-server` speaks the OpenAI chat API on this address.
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "local"  # llama-server ignores the name; kept for logs
    max_tokens: int = 120  # spoken answers are 1-2 sentences
    max_sentences: int = 2  # speech is cut off after this many; models ignore the prompt
    # Greedy (0) and no presence penalty: the same photo and question give the same answer,
    # and words from the question ("door", "left") aren't penalized. With 0.3 and the
    # Qwen-suggested presence penalty 1.5, two runs on the same 18 photos disagreed on 10.
    temperature: float = 0.0
    presence_penalty: float = 0.0
    context_tokens: int = 4096  # must match llama-server -c
    request_timeout_s: float = 30.0
    send_image: bool = True  # needs a vision model + --mmproj on the server
    image_tokens: int = 300  # budget estimate per image (Gemma 3: 256)
    # Send the image as soon as the button is pressed so the model reads it while the user
    # is still talking; only the question is left to process at release.
    prewarm: bool = True


@dataclass
class SttConfig:
    backend: str = "sherpa_whisper"  # sherpa_whisper | none
    model_dir: str = "models/sherpa-onnx-whisper-base.en"
    num_threads: int = 4


@dataclass
class CameraConfig:
    enabled: bool = True
    # "0" = webcam index; "file:/dev/shm/apa_latest.jpg" = frame shared by the detection
    # loop (needed on the Jetson, where only one process can open the CSI camera).
    source: str = "0"
    # Downscale keeping the native aspect ratio (fixes the stretched demo image).
    max_width: int = 640
    jpeg_quality: int = 75
    # Questions about text ("read the sign", "what's the total") get a fresh, sharper photo
    # this wide (at most 1 megapixel); skips the early read. 960 read "Hop Inn" and the signs as
    # well as 1280 for ~1 s extra instead of ~2.5 s (Mac, Oct 26). 0 = off.
    read_width: int = 960


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    max_record_s: float = 15.0


@dataclass
class TtsConfig:
    backend: str = "auto"  # auto (neural voice, espeak-ng, say, log) | sherpa | espeak | say | log
    rate_wpm: int = 200
    voice: str = "models/tts/vits-piper-en_US-ryan-medium"  # Piper voice folder for "sherpa"
    threads: int = 4  # CPU threads for the neural voice


@dataclass
class TriggerConfig:
    kind: str = "keyboard"  # keyboard | gpio
    gpio_pin: int = 15  # BOARD numbering on the Jetson 40-pin header
    active_low: bool = True


@dataclass
class HardwareConfig:
    # Off by default: "shut down" only logs what it would do.
    allow_power_commands: bool = False
    volume_step: int = 10
    alsa_control: str = "Master"


@dataclass
class MemoryConfig:
    profile_path: str = "data/profile.json"
    max_notes: int = 20  # oldest notes are dropped past this
    history_turns: int = 3  # previous questions kept in the prompt
    # false: only earlier questions are given to the model, so it re-reads each new frame
    # instead of repeating earlier answers (it said a door was 10 ft away while at the door)
    history_answers: bool = False


@dataclass
class DebugConfig:
    # Keep the exact image the model saw for each question (data/frames/), named in
    # latency_log.csv, so answers can be checked afterwards. Stays on the device.
    save_frames: bool = True
    max_saved_frames: int = 300  # oldest deleted beyond this


@dataclass
class DetectionConfig:
    # What an object detector saw goes to the AI with the photo, and an answer may never say
    # the way is clear when it saw something right in front (see detections.py).
    # "none" | "yolo" (runs YOLO here; Mac, tests) | "file:/dev/shm/apa_detections.json" (V0.2's)
    source: str = "none"
    model: str = "models/yolo11s.pt"  # downloaded on first use (~19 MB)
    min_confidence: float = 0.25
    max_age_s: float = 1.0  # shared detections older than this are ignored
    # How ONNX models run: "auto" = onnxruntime (GPU on the Jetson) if installed, else OpenCV;
    # "opencv" = OpenCV on the CPU. Next to V0.2 on the Jetson, "opencv" for YOLO11s saves
    # ~0.6 GB at the same answer speed (RESULTS section 29); hazard models always use auto.
    backend: str = "auto"
    # Optional open-vocabulary models (YOLOE, YOLO-World; scripts/export_detector.py) run next
    # to the standard one for stairs, doors, railings and poles. Always ONNX through OpenCV.
    # Each one's words and tuned cut-offs are in <model>.names.txt (RESULTS section 23).
    # [] = off. Example: [models/yoloe-11s-tuned.onnx, models/yolov8s-worldv2-tuned.onnx]
    hazard_models: list = field(default_factory=list)
    hazard_model: str = ""  # older single-model setting; added to hazard_models
    hazard_min_confidence: float = 0.1  # raw cut-off for models without tuned cut-offs
    # Words and cut-offs for hazard boxes read from V0.2 ("file:..." in hazard_models).
    hazard_vocab: str = "vocab/yolov8s-worldv2-tuned.names.txt"


@dataclass
class Config:
    llm: LlmConfig = field(default_factory=LlmConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)

    def resolve(self, path: str) -> Path:
        """Relative paths in the config are relative to local_assistant/."""
        p = Path(path).expanduser()
        return p if p.is_absolute() else PROJECT_DIR / p


def _merge(obj: Any, data: dict[str, Any], where: str) -> None:
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"Unknown config key {where}{key}")
        current = getattr(obj, key)
        if value is None:  # "key:" left blank in YAML -> keep the default
            continue
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"{where}{key} must be a section")
            _merge(current, value, f"{where}{key}.")
        else:
            setattr(obj, key, type(current)(value) if current is not None else value)


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    p = Path(path) if path else PROJECT_DIR / "config.yaml"
    if p.is_file():
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        _merge(cfg, data, "")
    return cfg
