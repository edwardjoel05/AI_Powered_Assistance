# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Re-export V0.1 detector."""

from ._v01_import import load_v01_module

_mod = load_v01_module("detector")
YoloDetector = _mod.YoloDetector
parse_yolo_results = _mod.parse_yolo_results
resolve_model_path = _mod.resolve_model_path
load_detector_model = getattr(_mod, "load_detector_model", None)
DEFAULT_NAV_CLASSES = getattr(_mod, "DEFAULT_NAV_CLASSES", [])

__all__ = [
    "YoloDetector",
    "parse_yolo_results",
    "resolve_model_path",
    "load_detector_model",
    "DEFAULT_NAV_CLASSES",
]
