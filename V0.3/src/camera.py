# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Re-export V0.1 camera (FrameSource) without copying implementation."""

from ._v01_import import load_v01_module

_mod = load_v01_module("camera")
FrameSource = _mod.FrameSource
is_image_path = _mod.is_image_path
is_gstreamer_source = _mod.is_gstreamer_source
build_nvargus_pipeline = _mod.build_nvargus_pipeline
resolve_gstreamer_pipeline = _mod.resolve_gstreamer_pipeline

__all__ = [
    "FrameSource",
    "is_image_path",
    "is_gstreamer_source",
    "build_nvargus_pipeline",
    "resolve_gstreamer_pipeline",
]
