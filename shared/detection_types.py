# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

# harness-round-12
"""Shared detection types and label formatting across V0.x versions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def as_dict(self) -> dict[str, float | str]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "x1": round(self.x1, 1),
            "y1": round(self.y1, 1),
            "x2": round(self.x2, 1),
            "y2": round(self.y2, 1),
        }


def format_confidence(confidence: float) -> str:
    """Format confidence as a whole-number percent (e.g. 82%)."""
    return f"{round(confidence * 100)}%"


def format_label(label: str, confidence: float) -> str:
    """Format a detection label with percent confidence (e.g. chair 82%)."""
    return f"{label} {format_confidence(confidence)}"


def detection_from_dict(data: dict[str, float | str]) -> Detection:
    return Detection(
        label=str(data["label"]),
        confidence=float(data["confidence"]),
        x1=float(data["x1"]),
        y1=float(data["y1"]),
        x2=float(data["x2"]),
        y2=float(data["y2"]),
    )