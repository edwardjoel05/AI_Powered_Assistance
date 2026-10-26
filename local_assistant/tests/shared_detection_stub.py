"""Same shape as shared/detection_types.Detection (V0.2's), without importing V0.2."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def as_dict(self):
        return {"label": self.label, "confidence": self.confidence, "x1": self.x1, "y1": self.y1,
                "x2": self.x2, "y2": self.y2}
