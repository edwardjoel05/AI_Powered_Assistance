# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Arbiter output adapter: log + interruptible TTS (no haptics)."""

from __future__ import annotations

from src.run_logger import RunLogger
from src.spatial.cues import Cue
from src.tts_engine import TtsEngine


class CueSpeechAdapter:
    def __init__(self, tts: TtsEngine | None, logger: RunLogger) -> None:
        self.tts = tts
        self.logger = logger

    def emit(self, cue: Cue, interrupt: bool = False) -> None:
        self.logger.cue(
            cue.text,
            priority=int(cue.priority),
            reason=str(cue.reason),
            interrupt=interrupt,
        )
        if self.tts is None:
            return
        self.tts.speak(cue.text, interrupt=interrupt)
