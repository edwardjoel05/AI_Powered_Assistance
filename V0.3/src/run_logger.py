# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Structured run artifacts for headless testing (jsonl + tee to stdout)."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunLogger:
    def __init__(
        self,
        directory: Path,
        *,
        tee_path: Path | None = None,
        frame_every_n: int = 5,
        save_debug_frames: bool = False,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.frame_every_n = max(1, int(frame_every_n))
        self.save_debug_frames = bool(save_debug_frames)
        self._tee_path = tee_path
        self._closed = False
        self.started_at = _now_iso()
        self._run: dict[str, Any] = {
            "started_at": self.started_at,
            "pid": os.getpid(),
        }
        self._metrics = (self.directory / "metrics.jsonl").open("w", encoding="utf-8")
        self._frames = (self.directory / "frames.jsonl").open("w", encoding="utf-8")
        self._cues = (self.directory / "cues.jsonl").open("w", encoding="utf-8")
        self._conversation = (self.directory / "conversation.jsonl").open(
            "w", encoding="utf-8"
        )
        self._events = (self.directory / "events.jsonl").open("w", encoding="utf-8")
        if self._tee_path is not None:
            self._tee_path.parent.mkdir(parents=True, exist_ok=True)

    def set_run_meta(self, **fields: Any) -> None:
        self._run.update(fields)
        self._write_run()

    def git_snapshot(self, repo_root: Path) -> dict[str, str]:
        info = {"branch": "", "commit": ""}
        try:
            branch = subprocess.check_output(
                ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
                text=True,
                timeout=2,
            ).strip()
            commit = subprocess.check_output(
                ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
                text=True,
                timeout=2,
            ).strip()
            info = {"branch": branch, "commit": commit}
        except Exception:
            pass
        return info

    def line(self, message: str) -> None:
        text = f"{message}"
        print(text, flush=True)
        if self._tee_path is not None:
            with self._tee_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{_now_iso()} {text}\n")

    def event(self, kind: str, **fields: Any) -> None:
        row = {"ts": _now_iso(), "kind": kind, **fields}
        self._write(self._events, row)
        extra = " ".join(f"{k}={v}" for k, v in fields.items() if k != "text")
        self.line(f"EVENT {kind}" + (f" {extra}" if extra else ""))

    def metrics(self, row: dict[str, Any]) -> None:
        payload = {"ts": _now_iso(), **row}
        self._write(self._metrics, payload)

    def frame(self, frame_index: int, row: dict[str, Any]) -> None:
        if frame_index % self.frame_every_n != 0:
            return
        self._write(self._frames, {"ts": _now_iso(), "frame": frame_index, **row})

    def cue(self, text: str, *, priority: int, reason: str, interrupt: bool) -> None:
        self._write(
            self._cues,
            {
                "ts": _now_iso(),
                "text": text,
                "priority": priority,
                "reason": reason,
                "interrupt": interrupt,
            },
        )

    def conversation(self, row: dict[str, Any]) -> None:
        self._write(self._conversation, {"ts": _now_iso(), **row})

    def save_debug_jpeg(self, name: str, image_bgr: Any) -> None:
        if not self.save_debug_frames:
            return
        try:
            import cv2

            path = self.directory / "debug" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), image_bgr)
        except Exception:
            pass

    def finish(self, **fields: Any) -> None:
        if self._closed:
            return
        self._run["ended_at"] = _now_iso()
        self._run.update(fields)
        self._write_run()
        for handle in (
            self._metrics,
            self._frames,
            self._cues,
            self._conversation,
            self._events,
        ):
            try:
                handle.close()
            except Exception:
                pass
        self._closed = True

    def _write_run(self) -> None:
        (self.directory / "run.json").write_text(
            json.dumps(self._run, indent=2, default=str),
            encoding="utf-8",
        )

    @staticmethod
    def _write(handle: Any, row: dict[str, Any]) -> None:
        handle.write(json.dumps(row, default=_json_default) + "\n")
        handle.flush()


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)
