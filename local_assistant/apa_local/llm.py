"""Client for a local LLM served by llama.cpp's `llama-server`.

llama-server exposes an OpenAI-compatible /v1/chat/completions endpoint, including
images for vision models started with --mmproj. Only the standard library is used,
so nothing extra has to be built on the Jetson.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

log = logging.getLogger(__name__)

# A sentence ends at . ! or ? (optionally followed by a closing quote or bracket) and then
# whitespace. Without the quote case, 'says "Ted's Hoot Beer." There's also...' counted as
# one sentence and slipped past the 2-sentence cap.
SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'\u201d\u2019)\]]))\s+")
_MARKDOWN = re.compile(r"[*_#`>]+")


class LlmUnavailable(RuntimeError):
    """The server can't be reached or returned an error."""


@dataclass
class LlmResult:
    text: str
    first_sentence_s: float | None = None
    total_s: float = 0.0
    # Filled from llama-server's `timings` block when it sends one.
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_s: float | None = None
    prompt_ms: float | None = None
    raw_timings: dict = field(default_factory=dict)


def clean_for_speech(text: str) -> str:
    """Strip markdown symbols and collapse whitespace so TTS doesn't read them out."""
    return " ".join(_MARKDOWN.sub("", text).split())


def iter_sse_lines(lines: Iterable[bytes]) -> Iterator[dict]:
    """Parse `data: {...}` server-sent-event lines into JSON objects."""
    for raw in lines:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            return
        try:
            yield json.loads(payload)
        except json.JSONDecodeError:
            continue


def stream_sentences(deltas: Iterable[str], on_sentence: Callable[[str], None],
                     max_sentences: int | None = None) -> str:
    """Call on_sentence for every complete sentence as text streams in.

    Stops after max_sentences: small models ignore "one or two sentences" (Qwen gave five
    for "describe this room" with the user's "keep it short" preference set). Returning
    early also closes the stream, so the server stops generating. Returns what was spoken."""
    pending = ""
    spoken: list[str] = []

    def emit(raw: str) -> bool:
        s = clean_for_speech(raw)
        if s:
            on_sentence(s)
            spoken.append(s)
        return max_sentences is not None and len(spoken) >= max_sentences

    for delta in deltas:
        if not delta:
            continue
        pending += delta
        parts = SENTENCE_END.split(pending)
        for sentence in parts[:-1]:
            if emit(sentence):
                return " ".join(spoken)
        pending = parts[-1]
    emit(pending)
    return " ".join(spoken)


class LocalLlm:
    def __init__(self, base_url: str, model: str = "local", max_tokens: int = 120,
                 temperature: float = 0.3, timeout_s: float = 30.0,
                 max_sentences: int | None = None, presence_penalty: float | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_sentences = max_sentences
        self.presence_penalty = presence_penalty

    def health(self, timeout_s: float = 2.0) -> bool:
        """True if llama-server is up and has finished loading the model."""
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            with urllib.request.urlopen(root + "/health", timeout=timeout_s) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def chat(self, messages: list[dict], on_sentence: Callable[[str], None] | None = None,
             max_tokens: int | None = None, cache_prompt: bool = True) -> LlmResult:
        """cache_prompt=False makes llama-server process the whole prompt again instead of
        reusing a matching prefix (including an identical image); bench uses it so every
        run costs what a new camera frame would."""
        request = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
            "cache_prompt": cache_prompt,
        }
        if self.presence_penalty is not None:  # overrides llama-server's --presence-penalty
            request["presence_penalty"] = self.presence_penalty
        body = json.dumps(request).encode()
        try:
            req = urllib.request.Request(self.base_url + "/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
        except ValueError as e:  # malformed base_url in the config
            raise LlmUnavailable(f"bad LLM url {self.base_url!r}: {e}") from e
        t0 = time.perf_counter()
        first: list[float] = []
        timings: dict = {}
        usage: dict = {}
        reasoning: list[int] = [0]  # hidden "thinking" pieces the server sent separately

        def sentence_cb(s: str) -> None:
            if not first:
                first.append(time.perf_counter() - t0)
            if on_sentence:
                on_sentence(s)

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                def deltas() -> Iterator[str]:
                    for event in iter_sse_lines(resp):
                        if event.get("timings"):
                            timings.update(event["timings"])
                        if event.get("usage"):
                            usage.update(event["usage"])
                        for choice in event.get("choices") or []:
                            delta = choice.get("delta") or {}
                            if delta.get("reasoning_content"):
                                reasoning[0] += 1
                            yield delta.get("content") or ""
                text = stream_sentences(deltas(), sentence_cb, self.max_sentences)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            raise LlmUnavailable(f"LLM server error {e.code}: {detail}") from e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise LlmUnavailable(f"LLM server not reachable at {self.base_url}: {e}") from e

        if reasoning[0] and not text.strip():
            # LFM3 on Oct 29: every answer empty because the model spent max_tokens thinking.
            log.warning("the model only 'thought' and gave no answer; start llama-server with "
                        "--reasoning off (scripts/models.sh does this for known models)")
        return LlmResult(
            text=text,
            first_sentence_s=first[0] if first else None,
            total_s=time.perf_counter() - t0,
            # Only llama-server's own count of newly read tokens. `usage` counts the whole prompt,
            # cached part included, which made early-read photos look re-read (~770 tokens) on
            # runs where the sentence cap closed the stream before the timings arrived.
            prompt_tokens=timings.get("prompt_n"),
            completion_tokens=timings.get("predicted_n") or usage.get("completion_tokens"),
            tokens_per_s=timings.get("predicted_per_second"),
            prompt_ms=timings.get("prompt_ms"),
            raw_timings=timings,
        )
