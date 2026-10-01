"""
Push-to-talk prototype (laptop version).

Flow: press Enter -> record question -> press Enter to stop
      -> speech-to-text AND grab webcam frame (at the same time)
      -> multimodal model (streamed) -> speak each sentence as soon as it arrives -> log timings

Setup:
    pip install openai opencv-python sounddevice numpy SpeechRecognition pyttsx3
    export GEMINI_API_KEY=...        # free key from aistudio.google.com
    python push_to_talk.py

To switch to OpenRouter later, set OPENROUTER_API_KEY instead (and unset GEMINI_API_KEY).

Options (environment variables):
    MODEL=...          which Gemini model (default gemini-3.5-flash-lite)
    AUDIO_DIRECT=1     send audio straight to the model, skipping separate STT (tested slower)
    FRAME_WIDTH=640    image width sent to the model (640 = 360p, 960 = 540p)
    JPEG_QUALITY=70    JPEG compression (lower = smaller, blurrier)
    SPEECH_RATE=240    speaking speed in words per minute

On macOS, allow your terminal to use the microphone and camera the first time.
"""

import base64
import csv
import io
import os
import queue
import re
import subprocess
import sys
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import cv2
import numpy as np
import sounddevice as sd
import speech_recognition as sr
from openai import OpenAI

# ---- Config ----
# Uses Google's free Gemini API if GEMINI_API_KEY is set, otherwise OpenRouter.
if os.environ.get("GEMINI_API_KEY"):
    PROVIDER = "gemini"
    MODEL = os.environ.get("MODEL", "gemini-3.5-flash-lite")   # override: MODEL=... python push_to_talk.py
    client = OpenAI(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=os.environ["GEMINI_API_KEY"],
    )
elif os.environ.get("OPENROUTER_API_KEY"):
    PROVIDER = "openrouter"
    MODEL = "google/gemini-2.5-flash"   # any OpenRouter model that accepts images
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )
else:
    sys.exit("Set GEMINI_API_KEY (free, aistudio.google.com) or OPENROUTER_API_KEY first.")

SAMPLE_RATE = 16000
CAMERA_INDEX = 0
FRAME_WIDTH = int(os.environ.get("FRAME_WIDTH", "640"))     # downscale before upload (640 wide = 360p at 16:9)
JPEG_QUALITY = int(os.environ.get("JPEG_QUALITY", "70"))    # lower = smaller upload; go back to 80 if small text gets missed
LOG_FILE = "latency_log_v3.csv"     # new columns (first-sentence vs full-answer timing), so a fresh file
AUDIO_DIRECT = os.environ.get("AUDIO_DIRECT") == "1"   # AUDIO_DIRECT=1 skips the separate STT step

SYSTEM_PROMPT = (
    "You are the voice of a wearable assistive device for a visually impaired user. "
    "You receive one camera frame and the user's spoken question. "
    "Answer in one or two short sentences that sound natural when spoken aloud. "
    "Put the most important information in the first sentence. "
    "Describe positions as left, center, or right. "
    "If you can't tell from the image, say so plainly. Never use lists or markdown."
)


# ---- Audio in ----
def record_until_enter() -> io.BytesIO:
    frames = []

    def callback(indata, n_frames, t, status):
        frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback):
        input("  Recording... press Enter to stop.")

    audio = np.concatenate(frames) if frames else np.zeros((0, 1), dtype="int16")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(audio.tobytes())
    buf.seek(0)
    return buf


def transcribe(wav_buf: io.BytesIO) -> str:
    recognizer = sr.Recognizer()
    with sr.AudioFile(wav_buf) as source:
        audio = recognizer.record(source)
    return recognizer.recognize_google(audio)  # free cloud STT, fine for a prototype


# ---- Camera ----
def grab_frame_b64(cap):
    """Returns (base64 JPEG, size in KB)."""
    for _ in range(3):          # flush stale buffered frames
        cap.grab()
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Couldn't read from camera")
    h, w = frame.shape[:2]
    if w > FRAME_WIDTH:
        frame = cv2.resize(frame, (FRAME_WIDTH, int(h * FRAME_WIDTH / w)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    jpg_bytes = jpg.tobytes()
    with open("last_frame.jpg", "wb") as f:   # exactly what the model saw, without a second encode
        f.write(jpg_bytes)
    return base64.b64encode(jpg_bytes).decode(), round(len(jpg_bytes) / 1024, 1)


# ---- Model ----
# Ask the model to think as little as possible (the main cause of slow answers).
# Tries the lowest setting first; if the API rejects a level, it steps up to the next one.
REASONING_LEVELS = ["minimal", "low"]
_reasoning_idx = 0

# A sentence ends at . ! or ? followed by whitespace.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _call(messages, max_tokens, **extra):
    global _reasoning_idx
    kwargs = dict(model=MODEL, max_tokens=max_tokens, messages=messages, **extra)
    while _reasoning_idx < len(REASONING_LEVELS):
        level = REASONING_LEVELS[_reasoning_idx]
        try:
            return client.chat.completions.create(reasoning_effort=level, **kwargs)
        except Exception as e:
            if "reasoning" not in str(e).lower():
                raise
            print(f"  (reasoning_effort={level} not supported; trying the next option)")
            _reasoning_idx += 1
    return client.chat.completions.create(**kwargs)


def ask_model_stream(question: str, jpg_b64: str, wav_b64: str, on_sentence) -> str:
    """Streams the answer and calls on_sentence(text) for each complete sentence as it arrives.
    Returns the full answer text ("" if the model returned nothing)."""
    content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpg_b64}"}}]
    if wav_b64:
        # Audio-direct mode: the model hears the question itself, no separate STT step.
        content.insert(0, {"type": "text", "text": "The user's spoken question is in the attached audio."})
        content.insert(1, {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}})
    else:
        content.insert(0, {"type": "text", "text": question})
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    stream = _call(messages, max_tokens=1000, stream=True)  # headroom in case it still thinks a little

    pending, full = "", ""
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content or ""
        if not delta:
            continue
        pending += delta
        full += delta
        parts = SENTENCE_END.split(pending)
        for sentence in parts[:-1]:          # everything before the last split is a finished sentence
            if sentence.strip():
                on_sentence(sentence.strip())
        pending = parts[-1]
    if pending.strip():                      # whatever is left at the end
        on_sentence(pending.strip())
    return full.strip()


def warm_up():
    """Tiny request at startup so the user's first question doesn't pay connection setup."""
    t0 = time.perf_counter()
    try:
        _call([{"role": "user", "content": "Reply with OK."}], max_tokens=50)
        print(f"  Model warm-up done in {time.perf_counter() - t0:.1f}s")
    except Exception as e:
        print(f"  Warm-up failed (will retry on first question): {e}")


# ---- Audio out ----
_engine = None
SPEECH_RATE = int(os.environ.get("SPEECH_RATE", "240"))   # words per minute; default voices are ~175-200


def speak(text: str):
    global _engine
    if sys.platform == "darwin":
        subprocess.run(["say", "-r", str(SPEECH_RATE), text])   # pyttsx3 can hang on repeat calls on macOS
        return
    import pyttsx3
    if _engine is None:
        _engine = pyttsx3.init()
        _engine.setProperty("rate", SPEECH_RATE)
    _engine.say(text)
    _engine.runAndWait()


# All speech goes through one background thread, so the device can talk
# while the rest of the answer is still arriving. Sentences play in order.
_speech_q = queue.Queue()


def _speech_worker():
    while True:
        text = _speech_q.get()
        try:
            speak(text)
        except Exception as e:
            print(f"  Speech error: {e}")
        finally:
            _speech_q.task_done()


def say(text: str):
    """Queue text to be spoken; returns immediately."""
    _speech_q.put(text)


def wait_for_speech():
    """Block until everything queued has been spoken."""
    _speech_q.join()


# ---- Logging ----
def log_timings(row: dict):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if new:
            writer.writeheader()
        writer.writerow(row)


# ---- Main loop ----
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit("Camera not available")

    # Let the webcam settle its exposure/focus so the first frame isn't dark or blurry.
    t_end = time.time() + 1.5
    while time.time() < t_end:
        cap.read()

    threading.Thread(target=_speech_worker, daemon=True).start()
    pool = ThreadPoolExecutor(max_workers=1)   # grabs the camera frame in parallel with STT

    warm_up()
    print(f"Push-to-talk ready ({PROVIDER}, model: {MODEL}, "
          f"{'audio-direct' if AUDIO_DIRECT else 'separate STT'}).")
    try:
        while True:
            cmd = input("\nPress Enter to ask a question (q to quit): ").strip().lower()
            if cmd == "q":
                break

            wav = record_until_enter()
            t_release = time.perf_counter()
            frame_future = pool.submit(grab_frame_b64, cap)   # starts now, runs during STT

            if AUDIO_DIRECT:
                wav_b64 = base64.b64encode(wav.getvalue()).decode()
                question = "(sent as audio)"
            else:
                wav_b64 = None
                try:
                    question = transcribe(wav)
                except sr.UnknownValueError:
                    frame_future.result()
                    say("Sorry, I didn't catch that.")
                    wait_for_speech()
                    continue
                except sr.RequestError:
                    frame_future.result()
                    say("I can't connect right now.")
                    wait_for_speech()
                    continue
            t_stt = time.perf_counter()
            print(f"  You: {question}")

            frame_b64, frame_kb = frame_future.result()   # usually already done by now
            t_ready = time.perf_counter()

            first = {}

            def on_sentence(sentence):
                if "t" not in first:
                    first["t"] = time.perf_counter()
                say(sentence)

            try:
                answer = ask_model_stream(question, frame_b64, wav_b64, on_sentence)
            except Exception as e:
                print(f"  Model error: {e}")
                wait_for_speech()
                say("I can't connect right now.")
                wait_for_speech()
                continue
            t_done = time.perf_counter()

            if not answer:
                first.setdefault("t", time.perf_counter())
                say("Sorry, I couldn't come up with an answer.")
                answer = "(empty)"
            print(f"  Device: {answer}")
            wait_for_speech()

            row = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "question": question,
                "model": MODEL,
                "mode": "audio-direct" if AUDIO_DIRECT else "stt",
                "frame_kb": frame_kb,
                "stt_s": round(t_stt - t_release, 2),
                "frame_wait_s": round(t_ready - t_stt, 2),         # extra wait for the camera after STT (ideally 0)
                "first_sentence_s": round(first["t"] - t_ready, 2),
                "full_answer_s": round(t_done - t_ready, 2),
                "release_to_speech_s": round(first["t"] - t_release, 2),
            }
            log_timings(row)
            print(f"  image {frame_kb} KB | STT {row['stt_s']}s | "
                  f"model first sentence {row['first_sentence_s']}s (full {row['full_answer_s']}s) | "
                  f"button-release -> speech {row['release_to_speech_s']}s")
    finally:
        pool.shutdown(wait=False)
        cap.release()


if __name__ == "__main__":
    main()
