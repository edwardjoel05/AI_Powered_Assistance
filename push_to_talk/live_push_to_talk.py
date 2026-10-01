"""
Push-to-talk using Gemini's Live API (experimental, aims for ~1 s to first audio).

Difference from push_to_talk.py: your voice streams to Gemini WHILE you're still talking,
and Gemini answers with its own voice (streamed back as audio). There's no separate
speech-to-text step and no say/espeak, so most of the work is done by the time you let go.

Flow: press Enter -> camera frame + your audio stream up live -> press Enter to stop
      -> Gemini starts speaking -> log timings

Setup (inside ptt-env):
    pip install google-genai opencv-python sounddevice numpy
    export GEMINI_API_KEY=...
    python live_push_to_talk.py

Options (environment variables):
    LIVE_MODEL=...     Live API model (default gemini-3.8-live)
    FRAME_WIDTH=640    image width sent (640 = 360p)
    JPEG_QUALITY=70    JPEG compression

push_to_talk.py is still the working fallback; this script doesn't change it.
"""

import asyncio
import csv
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime

import cv2
import sounddevice as sd
from google import genai
from google.genai import types

# ---- Config ----
if not os.environ.get("GEMINI_API_KEY"):
    sys.exit("Set GEMINI_API_KEY first (free key from aistudio.google.com).")

MODEL = os.environ.get("LIVE_MODEL", "gemini-3.8-live")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

IN_RATE = 16000          # Live API input: 16-bit PCM, 16 kHz, mono
OUT_RATE = 24000         # Live API output: 16-bit PCM, 24 kHz, mono
CHUNK = 1600             # 100 ms of mic audio per message
CAMERA_INDEX = 0
FRAME_WIDTH = int(os.environ.get("FRAME_WIDTH", "640"))
JPEG_QUALITY = int(os.environ.get("JPEG_QUALITY", "70"))
SESSION_MAX_S = 90       # reconnect before this age; sessions with video are time-limited
FIRST_AUDIO_TIMEOUT_S = 6   # give up (and say so out loud) if no voice starts within this
FULL_ANSWER_TIMEOUT_S = 30  # hard cap on a whole answer once it has started
LOG_FILE = "live_latency_log_v2.csv"   # adds a status column (ok / what went wrong)

SYSTEM_PROMPT = (
    "You are the voice of a wearable assistive device for a visually impaired user. "
    "Each time the user speaks, you also receive one camera frame showing what is in front of them. "
    "Answer in one or two short sentences, spoken briskly and clearly. "
    "Put the most important information first. "
    "Describe positions as left, center, or right. "
    "Only name things you can clearly see or read; never guess names of artists, brands, or people. "
    "If you can't tell from the image, say so plainly. "
    "Don't ask the user questions back; just answer."
)

CONFIG = types.LiveConnectConfig(
    response_modalities=["AUDIO"],
    system_instruction=SYSTEM_PROMPT,
    # Push-to-talk: WE say when the user starts and stops talking (no automatic voice detection).
    realtime_input_config=types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
    ),
    output_audio_transcription=types.AudioTranscriptionConfig(),   # text copy of what it says, for the log
)


# ---- Local helpers ----
def speak_local(text: str):
    """Fallback voice for errors (Gemini's voice isn't available when the connection fails)."""
    if sys.platform == "darwin":
        subprocess.run(["say", "-r", "240", text])
    elif shutil.which("espeak-ng"):
        subprocess.run(["espeak-ng", "-s", "200", text])


def flush_keyboard():
    """Throw away Enter presses typed while the device was busy, so they don't start a recording."""
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass


# ---- Camera ----
def grab_frame_jpg(cap):
    """Returns (JPEG bytes, size in KB)."""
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
    with open("last_frame.jpg", "wb") as f:
        f.write(jpg_bytes)
    return jpg_bytes, round(len(jpg_bytes) / 1024, 1)


# ---- Audio out ----
class Player:
    """Plays 24 kHz PCM chunks from Gemini as they arrive, on a background thread."""

    def __init__(self):
        self.q = queue.Queue()
        self.stream = sd.RawOutputStream(samplerate=OUT_RATE, channels=1, dtype="int16")
        self.stream.start()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            data = self.q.get()
            try:
                self.stream.write(data)
            finally:
                self.q.task_done()

    def play(self, data: bytes):
        self.q.put(data)

    def wait(self):
        self.q.join()
        time.sleep(0.15)    # let the device buffer finish the last bit

    def close(self):
        self.stream.stop()
        self.stream.close()


# ---- Live session ----
class LiveSession:
    """Keeps one Live API connection open between questions, reconnecting when it gets old."""

    def __init__(self):
        self._cm = None
        self.session = None
        self.opened_at = 0.0

    async def connect(self):
        t0 = time.perf_counter()
        self._cm = client.aio.live.connect(model=MODEL, config=CONFIG)
        self.session = await self._cm.__aenter__()
        self.opened_at = time.monotonic()
        return time.perf_counter() - t0

    async def close(self):
        if self._cm is not None:
            try:
                await self._cm.__aexit__(None, None, None)
            except Exception:
                pass
        self._cm, self.session = None, None

    async def ensure_fresh(self):
        if self.session is None or time.monotonic() - self.opened_at > SESSION_MAX_S:
            await self.close()
            await self.connect()


# ---- One question ----
async def ask(live: LiveSession, cap, player: Player) -> dict:
    s = live.session
    loop = asyncio.get_running_loop()
    audio_q: asyncio.Queue = asyncio.Queue()

    def on_mic(indata, frames, t, status):
        loop.call_soon_threadsafe(audio_q.put_nowait, bytes(indata))

    async def send_audio():
        while True:
            chunk = await audio_q.get()
            if chunk is None:
                return
            await s.send_realtime_input(audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={IN_RATE}"))

    # User starts talking: open the turn and send the camera frame right away.
    await s.send_realtime_input(activity_start=types.ActivityStart())
    sender = asyncio.create_task(send_audio())
    t_press = time.perf_counter()
    with sd.RawInputStream(samplerate=IN_RATE, channels=1, dtype="int16", blocksize=CHUNK, callback=on_mic):
        jpg, frame_kb = await asyncio.to_thread(grab_frame_jpg, cap)
        await s.send_realtime_input(video=types.Blob(data=jpg, mime_type="image/jpeg"))
        await asyncio.to_thread(input, "  Recording (streaming live)... press Enter to stop.")
    t_release = time.perf_counter()

    # User stops talking: flush remaining audio, then close the turn.
    loop.call_soon_threadsafe(audio_q.put_nowait, None)   # queued after any last mic chunks
    await sender
    await s.send_realtime_input(activity_end=types.ActivityEnd())

    # Gemini answers: play audio chunks as they arrive.
    first_audio = None
    transcript = []
    started = asyncio.Event()

    async def receive():
        nonlocal first_audio
        async for resp in s.receive():
            sc = resp.server_content
            if sc is None:
                continue
            if sc.model_turn:
                for part in sc.model_turn.parts or []:
                    if part.inline_data and isinstance(part.inline_data.data, bytes):
                        if first_audio is None:
                            first_audio = time.perf_counter()
                            started.set()
                        player.play(part.inline_data.data)
            if sc.output_transcription and sc.output_transcription.text:
                transcript.append(sc.output_transcription.text)
            if sc.turn_complete:
                return

    rx = asyncio.create_task(receive())
    started_task = asyncio.create_task(started.wait())
    # Short wait for the voice to START (or for Gemini to finish); a long answer is fine once it's talking.
    done, _ = await asyncio.wait({started_task, rx}, timeout=FIRST_AUDIO_TIMEOUT_S,
                                 return_when=asyncio.FIRST_COMPLETED)
    started_task.cancel()
    if not done:
        rx.cancel()
        raise TimeoutError(f"no answer started within {FIRST_AUDIO_TIMEOUT_S}s")
    try:
        await asyncio.wait_for(rx, timeout=FULL_ANSWER_TIMEOUT_S)
    except (asyncio.TimeoutError, TimeoutError):
        raise TimeoutError("answer took too long to finish")
    if first_audio is None:
        raise RuntimeError("Gemini finished without saying anything")
    t_done = time.perf_counter()
    await asyncio.to_thread(player.wait)

    answer = "".join(transcript).strip() or "(no transcript)"
    print(f"  Device: {answer}")
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL,
        "status": "ok",
        "frame_kb": frame_kb,
        "talk_s": round(t_release - t_press, 2),
        "release_to_first_audio_s": round(first_audio - t_release, 2),
        "full_answer_s": round(t_done - t_release, 2),
        "answer": answer,
    }


# ---- Logging ----
def log_timings(row: dict):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if new:
            writer.writeheader()
        writer.writerow(row)


# ---- Main loop ----
async def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit("Camera not available")
    t_end = time.time() + 1.5          # let exposure/focus settle
    while time.time() < t_end:
        cap.read()

    player = Player()
    live = LiveSession()
    try:
        secs = await live.connect()
        print(f"  Connected to Live API in {secs:.1f}s")
    except Exception as e:
        sys.exit(f"Couldn't open a Live API session with {MODEL}: {e}")
    print(f"Live push-to-talk ready (model: {MODEL}).")

    try:
        while True:
            flush_keyboard()
            cmd = (await asyncio.to_thread(input, "\nPress Enter to ask a question (q to quit): ")).strip().lower()
            if cmd == "q":
                break
            try:
                await live.ensure_fresh()
                row = await ask(live, cap, player)
            except Exception as e:
                reason = f"{type(e).__name__}: {e}"
                print(f"  Error: {reason}")
                await asyncio.to_thread(speak_local, "Sorry, try again.")
                log_timings({
                    "time": datetime.now().isoformat(timespec="seconds"), "model": MODEL,
                    "status": reason[:80], "frame_kb": "", "talk_s": "",
                    "release_to_first_audio_s": "", "full_answer_s": "", "answer": "",
                })
                print("  Reconnecting...")
                await live.close()
                try:
                    secs = await live.connect()
                    print(f"  Reconnected in {secs:.1f}s; ask again.")
                except Exception as e2:
                    print(f"  Reconnect failed (will retry next question): {e2}")
                continue
            log_timings(row)
            print(f"  image {row['frame_kb']} KB | button-release -> first audio "
                  f"{row['release_to_first_audio_s']}s (full answer {row['full_answer_s']}s)")
            # Reconnect now if the session is getting old, so the next question doesn't wait for it.
            try:
                await live.ensure_fresh()
            except Exception as e:
                print(f"  (background reconnect failed, will retry: {e})")
    finally:
        await live.close()
        player.close()
        cap.release()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
