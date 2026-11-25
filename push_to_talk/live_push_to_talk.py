"""
Push-to-talk using Gemini's Live API (experimental, aims for ~1 s to first audio).

Difference from push_to_talk.py: your voice streams to Gemini WHILE you're still talking,
and Gemini answers with its own voice (streamed back as audio). There's no separate
speech-to-text step and no say/espeak, so most of the work is done by the time you let go.

Flow: hold button (or press Enter) -> camera frame + your audio stream up live
      -> release button (or press Enter) -> Gemini starts speaking -> log timings

Laptop setup (inside ptt-env):
    pip install google-genai opencv-python sounddevice numpy
    export GEMINI_API_KEY=...
    python live_push_to_talk.py

Jetson setup (see the steps Claude gave; short version):
    sudo apt install -y python3-venv libportaudio2 espeak-ng
    python3 -m venv --system-site-packages ptt-env     # keeps JetPack's OpenCV (needed for CSI cameras)
    source ptt-env/bin/activate
    pip install google-genai sounddevice Jetson.GPIO   # do NOT pip install opencv-python here
    export GEMINI_API_KEY=...
    BUTTON_PIN=15 CAMERA=0 python live_push_to_talk.py

Options (environment variables):
    LIVE_MODEL=...     Live API model (default gemini-3.8-live)
    BUTTON_PIN=15      physical button on this 40-pin header pin (BOARD numbering); unset = Enter key
    BUTTON_DRIVE_PIN=16  no-resistor wiring: button between BUTTON_PIN and this pin (instead of 3.3V)
    CAMERA=0           USB camera index (0, 1, ...), or "csi" for a ribbon-cable camera
    CAMERA_FLIP=0      CSI only: 2 = rotate 180 degrees (camera mounted upside down)
    MIC_DEVICE=...     mic index or name (list them: python -m sounddevice)
    SPEAKER_DEVICE=... speaker index or name
    FRAME_WIDTH=640    image width sent (640 = 360p)
    JPEG_QUALITY=70    JPEG compression

push_to_talk.py is still the working fallback; this script doesn't change it.
"""

import asyncio
import csv
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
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
CAMERA = os.environ.get("CAMERA", "0")
CAMERA_FLIP = int(os.environ.get("CAMERA_FLIP", "0"))
BUTTON_PIN = int(os.environ["BUTTON_PIN"]) if os.environ.get("BUTTON_PIN") else None
BUTTON_DRIVE_PIN = int(os.environ["BUTTON_DRIVE_PIN"]) if os.environ.get("BUTTON_DRIVE_PIN") else None


def _device(name):
    v = os.environ.get(name)
    return int(v) if v and v.isdigit() else (v or None)


MIC_DEVICE = _device("MIC_DEVICE")
SPEAKER_DEVICE = _device("SPEAKER_DEVICE")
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


# ---- Button (Jetson GPIO) ----
class Button:
    """Hold-to-talk button on the Jetson's 40-pin header.

    Works with either wiring (button to 3.3V or to GND): at startup it reads the pin while the
    button is NOT pressed and treats the opposite level as "pressed". The Jetson can't turn on
    internal pull resistors from Python, so the pin needs an external pull-up or pull-down
    resistor (~10k), or readings will flicker."""

    def __init__(self, pin: int, drive_pin: int = None):
        import Jetson.GPIO as GPIO
        self.GPIO, self.pin, self.drive = GPIO, pin, drive_pin
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)
        if drive_pin:
            # No-resistor wiring: button sits between `pin` (input only) and `drive_pin` (output).
            # Pressed means `pin` follows `drive_pin` both ways: HIGH -> 1 and LOW -> 0.
            # A floating `pin` left at 1 after release fails the LOW check, so it can't fake a press.
            # Needs drive_pin unlocked for output once per boot: sudo busybox devmem 0x243D020 w 0x5 (pin 16)
            GPIO.setup(drive_pin, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(pin, GPIO.IN)
            self.idle = 0
            print(f"  Button between pins {pin} and {drive_pin} (no-resistor mode)")
            return
        GPIO.setup(pin, GPIO.IN)
        samples = []
        for _ in range(30):                     # 0.3 s of readings; don't press it during startup
            samples.append(GPIO.input(pin))
            time.sleep(0.01)
        self.idle = 1 if sum(samples) > len(samples) / 2 else 0
        if 0 < sum(samples) < len(samples):
            print(f"  Warning: pin {pin} flickered while idle; it probably needs a pull-up/pull-down resistor.")
        print(f"  Button on pin {pin}: idle reads {'HIGH' if self.idle else 'LOW'}, "
              f"pressed = {'LOW' if self.idle else 'HIGH'}")

    def read(self) -> int:
        G = self.GPIO
        if not self.drive:
            return G.input(self.pin)
        G.output(self.drive, G.HIGH)
        time.sleep(0.0005)
        high = G.input(self.pin)
        G.output(self.drive, G.LOW)
        time.sleep(0.0005)
        low = G.input(self.pin)
        return 1 if (high == 1 and low == 0) else 0

    async def _wait_level(self, level: int, stable_s: float = 0.03):
        """Wait until the pin holds `level` for stable_s (debounce)."""
        since = None
        while True:
            if self.read() == level:
                since = since or time.monotonic()
                if time.monotonic() - since >= stable_s:
                    return
            else:
                since = None
            await asyncio.sleep(0.01)

    async def wait_press(self):
        await self._wait_level(self.idle)        # make sure it was let go first
        await self._wait_level(1 - self.idle)

    async def wait_release(self):
        await self._wait_level(self.idle)

    def cleanup(self):
        try:
            if self.drive:
                self.GPIO.output(self.drive, self.GPIO.LOW)
            self.GPIO.cleanup()
        except Exception:
            pass


# ---- Audio device rates ----
# Gemini wants 16 kHz in and sends 24 kHz out. Many USB mics/speakers only do 48 kHz,
# so fall back to 48 kHz and convert (48k -> 16k: average every 3 samples; 24k -> 48k: repeat each sample).
def _pick_rate(check, preferred: int, device):
    for rate in (preferred, 48000):
        try:
            check(device=device, samplerate=rate, channels=1, dtype="int16")
            return rate
        except Exception:
            continue
    sys.exit(f"Audio device {device or '(default)'} doesn't support {preferred} or 48000 Hz. "
             "List devices with: python -m sounddevice")


MIC_RATE = _pick_rate(sd.check_input_settings, IN_RATE, MIC_DEVICE)
SPEAKER_RATE = _pick_rate(sd.check_output_settings, OUT_RATE, SPEAKER_DEVICE)


def mic_to_16k(data: bytes) -> bytes:
    if MIC_RATE == IN_RATE:
        return data
    a = np.frombuffer(data, dtype=np.int16)
    a = a[: len(a) // 3 * 3].reshape(-1, 3).mean(axis=1)
    return a.astype(np.int16).tobytes()


def gemini_to_speaker(data: bytes) -> bytes:
    if SPEAKER_RATE == OUT_RATE:
        return data
    return np.repeat(np.frombuffer(data, dtype=np.int16), 2).tobytes()


# ---- Camera ----
def open_camera():
    if CAMERA.lower() == "csi":
        pipeline = (
            "nvarguscamerasrc sensor-id=0 ! "
            "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
            f"nvvidconv flip-method={CAMERA_FLIP} ! video/x-raw, format=BGRx ! "
            "videoconvert ! video/x-raw, format=BGR ! appsink drop=1 max-buffers=1"
        )
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            has_gst = re.search(r"GStreamer:\s*YES", cv2.getBuildInformation()) is not None
            hint = ("" if has_gst else
                    " This OpenCV has no GStreamer support: make the venv with --system-site-packages "
                    "and run 'pip uninstall opencv-python' inside it.")
            sys.exit("CSI camera didn't open." + hint)
        return cap
    index = int(CAMERA) if CAMERA.isdigit() else CAMERA      # 0, 1, ... or a path like /dev/video0
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Camera {CAMERA} not available. On the Jetson, list cameras with: ls /dev/video*")
    return cap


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
        self.stream = sd.RawOutputStream(samplerate=SPEAKER_RATE, channels=1, dtype="int16",
                                         device=SPEAKER_DEVICE)
        self.stream.start()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            data = self.q.get()
            try:
                self.stream.write(gemini_to_speaker(data))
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
async def ask(live: LiveSession, cap, player: Player, button) -> dict:
    s = live.session
    loop = asyncio.get_running_loop()
    audio_q: asyncio.Queue = asyncio.Queue()

    def on_mic(indata, frames, t, status):
        loop.call_soon_threadsafe(audio_q.put_nowait, mic_to_16k(bytes(indata)))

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
    blocksize = CHUNK * MIC_RATE // IN_RATE
    with sd.RawInputStream(samplerate=MIC_RATE, channels=1, dtype="int16", blocksize=blocksize,
                           device=MIC_DEVICE, callback=on_mic):
        jpg, frame_kb = await asyncio.to_thread(grab_frame_jpg, cap)
        await s.send_realtime_input(video=types.Blob(data=jpg, mime_type="image/jpeg"))
        if button:
            print("  Recording (streaming live)... release the button to stop.")
            await button.wait_release()
        else:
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
    cap = open_camera()
    t_end = time.time() + 1.5          # let exposure/focus settle
    while time.time() < t_end:
        cap.read()

    button = Button(BUTTON_PIN, BUTTON_DRIVE_PIN) if BUTTON_PIN else None
    if MIC_RATE != IN_RATE or SPEAKER_RATE != OUT_RATE:
        print(f"  Audio: mic {MIC_RATE} Hz, speaker {SPEAKER_RATE} Hz (converting for Gemini)")
    player = Player()
    live = LiveSession()
    try:
        secs = await live.connect()
        print(f"  Connected to Live API in {secs:.1f}s")
    except Exception as e:
        sys.exit(f"Couldn't open a Live API session with {MODEL}: {e}")
    print(f"Live push-to-talk ready (model: {MODEL}, camera: {CAMERA}, "
          f"{'button on pin ' + str(BUTTON_PIN) if button else 'Enter key'}).")
    if button:
        await asyncio.to_thread(speak_local, "Ready.")

    try:
        while True:
            if button:
                print("\nHold the button to ask a question (Ctrl+C to quit).")
                await button.wait_press()
            else:
                flush_keyboard()
                cmd = (await asyncio.to_thread(input, "\nPress Enter to ask a question (q to quit): ")).strip().lower()
                if cmd == "q":
                    break
            try:
                await live.ensure_fresh()
                row = await ask(live, cap, player, button)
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
        if button:
            button.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
