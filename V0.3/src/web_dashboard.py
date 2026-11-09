# Author: Anthony M. DiTano (Villanova ECE) — APA captain / Jetson lead
"""Ethernet-only live dashboard with a real push-to-talk control."""

from __future__ import annotations

import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


_PAGE = b"""<!doctype html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>APA Jetson Live Control</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#070b10;
color:#e9f0f5;font:16px system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:12px}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px}
h1{font-size:18px;margin:0}.state{font-weight:700;color:#65efa0}.screen{width:100%;
display:block;border:1px solid #40505c;border-radius:8px;background:#000}
.controls{display:flex;gap:12px;align-items:center;margin-top:12px}.ptt{flex:1;min-height:72px;
border:1px solid #7bc8ff;border-radius:10px;background:#19658a;color:white;font-size:22px;
font-weight:800;touch-action:none;user-select:none}.ptt.recording{background:#b5212f;border-color:#ff99a2}
.ptt:disabled{background:#444;border-color:#666;color:#bbb}.hint{color:#aebbc4;font-size:13px}
</style></head><body><main><header><h1>APA JETSON &mdash; LIVE CONTROL</h1>
<div id="state" class="state">CONNECTING</div></header>
<img class="screen" src="/stream.mjpg" alt="Live Jetson dashboard">
<div class="controls"><button id="ptt" class="ptt" disabled>WAITING FOR ASSISTANT</button>
<div class="hint">Hold while speaking, release to submit<br>Keyboard: T starts/stops</div></div>
<div id="detail" class="hint"></div>
<form id="ask" class="controls"><input id="question" maxlength="512" required
placeholder="Ask the local assistant about what is ahead" aria-label="Question"
style="flex:1;min-height:44px;padding:10px;font:inherit">
<button type="submit" style="min-height:44px">Ask locally</button></form>
<p id="answer" aria-live="polite"></p>
<p class="hint">Answers describe the camera image captured when you ask.</p></main><script>
const ptt=document.getElementById('ptt'), state=document.getElementById('state'),
detail=document.getElementById('detail');let recording=false;
async function command(name){const r=await fetch('/ptt/'+name,{method:'POST',
headers:{'X-APA-Control':'1'}});if(!r.ok)throw new Error(await r.text());}
async function start(e){if(e)e.preventDefault();if(ptt.disabled||recording)return;
recording=true;ptt.classList.add('recording');ptt.textContent='RELEASE TO SEND';
try{await command('start')}catch(err){recording=false;detail.textContent=err}}
async function stop(e){if(e)e.preventDefault();if(!recording)return;recording=false;
ptt.classList.remove('recording');ptt.textContent='HOLD TO ASK';
try{await command('stop')}catch(err){detail.textContent=err}}
ptt.addEventListener('pointerdown',e=>{ptt.setPointerCapture(e.pointerId);start(e)});
ptt.addEventListener('pointerup',stop);ptt.addEventListener('pointercancel',stop);
document.addEventListener('keydown',e=>{if(e.target.closest('input,textarea'))return;
if(e.key.toLowerCase()==='t'&&!e.repeat)
recording?stop(e):start(e)});
async function refresh(){try{const s=await (await fetch('/status.json',{cache:'no-store'})).json();
state.textContent=s.state;detail.textContent=s.detail||'';
document.getElementById('answer').textContent=s.answer||'';
const ready=s.state==='READY'||s.state==='RECORDING';
ptt.disabled=!ready;if(!recording)ptt.textContent=s.state==='READY'?'HOLD TO ASK':s.state;
}catch(e){state.textContent='DISCONNECTED';ptt.disabled=true}}
document.getElementById('ask').addEventListener('submit',async e=>{e.preventDefault();
const q=document.getElementById('question');try{const r=await fetch('/assistant/text',
{method:'POST',headers:{'X-APA-Control':'1','Content-Type':'application/json'},
body:JSON.stringify({text:q.value})});if(!r.ok)throw new Error(await r.text());
document.getElementById('answer').textContent='Thinking locally...';q.value='';
}catch(err){detail.textContent=err}});
setInterval(refresh,400);refresh();
</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "APA-Live-Control/1.0"

    @property
    def dashboard(self) -> "WebDashboard":
        return self.server.dashboard  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", _PAGE)
            return
        if self.path == "/status.json":
            body = json.dumps(self.dashboard.status()).encode("utf-8")
            self._send(200, "application/json", body)
            return
        if self.path != "/stream.mjpg":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        sequence = -1
        try:
            while not self.dashboard.stopped:
                sequence, jpeg = self.dashboard.wait_for_jpeg(sequence, timeout=2.0)
                if jpeg is None:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def do_POST(self) -> None:  # noqa: N802
        if self.headers.get("X-APA-Control") != "1":
            self.send_error(403)
            return
        if self.path == "/assistant/text":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid request size")
                text = str(json.loads(self.rfile.read(size))["text"]).strip()
                if not text or len(text) > 512:
                    raise ValueError("Invalid question")
            except (ValueError, KeyError, TypeError):
                self.send_error(400)
                return
            if self.dashboard.status()["state"] not in {"READY", "MIC MISSING"}:
                self._send(409, "application/json", b'{"error":"Assistant busy or unavailable"}')
                return
            self.dashboard.request(("ask_text", text))
            self._send(202, "application/json", b'{"accepted":true}')
            return
        action = {"/ptt/start": "ptt_start", "/ptt/stop": "ptt_stop"}.get(self.path)
        if action is None:
            self.send_error(404)
            return
        self.dashboard.request(action)
        self._send(202, "application/json", b'{"accepted":true}')

    def _send(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class WebDashboard:
    def __init__(
        self,
        host: str = "192.168.137.2",
        port: int = 8080,
        max_fps: float = 8.0,
        jpeg_quality: int = 72,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.max_fps = max(0.5, float(max_fps))
        self.jpeg_quality = max(20, min(95, int(jpeg_quality)))
        self._actions: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._status_lock = threading.Lock()
        self._status = {"state": "STARTING", "detail": "Jetson service starting"}
        self._input = threading.Condition()
        self._pending_frame = None
        self._pending_sequence = 0
        self._jpeg_ready = threading.Condition()
        self._jpeg: bytes | None = None
        self._jpeg_sequence = 0
        self._stop = threading.Event()
        self._server: _Server | None = None
        self._threads: list[threading.Thread] = []

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    @property
    def url(self) -> str:
        port = self._server.server_port if self._server else self.port
        return f"http://{self.host}:{port}/"

    def start(self) -> None:
        if self._server is not None:
            return
        self._stop.clear()
        self._server = _Server((self.host, self.port), _Handler)
        self._server.dashboard = self  # type: ignore[attr-defined]
        self._threads = [
            threading.Thread(target=self._server.serve_forever, daemon=True, name="apa-web"),
            threading.Thread(target=self._encode_loop, daemon=True, name="apa-web-jpeg"),
        ]
        for thread in self._threads:
            thread.start()

    def request(self, action: str | tuple[str, str]) -> None:
        self._actions.put(action)

    def actions(self) -> list[str | tuple[str, str]]:
        items: list[str | tuple[str, str]] = []
        while True:
            try:
                items.append(self._actions.get_nowait())
            except queue.Empty:
                return items

    def update_status(self, state: str, detail: str, *, answer: str = "") -> None:
        with self._status_lock:
            self._status = {"state": state, "detail": detail}
            if answer:
                self._status["answer"] = answer

    def status(self) -> dict[str, str]:
        with self._status_lock:
            return dict(self._status)

    def publish(self, frame: Any) -> None:
        if frame is None or self._stop.is_set():
            return
        with self._input:
            self._pending_frame = frame
            self._pending_sequence += 1
            self._input.notify()

    def _encode_loop(self) -> None:
        import cv2

        consumed = -1
        next_encode = 0.0
        interval = 1.0 / self.max_fps
        while not self._stop.is_set():
            with self._input:
                self._input.wait_for(
                    lambda: self._stop.is_set() or self._pending_sequence != consumed,
                    timeout=1.0,
                )
                if self._stop.is_set():
                    break
                consumed = self._pending_sequence
                frame = self._pending_frame
            delay = next_encode - time.monotonic()
            if delay > 0 and self._stop.wait(delay):
                break
            if frame is None:
                continue
            ok, encoded = cv2.imencode(
                ".jpg", frame.copy(), [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
            )
            next_encode = time.monotonic() + interval
            if ok:
                with self._jpeg_ready:
                    self._jpeg = encoded.tobytes()
                    self._jpeg_sequence += 1
                    self._jpeg_ready.notify_all()

    def wait_for_jpeg(self, sequence: int, timeout: float) -> tuple[int, bytes | None]:
        with self._jpeg_ready:
            self._jpeg_ready.wait_for(
                lambda: self._stop.is_set() or self._jpeg_sequence != sequence,
                timeout=timeout,
            )
            return self._jpeg_sequence, self._jpeg

    def stop(self) -> None:
        if self._server is None:
            return
        self._stop.set()
        with self._input:
            self._input.notify_all()
        with self._jpeg_ready:
            self._jpeg_ready.notify_all()
        self._server.shutdown()
        self._server.server_close()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._server = None
