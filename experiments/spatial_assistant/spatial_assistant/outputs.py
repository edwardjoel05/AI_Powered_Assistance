"""Interruptible local speech plus log/serial haptics with explicit stop frames."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time


class Speech:
    def __init__(self,backend="log"):
        self.backend=backend
        self.process=None
        self.lock=threading.Lock()
        self.pending=queue.Queue(maxsize=1)
        self.stop=threading.Event()
        self.generation=0
        if backend=="system":
            self.executable=shutil.which("say") or shutil.which("espeak-ng") or shutil.which("espeak")
            if not self.executable:
                raise RuntimeError("Install espeak-ng for offline speech, or use --speech log")
        self.worker=threading.Thread(target=self._run,daemon=True,name="speech")
        self.worker.start()

    def _cancel_locked(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

    def speak(self,text,interrupt=False,ttl=2):
        with self.lock:
            if interrupt:
                self.generation+=1
                self._cancel_locked()
            item=(text,time.monotonic()+ttl,self.generation)
            try:
                self.pending.get_nowait()
            except queue.Empty:
                pass
            self.pending.put_nowait(item)

    def _run(self):
        while not self.stop.is_set():
            try:
                text,deadline,generation=self.pending.get(timeout=.05)
            except queue.Empty:
                continue
            with self.lock:
                if deadline<time.monotonic() or generation!=self.generation or self.stop.is_set():
                    continue
                if self.backend=="log":
                    continue
                # Text goes through stdin, never a shell or command option.
                self.process=subprocess.Popen([self.executable],stdin=subprocess.PIPE,
                                              stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                process=self.process
            try:
                process.communicate(text.encode(),timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()

    def close(self):
        self.stop.set()
        with self.lock:
            self.generation+=1
            self._cancel_locked()
        self.worker.join(timeout=2)


class Haptics:
    def __init__(self,port=None):
        self.serial=None
        self.sequence=0
        if port:
            import serial
            self.serial=serial.Serial(port,115200,timeout=0,write_timeout=.02)

    def packet(self,cue):
        self.sequence+=1
        both=cue.direction in {"center","both"} or cue.pattern in {"stop","fault"}
        return {"version":1,"seq":self.sequence,"pattern":cue.pattern,
                "left":round(cue.intensity if both or cue.direction=="left" else 0,2),
                "right":round(cue.intensity if both or cue.direction=="right" else 0,2),
                "duration_ms":min(500,int(cue.ttl*1000)),"watchdog_ms":600}

    def send(self,packet):
        if self.serial:
            self.serial.write((json.dumps(packet)+"\n").encode())

    def close(self):
        if self.serial:
            try:
                self.send({"version":1,"seq":self.sequence+1,"pattern":"off","left":0,
                           "right":0,"duration_ms":0,"watchdog_ms":600})
            finally:
                self.serial.close()


class Outputs:
    def __init__(self,directory,speech="log",haptic_port=None):
        self.speech=Speech(speech)
        self.haptics=Haptics(haptic_port)
        self.events=[]
        self.file=(Path(directory)/"cues.jsonl").open("w")
        self.lock=threading.Lock()

    def emit(self,cue,interrupt=False):
        packet=self.haptics.packet(cue)
        event={**cue.as_dict(),"interrupt":interrupt,"haptics":packet}
        with self.lock:
            self.events.append(event)
            self.events=self.events[-100:]
            self.file.write(json.dumps(event)+"\n")
            self.file.flush()
        self.speech.speak(cue.text,interrupt,ttl=cue.ttl)
        try:
            self.haptics.send(packet)
        except Exception as exc:
            # Speech continues when the optional haptic peripheral disconnects.
            with self.lock:
                self.file.write(json.dumps({"output_fault":"haptics","error":str(exc)})+"\n")
                self.file.flush()

    def close(self):
        self.speech.close()
        self.haptics.close()
        self.file.close()
