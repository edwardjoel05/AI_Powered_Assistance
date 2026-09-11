"""Probe a local VLM using an exported map, recording RAM and response latency."""
import argparse
import json
from pathlib import Path
import threading
import time
import cv2
import numpy as np
import psutil
from spatial_assistant.conversation import LocalVLM


def benchmark(client,summary,question,image=None,server_pid=None):
    samples=[]
    stop=threading.Event()
    process=psutil.Process(server_pid) if server_pid else None
    def sample():
        while not stop.is_set():
            record={"available_mb":psutil.virtual_memory().available/1024**2}
            if process:
                try: record["server_rss_mb"]=process.memory_info().rss/1024**2
                except psutil.Error: pass
            samples.append(record)
            stop.wait(.05)
    thread=threading.Thread(target=sample,daemon=True);thread.start()
    try:
        result=client.answer(question,summary,image)
    finally:
        stop.set();thread.join()
    result["minimum_available_ram_mb"]=min(s["available_mb"] for s in samples)
    rss=[s["server_rss_mb"] for s in samples if "server_rss_mb" in s]
    if rss: result["peak_server_rss_mb"]=max(rss)
    result["note"]="Host observations. Process RSS may not fully account for shared GPU allocations. Not a Jetson fit guarantee."
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("map",type=Path)
    p.add_argument("--backend",choices=["llamacpp","ollama"],default="llamacpp")
    p.add_argument("--endpoint",default="http://127.0.0.1:8080")
    p.add_argument("--model",default="smolvlm")
    p.add_argument("--image",type=Path)
    p.add_argument("--server-pid",type=int)
    p.add_argument("--question",default="Describe the nearby mapped objects in two sentences.")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    summary=json.loads(args.map.read_text())["last_summary"]
    image=None
    if args.image:
        raw=cv2.imread(str(args.image))
        if raw is None: p.error("Cannot read image")
        image=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
    result=benchmark(LocalVLM(args.backend,args.endpoint,args.model),summary,args.question,image,args.server_pid)
    text=json.dumps(result,indent=2)
    print(text)
    if args.out: args.out.write_text(text+"\n")
