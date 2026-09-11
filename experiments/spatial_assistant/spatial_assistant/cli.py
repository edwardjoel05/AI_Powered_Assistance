from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import cv2

from .conversation import LocalVLM
from .runtime import Experiment
from .server import start_server
from .sources import SyntheticRoom,Recording,TUMRecording,YOLODetector


def parser():
    p=argparse.ArgumentParser(description="APA spatial memory experiment")
    p.add_argument("mode",choices=["demo","replay","tum"])
    p.add_argument("--input",type=Path,help="Recording manifest, or TUM directory")
    p.add_argument("--intrinsics",type=Path,help="JSON file with K matrix for TUM")
    p.add_argument("--frames",type=int,default=100)
    p.add_argument("--out",type=Path,default=None)
    p.add_argument("--load-map",type=Path)
    p.add_argument("--serve",action="store_true")
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--realtime",action="store_true",help="Pace replay using source timestamps")
    p.add_argument("--speech",choices=["log","system"],default="log")
    p.add_argument("--haptic-port",help="Optional USB serial microcontroller, 115200 baud")
    p.add_argument("--detector",help="Existing Ultralytics weights; optional detector extra")
    p.add_argument("--vlm",choices=["off","llamacpp","ollama"],default="off")
    p.add_argument("--endpoint",help="Local model server URL")
    p.add_argument("--model",help="Served model name")
    p.add_argument("--ask",help="Question to ask after replay")
    p.add_argument("--include-image",action="store_true")
    p.add_argument("--voice-model",type=Path,help="Local faster-whisper model; Enter-to-record after replay")
    return p


def main(argv=None):
    p=parser()
    args=p.parse_args(argv)
    if args.frames<2:
        p.error("--frames must be >= 2")
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    out=args.out or Path("runs")/datetime.now().strftime("%Y%m%d-%H%M%S")
    if out.exists() and any(out.iterdir()):
        p.error("Output directory must be empty; choose a new --out to preserve prior runs")
    if args.mode=="demo":
        source=SyntheticRoom(frames=args.frames)
    elif args.mode=="replay":
        if not args.input:
            p.error("replay requires --input manifest.json")
        source=Recording(args.input)
    else:
        if not args.input or not args.intrinsics:
            p.error("tum requires --input directory and --intrinsics camera.json")
        calibration=json.loads(args.intrinsics.read_text())
        source=TUMRecording(args.input,calibration["K"],args.frames,
                            distortion=calibration.get("distortion"))
    vlm=None
    if args.vlm!="off":
        endpoint=args.endpoint or ("http://127.0.0.1:11434" if args.vlm=="ollama" else "http://127.0.0.1:8080")
        model=args.model or ("qwen2.5vl:3b" if args.vlm=="ollama" else "smolvlm")
        vlm=LocalVLM(args.vlm,endpoint,model)
    detector=YOLODetector(args.detector) if args.detector else None
    experiment=Experiment(out,args.speech,args.haptic_port,vlm,args.load_map,detector)
    server=None
    try:
        if args.serve:
            server=start_server(experiment,args.port)
            print(f"Viewer: http://127.0.0.1:{server.server_port}",flush=True)
        previous=None
        for i,frame in enumerate(source):
            if i>=args.frames:
                break
            if args.realtime and previous is not None:
                time.sleep(min(1,max(0,frame.timestamp-previous)))
            previous=frame.timestamp
            result=experiment.process(frame)
            if i%20==0:
                print(f"frame={i} tracking={result.status} inliers={result.inliers} keyframes={len(experiment.slam.graph.keyframes)} loops={experiment.slam.loop_count}",flush=True)
        metrics=experiment.finish(source.ground_truth if isinstance(source,SyntheticRoom) else None)
        print(json.dumps(metrics,indent=2),flush=True)
        if args.ask:
            # Let the final short hazard hold expire before a user-requested query.
            time.sleep(1.1)
            experiment.ask(args.ask,args.include_image)
            deadline=time.monotonic()+25
            while not experiment.answers and time.monotonic()<deadline:
                experiment.poll_conversation()
                time.sleep(.05)
            if experiment.answers:
                print(json.dumps(experiment.answers[-1],indent=2),flush=True)
        if args.voice_model:
            from .voice import VoiceInput
            voice=VoiceInput(args.voice_model)
            while True:
                command=input("Enter to record 5 seconds; q to exit: ")
                if command.strip().lower()=="q":
                    break
                question=voice.record()
                print("You:",question,flush=True)
                experiment.ask(question,args.include_image)
        elif server:
            print("Replay complete. Viewer and map questions remain available. Ctrl-C to exit.",flush=True)
            while True:
                time.sleep(.2)
    except KeyboardInterrupt:
        print("Stopped.",flush=True)
    finally:
        if server:
            server.shutdown()
            server.server_close()
        experiment.close()


if __name__=="__main__":
    main()
