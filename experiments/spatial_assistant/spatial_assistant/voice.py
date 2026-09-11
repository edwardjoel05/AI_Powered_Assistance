"""Optional explicit push-to-talk recording and local Whisper transcription."""
import numpy as np


class VoiceInput:
    def __init__(self,model_directory):
        from pathlib import Path
        if not Path(model_directory).is_dir():
            raise ValueError("Supply a local faster-whisper model directory")
        from faster_whisper import WhisperModel
        self.model=WhisperModel(model_directory,device="cpu",compute_type="int8",local_files_only=True)

    def record(self,seconds=5):
        import sounddevice as sd
        if not 1<=seconds<=10:
            raise ValueError("Record duration must be between 1 and 10 seconds")
        samples=sd.rec(int(seconds*16000),samplerate=16000,channels=1,dtype="float32")
        sd.wait()
        segments,_=self.model.transcribe(np.asarray(samples[:,0]),beam_size=1,vad_filter=True)
        return " ".join(segment.text.strip() for segment in segments)
