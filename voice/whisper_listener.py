"""Speech-to-text front end.

On the laptop: press-to-talk with the microphone, transcribed locally by faster-whisper
(pip install faster-whisper sounddevice). On the Vision Pro the equivalent is Apple's
on-device speech recognition; the headset would send the *text* to this server, so the
rest of the pipeline is identical.
"""
from __future__ import annotations


class WhisperListener:
    def __init__(self, model_size=None, seconds=None, rate=16000):
        from faster_whisper import WhisperModel
        import sounddevice  # noqa: F401  (fail early if missing)
        import os
        # CPU by default: device="auto" picks CUDA whenever an NVIDIA driver exists, then fails if the CUDA
        # libraries (cublas64_12.dll) are missing. base.en on CPU transcribes 4 s of audio in ~1 s.
        device = os.environ.get("SWARM_WHISPER_DEVICE", "cpu")
        # small.en is far more accurate than base.en on short commands (~480 MB, ~1-2 s more on CPU).
        # Override with SWARM_WHISPER_MODEL=base.en for speed.
        model_size = model_size or os.environ.get("SWARM_WHISPER_MODEL", "small.en")
        seconds = seconds or float(os.environ.get("SWARM_VOICE_SECONDS", "4"))
        print(f"[voice] loading Whisper {model_size} on {device} ...")
        self.model = WhisperModel(model_size, device=device, compute_type="int8" if device == "cpu" else "float16")
        self.seconds = seconds
        self.rate = rate

    HOTWORDS = "drones formation circle V line grid square triangle orbit room land takeoff rotate"

    def listen(self) -> str:
        import numpy as np
        import sounddevice as sd
        print(f"[voice] >>> SPEAK NOW ({self.seconds:.0f} s) <<<")
        audio = sd.rec(int(self.seconds * self.rate), samplerate=self.rate, channels=1, dtype="float32")
        sd.wait()
        kw = dict(language="en", vad_filter=True, beam_size=5,
                  # bias recognition toward the command vocabulary
                  initial_prompt="Drone swarm commands: form a circle, create a V formation, form a line, "
                                 "grid, square, triangle, fly in a circle around the room, orbit, land, take off.")
        try:  # hotwords exist in faster-whisper >= 1.0; older versions just skip them
            segs, _ = self.model.transcribe(np.squeeze(audio), hotwords=self.HOTWORDS, **kw)
        except TypeError:
            segs, _ = self.model.transcribe(np.squeeze(audio), **kw)
        text = " ".join(s.text for s in segs).strip()
        print(f"[voice] heard: {text!r}")
        return text
