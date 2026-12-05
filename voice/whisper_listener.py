"""Speech-to-text front end.

On the laptop: press-to-talk with the microphone, transcribed locally by faster-whisper
(pip install faster-whisper sounddevice). On the Vision Pro the equivalent is Apple's
on-device speech recognition; the headset would send the *text* to this server, so the
rest of the pipeline is identical.
"""
from __future__ import annotations


class WhisperListener:
    def __init__(self, model_size="base.en", seconds=4.0, rate=16000):
        from faster_whisper import WhisperModel
        import sounddevice  # noqa: F401  (fail early if missing)
        import os
        # CPU by default: device="auto" picks CUDA whenever an NVIDIA driver exists, then fails if the CUDA
        # libraries (cublas64_12.dll) are missing. base.en on CPU transcribes 4 s of audio in ~1 s.
        device = os.environ.get("SWARM_WHISPER_DEVICE", "cpu")
        self.model = WhisperModel(model_size, device=device, compute_type="int8" if device == "cpu" else "float16")
        self.seconds = seconds
        self.rate = rate

    def listen(self) -> str:
        import numpy as np
        import sounddevice as sd
        print(f"[voice] >>> SPEAK NOW ({self.seconds:.0f} s) <<<")
        audio = sd.rec(int(self.seconds * self.rate), samplerate=self.rate, channels=1, dtype="float32")
        sd.wait()
        segs, _ = self.model.transcribe(np.squeeze(audio), language="en", vad_filter=True,
                                        # bias recognition toward the command vocabulary
                                        initial_prompt="Drone swarm commands: form a circle, V formation, "
                                                       "line, grid, orbit around the room, land, take off.")
        text = " ".join(s.text for s in segs).strip()
        print(f"[voice] heard: {text!r}")
        return text
