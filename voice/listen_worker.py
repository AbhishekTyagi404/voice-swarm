"""Speech-to-text in its own process.

Whisper (ctranslate2 -> Intel OpenMP) and PyBullet/NumPy (LLVM OpenMP) cannot share one process on
Windows ("OMP: Error #15 ... libiomp5md.dll already initialized"). voice_demo.py --voice starts this
worker as a child process and talks to it over stdin/stdout, one JSON line per message:

  parent -> child:  listen
  child  -> parent: {"ready": true}            once, after the model has loaded
                    {"text": "form a circle"}  after each listen

Human-readable logs ("[voice] listening ...") go to stderr, so they still show in the terminal.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    proto = sys.stdout          # keep the real stdout for the protocol
    sys.stdout = sys.stderr     # everything else printed goes to the terminal via stderr
    fake = "--fake" in sys.argv  # for tests: no microphone, no model
    if fake:
        listen = lambda: "form a circle"  # noqa: E731
    else:
        from voice.whisper_listener import WhisperListener
        listen = WhisperListener().listen
    proto.write(json.dumps({"ready": True}) + "\n")
    proto.flush()
    for line in sys.stdin:
        if line.strip() == "listen":
            try:
                text = listen()
            except Exception as e:  # mic unplugged etc.: report, keep running
                print(f"[voice] error: {e}")
                text = ""
            proto.write(json.dumps({"text": text}) + "\n")
            proto.flush()


if __name__ == "__main__":
    main()
