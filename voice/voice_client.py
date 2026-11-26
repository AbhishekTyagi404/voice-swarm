"""Voice client: stands in for the Vision Pro. Runs on your Windows host (where the mic is),
transcribes locally with Whisper, and POSTs the text to the simulator running in the VM.

  pip install faster-whisper sounddevice numpy
  python voice/voice_client.py --server http://<VM-IP>:8765
  (press Enter, speak for 4 s; type text instead to skip speech; 'q' quits)
"""
from __future__ import annotations

import argparse
import json
import urllib.request


def post(server, text):
    req = urllib.request.Request(server.rstrip("/") + "/command", data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--model", default="base.en")
    a = ap.parse_args()
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from voice.whisper_listener import WhisperListener
    listener = WhisperListener(model_size=a.model, seconds=a.seconds)
    while True:
        line = input("Enter = speak, or type a command > ").strip()
        if line in ("q", "quit"):
            break
        text = line or listener.listen()
        if text:
            print(post(a.server, text))


if __name__ == "__main__":
    main()
