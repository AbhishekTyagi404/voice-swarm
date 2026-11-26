"""Tiny HTTP endpoint so any device can send commands: the Vision Pro app in the lab, or
voice/voice_client.py on your Windows host today.

  POST /command   {"text": "form a circle"}   -> {"queued": true}
  GET  /state                                 -> {"positions": [...], "current_behavior": "..."}

Same contract the visionOS app will use: on-device speech recognition -> text -> POST here.
Standard library only.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def start_server(worker, get_state, host="0.0.0.0", port=8765):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/command":
                return self._send(404, {"error": "use POST /command"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 10_000:
                    return self._send(413, {"error": "too large"})
                text = str(json.loads(self.rfile.read(n) or b"{}").get("text", "")).strip()[:500]
            except (ValueError, json.JSONDecodeError):
                return self._send(400, {"error": "body must be JSON {\"text\": ...}"})
            if not text:
                return self._send(400, {"error": "empty text"})
            print(f"[http] {self.client_address[0]}: {text!r}")
            worker.submit(text)
            self._send(200, {"queued": True, "text": text})

        def do_GET(self):
            if self.path == "/state":
                return self._send(200, get_state())
            self._send(404, {"error": "use GET /state"})

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[http] listening on http://{host}:{port}  (POST /command, GET /state)")
    return srv
