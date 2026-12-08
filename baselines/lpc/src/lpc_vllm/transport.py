"""Current-request-only, single EngineCore LPC broker transport."""
from __future__ import annotations

import json
import os
import socket


class PredictionClient:
    def __init__(self, path=None, timeout=30):
        self.path = path or os.environ.get("LPC_PREDICTOR_SOCKET")
        self.timeout = timeout
        if not self.path:
            raise RuntimeError("LPC_PREDICTOR_SOCKET must name the owned GPU predictor broker")

    def rpc(self, payload):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout)
            sock.connect(self.path)
            stream = sock.makefile("rwb")
            stream.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()+b"\n")
            stream.flush()
            response = stream.readline(4*1024*1024)
        if not response or not response.endswith(b"\n"):
            raise RuntimeError("LPC broker did not return a bounded complete response")
        result = json.loads(response)
        if result.get("status") == "error":
            raise RuntimeError(f"LPC broker error: {result.get('error')}")
        return result

    def submit(self, request):
        return self.rpc({"op": "submit", "request": request})

    def activate(self, metadata):
        return self.rpc({"op": "activate", "job_id": metadata["job_id"]})

    def resolve(self, metadata):
        return self.rpc({"op": "resolve", "job_id": metadata["job_id"]})
