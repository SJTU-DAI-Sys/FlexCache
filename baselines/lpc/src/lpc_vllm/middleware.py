"""Stage only visible LPC features; actual prediction begins at scheduling."""
from __future__ import annotations

import asyncio
import json
import re

from .predictor_service import prediction_request
from .transport import PredictionClient


def prepare_metadata(payload):
    extra = payload.get("vllm_xargs") or {}
    if not isinstance(extra, dict):
        raise ValueError("vllm_xargs must be a mapping")
    allowed = {"flexkv_client_request_id", "client_session_id", "client_turn"}
    if set(extra) - allowed:
        raise ValueError("LPC accepts current neutral identity fields only; no prediction or class labels")
    job = extra.get("flexkv_client_request_id")
    session = extra.get("client_session_id")
    turns = extra.get("client_turn")
    if not isinstance(job, str) or re.fullmatch(r"fc_[0-9a-f]{32}", job) is None:
        raise ValueError("LPC requires the common opaque current request identity")
    if not isinstance(session, str) or re.fullmatch(r"fc_s_[0-9a-f]{32}", session) is None:
        raise ValueError("LPC requires the common opaque current conversation identity")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("LPC requires currently visible chat messages")
    visible_turn = max(0, sum(m.get("role") == "user" for m in messages)-1)
    if type(turns) is not int or turns != visible_turn:
        raise ValueError("LPC current turn must equal the visible zero-based user-turn count")
    metadata = {"job_id": job, "session_id": session, "current_turn": turns}
    request = prediction_request(job, session, turns, messages)
    return metadata, request


class LPCMetadataMiddleware:
    def __init__(self, app, client=None):
        self.app = app
        self.client = client or PredictionClient()

    async def __call__(self, scope, receive, send):
        if (scope.get("type") != "http" or scope.get("method") != "POST"
                or scope.get("path") != "/v1/chat/completions"):
            return await self.app(scope, receive, send)
        chunks = []
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            if event["type"] != "http.request":
                raise ValueError("Unexpected LPC request transport event")
            chunks.append(event.get("body", b""))
            if not event.get("more_body", False):
                break
        try:
            payload = json.loads(b"".join(chunks))
            metadata, request = prepare_metadata(payload)
            # This bounded local RPC stages features only. It never loads an
            # encoder or runs prediction in the HTTP frontend.
            response = await asyncio.to_thread(self.client.submit, request)
            if response.get("status") not in ("staged", "duplicate"):
                raise RuntimeError("LPC broker did not stage the current request")
            payload["vllm_xargs"] = {**payload.get("vllm_xargs", {}),
                # OpenAI's vLLM 0.34 xargs schema permits scalar values only.
                # Preserve the same metadata as a JSON string across that
                # transport boundary; EngineCore decodes it after validation.
                "lpc_vllm_metadata": json.dumps(metadata, sort_keys=True,
                                                separators=(",", ":"), allow_nan=False)}
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        except (ValueError, TypeError) as error:
            body = json.dumps({"error": {"message": str(error), "type": "invalid_request_error"}}).encode()
            await send({"type": "http.response.start", "status": 400,
                        "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": body})
            return
        updated = {**scope, "headers": [(k, v) for k, v in scope.get("headers", [])
                   if k.lower() not in (b"content-length", b"transfer-encoding")]
                   + [(b"content-length", str(len(body)).encode())]}
        supplied = False
        async def replay():
            nonlocal supplied
            if not supplied:
                supplied = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()
        return await self.app(updated, replay, send)
