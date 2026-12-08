"""ASGI validation and original-body context for native feature reuse.

The original HTTP bytes are replayed without JSON serialization. Classification
runs only after the framework has rendered/tokenized the accepted chat request.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .classifier import get_classifier
from .frontend_reuse import FrontendContext, REQUEST_CONTEXT, install_render_hook
from .request_metadata import RequestMetadataError, metadata_from_extra_args


def _reject_json_constant(value: str) -> None:
    raise RequestMetadataError(f"Non-finite JSON constant {value} is not allowed.")


class FlexKVMetadataMiddleware:
    def __init__(self, app: Any, config: Any = None) -> None:
        self.app = app
        if config is None:
            from .config import FlexKVConfig
            config = FlexKVConfig.from_env()
        self.config = config
        self.classifier = None
        self.enabled = config.mode != "lru" or config.observe_lru
        if self.enabled and config.classifier_mode not in ("labels", "mlp"):
            raise RequestMetadataError("classifier_mode must be labels or mlp.")
        if self.enabled and config.classifier_mode == "mlp":
            self.classifier = get_classifier(config.classifier_checkpoint)
            install_render_hook()

    @staticmethod
    async def _error(send: Any, message: str) -> None:
        body = json.dumps({"error": {"message": message, "type": "invalid_request_error",
                                     "code": "flexkv_metadata_error"}}, separators=(",", ":")).encode()
        await send({"type": "http.response.start", "status": 400,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if not self.enabled or scope.get("type") != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if path not in {"/v1/chat/completions", "/v1/completions"}:
            if path.startswith("/v1/") or path == "/generate":
                await self._error(send, "This inference endpoint does not support the configured FlexKV metadata mode.")
            else:
                await self.app(scope, receive, send)
            return
        if self.config.classifier_mode == "mlp" and path != "/v1/chat/completions":
            await self._error(send, "MLP mode requires chat message structure; token-only completions require explicit-label mode.")
            return
        chunks = []
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            if event["type"] != "http.request":
                await self._error(send, "Invalid HTTP request body transport.")
                return
            chunks.append(event.get("body", b""))
            if not event.get("more_body", False):
                break
        body = b"".join(chunks)
        try:
            payload = json.loads(body, parse_constant=_reject_json_constant)
            if not isinstance(payload, dict):
                raise RequestMetadataError("The request body must be a JSON object.")
            existing = payload.get("vllm_xargs")
            tracking = None
            if self.config.classifier_mode == "labels":
                metadata = metadata_from_extra_args(existing, regions=self.config.regions)
                if metadata.label_source != "explicit":
                    raise RequestMetadataError("Explicit-label mode requires label_source=explicit.")
                existing = dict(existing)
            else:
                existing = {} if existing is None else existing
                if (not isinstance(existing, dict)
                        or any(not isinstance(k, str) for k in existing)):
                    raise RequestMetadataError("vllm_xargs must be a mapping with string keys.")
                reserved = {k for k in existing if k.startswith("flexkv_")}
                if reserved - {"flexkv_client_request_id"}:
                    raise RequestMetadataError("Online classification forbids client-supplied FlexKV decision metadata.")
                tracking = existing.get("flexkv_client_request_id")
                if "flexkv_client_request_id" in existing and (not isinstance(tracking, str)
                        or re.fullmatch(r"fc_[0-9a-f]{32}", tracking) is None):
                    raise RequestMetadataError("Online client request ID must be an opaque fc_ digest.")
                existing = {k: v for k, v in existing.items() if k != "flexkv_client_request_id"}
        except (ValueError, TypeError) as exc:
            await self._error(send, str(exc))
            return
        new_scope = dict(scope)
        new_scope["headers"] = [(k, v) for k, v in scope.get("headers", [])
                                if k.lower() not in (b"content-length", b"transfer-encoding")]
        new_scope["headers"].append((b"content-length", str(len(body)).encode()))
        replayed = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        token = REQUEST_CONTEXT.set(FrontendContext(
            payload, self.config, self.classifier, existing, tracking))
        try:
            await self.app(new_scope, replay_receive, send)
        finally:
            REQUEST_CONTEXT.reset(token)
