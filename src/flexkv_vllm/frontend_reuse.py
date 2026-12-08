"""Process-local native render hook; no installed vLLM source is changed.

The HTTP middleware owns a context for each request. Native rendering runs once,
then this hook attaches validated classifier metadata before sampling parameters
and engine admission. No raw body is transported to the engine or scheduler.

Equivalence is scoped to the independently verified frozen experiment inputs
and serving configuration. Arbitrary requests are not claimed equivalent to
training canonicalization (tool dictionary order can change token counts).
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import Any

from .request_metadata import (RequestMetadataError, metadata_to_extra_args,
                               prepare_metadata_from_preprocessed)


@dataclass
class FrontendContext:
    body: dict[str, Any]
    config: Any
    classifier: Any
    existing_xargs: dict[str, Any]
    tracking: str | None
    classified: bool = False


REQUEST_CONTEXT: ContextVar[FrontendContext | None] = ContextVar(
    "flexkv_frontend_reuse_context", default=None)


def install_render_hook() -> None:
    """Install once in this API process, using request-local configuration."""
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse

    original = OpenAIServingChat.render_chat_request
    if getattr(original, "_flexkv_native_feature_reuse", False):
        return

    @wraps(original)
    async def render_with_metadata(self, request):
        context = REQUEST_CONTEXT.get()
        if context is None:
            return self.create_error_response(
                "FlexKV native feature reuse requires its HTTP middleware context.")
        if context.classified:
            return self.create_error_response("FlexKV request was already classified.")
        result = await original(self, request)
        if isinstance(result, ErrorResponse):
            return result
        if context.config.classifier_mode != "mlp":
            return result
        try:
            _, engine_inputs = result
            if len(engine_inputs) != 1 or engine_inputs[0].get("type") != "token":
                raise RequestMetadataError("Native classifier reuse requires one text-token prompt.")
            components = self._extract_prompt_components(engine_inputs[0])
            metadata = prepare_metadata_from_preprocessed(
                context.body, components.text, components.token_ids,
                regions=context.config.regions, classifier=context.classifier)
            extra = metadata_to_extra_args(
                metadata, context.existing_xargs, regions=context.config.regions)
            if context.tracking is not None:
                extra["flexkv_client_request_id"] = context.tracking
            if context.config.mode == "unicache":
                extra["flexkv_unicache_type"] = (
                    "multi_turn_agentic" if metadata.region == "agent" else "multi_turn_text")
            request.vllm_xargs = extra
            context.classified = True
        except (ValueError, TypeError) as exc:
            return self.create_error_response(str(exc))
        return result

    render_with_metadata._flexkv_native_feature_reuse = True
    OpenAIServingChat.render_chat_request = render_with_metadata
