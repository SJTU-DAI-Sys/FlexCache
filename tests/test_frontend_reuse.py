"""CPU correctness of the real serving hook, transport and request isolation.

Native render outputs are fixtures here; full workload native-render equivalence
is verified independently. No model/GPU is constructed by this test suite.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from flexkv_vllm.classifier import DEFAULT_CHECKPOINT, _feature_extractor, get_classifier
from flexkv_vllm.frontend_reuse import REQUEST_CONTEXT, install_render_hook
from flexkv_vllm.middleware import FlexKVMetadataMiddleware
from flexkv_vllm.request_metadata import (
    FIELDS, RequestMetadataError, metadata_from_extra_args, metadata_to_extra_args,
    prepare_metadata, prepare_metadata_from_preprocessed,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.serve.engine.protocol import ErrorResponse


def config(mode="mlp", cache_mode="fixed"):
    return SimpleNamespace(mode=cache_mode, observe_lru=False, classifier_mode=mode,
                           classifier_checkpoint=DEFAULT_CHECKPOINT, regions=("agent", "request"))


def body(i=0):
    return {"model": "test", "messages": [
        {"role": "system", "content": "system " * (i+1)},
        {"role": "user", "content": "hello " * (i+2)}],
        "chat_template_kwargs": {"thinking": False},
        "vllm_xargs": {"flexkv_client_request_id": f"fc_{i:032x}", "user_custom": i}}


def fixture_for(payload):
    _, renderer = _feature_extractor()
    text, _ = renderer.render(payload, "chat")
    ids = renderer.tokenizer.encode(text, add_special_tokens=False).ids
    return {"type": "token", "prompt": text, "prompt_token_ids": ids}


def serving_for(outputs):
    """Use the real render_chat_request, prompt extraction and sampling API."""
    serving = object.__new__(OpenAIServingChat)
    serving.model_config = SimpleNamespace(is_encoder_decoder=False)
    serving.engine_client = SimpleNamespace(errored=False, check_admission=lambda n: None)
    async def check_model(request):
        return None
    async def render_chat(request):
        await asyncio.sleep(0)  # interleave tasks at the real native-await boundary
        return [], [outputs[request.vllm_xargs["flexkv_client_request_id"]]]
    serving._check_model = check_model
    serving.online_renderer = SimpleNamespace(render_chat=render_chat)
    return serving


async def call_middleware(middleware, raw, *, disconnect=False, path="/v1/chat/completions"):
    events = []
    if disconnect:
        incoming = [{"type": "http.request", "body": raw[:3], "more_body": True},
                    {"type": "http.disconnect"}]
    else:
        split = len(raw)//2
        incoming = [{"type": "http.request", "body": raw[:split], "more_body": True},
                    {"type": "http.request", "body": raw[split:], "more_body": False},
                    {"type": "http.disconnect"}]
    async def receive():
        return incoming.pop(0)
    async def send(event):
        events.append(event)
    await middleware({"type": "http", "method": "POST", "path": path,
                      "headers": [(b"transfer-encoding", b"chunked")]}, receive, send)
    return events


def test_real_serving_hook_sampling_args_and_concurrent_isolation(monkeypatch):
    payloads = [body(i) for i in range(16)]
    outputs = {p["vllm_xargs"]["flexkv_client_request_id"]: fixture_for(p) for p in payloads}
    classifier = get_classifier()
    expected = {p["vllm_xargs"]["flexkv_client_request_id"]: prepare_metadata(p, classifier=classifier)
                for p in payloads}
    serving = serving_for(outputs)
    observed = {}
    async def app(scope, receive, send):
        event = await receive()
        raw = event["body"]
        request = ChatCompletionRequest.model_validate_json(raw)
        tracking = request.vllm_xargs["flexkv_client_request_id"]
        before = REQUEST_CONTEXT.get()
        result = await serving.render_chat_request(request)
        assert not isinstance(result, ErrorResponse), result
        assert REQUEST_CONTEXT.get() is before
        assert result[1][0] is outputs[tracking]
        params = request.to_sampling_params(16, {})
        metadata = metadata_from_extra_args(params.extra_args)
        truth = expected[tracking]
        assert metadata.features == truth.features
        assert metadata.probability == truth.probability
        assert metadata.region == truth.region
        assert metadata.checkpoint_sha256 == truth.checkpoint_sha256
        assert metadata.structural_features_ms >= 0
        assert metadata.mlp_inference_ms >= 0
        assert metadata.classification_elapsed_ms >= metadata.structural_features_ms + metadata.mlp_inference_ms
        assert params.extra_args["flexkv_client_request_id"] == tracking
        assert params.extra_args["user_custom"] == int(tracking[3:], 16)
        assert (await receive())["type"] == "http.disconnect"
        observed[tracking] = raw
        await send({"type": "http.response.start", "status": 200, "headers": []})
    middleware = FlexKVMetadataMiddleware(app, config())
    first_hook = OpenAIServingChat.render_chat_request
    install_render_hook()
    assert OpenAIServingChat.render_chat_request is first_hook
    _, renderer = _feature_extractor()
    def forbidden(*args, **kwargs):
        raise AssertionError("Duplicate render/tokenize is forbidden")
    monkeypatch.setattr(renderer, "render", forbidden)
    monkeypatch.setattr(renderer, "tokenizer", SimpleNamespace(encode=forbidden))
    raws = [json.dumps(p, ensure_ascii=False, indent=2).encode() for p in payloads]
    async def run():
        results = await asyncio.gather(*(call_middleware(middleware, raw) for raw in raws))
        assert all(x[0]["status"] == 200 for x in results)
        assert REQUEST_CONTEXT.get() is None
    asyncio.run(run())
    assert list(sorted(observed.values())) == sorted(raws)


@pytest.mark.parametrize("forged", sorted(FIELDS | {"flexkv_unknown", "flexkv_unicache_type"}))
def test_forged_decision_or_timing_fields_rejected(forged):
    calls = []
    async def app(*args):
        calls.append(True)
    payload = body()
    payload["vllm_xargs"][forged] = 1
    events = asyncio.run(call_middleware(FlexKVMetadataMiddleware(app, config()), json.dumps(payload).encode()))
    assert events[0]["status"] == 400
    assert not calls
    assert REQUEST_CONTEXT.get() is None


@pytest.mark.parametrize("value", ["session-secret", "fc_abc", "fc_"+"A"*32, 123, None])
def test_nonopaque_tracking_id_rejected(value):
    async def app(*args):
        pytest.fail("invalid ID reached serving")
    payload = body()
    payload["vllm_xargs"]["flexkv_client_request_id"] = value
    events = asyncio.run(call_middleware(FlexKVMetadataMiddleware(app, config()), json.dumps(payload).encode()))
    assert events[0]["status"] == 400


def test_missing_context_and_native_error_fail_closed():
    install_render_hook()
    serving = serving_for({})
    async def run():
        result = await serving.render_chat_request(ChatCompletionRequest.model_validate(body()))
        assert isinstance(result, ErrorResponse)
        assert result.error.code == 400
    asyncio.run(run())


def test_context_reset_on_downstream_exception_and_disconnect():
    async def app(*args):
        assert REQUEST_CONTEXT.get() is not None
        raise RuntimeError("downstream failed")
    middleware = FlexKVMetadataMiddleware(app, config())
    async def run():
        with pytest.raises(RuntimeError, match="downstream failed"):
            await call_middleware(middleware, json.dumps(body()).encode())
        assert REQUEST_CONTEXT.get() is None
        assert await call_middleware(middleware, json.dumps(body()).encode(), disconnect=True) == []
        assert REQUEST_CONTEXT.get() is None
    asyncio.run(run())


def test_explicit_label_bytes_and_fields_unchanged():
    payload = body()
    payload["vllm_xargs"] = metadata_to_extra_args(prepare_metadata(label="agent"))
    raw = json.dumps(payload, indent=3).encode()
    async def app(scope, receive, send):
        assert (await receive())["body"] == raw
        assert REQUEST_CONTEXT.get().config.classifier_mode == "labels"
        await send({"type": "http.response.start", "status": 200, "headers": []})
    result = asyncio.run(call_middleware(FlexKVMetadataMiddleware(app, config("labels")), raw))
    assert result[0]["status"] == 200
    assert REQUEST_CONTEXT.get() is None


def test_lru_disabled_does_not_consume_or_require_body():
    async def app(scope, receive, send):
        assert REQUEST_CONTEXT.get() is None
        assert (await receive())["body"] == b"not json"
        await send({"type": "http.response.start", "status": 200, "headers": []})
    incoming = [{"type": "http.request", "body": b"not json", "more_body": False}]
    async def receive():
        return incoming.pop(0)
    async def send(event):
        assert event["status"] == 200
    asyncio.run(FlexKVMetadataMiddleware(app, config(cache_mode="lru"))(
        {"type": "http", "method": "POST", "path": "/v1/chat/completions"}, receive, send))


@pytest.mark.parametrize("field", ["classification_elapsed_ms", "structural_features_ms", "mlp_inference_ms"])
@pytest.mark.parametrize("invalid", [-1.0, float("nan"), float("inf"), True, "bad"])
def test_invalid_timings_rejected(field, invalid):
    payload = body()
    output = fixture_for(payload)
    metadata = prepare_metadata_from_preprocessed(payload, output["prompt"], output["prompt_token_ids"], classifier=get_classifier())
    with pytest.raises(RequestMetadataError):
        metadata_to_extra_args(replace(metadata, **{field: invalid}))


def test_truncated_native_prompt_rejected():
    payload = body()
    payload["truncate_prompt_tokens"] = 10
    with pytest.raises(RequestMetadataError, match="untruncated"):
        prepare_metadata_from_preprocessed(payload, "prompt", [1], classifier=get_classifier())


@pytest.mark.parametrize("override", [
    {"add_generation_prompt": False}, {"continue_final_message": True},
    {"add_special_tokens": True}, {"chat_template": "custom"},
    {"chat_template_kwargs": {"enable_thinking": True}},
    {"chat_template_kwargs": {"drop_thinking": False}},
    {"chat_template_kwargs": {"reasoning_effort": "high"}},
    {"chat_template_kwargs": {"custom": True}},
])
def test_unverified_prompt_controls_rejected(override):
    payload = body()
    payload.update(override)
    with pytest.raises(RequestMetadataError):
        prepare_metadata_from_preprocessed(payload, "prompt", [1], classifier=get_classifier())


def test_native_validation_error_propagates_without_classification():
    serving = serving_for({})
    native_error = serving.create_error_response("native validation error")
    async def check_model(request):
        return native_error
    serving._check_model = check_model
    async def app(scope, receive, send):
        request = ChatCompletionRequest.model_validate_json((await receive())["body"])
        result = await serving.render_chat_request(request)
        assert result is native_error
        assert not REQUEST_CONTEXT.get().classified
        assert "flexkv_features" not in request.vllm_xargs
    asyncio.run(call_middleware(FlexKVMetadataMiddleware(app, config()), json.dumps(body()).encode()))
    assert REQUEST_CONTEXT.get() is None


def test_context_reset_on_cancellation():
    async def app(*args):
        assert REQUEST_CONTEXT.get() is not None
        raise asyncio.CancelledError()
    async def run():
        with pytest.raises(asyncio.CancelledError):
            await call_middleware(FlexKVMetadataMiddleware(app, config()), json.dumps(body()).encode())
        assert REQUEST_CONTEXT.get() is None
    asyncio.run(run())


@pytest.mark.parametrize("case", ["single_tool", "synthetic_special_tokens", "unverified_tool_order_counterexample"])
def test_real_native_renderer_tool_key_order_and_special_token_text(monkeypatch, case):
    """Exercise actual CPU rendering through the installed hook to sampling.

    Tool property order can change native text/IDs while counts remain equal;
    the frozen classifier requires exact feature/probability equality, not a
    false claim that reconstructed token sequences always equal native ones.
    """
    import os
    from pathlib import Path
    from flexkv_vllm.launch import DEFAULT_MODEL
    from vllm.config import ModelConfig
    from vllm.tokenizers.deepseek_v4 import DeepseekV4Tokenizer
    from vllm.renderers.deepseek_v4 import DeepseekV4Renderer
    from vllm.renderers.online_renderer import OnlineRenderer
    model_path = os.environ.get("FLEXKV_TEST_MODEL", DEFAULT_MODEL)
    if not Path(model_path).is_dir():
        pytest.skip("Set FLEXKV_TEST_MODEL to a local DeepSeek-V4-Flash directory for native renderer parity tests")
    model_config = ModelConfig(model=model_path, tokenizer=model_path,
        tokenizer_mode="deepseek_v4", trust_remote_code=True, max_model_len=131072)
    renderer_config = SimpleNamespace(model_config=model_config,
        parallel_config=SimpleNamespace(_api_process_rank=0, _api_process_count=1))
    tokenizer = DeepseekV4Tokenizer.from_pretrained(model_path, local_files_only=True)
    renderer = DeepseekV4Renderer(renderer_config, tokenizer)
    native = OnlineRenderer(model_config, renderer, request_logger=None,
        chat_template=None, chat_template_content_format="string", enable_auto_tools=True,
        tool_parser="deepseek_v4", reasoning_parser="deepseek_v4")
    serving = serving_for({})
    serving.model_config = model_config
    serving.online_renderer = native
    if case == "single_tool":
        fixture = Path(__file__).parent / "fixtures/frontend_single_tool.json"
        payload = json.loads(fixture.read_text(encoding="utf-8"))
        payload["vllm_xargs"] = {"flexkv_client_request_id": "fc_"+"a"*32}
    else:
        payload = body(50)
        payload["messages"][-1]["content"] += "literal <｜begin▁of▁sentence｜> and <｜end▁of▁sentence｜> 你好"
        function = {"description": "Look up a city", "name": "lookup_city", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"]}}
        if case == "unverified_tool_order_counterexample":
            function = dict(reversed(list(function.items())))
        payload["tools"] = [{"type": "function", "function": function}]
    payloads = [payload]
    classifier = get_classifier()
    expected = {p["vllm_xargs"]["flexkv_client_request_id"]: prepare_metadata(p, classifier=classifier)
                for p in payloads}
    async def app(scope, receive, send):
        request = ChatCompletionRequest.model_validate_json((await receive())["body"])
        tracking = request.vllm_xargs["flexkv_client_request_id"]
        result = await serving.render_chat_request(request)
        assert not isinstance(result, ErrorResponse), result
        metadata = metadata_from_extra_args(request.to_sampling_params(16, {}).extra_args)
        truth = expected[tracking]
        engine_input = result[1][0]
        native_features = (*truth.features[:6], float(len(engine_input["prompt_token_ids"])),
                           float(len(engine_input["prompt"])))
        assert metadata.features == native_features
        assert metadata.probability == classifier.probability_from_features(native_features)
        if case == "unverified_tool_order_counterexample":
            # Deliberately outside the frozen workload: preserve this real
            # counterexample, never relax equality or claim universal parity.
            assert metadata.features[6] + 1 == truth.features[6]
            assert metadata.features[7] == truth.features[7]
        else:
            assert metadata.features == truth.features
            assert metadata.probability == truth.probability
            assert metadata.region == truth.region
        await send({"type": "http.response.start", "status": 200, "headers": []})
    middleware = FlexKVMetadataMiddleware(app, config())
    _, old_renderer = _feature_extractor()
    def forbidden(*args, **kwargs):
        raise AssertionError("Classifier must not render/tokenize")
    monkeypatch.setattr(old_renderer, "render", forbidden)
    monkeypatch.setattr(old_renderer, "tokenizer", SimpleNamespace(encode=forbidden))
    async def run():
        for payload in payloads:
            assert (await call_middleware(middleware, json.dumps(payload).encode()))[0]["status"] == 200
    try:
        asyncio.run(run())
    finally:
        renderer._executor.shutdown(wait=True)
    import torch
    assert not torch.cuda.is_initialized()
