"""UniCache consumes the same current-input MLP prediction, never source truth."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")]
from flexkv_vllm.classifier import DEFAULT_CHECKPOINT, get_classifier
from flexkv_vllm.config import FlexKVConfig
from flexkv_vllm.frontend_reuse import REQUEST_CONTEXT
from flexkv_vllm.middleware import FlexKVMetadataMiddleware
from flexkv_vllm.request_metadata import metadata_to_extra_args, prepare_metadata
from flexkv_vllm.scheduler import NativeCacheBridge
from native_support import native_api, make_manager, make_request, allocate_prefill

CHECKPOINT = DEFAULT_CHECKPOINT


def process(body):
    captured, responses = {}, []
    config = FlexKVConfig(mode="unicache", eviction_policy="unicache",
        history_enabled=False, classifier_mode="mlp", classifier_checkpoint=str(CHECKPOINT))
    async def app(scope, receive, send):
        event = await receive()
        payload = json.loads(event["body"])
        ctx = REQUEST_CONTEXT.get()
        assert ctx is not None
        started = time.perf_counter()
        meta = prepare_metadata(ctx.body, classifier=ctx.classifier, regions=config.regions)
        meta = replace(meta, classification_elapsed_ms=(time.perf_counter() - started) * 1000)
        extra = metadata_to_extra_args(meta, ctx.existing_xargs, regions=config.regions)
        if ctx.tracking is not None:
            extra["flexkv_client_request_id"] = ctx.tracking
        if config.mode == "unicache":
            extra["flexkv_unicache_type"] = (
                "multi_turn_agentic" if meta.region == "agent" else "multi_turn_text")
        payload["vllm_xargs"] = extra
        captured.update(payload)
    sent = False
    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
    async def send(event):
        responses.append(event)
    middleware = FlexKVMetadataMiddleware(app, config)
    asyncio.run(middleware({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}, receive, send))
    return captured, responses, config


@pytest.mark.parametrize("tools", [False, True])
def test_predicted_task_mapping_roundtrips_to_real_native_policy(tools):
    body = {"messages": [{"role": "user", "content": "Please answer using the context."}],
            "vllm_xargs": {"flexkv_client_request_id": "fc_" + "a" * 32,
                           "client_session_id": "fc_s_" + "b" * 32, "client_turn": 0}}
    if tools:
        body["tools"] = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    processed, errors, config = process(body)
    assert not errors
    expected_region = get_classifier(CHECKPOINT).classify(body)
    expected_task = "multi_turn_agentic" if expected_region == "agent" else "multi_turn_text"
    assert processed["messages"] == body["messages"]
    assert processed.get("tools") == body.get("tools")
    extra = processed["vllm_xargs"]
    assert extra["flexkv_region"] == expected_region
    assert extra["flexkv_unicache_type"] == expected_task
    assert extra["flexkv_label_source"] == "classifier"
    assert extra["flexkv_client_request_id"] == body["vllm_xargs"]["flexkv_client_request_id"]
    api = native_api()
    manager = make_manager(api, num_blocks=17)
    bridge = NativeCacheBridge(manager, config)
    request = make_request(api, "predicted-" + str(tools), range(64), metadata=extra)
    allocate_prefill(manager, request)
    assert bridge.feedback is bridge.policy
    assert bridge.controller is None and bridge.history is None
    assert bridge.policy.hit_tracker.step_track == 0
    bridge.publish_unicache_hits([request.request_id])
    assert bridge.policy.hit_tracker.step_track == 1
    assert bridge.states[request.request_id].unicache_type == expected_task
    bridge.note_scheduled([request.request_id], now=100.)
    manager.free(request)
    bridge.forget_request(request.request_id)
    assert bridge.page_metadata  # Author policy path retains original metadata.
    bridge.snapshot(verify=True)
    assert not api.torch.cuda.is_initialized()


def test_client_cannot_supply_oracle_task_or_region():
    body = {"messages": [{"role": "user", "content": "hello"}],
            "vllm_xargs": {"flexkv_unicache_type": "multi_turn_agentic"}}
    processed, errors, _ = process(body)
    assert not processed
    assert errors[0]["status"] == 400
