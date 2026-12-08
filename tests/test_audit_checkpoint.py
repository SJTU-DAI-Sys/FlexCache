"""Native physical census must be durable before process teardown starts."""
import json

from native_support import allocate_prefill, make_manager, make_request, native_api


def test_last_request_completion_flushes_verified_native_census(tmp_path):
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.request_metadata import metadata_to_extra_args, prepare_metadata
    from flexkv_vllm.scheduler import NativeCacheBridge

    api = native_api()
    manager = make_manager(api, num_blocks=17)
    audit = tmp_path / "native_audit.jsonl"
    bridge = NativeCacheBridge(manager, FlexKVConfig(mode="fixed", audit_path=str(audit)))
    first = make_request(api, "audit-first", range(32), metadata=metadata_to_extra_args(prepare_metadata(label="agent")))
    second = make_request(api, "audit-second", range(100,132), metadata=metadata_to_extra_args(prepare_metadata(label="request")))
    bridge.register_request(first)
    bridge.register_request(second)
    try:
        for request in (first, second):
            allocate_prefill(manager, request)
            # A CPU metadata fixture explicitly supplies a consumed worker result.
            bridge.confirm_processed(request, request.num_prompt_tokens)
            manager.free(request)
            bridge.forget_request(request.request_id)
        # Read while the bridge is still open: shutdown/atexit is not involved.
        events = [json.loads(line) for line in audit.read_text().splitlines()]
        finished = [row for row in events if row["event"] == "request_finished_checkpoint"]
        assert len(finished) == 2
        assert finished[0]["snapshot"]["live_request_states"] == 1
        assert finished[0]["snapshot"]["physical"]["census_verified"] is False
        final = finished[-1]["snapshot"]
        assert final["live_request_states"] == 0
        assert final["physical"]["census_verified"] is True
        assert final["physical"]["active_by_region"] == {"agent":0, "request":0}
        assert final["physical"]["occupied_blocks"] == 4
        assert final["physical"]["free_hashless_blocks"] == 12
    finally:
        bridge.close()
