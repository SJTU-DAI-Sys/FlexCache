from native_support import allocate_prefill, make_manager, native_api


def _request(api, request_id, tokens, label="agent"):
    from flexkv_vllm.request_metadata import metadata_to_extra_args, prepare_metadata
    metadata = metadata_to_extra_args(prepare_metadata(label=label))
    return api.Request(request_id=request_id, prompt_token_ids=list(tokens),
        sampling_params=api.SamplingParams(max_tokens=4, extra_args=metadata),
        pooling_params=None,
        block_hasher=api.get_request_block_hasher(16, api.sha256_cbor))


def test_only_lookup_hashes_still_native_valid_after_gpu_completion_enter_evidence():
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge

    api = native_api()
    manager = make_manager(api, num_blocks=17)
    config = FlexKVConfig(mode="efficiency_partition",
        capacity_feedback="confirmed_efficiency", history_enabled=False)
    bridge = NativeCacheBridge(manager, config)
    tokens = range(64)

    first = _request(api, "seed", tokens)
    _blocks, first_hit = allocate_prefill(manager, first)
    assert first_hit == 0
    assert bridge.confirm_processed(first, 64)
    manager.free(first)
    bridge.forget_request(first.request_id)

    repeated = _request(api, "repeat", tokens)
    _blocks, hit = allocate_prefill(manager, repeated)
    assert hit == 48
    state = bridge.states[repeated.request_id]
    assert state.feedback_observation_tick == 2
    assert len(state.first_hit_hashes) == 3
    assert bridge.confirm_processed(repeated, 64)
    snapshot = bridge.controller.snapshot()
    assert snapshot["feedback"]["confirmed_saved_tokens"]["agent"] == 48
    assert snapshot["counters"]["committed_prefills"] == 2
    manager.free(repeated)
    bridge.forget_request(repeated.request_id)


def test_deepseek_full_prefix_is_confirmed_despite_suffix_only_state_groups():
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge
    from flexkv_vllm.request_metadata import metadata_to_extra_args, prepare_metadata
    from native_support import make_request, packed_deepseek_geometry

    api = native_api()
    manager, _worker, _scheduler = packed_deepseek_geometry(
        api, num_blocks=513, max_model_len=8192, production_spans=True)
    config = FlexKVConfig(mode="efficiency_partition",
        capacity_feedback="confirmed_efficiency", history_enabled=False)
    bridge = NativeCacheBridge(manager, config)
    metadata = metadata_to_extra_args(prepare_metadata(label="agent"))
    tokens = list(range(1024))

    seed = make_request(api, "packed-seed", tokens, hash_block_size=4,
                        metadata=metadata)
    cached, hit = bridge.get_computed_blocks(seed)[:2]
    assert hit == 0
    manager.allocate_slots(seed, num_new_tokens=seed.num_prompt_tokens-hit,
        num_new_computed_tokens=hit, new_computed_blocks=cached)
    seed.num_computed_tokens = seed.num_prompt_tokens
    assert bridge.confirm_processed(seed, seed.num_prompt_tokens)
    manager.free(seed)
    bridge.forget_request(seed.request_id)

    repeated = make_request(api, "packed-repeat", tokens+[3000, 3001, 3002, 3003],
                            hash_block_size=4, metadata=metadata)
    cached, hit = bridge.get_computed_blocks(repeated)[:2]
    assert hit == 1024
    state = bridge.states[repeated.request_id]
    assert {group_id for group_id, *_ in state.first_hit_hashes} == {0, 1, 2, 3}
    # Sliding and compressor state groups only expose suffix boundaries.
    assert min(end for group_id, _, _, end in state.first_hit_hashes if group_id == 1) > 0
    manager.allocate_slots(repeated,
        num_new_tokens=repeated.num_prompt_tokens-hit,
        num_new_computed_tokens=hit, new_computed_blocks=cached)
    repeated.num_computed_tokens = repeated.num_prompt_tokens
    assert bridge.confirm_processed(repeated, repeated.num_prompt_tokens)
    assert state.confirmed_reusable_tokens == 1024
    manager.free(repeated)
    bridge.forget_request(repeated.request_id)
