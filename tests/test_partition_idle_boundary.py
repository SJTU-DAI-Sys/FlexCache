"""Real vLLM cache metadata regressions; these do not run GPU inference.

The feedback formula and its max-transfer setting are left unchanged. Distinct
prompts produce zero reuse evidence, holding the declared initial quotas so
these tests isolate donor selection rather than feedback quality.
"""
from __future__ import annotations

import pytest

from native_support import (
    allocate_prefill,
    assert_native_conservation,
    make_manager,
    make_request,
    native_api,
    packed_deepseek_geometry,
    queue_blocks,
)


@pytest.fixture
def api():
    return native_api()


def _config(*, initial_agent_ratio=0.8):
    from flexkv_vllm.config import FlexKVConfig

    return FlexKVConfig(
        mode="efficiency_partition",
        eviction_policy="lru",
        history_enabled=False,
        classifier_mode="labels",
        capacity_feedback="confirmed_efficiency",
        capacity_initial_agent_ratio=initial_agent_ratio,
        capacity_adjustment_enabled=True,
        floor_total=0.0,
        max_transfer=0.1,
        idle_lending=True,
    )


def _bridge(api, *, num_blocks=11, initial_agent_ratio=0.8):
    from flexkv_vllm.scheduler import NativeCacheBridge

    manager = make_manager(api, num_blocks=num_blocks)
    return manager, NativeCacheBridge(
        manager, _config(initial_agent_ratio=initial_agent_ratio))


def _request(api, rid, start, pages, region, *, hash_size=16):
    from flexkv_vllm.request_metadata import metadata_to_extra_args, prepare_metadata

    return make_request(
        api, rid, range(start, start + pages * 16), label=region,
        hash_block_size=hash_size,
        metadata=metadata_to_extra_args(prepare_metadata(label=region)))


def _complete_and_free(manager, bridge, request):
    blocks, hit = allocate_prefill(manager, request)
    assert hit == 0
    assert bridge.confirm_processed(request, request.num_prompt_tokens)
    manager.free(request)
    bridge.forget_request(request.request_id)
    assert_native_conservation(manager)
    return blocks


def _ids(blocks):
    return {block.block_id for group in blocks.blocks for block in group
            if not block.is_null}


@pytest.mark.parametrize("incoming_region", ["agent", "request"])
def test_idle_peer_at_quota_is_protected_when_own_lru_exists(api, incoming_region):
    manager, bridge = _bridge(api)
    quotas = {"agent": 8, "request": 2}
    other = "request" if incoming_region == "agent" else "agent"
    peer = _request(api, "older-idle-peer", 1000, quotas[other], other)
    peer_pages = _complete_and_free(manager, bridge, peer)
    own = _request(api, "newer-own-cache", 2000, quotas[incoming_region], incoming_region)
    own_pages = _complete_and_free(manager, bridge, own)
    before_order = queue_blocks(manager.block_pool)
    assert before_order[0].block_id in _ids(peer_pages)
    expected = next(block.block_id for block in before_order
                    if block.block_id in _ids(own_pages))
    peer_hashes = {bid: manager.block_pool.blocks[bid].block_hash
                   for bid in _ids(peer_pages)}

    incoming = _request(api, "incoming", 3000, 1, incoming_region)
    allocated, hit = allocate_prefill(manager, incoming)
    assert hit == 0 and _ids(allocated) == {expected}
    assert bridge.controller.activity == {incoming_region: 1, other: 0}
    assert bridge.controller.last_tier == "local_lru"
    assert bridge.used_by_region == quotas
    assert all(manager.block_pool.blocks[bid].block_hash == old_hash
               for bid, old_hash in peer_hashes.items())
    assert bridge.counters.get(f"reclaimed_{other}_by_{incoming_region}", 0) == 0
    assert bridge.counters.get("active_pressure_borrow_pages", 0) == 0
    assert_native_conservation(manager)


def test_return_is_a_quantity_and_uses_peer_native_lru_not_borrowed_page_tags(api):
    manager, bridge = _bridge(api)
    # These two ordinary pages initially fit their target. The next two use
    # otherwise free capacity. Repayment must evict the older first pair,
    # although they were not the pages inserted beyond the ordinary target.
    old = _request(api, "ordinary-original-quota", 4000, 2, "request")
    old_pages = _complete_and_free(manager, bridge, old)
    recent = _request(api, "ordinary-extra-capacity", 5000, 2, "request")
    recent_pages = _complete_and_free(manager, bridge, recent)
    agent = _request(api, "agent-six", 6000, 6, "agent")
    agent_pages = _complete_and_free(manager, bridge, agent)
    assert bridge.used_by_region == {"agent": 6, "request": 4}
    order = [block.block_id for block in queue_blocks(manager.block_pool)]
    ordinary_order = [bid for bid in order if bid in _ids(old_pages) | _ids(recent_pages)]
    agent_order = [bid for bid in order if bid in _ids(agent_pages)]
    recent_hashes = {bid: manager.block_pool.blocks[bid].block_hash
                     for bid in _ids(recent_pages)}

    incoming = _request(api, "agent-return-four", 7000, 4, "agent")
    allocated, hit = allocate_prefill(manager, incoming)
    actual = [block.block_id for block in allocated.blocks[0]]
    # Only the two-page excess is repaid; the remaining allocations switch
    # back to Agent's own LRU in this same multi-page native transaction.
    assert hit == 0 and actual == ordinary_order[:2] + agent_order[:2]
    assert set(actual[:2]) == _ids(old_pages)
    assert bridge.used_by_region == {"agent": 8, "request": 2}
    assert bridge.counters["capacity_return_pages"] == 2
    assert all(manager.block_pool.blocks[bid].block_hash == old_hash
               for bid, old_hash in recent_hashes.items())
    assert bridge.controller.snapshot()["counters"].get("ratio_updates", 0) == 0
    assert_native_conservation(manager)


@pytest.mark.parametrize("incoming_region", ["agent", "request"])
def test_hashless_pages_hidden_behind_cached_pages_are_used_first(api, incoming_region):
    manager, bridge = _bridge(api)
    ordinary = _request(api, "ordinary-two", 8000, 2, "request")
    _complete_and_free(manager, bridge, ordinary)
    agent = _request(api, "agent-six", 9000, 6, "agent")
    _complete_and_free(manager, bridge, agent)
    census = assert_native_conservation(manager)
    assert len(census["hashless"]) == 2
    hashes = {bid: manager.block_pool.blocks[bid].block_hash
              for bid in census["cached"]}
    queue = manager.block_pool.free_block_queue
    unused = [block for block in queue_blocks(manager.block_pool)
              if block.block_hash is None]
    for block in unused:
        queue.remove(block)
    queue.append_n(unused)
    assert queue_blocks(manager.block_pool)[0].block_hash is not None
    assert_native_conservation(manager)

    incoming = _request(api, "uses-truly-unused", 10000, 2, incoming_region)
    allocated, hit = allocate_prefill(manager, incoming)
    assert hit == 0 and _ids(allocated) == census["hashless"]
    assert all(manager.block_pool.blocks[bid].block_hash == old_hash
               for bid, old_hash in hashes.items())
    assert not any(value for key, value in bridge.counters.items()
                   if key.startswith("reclaimed_") and "_by_" in key)
    assert bridge.counters.get("active_pressure_borrow_pages", 0) == 0
    assert_native_conservation(manager)


@pytest.mark.parametrize("incoming_region", ["agent", "request"])
def test_full_pool_with_own_all_active_preserves_explicit_progress_exception(api, incoming_region):
    manager, bridge = _bridge(api)
    quotas = {"agent": 8, "request": 2}
    other = "request" if incoming_region == "agent" else "agent"
    own = _request(api, "active-own", 11000, quotas[incoming_region], incoming_region)
    active_pages, hit = allocate_prefill(manager, own)
    assert hit == 0 and bridge.confirm_processed(own, own.num_prompt_tokens)
    active_ids = _ids(active_pages)
    active_hashes = {bid: manager.block_pool.blocks[bid].block_hash for bid in active_ids}
    peer = _request(api, "inactive-peer", 12000, quotas[other], other)
    peer_pages = _complete_and_free(manager, bridge, peer)
    assert bridge.evictable_by_region[incoming_region] == 0

    incoming = _request(api, "requires-progress-exception", 13000, 1, incoming_region)
    allocated, hit = allocate_prefill(manager, incoming)
    assert hit == 0 and _ids(allocated) <= _ids(peer_pages)
    assert not (_ids(allocated) & active_ids)
    assert bridge.counters["active_pressure_borrow_pages"] == 1
    assert bridge.counters["active_pressure_borrow_below_quota_pages"] == 1
    assert all(manager.block_pool.blocks[bid].ref_cnt == 1
               and manager.block_pool.blocks[bid].block_hash == old_hash
               for bid, old_hash in active_hashes.items())
    assert_native_conservation(manager)


@pytest.mark.parametrize("incoming_region", ["agent", "request"])
def test_zero_quota_category_can_start_under_full_pool_pressure(api, incoming_region):
    initial_agent_ratio = 0.0 if incoming_region == "agent" else 1.0
    manager, bridge = _bridge(api, initial_agent_ratio=initial_agent_ratio)
    other = "request" if incoming_region == "agent" else "agent"
    cached = _request(api, "all-capacity-peer", 14000, 10, other)
    cached_pages = _complete_and_free(manager, bridge, cached)
    assert bridge.controller.snapshot()["quotas_blocks"][incoming_region] == 0
    incoming = _request(api, "zero-quota-first-request", 15000, 1, incoming_region)
    allocated, hit = allocate_prefill(manager, incoming)
    assert hit == 0 and _ids(allocated) <= _ids(cached_pages)
    assert bridge.counters["active_pressure_borrow_pages"] == 1
    assert bridge.counters["active_pressure_borrow_below_quota_pages"] == 1
    assert_native_conservation(manager)


def test_v4_native_packed_groups_prefill_free_and_pressure_conserve_physical_pages(api):
    from flexkv_vllm.scheduler import NativeCacheBridge

    manager, worker, native_config = packed_deepseek_geometry(
        api, num_blocks=193, max_model_len=8192, production_spans=True)
    bridge = NativeCacheBridge(manager, _config())
    # The native planner coalesces the five specification families into its
    # actual scheduler groups. Do not manufacture an independent fifth pool.
    layer_names = {name for group in native_config.kv_cache_groups for name in group.layer_names}
    assert {"c4.main", "c128.main", "swa.main", "state4.main", "state128.main"} <= layer_names
    assert len(worker.kv_cache_tensors) > 1
    for index in range(12):
        region = "agent" if index % 3 else "request"
        request = _request(api, f"packed-{index}", 20000 + index * 1000,
                           32, region, hash_size=4)
        cached, hit, _boundary = manager.get_computed_blocks(request)
        assert hit == 0
        # Native sliding/state groups need chunked prefill to release expired
        # intermediate states; allocating all 512 input tokens in one chunk
        # would exceed this deliberately small physical test pool.
        first = manager.allocate_slots(request, 256, new_computed_blocks=cached)
        assert first is not None
        request.num_computed_tokens = 256
        assert not bridge.confirm_processed(request, 256)
        blocks = manager.allocate_slots(request, 256)
        assert blocks is not None and len(blocks.blocks) == len(native_config.kv_cache_groups)
        request.num_computed_tokens = request.num_prompt_tokens
        assert bridge.confirm_processed(request, request.num_prompt_tokens)
        census = assert_native_conservation(manager)
        assert census["active"]
        assert bridge.snapshot()["physical"]["occupied_blocks"] == sum(bridge.used_by_region.values())
        manager.free(request)
        bridge.forget_request(request.request_id)
        final = assert_native_conservation(manager)
        assert not final["active"]
        assert not any(bridge.snapshot()["physical"]["active_by_region"].values())
    assert any(value for key, value in bridge.counters.items()
               if key.startswith("reclaimed_") and "_by_" in key)
    assert sum(bridge.controller.snapshot()["quotas_blocks"].values()) == 192
    assert manager.reset_prefix_cache() is True
    assert bridge.snapshot()["physical"]["occupied_blocks"] == 0
    assert len(assert_native_conservation(manager)["hashless"]) == 192
