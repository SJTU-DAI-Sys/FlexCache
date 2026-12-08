"""Metadata-only tests on genuine vLLM pages; no model or GPU simulation."""
from __future__ import annotations

import random

import pytest

from native_support import (allocate_prefill, assert_native_conservation,
                            make_manager, make_request, native_api,
                            packed_deepseek_geometry, queue_blocks)
from tlru_vllm.bridge import NativeTLRUBridge
from tlru_vllm.upstream import build_author_pool, queue_blocks as author_queue


@pytest.fixture
def api():
    return native_api()


def author_ids(bridge, name):
    return [b.block_id for b in author_queue(getattr(bridge.author, name))]


def test_author_safe_decision_changes_real_native_allocator(api):
    manager = make_manager(api, num_blocks=17)
    bridge = NativeTLRUBridge(manager)
    request = make_request(api, "first", range(64))
    blocks, hit = allocate_prefill(manager, request)
    ids = [b.block_id for b in blocks.blocks[0]]
    assert hit == 0
    manager.free(request)
    # Fixed published xi=4096 makes this short request entirely TEL-safe.
    assert author_ids(bridge, "tel_safe_queue") == ids[::-1]
    # The author's safe-first rule also precedes never-used normal pages.
    incoming = make_request(api, "second", range(1000, 1016))
    actual, _ = allocate_prefill(manager, incoming)
    assert actual.blocks[0][0].block_id == ids[-1]
    assert bridge.counters["physical_cached_page_reuses"] == 1
    bridge.assert_consistent()
    assert_native_conservation(manager)


def test_shared_active_pages_are_not_candidates_until_last_native_release(api):
    manager = make_manager(api, num_blocks=17)
    bridge = NativeTLRUBridge(manager)
    first = make_request(api, "shared-1", range(48))
    first_blocks, _ = allocate_prefill(manager, first)
    shared = list(first_blocks.blocks[0])
    second = make_request(api, "shared-2", [*range(48), 990])
    cached, hit, _ = manager.get_computed_blocks(second)
    assert hit == 48
    manager.allocate_slots(second, 1, num_new_computed_tokens=hit,
                           new_computed_blocks=cached)
    manager.free(first)
    assert all(b.ref_cnt == 1 for b in shared)
    assert not ({b.block_id for b in shared} & set(author_ids(bridge, "tel_safe_queue")))
    assert not ({b.block_id for b in shared} & set(author_ids(bridge, "free_block_queue")))
    manager.free(second)
    assert all(b.ref_cnt == 0 for b in shared)
    bridge.assert_consistent()
    assert_native_conservation(manager)


def test_sparse_native_block_table_preserves_original_tel_boundary(api):
    manager = make_manager(api, num_blocks=17, block_sizes=(1024,), max_model_len=8192)
    bridge = NativeTLRUBridge(manager)
    actual = manager.block_pool.get_new_blocks(3)
    null = manager.block_pool.null_block
    group = manager.coordinator.single_type_managers[0]
    group.req_to_blocks["sparse"] = [actual[0], null, actual[1], null, actual[2], null]
    group.free("sparse")
    # H=6, ceil(4096/1024)=4, ceil(200/1024)=1 => B=3.
    # Only real position 4 is safe; missing slots must not become positions.
    assert author_ids(bridge, "tel_safe_queue") == [actual[2].block_id]
    assert author_ids(bridge, "free_block_queue")[-2:] == [actual[1].block_id, actual[0].block_id]
    assert manager.block_pool.get_new_blocks(1)[0] is actual[2]
    bridge.assert_consistent()


def test_native_hybrid_groups_use_actual_token_spans_and_one_physical_pool(api):
    manager = make_manager(api, num_blocks=17, block_sizes=(256, 1024), max_model_len=4096)
    bridge = NativeTLRUBridge(manager)
    assert [(p["xi_blocks"], p["qhat_blocks"]) for p in bridge.group_parameters] == [(16, 1), (4, 1)]
    req = make_request(api, "hybrid", range(2048), hash_block_size=256)
    blocks, hit = allocate_prefill(manager, req)
    assert hit == 0
    ids = [b.block_id for group in blocks.blocks for b in group]
    assert len(ids) == len(set(ids)) == 10
    manager.free(req)
    assert bridge.snapshot()["free_physical_pages"] == 16
    bridge.assert_consistent()


def test_native_touch_removes_tel_safe_hit_from_the_correct_author_queue(api):
    manager = make_manager(api, num_blocks=13)
    bridge = NativeTLRUBridge(manager)
    request = make_request(api, "released", range(48))
    blocks, _ = allocate_prefill(manager, request)
    manager.free(request)
    followup = make_request(api, "hit", [*range(48), 500])
    cached, hit, _ = manager.get_computed_blocks(followup)
    assert hit == 48
    manager.allocate_slots(followup, 1, num_new_computed_tokens=hit, new_computed_blocks=cached)
    hit_ids = {b.block_id for b in cached.blocks[0]}
    assert not hit_ids.intersection(author_ids(bridge, "tel_safe_queue"))
    assert all(manager.block_pool.blocks[bid].ref_cnt > 0 for bid in hit_ids)
    bridge.assert_consistent()


def test_native_hash_removal_clears_all_group_aliases_of_one_physical_page(api):
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
    manager = make_manager(api, num_blocks=9)
    bridge = NativeTLRUBridge(manager)
    req = make_request(api, "alias", range(16))
    blocks, _ = allocate_prefill(manager, req)
    block = blocks.blocks[0][0]
    pool = manager.block_pool
    alias = make_block_hash_with_group_id(req.block_hashes[0], 7)
    pool._insert_block_hash(alias, block, 16)
    # The native side map stores extra aliases; the primary remains on block.
    primary = block.block_hash
    assert len(pool.cached_block_hashes_by_block[block.block_id]) == 1
    manager.free(req)
    got = pool.get_new_blocks(1)[0]
    assert got is block
    assert block.block_hash is None
    assert block.block_id not in pool.cached_block_hashes_by_block
    assert pool.cached_block_hash_to_block.get_one_block(alias) is None
    assert pool.cached_block_hash_to_block.get_one_block(primary) is None
    assert bridge.counters["physical_cached_page_reuses"] == 1
    bridge.assert_consistent()


def test_1000_lifecycle_operations_match_unchanged_author_pool(api):
    manager = make_manager(api, num_blocks=65, block_sizes=(256,))
    bridge = NativeTLRUBridge(manager)
    reference = build_author_pool(num_gpu_blocks=65, tlru_xi_blocks=16, tlru_qhat_blocks=1)
    rng = random.Random(1803)
    pending = []
    native = manager.block_pool
    group = manager.coordinator.single_type_managers[0]
    for index in range(1000):
        if pending and (reference.get_num_free_blocks() < 10 or rng.random() < .50):
            request_id, original_blocks = pending.pop(rng.randrange(len(pending)))
            group.free(request_id)
            reference.free_blocks_tlru(reversed(original_blocks), len(original_blocks))
        elif reference.get_num_free_blocks():
            count = rng.randint(1, min(22, reference.get_num_free_blocks()))
            expected = reference.get_new_blocks(count)
            actual = native.get_new_blocks(count)
            assert [b.block_id for b in actual] == [b.block_id for b in expected]
            request_id = f"life-{index}"
            group.req_to_blocks[request_id] = actual
            pending.append((request_id, expected))
        if pending and rng.random() < .20:
            _, blocks = pending[rng.randrange(len(pending))]
            chosen = blocks[rng.randrange(len(blocks))]
            native.touch([native.blocks[chosen.block_id]])
            reference.touch([chosen])
            native.free_blocks([native.blocks[chosen.block_id]])
            reference.free_blocks([chosen])
        for name in ("tel_safe_queue", "free_block_queue"):
            assert author_ids(bridge, name) == [b.block_id for b in author_queue(getattr(reference, name))]
        bridge.assert_consistent()


def test_native_reset_clears_hashes_and_preserves_author_queue_lifecycle(api):
    manager = make_manager(api, num_blocks=13)
    bridge = NativeTLRUBridge(manager)
    req = make_request(api, "reset", range(48))
    allocate_prefill(manager, req)
    assert manager.reset_prefix_cache() is False  # active pages must block reset.
    manager.free(req)
    assert manager.reset_prefix_cache() is True
    assert bridge.reset_epoch == 1
    assert bridge.author.tel_safe_queue.num_free_blocks == 0
    assert all(b.block_hash is None for b in manager.block_pool.blocks)
    bridge.assert_consistent()


def test_packed_v4_production_spans_preserve_real_native_lifecycle(api):
    manager, worker, scheduler = packed_deepseek_geometry(api, num_blocks=193,
        max_model_len=4096, production_spans=True)
    bridge = NativeTLRUBridge(manager)
    req = make_request(api, "v4-packed", range(2048), hash_block_size=4)
    # Production state groups recycle pages between native prefill chunks.
    blocks, hit = allocate_prefill(manager, req, num_tokens=256)
    assert hit == 0
    assert len(blocks.blocks) > 1
    for end in range(512, 2049, 256):
        manager.remove_skipped_blocks(req.request_id, req.num_computed_tokens,
                                      req.num_prompt_tokens)
        assert manager.allocate_slots(req, 256) is not None
        req.num_computed_tokens = end
    manager.free(req)
    snapshot = bridge.snapshot()
    assert snapshot["total_physical_pages"] == 193
    assert snapshot["free_physical_pages"] == 192
    assert len({p["block_size"] for p in snapshot["group_parameters"]}) > 1
    for group in manager.coordinator.single_type_managers:
        assert "v4-packed" not in group.req_to_blocks
    bridge.assert_consistent()


def test_cold_start_policy_does_not_read_request_labels_or_future_queries(api):
    manager = make_manager(api, num_blocks=9)
    bridge = NativeTLRUBridge(manager)
    request = make_request(api, "opaque-only", range(48), metadata={})
    del request.flexkv_test_label
    allocate_prefill(manager, request)
    manager.free(request)
    assert bridge.snapshot()["counters"]["request_release_calls"] == 1
    assert bridge.snapshot()["parameter_source"] == "author_enablement_example_and_qhat_default"
