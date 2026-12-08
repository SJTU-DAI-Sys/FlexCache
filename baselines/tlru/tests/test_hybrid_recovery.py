"""Actual native cache-prefix qualifications; CPU metadata, no GPU inference."""
import pytest

from native_support import native_api, packed_deepseek_geometry, make_request
from tlru_vllm.bridge import NativeTLRUBridge
from tlru_vllm.upstream import queue_blocks


def setup():
    api = native_api()
    cache, _, _ = packed_deepseek_geometry(api, num_blocks=20001,
        max_model_len=65536, production_spans=True, retention=4096)
    return api, cache, NativeTLRUBridge(cache)


def prefill(api, cache, name, tokens):
    request = make_request(api, name, tokens, max_tokens=16, hash_block_size=4)
    cached, hit, junction = cache.get_computed_blocks(request)
    request.shared_prefix_boundary = junction
    first = True
    while request.num_computed_tokens < request.num_prompt_tokens:
        start = hit if first else request.num_computed_tokens
        end = min((start // 4096 + 1) * 4096, request.num_prompt_tokens)
        assert cache.allocate_slots(request, end-start,
            num_new_computed_tokens=hit if first else 0,
            new_computed_blocks=cached if first else None) is not None
        request.num_computed_tokens = end
        cache.cache_blocks(request, end)
        first = False
    return request


def test_hybrid_restore_survives_every_author_TEL_candidate():
    api, cache, bridge = setup()
    tokens = list(range(1000, 1000+32784))
    request = prefill(api, cache, "necessary-state", tokens)
    cache.free(request)
    plan = bridge.last_recovery_plan
    assert plan["author_B_tokens"] == 29184
    assert plan["restore_tokens"] == 32768
    assert plan["restore_point_certified"] is True
    assert plan["dependency_pages_removed_from_safe"] > 0
    safe_ids = [b.block_id for b in queue_blocks(bridge.author.tel_safe_queue)]
    assert safe_ids  # TEL is still active.
    assert [b.block_id for b in cache.block_pool.get_new_blocks(len(safe_ids))] == safe_ids
    followup = make_request(api, "next-query", tokens+[987654]*200,
        max_tokens=16, hash_block_size=4)
    _, hit, _ = cache.get_computed_blocks(followup)
    assert hit >= plan["author_B_tokens"]
    assert hit == 32768
    assert len(tokens)+bridge.qhat_tokens-hit <= bridge.xi_tokens
    bridge.assert_consistent()


def test_native_hashless_order_is_only_inside_normal_not_before_TEL():
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
    api, cache, bridge = setup()
    hashed, blank, safe = cache.block_pool.get_new_blocks(3)
    request = make_request(api, "hash", range(256), hash_block_size=4)
    cache.block_pool._insert_block_hash(
        make_block_hash_with_group_id(request.block_hashes[-1], 0), hashed, 256)
    group = cache.coordinator.single_type_managers[0]
    group.req_to_blocks["direct-dense-release"] = [safe]
    group.free("direct-dense-release")
    cache.block_pool.free_blocks([hashed, blank])
    assert next(queue_blocks(bridge.author.free_block_queue)).block_id == blank.block_id
    assert cache.block_pool.get_new_blocks(1)[0].block_id == safe.block_id
    assert cache.block_pool.get_new_blocks(1)[0].block_id == blank.block_id
    bridge.assert_consistent()


def test_no_feasible_checkpoint_does_not_claim_a_TEL_certificate():
    from vllm.v1.core.kv_cache_utils import get_group_id
    api, cache, bridge = setup()
    request = prefill(api, cache, "missing-state", range(1000, 1000+32784))
    # Genuine native hash removal, including active pages. An absent sparse
    # group makes every positive common restore point unavailable.
    missing_group = bridge.sparse_groups[-1]
    lost = {b.block_id for b in cache.block_pool.blocks
            if b.block_hash is not None and get_group_id(b.block_hash) == missing_group}
    assert lost
    cache.block_pool.evict_blocks(lost)
    current_ids = {b.block_id for m in cache.coordinator.single_type_managers
                   for b in m.req_to_blocks[request.request_id] if not b.is_null}
    cache.free(request)
    plan = bridge.last_recovery_plan
    assert plan["restore_tokens"] is None
    assert plan["restore_point_certified"] is False
    assert plan["uncertified_cached_pages_retained_normal"] > 0
    assert bridge.counters["hybrid_no_feasible_restore_point"] == 1
    assert not any(cache.block_pool.blocks[i].block_hash is not None
        and bridge.author.blocks[i].is_tel_safe for i in current_ids)
    # Hashless TEL-safe memory remains usable; this is not global disabling.
    assert bridge.author.tel_safe_queue.num_free_blocks > 0
    bridge.assert_consistent()
