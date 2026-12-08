"""Differential CPU metadata tests against the frozen pre-index allocator.

The oracle is the actual old NativeCacheBridge attached to another real native
vLLM BlockPool, not a reimplementation. No model or GPU tensors are allocated.
Synthetic hashes exercise native cached/hashless/refcount/queue lifecycles;
all physical block choices and free order must match after every operation.
"""
from __future__ import annotations

from collections import Counter
import importlib
import importlib.util
import random
import sys

import pytest

from native_support import (assert_native_conservation, config_type, historical_package,
                            make_manager, native_api, queue_blocks)


@pytest.fixture(scope="module")
def parity_api():
    return native_api()


@pytest.fixture(scope="module")
def old_modules():
    old = historical_package("frontend_reuse_040_20261106/source")
    name = "_allocator_index_frozen_oracle"
    spec = importlib.util.spec_from_file_location(
        name, old / "__init__.py", submodule_search_locations=[str(old)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return (importlib.import_module(name + ".scheduler"),
            importlib.import_module(name + ".config"))


def frozen_allocator(manager, config, scheduler):
    """Run archived policy methods on a pool initialized for the current ABI.

    The frozen code retains its allocator, refcount bookkeeping, lookup and
    controller. Only installation and layout validation come from this release.
    """
    from flexkv_vllm.scheduler import NativeCacheBridge

    class FrozenAllocator(scheduler.NativeCacheBridge):
        def __init__(self):
            from flexkv_vllm.config import FlexKVConfig
            NativeCacheBridge.__init__(self, manager, FlexKVConfig(**vars(config)))
            self.config = config
            self.controller = scheduler.ConfirmedEfficiencyCapacityController(
                config, self.capacity_blocks, self.capacity_blocks * self.block_size)
            self.feedback = self.controller
            # The pre-index implementation scans the queue. Its eviction
            # hook cannot maintain an index introduced by a later release.
            if not hasattr(scheduler, "CachedFreeIndex") and self._cached_free_index:
                for name, original in self._cached_free_index.originals.items():
                    setattr(self.pool.free_block_queue, name, original)
                self._cached_free_index = None

    return FrozenAllocator()


class Pair:
    def __init__(self, api, old_modules, capacity=256, *, packed=False):
        from flexkv_vllm import scheduler, config
        self.api = api
        self.sides = []
        self.sequence = 0
        self.coverage = Counter()
        for sched, cfg in [old_modules, (scheduler, config)]:
            if packed:
                from native_support import packed_deepseek_geometry
                manager, _, _ = packed_deepseek_geometry(api,
                    num_blocks=capacity + 1, max_model_len=16384,
                    production_spans=True)
            else:
                manager = make_manager(api, num_blocks=capacity + 1,
                                       max_model_len=16384)
            options = config_type(cfg)(
                mode="efficiency_partition", eviction_policy="lru",
                capacity_feedback="confirmed_efficiency", history_enabled=False,
                idle_lending=True, capacity_initial_agent_ratio=.8,
                floor_total=0, max_transfer=.1, audit_events=False)
            bridge = (sched.NativeCacheBridge(manager, options) if sched is scheduler
                      else frozen_allocator(manager, options, sched))
            self.sides.append((manager, bridge, sched))

    def check(self):
        observed = []
        for manager, bridge, _ in self.sides:
            pool = manager.block_pool
            physical = bridge.snapshot(verify=True)["physical"]
            assert_native_conservation(manager)
            observed.append(dict(
                order=[b.block_id for b in queue_blocks(pool)],
                blocks=[(b.block_id, b.ref_cnt, b.block_hash,
                         b.block_hash_num_tokens) for b in pool.blocks],
                owners=dict(bridge.owners), groups=dict(bridge.page_groups),
                evictable_owner=dict(bridge._evictable_owner),
                physical=physical,
                ratios=dict(bridge.controller.ratios),
                saved=dict(bridge.controller._saved_confirmed),
                tier=bridge.controller.last_tier))
        assert observed[0] == observed[1], f"Diverged after operation {self.sequence}"

    def allocate(self, n, region, *, is_prefill=True):
        self.sequence += 1
        values = []
        for manager, bridge, sched in self.sides:
            bridge.context = sched.AllocationContext(
                f"parity-{self.sequence}", region, is_prefill)
            bridge._allocation_group_id = 0
            try:
                blocks = manager.block_pool.get_new_blocks(n)
            finally:
                bridge.context = None
                bridge._allocation_group_id = None
            values.append([b.block_id for b in blocks])
        assert values[0] == values[1]
        self.coverage["allocate"] += 1
        self.check()
        return values[0]

    def hash(self, ids):
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
        self.sequence += 1
        for manager, _, _ in self.sides:
            pool = manager.block_pool
            for bid in ids:
                block = pool.blocks[bid]
                assert block.ref_cnt > 0 and block.block_hash is None
                raw = (self.sequence * 10000 + bid).to_bytes(32, "little")
                pool._insert_block_hash(make_block_hash_with_group_id(raw, 0),
                                        block, num_tokens=16)
        self.coverage["hash_active"] += len(ids)
        self.check()

    def free(self, ids):
        self.sequence += 1
        for manager, _, _ in self.sides:
            manager.block_pool.free_blocks(
                [manager.block_pool.blocks[bid] for bid in ids])
        self.coverage["free"] += 1
        self.check()

    def touch(self, ids):
        self.sequence += 1
        for manager, _, _ in self.sides:
            manager.block_pool.touch([manager.block_pool.blocks[bid] for bid in ids])
        self.coverage["touch"] += 1
        self.coverage["touch_duplicate"] += len(ids) != len(set(ids))
        self.check()

    def evict(self, ids):
        self.sequence += 1
        for manager, _, _ in self.sides:
            for bid in ids:
                manager.block_pool._maybe_evict_cached_block(
                    manager.block_pool.blocks[bid])
        self.coverage["explicit_evict"] += len(ids)
        self.check()

    def feedback(self, region, saved):
        self.sequence += 1
        for _, bridge, _ in self.sides:
            tick = bridge.controller.observe_request(f"feedback-{self.sequence}")
            bridge.controller.commit_confirmed(region, 128, saved,
                reusable_tokens=saved, observation_tick=tick)
        self.coverage["feedback"] += 1
        self.check()

    def reset(self):
        self.sequence += 1
        values = [manager.block_pool.reset_prefix_cache()
                  for manager, _, _ in self.sides]
        assert values == [True, True]
        self.coverage["reset"] += 1
        self.check()

    def seed_mixed_full_pool(self, capacity):
        agent = self.allocate(capacity * 3 // 4, "agent")
        self.hash(agent)
        self.free(agent)
        ordinary = self.allocate(capacity - len(agent), "request")
        self.hash(ordinary)
        self.free(ordinary)
        self.check()


@pytest.mark.parametrize("seed", [11, 39, 2026, 3481])
def test_randomized_native_pool_matches_frozen_allocator(parity_api, old_modules, seed):
    rng = random.Random(seed)
    capacity = 256
    pair = Pair(parity_api, old_modules, capacity)
    pair.seed_mixed_full_pool(capacity)
    handles = []
    for step in range(650):
        if step and step % 211 == 0:
            while handles:
                pair.free(handles.pop())
            pair.reset()
            pair.seed_mixed_full_pool(capacity)
        manager, _, _ = pair.sides[0]
        pool = manager.block_pool
        available = pool.get_num_free_blocks()
        draw = rng.random()
        if draw < .43 and available:
            ids = pair.allocate(rng.randint(1, min(20, available)),
                rng.choice(["agent", "request"]), is_prefill=rng.random() < .8)
            # Mix native hashless prepends and cached tail appends on release.
            cached = [bid for bid in ids if rng.random() < .72]
            pair.hash(cached)
            handles.append(ids)
        elif draw < .68 and handles:
            ids = handles.pop(rng.randrange(len(handles)))
            rng.shuffle(ids)
            pair.free(ids)
        elif draw < .86:
            candidates = [b.block_id for b in pool.blocks
                          if not b.is_null and b.block_hash is not None]
            if candidates:
                # Repeated physical references are legal: each touch increments
                # the native refcount, and freeing this handle decrements it.
                ids = rng.choices(candidates, k=rng.randint(1, 8))
                pair.touch(ids)
                handles.append(ids)
        elif draw < .95:
            cached = [b.block_id for b in pool.blocks
                      if not b.is_null and b.block_hash is not None]
            if cached:
                pair.evict(rng.sample(cached, min(len(cached), rng.randint(1, 5))))
        else:
            pair.feedback(rng.choice(["agent", "request"]), rng.randint(0, 128))
    while handles:
        pair.free(handles.pop())
    pair.reset()
    for operation in ["allocate", "hash_active", "free", "touch",
                      "explicit_evict", "feedback", "reset"]:
        assert pair.coverage[operation] > 0
    assert pair.coverage["touch_duplicate"] > 0


def test_protected_prefix_blank_prepend_and_reset_order(parity_api, old_modules):
    pair = Pair(parity_api, old_modules, capacity=64)
    pair.seed_mixed_full_pool(64)
    # The incoming class has cached pages behind the protected agent prefix.
    selected = pair.allocate(8, "request")
    assert pair.sides[0][1].counters["local_queue_projection_scanned_pages"] > 0
    assert pair.sides[1][1].counters["cached_free_index_lookups"] > 0
    # Some pages become cached, the rest remain hashless and prepend on free.
    pair.hash(selected[::2])
    pair.free(list(reversed(selected)))
    # Native explicit eviction of a free cached page leaves it in its current
    # global queue position; the index must change its category in place.
    free_cached = [b.block_id for b in queue_blocks(pair.sides[0][0].block_pool)
                   if b.block_hash is not None]
    pair.evict(free_cached[::7])
    chosen = pair.allocate(12, "agent")
    pair.hash(chosen[1::3])
    pair.free(chosen)
    pair.reset()
    after_reset = pair.allocate(64, "request")
    pair.free(list(reversed(after_reset)))
    pair.reset()


def test_packed_native_request_lifecycle_matches_frozen_allocator(parity_api, old_modules):
    from native_support import make_request
    pair = Pair(parity_api, old_modules, capacity=10326, packed=True)
    held = []
    for step in range(48):
        # Revisit complete shared prefixes, and interleave fresh long inputs.
        region = "agent" if step % 4 else "request"
        prefix = step % 8
        count = 4096 + (prefix % 3) * 512
        tokens = list(range(100000 * prefix, 100000 * prefix + count))
        tokens.extend([8000000 + step] * 4)
        current = []
        outputs = []
        pair.sequence += 1
        for manager, bridge, scheduler in pair.sides:
            request_api = importlib.import_module(scheduler.__package__ + ".request_metadata")
            metadata = request_api.metadata_to_extra_args(request_api.prepare_metadata(label=region))
            request = make_request(parity_api, f"packed-parity-{step}", tokens,
                hash_block_size=4, metadata=metadata)
            cached, hit, _ = manager.get_computed_blocks(request)
            allocated = manager.allocate_slots(request,
                num_new_tokens=request.num_prompt_tokens - hit,
                num_new_computed_tokens=hit, new_computed_blocks=cached)
            assert allocated is not None
            request.num_computed_tokens = request.num_prompt_tokens
            bridge.confirm_processed(request, request.num_prompt_tokens)
            outputs.append((hit, [[b.block_id for b in group]
                                  for group in allocated.blocks]))
            current.append(request)
        assert outputs[0] == outputs[1]
        pair.check()
        held.append(current)
        if len(held) >= 2:
            prior = held.pop(0)
            for (manager, bridge, _), request in zip(pair.sides, prior, strict=True):
                manager.free(request)
                bridge.forget_request(request.request_id)
            pair.check()
    for requests in held:
        for (manager, bridge, _), request in zip(pair.sides, requests, strict=True):
            manager.free(request)
            bridge.forget_request(request.request_id)
    pair.check()
    pair.reset()


def test_quota_cache_tracks_inputs_without_leaking_through_snapshot(parity_api, old_modules):
    pair = Pair(parity_api, old_modules, capacity=65)
    controller = pair.sides[1][1].controller
    frozen_core = importlib.import_module("_allocator_index_frozen_oracle.core")
    for capacity, ratios in [
        (65, {"agent": .5, "request": .5}),
        (65, {"request": .5, "agent": .5}),
        (66, {"request": .5, "agent": .5}),
        (66, {"agent": 1., "request": 0.}),
        (66, {"agent": .2, "request": .8}),
    ]:
        controller.capacity_blocks = capacity
        # Direct in-place edits must invalidate the cached values too.
        controller.ratios.clear()
        controller.ratios.update(ratios)
        expected = frozen_core.apportion(capacity, ratios)
        assert controller.quotas() == expected
        snapshot = controller.snapshot()
        snapshot["quotas_blocks"]["agent"] = -123
        assert controller.quotas() == expected
