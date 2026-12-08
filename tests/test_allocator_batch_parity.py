"""Batch-bookkeeping differential checks against the frozen indexed bridge.

All operations use real native CPU BlockPools. No model or GPU is started.
"""
from __future__ import annotations

import importlib
import importlib.util
import random
import sys

import pytest

from native_support import historical_package, native_api
from test_allocator_index_parity import Pair


@pytest.fixture(scope="module")
def batch_api():
    return native_api()


@pytest.fixture(scope="module")
def indexed_reference_modules():
    path = historical_package("allocator_index_040_20261107/source")
    name = "_allocator_batch_frozen_index_oracle"
    spec = importlib.util.spec_from_file_location(
        name, path / "__init__.py", submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return (importlib.import_module(name + ".scheduler"),
            importlib.import_module(name + ".config"))


class BatchPair(Pair):
    def check(self):
        super().check()
        left, right = (bridge for _, bridge, _ in self.sides)
        assert dict(left.counters) == dict(right.counters)
        assert dict(left.controller.counters) == dict(right.controller.counters)
        assert left.controller.current_used == right.controller.current_used

    def allocate_group(self, n, region, group):
        self.sequence += 1
        choices = []
        for manager, bridge, sched in self.sides:
            bridge.context = sched.AllocationContext(f"batch-{self.sequence}", region, True)
            bridge._allocation_group_id = group
            try:
                choices.append([b.block_id for b in manager.block_pool.get_new_blocks(n)])
            finally:
                bridge.context = None
                bridge._allocation_group_id = None
        assert choices[0] == choices[1]
        self.check()
        return choices[0]

    def hash_groups(self, ids):
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
        self.sequence += 1
        for manager, bridge, _ in self.sides:
            pool = manager.block_pool
            for bid in ids:
                block = pool.blocks[bid]
                assert block.ref_cnt > 0 and block.block_hash is None
                group = bridge.page_groups[bid]
                raw = (self.sequence * 10000 + bid).to_bytes(32, "little")
                pool._insert_block_hash(make_block_hash_with_group_id(raw, group),
                                        block, num_tokens=16)
        self.check()


@pytest.mark.parametrize("packed", [False, True])
def test_duplicate_refs_mixed_groups_shared_pages_and_null(batch_api, indexed_reference_modules, packed):
    pair = BatchPair(batch_api, indexed_reference_modules, capacity=256, packed=packed)
    groups = range(5) if packed else range(1)
    ids = []
    for group in groups:
        ids.extend(pair.allocate_group(8, "agent" if group % 2 else "request", group))
    pair.hash_groups(ids[::2])
    # Both cached and hashless physical pages have multiple legitimate refs.
    pair.touch([ids[0], ids[0], ids[1], ids[2]])
    null_id = pair.sides[0][0].block_pool.null_block.block_id
    pair.touch([null_id, null_id])
    # Reverse interleaving alternates group/owner runs and includes null refs.
    order = ids[::2] + list(reversed(ids[1::2])) + [null_id, null_id]
    pair.free(order)
    for manager, bridge, _ in pair.sides:
        assert manager.block_pool.blocks[ids[0]].ref_cnt == 2
        assert manager.block_pool.blocks[ids[1]].ref_cnt == 1
        assert manager.block_pool.blocks[ids[2]].ref_cnt == 1
        assert all(bid not in bridge._evictable_owner for bid in ids[:3])
    pair.free([ids[0], ids[1], ids[0], ids[2]])
    pair.reset()


@pytest.mark.parametrize("seed", [23, 617])
def test_mixed_group_lifecycles_preserve_choices_and_published_counters(batch_api, indexed_reference_modules, seed):
    pair = BatchPair(batch_api, indexed_reference_modules, capacity=128, packed=True)
    rng = random.Random(seed)
    handles = []
    for _ in range(280):
        pool = pair.sides[0][0].block_pool
        draw = rng.random()
        if draw < .48 and pool.get_num_free_blocks():
            ids = pair.allocate_group(rng.randint(1, min(12, pool.get_num_free_blocks())),
                                      rng.choice(["agent", "request"]), rng.randrange(5))
            pair.hash_groups([bid for bid in ids if rng.random() < .6])
            handles.append(ids)
        elif draw < .73 and handles:
            ids = handles.pop(rng.randrange(len(handles)))
            rng.shuffle(ids)
            pair.free(ids)
        elif draw < .89:
            candidates = [b.block_id for b in pool.blocks if not b.is_null and b.block_hash is not None]
            if candidates:
                ids = rng.choices(candidates, k=rng.randint(1, 6))
                pair.touch(ids)
                handles.append(ids)
        else:
            cached = [b.block_id for b in pool.blocks if not b.is_null and b.block_hash is not None]
            if cached:
                pair.evict(rng.sample(cached, min(len(cached), 3)))
        if rng.random() < .05:
            pair.feedback(rng.choice(["agent", "request"]), rng.randrange(129))
    while handles:
        pair.free(handles.pop())
    pair.reset()


class Metrics:
    def __init__(self, failure=None):
        self.events = []
        self.failure = failure

    def record(self, event, block=None):
        self.events.append((event, None if block is None else block.block_id))
        if self.failure is not None and event == self.failure[0]:
            raise self.failure[1]

    def on_block_allocated(self, block):
        self.record("allocated", block)

    def on_block_evicted(self, block):
        self.record("evicted", block)

    def on_block_accessed(self, block):
        self.record("accessed", block)

    def reset(self):
        self.record("reset")


def test_native_metrics_preserved_for_blank_cached_touch_and_reset(batch_api, indexed_reference_modules):
    pair = BatchPair(batch_api, indexed_reference_modules, capacity=32)
    metrics = []
    for manager, _, _ in pair.sides:
        manager.block_pool.metrics_collector = item = Metrics()
        metrics.append(item)
    ids = pair.allocate_group(32, "request", 0)
    pair.hash_groups(ids[::2])
    pair.touch(ids[::3])
    pair.free(ids)
    pair.free(ids[::3])
    replacements = pair.allocate_group(24, "request", 0)
    pair.free(replacements)
    pair.reset()
    assert metrics[0].events == metrics[1].events
    assert sum(e == "allocated" for e, _ in metrics[1].events) == 56
    assert sum(e == "evicted" for e, _ in metrics[1].events) == 56
    assert metrics[1].events[-1] == ("reset", None)


@pytest.mark.parametrize("failure_event", ["evicted", "allocated"])
def test_bulk_native_hook_is_restored_if_metrics_raises(batch_api, indexed_reference_modules, failure_event):
    pair = BatchPair(batch_api, indexed_reference_modules, capacity=16)
    error = RuntimeError("injected native metrics failure")
    # A native callback can fail after dequeueing pages; rollback is not native
    # behavior. Check exception identity and hook restoration, not pool rollback.
    for manager, bridge, sched in pair.sides:
        pool = manager.block_pool
        original_hook = pool._maybe_evict_cached_block
        original_prepend = pool.free_block_queue.prepend_n
        pool.metrics_collector = Metrics((failure_event, error))
        bridge.context = sched.AllocationContext("metrics-failure", "request", True)
        bridge._allocation_group_id = 0
        try:
            with pytest.raises(RuntimeError) as raised:
                pool.get_new_blocks(4)
            assert raised.value is error
        finally:
            bridge.context = None
            bridge._allocation_group_id = None
        assert pool._maybe_evict_cached_block is original_hook
        assert pool.free_block_queue.prepend_n is original_prepend


def test_free_queue_hook_is_restored_if_native_release_raises(batch_api, indexed_reference_modules):
    pair = BatchPair(batch_api, indexed_reference_modules, capacity=16)
    ids = pair.allocate_group(4, "request", 0)
    error = RuntimeError("injected native free failure")
    for manager, bridge, _ in pair.sides:
        queue = manager.block_pool.free_block_queue
        original_prepend = queue.prepend_n
        original_free = bridge._originals["free_blocks"]

        def fail(_, evict_first=False):
            raise error

        bridge._originals["free_blocks"] = fail
        try:
            with pytest.raises(RuntimeError) as raised:
                manager.block_pool.free_blocks([manager.block_pool.blocks[bid] for bid in ids])
            assert raised.value is error
            assert queue.prepend_n is original_prepend
        finally:
            bridge._originals["free_blocks"] = original_free
    pair.check()
    pair.free(ids)
    pair.reset()


def test_strict_missing_owner_on_still_shared_page_is_not_silenced(batch_api, indexed_reference_modules):
    pair = BatchPair(batch_api, indexed_reference_modules, capacity=16)
    ids = pair.allocate_group(2, "request", 0)
    pair.touch([ids[0]])
    for manager, bridge, _ in pair.sides:
        del bridge.owners[ids[0]]
        with pytest.raises(RuntimeError, match="no first-allocation owner"):
            manager.block_pool.free_blocks([manager.block_pool.blocks[ids[0]]])
