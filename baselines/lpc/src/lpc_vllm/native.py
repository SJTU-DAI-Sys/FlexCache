"""Official LPC on the real vLLM 0.34 V1 shared physical page pool.

Only victim selection and published metadata are adapted. Native hashes,
hybrid-group allocation, reference counts and scheduling remain vLLM's.
"""
from __future__ import annotations

import atexit
from collections import Counter
import copy
from dataclasses import dataclass
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time

from .transport import PredictionClient
from .upstream import (UPSTREAM_COMMIT, build_metadata_tracker, build_policy,
                       make_hint, validate_hint)


@dataclass
class State:
    request: object
    metadata: dict
    activated: bool = False
    last_scheduled: float | None = None
    resolved_hint: dict | None = None


class LPCNativeBridge:
    def __init__(self, cache_manager, *, client=None, clock=time.time,
                 audit_path=None):
        if cache_manager.kv_cache_config.hisparse_host_num_blocks:
            raise ValueError("The baseline requires a single GPU block pool")
        if importlib.metadata.version("vllm") != "0.34.0":
            raise RuntimeError("The LPC native adapter requires vllm==0.34.0")
        if not cache_manager.enable_caching:
            raise ValueError("LPC requires native prefix caching")
        self.cache = cache_manager
        self.pool = cache_manager.block_pool
        self.clock = clock
        self.client = client or PredictionClient()
        self.policy = build_policy(clock=self.clock)
        self.states = {}
        self.trackers = {}
        self.provisional = {}
        self.num_hashed_tokens = {}
        self.context = None
        self.finishing = False
        self.counters = Counter()
        self.reset_epoch = 0
        path = audit_path or os.environ.get("LPC_AUDIT_PATH")
        self.audit_stream = None
        if path:
            path = Path(path.format(pid=os.getpid()))
            path.parent.mkdir(parents=True, exist_ok=True)
            self.audit_stream = path.open("a", buffering=1024*1024)
        self.originals = {
            "allocate_slots": self.cache.allocate_slots,
            "free": self.cache.free,
            "get_computed_blocks": self.cache.get_computed_blocks,
            "get_new_blocks": self.pool.get_new_blocks,
            "free_blocks": self.pool.free_blocks,
            "touch": self.pool.touch,
            "maybe_evict": self.pool._maybe_evict_cached_block,
            "move_block_hashes": self.pool.move_block_hashes,
            "reset": self.pool.reset_prefix_cache,
        }
        if any(b.ref_cnt or b.block_hash is not None for b in self.pool.blocks if not b.is_null):
            raise RuntimeError("Install LPC before serving any cache request")
        self.cache.allocate_slots = self.allocate_slots
        self.cache.free = self.free_request
        self.cache.get_computed_blocks = self.get_computed_blocks
        self.pool.get_new_blocks = self.get_new_blocks
        self.pool.free_blocks = self.free_blocks
        self.pool.touch = self.touch
        self.pool._maybe_evict_cached_block = self.maybe_evict
        self.pool.move_block_hashes = self.move_block_hashes
        self.pool.reset_prefix_cache = self.reset_prefix_cache
        self.audit("startup", snapshot=self.snapshot())
        atexit.register(self.close)

    def audit(self, event, **fields):
        if self.audit_stream is not None:
            self.audit_stream.write(json.dumps({"event": event, "wall_time_s": self.clock(),
                "reset_epoch": self.reset_epoch, **fields}, separators=(",", ":"))+"\n")

    def register(self, request):
        if request.request_id in self.states:
            return self.states[request.request_id]
        extra = getattr(getattr(request, "sampling_params", None), "extra_args", None) or {}
        metadata = extra.get("lpc_vllm_metadata")
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                raise ValueError("LPC current-request metadata JSON is invalid") from None
        if not isinstance(metadata, dict) or set(metadata) != {"job_id", "session_id", "current_turn"}:
            raise ValueError("LPC requires current-request metadata staged by its HTTP middleware")
        # make_hint also rejects invalid identity/turn and accepts no future data.
        make_hint(metadata["session_id"], metadata["current_turn"], 0.0)
        if not isinstance(metadata["job_id"], str) or not metadata["job_id"]:
            raise ValueError("LPC current job identity is missing")
        state = self.states[request.request_id] = State(request, dict(metadata))
        self.counters["registered_requests"] += 1
        self.audit("request_registered", request_id=request.request_id,
                   client_request_id=metadata["job_id"], current_turn=metadata["current_turn"])
        return state

    def activate_scheduled(self, request_ids):
        # V1 has one EngineCore scheduler, so there is no per-TP model or RPC.
        # Run after native scheduling chooses the batch, before GPU dispatch.
        now = self.clock()
        for rid in request_ids:
            state = self.states[rid]
            if not state.activated:
                result = self.client.activate(state.metadata)
                if result.get("status") not in ("activated", "duplicate"):
                    raise RuntimeError("LPC broker did not activate the scheduled request")
                state.activated = True
                self.counters["prediction_activations"] += 1
            state.last_scheduled = now

    def resolve(self, state):
        if state.resolved_hint is None:
            if not state.activated:
                # An unscheduled aborted request cannot own computed pages.
                raise RuntimeError("Cannot resolve LPC probability before first real schedule")
            result = self.client.resolve(state.metadata)
            pending = result.get("status") == "pending"
            if pending:
                probability = 0.0
            elif result.get("status") == "complete":
                probability = result.get("prob_has_next")
                if type(probability) not in (int, float) or not math.isfinite(probability):
                    raise RuntimeError("LPC broker returned an invalid probability")
            else:
                raise RuntimeError("LPC broker returned an unsupported release status")
            state.resolved_hint = make_hint(state.metadata["session_id"],
                state.metadata["current_turn"], probability)
            self.counters["temporary_zero_predictions" if pending else "ready_predictions"] += 1
            self.audit("prediction_release", request_id=state.request.request_id,
                client_request_id=state.metadata["job_id"], temporary_zero=pending,
                probability=probability)
        return state.resolved_hint

    def request_blocks(self, request):
        # A physical slot can carry several prefix/group hashes. Count and
        # update it once, using the native group's logical token boundary.
        seen = set()
        for manager in self.cache.coordinator.single_type_managers:
            for index, block in enumerate(manager.req_to_blocks.get(request.request_id, ())):
                if block.is_null or block.block_id in seen:
                    continue
                seen.add(block.block_id)
                self.num_hashed_tokens[block.block_id] = (int(block.block_hash_num_tokens)
                    if block.block_hash_num_tokens is not None else (index+1)*manager.block_size)
                yield block

    def mark(self, state, blocks, *, completed):
        if state.last_scheduled is None:
            return
        if completed:
            hint = self.resolve(state)
        else:
            hint = make_hint(state.metadata["session_id"], state.metadata["current_turn"], 0.0)
        for block in blocks:
            if block.is_null:
                continue
            if completed:
                tracker = self.trackers.get(block.block_id)
                if tracker is None:
                    tracker = self.trackers[block.block_id] = build_metadata_tracker()
                    tracker.enable()
                tracker.overwrite_block_metadata(state.last_scheduled, hint)
                self.provisional.pop(block.block_id, None)
            elif block.block_id not in self.trackers:
                # Hybrid SWA can release a page before the whole request ends.
                # Keep a separate temporary zero: it must not suppress the
                # final same-turn published BlockTracker update.
                self.provisional[block.block_id] = (state.last_scheduled, copy.deepcopy(hint))

    def metadata(self, block):
        tracker = self.trackers.get(block.block_id)
        if tracker is not None and tracker.cache_hint is not None:
            return tracker.last_accessed, tracker.cache_hint
        if block.block_id in self.provisional:
            return self.provisional[block.block_id]
        # The cache must not silently become LRU or a constant-score policy.
        raise RuntimeError(f"Hashed free LPC block {block.block_id} has no current-request metadata")

    def remove_policy(self, block_id):
        if block_id in self.policy:
            self.policy.remove(block_id)

    def sync(self, block):
        self.remove_policy(block.block_id)
        if not block.is_null and block.ref_cnt == 0 and block.block_hash is not None:
            last_accessed, hint = self.metadata(block)
            self.policy.add(block.block_id, block.block_hash,
                self.num_hashed_tokens.get(block.block_id, self.pool.hash_block_size),
                last_accessed, copy.deepcopy(validate_hint(hint)))

    def get_computed_blocks(self, request, max_cache_hit_length=None):
        result = self.originals["get_computed_blocks"](request, max_cache_hit_length)
        self.counters["prefix_lookups"] += 1
        self.counters["prefix_hit_tokens"] += int(result[1])
        return result

    def allocate_slots(self, request, *args, **kwargs):
        previous = self.context
        self.context = self.register(request)
        try:
            return self.originals["allocate_slots"](request, *args, **kwargs)
        finally:
            self.context = previous

    def free_request(self, request):
        state = self.states.get(request.request_id)
        blocks = list(self.request_blocks(request))
        if state is not None and blocks:
            self.mark(state, blocks, completed=True)
        previous, previous_finishing = self.context, self.finishing
        self.context, self.finishing = state, True
        try:
            return self.originals["free"](request)
        finally:
            self.context, self.finishing = previous, previous_finishing
            if callable(getattr(request, "is_finished", None)) and request.is_finished():
                self.states.pop(request.request_id, None)

    def free_blocks(self, ordered_blocks, evict_first=False):
        blocks = list(ordered_blocks)
        if self.context is not None and not self.finishing:
            self.mark(self.context, blocks, completed=False)
        result = self.originals["free_blocks"](blocks, evict_first=evict_first)
        for block in {b.block_id: b for b in blocks if not b.is_null}.values():
            self.sync(block)
        return result

    def touch(self, blocks):
        blocks = list(blocks)
        for block in blocks:
            self.remove_policy(block.block_id)
        return self.originals["touch"](blocks)

    def maybe_evict(self, block):
        self.remove_policy(block.block_id)
        result = self.originals["maybe_evict"](block)
        # Also clear stale metadata for an unhashed physical page reuse.
        self.trackers.pop(block.block_id, None)
        self.provisional.pop(block.block_id, None)
        self.num_hashed_tokens.pop(block.block_id, None)
        return result

    def move_block_hashes(self, source, destination):
        # A native CoW hash move relocates existing immutable content rather
        # than creating evidence of another access. Relocate its metadata too.
        self.remove_policy(source.block_id)
        self.remove_policy(destination.block_id)
        tracker = self.trackers.pop(source.block_id, None)
        provisional = self.provisional.pop(source.block_id, None)
        tokens = self.num_hashed_tokens.pop(source.block_id, None)
        result = self.originals["move_block_hashes"](source, destination)
        self.trackers.pop(destination.block_id, None)
        self.provisional.pop(destination.block_id, None)
        if tracker is not None:
            self.trackers[destination.block_id] = copy.deepcopy(tracker)
        if provisional is not None:
            self.provisional[destination.block_id] = copy.deepcopy(provisional)
        if tokens is not None:
            self.num_hashed_tokens[destination.block_id] = tokens
        self.sync(destination)
        self.counters["native_hash_metadata_moves"] += 1
        return result

    def evict_author_candidate(self):
        """Keep the author's auxiliary indexes valid across V1 page reuse.

        The published outdated queue can retain duplicate records after a
        physical ID is reused. Its evict loop checks membership before
        rechecking a stale record's hash/timestamp, and its outdated path
        leaves the removed block in the sorted index. Remove only invalid
        index references; valid outdated priority and score order are intact.
        """
        policy = self.policy
        while policy.to_delete_blocks:
            block_id, content_hash, last_accessed = policy.to_delete_blocks[-1]
            metadata = policy.free_table.get(block_id)
            if (metadata is not None and metadata.content_hash == content_hash
                    and metadata.last_accessed == last_accessed):
                break
            policy.to_delete_blocks.pop()
            self.counters["author_stale_outdated_references_removed"] += 1
        if policy.to_delete_blocks:
            expected_id = policy.to_delete_blocks[-1][0]
        else:
            while policy.sorted_dict:
                key, (block_id, content_hash) = policy.sorted_dict.peekitem(0)
                metadata = policy.free_table.get(block_id)
                if (metadata is not None and metadata.content_hash == content_hash
                        and key == (metadata.score, metadata.last_accessed, block_id)):
                    break
                policy.sorted_dict.popitem(0)
                self.counters["author_stale_sorted_references_removed"] += 1
            if not policy.sorted_dict:
                raise RuntimeError("LPC has no valid author-index candidate")
            expected_id = policy.sorted_dict.peekitem(0)[1][0]
        expected = policy.free_table[expected_id]
        expected_key = (expected.score, expected.last_accessed, expected_id)
        block_id, content_hash = policy.evict()  # unchanged, hash-verified AST
        if block_id != expected_id or content_hash != expected.content_hash:
            raise RuntimeError("The author LPC returned a different candidate than its valid index head")
        # Normal score eviction already pops this key. Outdated eviction does
        # not, so remove that precise dangling key before this ID can be reused.
        if expected_key in policy.sorted_dict:
            del policy.sorted_dict[expected_key]
            self.counters["author_outdated_sorted_entries_removed"] += 1
        return block_id, content_hash

    def get_new_blocks(self, num_blocks):
        if num_blocks > self.pool.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
        result = []
        queue = self.pool.free_block_queue
        for _ in range(num_blocks):
            first = queue.fake_free_list_head.next_free_block
            if first is queue.fake_free_list_tail:
                raise RuntimeError("Native LPC free queue is unexpectedly empty")
            if first.block_hash is None:
                block = queue.popleft()
                self.remove_policy(block.block_id)
                self.counters["unhashed_allocations"] += 1
            else:
                block_id, content_hash = self.evict_author_candidate()
                block = self.pool.blocks[block_id]
                if block.ref_cnt != 0 or block.is_null or block.block_hash != content_hash:
                    raise RuntimeError("The author LPC selected a nonfree/stale physical page")
                queue.remove(block)
                self.counters["physical_cache_evictions"] += 1
            if block.ref_cnt != 0 or block.is_null:
                raise RuntimeError("LPC must never reuse an active or null physical page")
            self.pool._maybe_evict_cached_block(block)
            block.ref_cnt += 1
            if self.pool.metrics_collector:
                self.pool.metrics_collector.on_block_allocated(block)
            result.append(block)
        self.counters["physical_allocations"] += len(result)
        return result

    def reset_prefix_cache(self):
        if self.pool.num_gpu_blocks-self.pool.get_num_free_blocks() != 1:
            return False
        # This endpoint is outside the measured replay. Drain predictions from
        # warmup before deleting broker jobs; release itself never waits.
        deadline = time.monotonic()+30
        while True:
            stats = self.client.rpc({"op": "stats"})
            counters = stats["counters"]
            pending = counters["submitted_requests"]-counters["completed_predictions"]
            if pending == 0:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("LPC cold reset still has outstanding warmup predictions")
            time.sleep(.01)
        # Preserve measured-epoch statistics before root's post-replay reset.
        # This endpoint and JSON write are outside inference measurement.
        self.audit("before_cold_reset", snapshot=self.snapshot(), predictor_stats=stats)
        if self.audit_stream:
            self.audit_stream.flush()
        result = self.originals["reset"]()
        if result:
            self.client.rpc({"op": "reset"})
            self.policy = build_policy(clock=self.clock)
            self.trackers.clear()
            self.provisional.clear()
            self.num_hashed_tokens.clear()
            self.states.clear()
            self.counters.clear()
            self.reset_epoch += 1
            self.audit("cold_reset", snapshot=self.snapshot())
            if self.audit_stream:
                self.audit_stream.flush()
        return result

    def snapshot(self):
        candidates = {b.block_id for b in self.pool.blocks
                      if not b.is_null and b.ref_cnt == 0 and b.block_hash is not None}
        if candidates != set(self.policy.free_table):
            raise RuntimeError("The author LPC candidate set differs from native legal hashed free pages")
        expected_index = {(metadata.score, metadata.last_accessed, block_id):
            (block_id, metadata.content_hash) for block_id, metadata in self.policy.free_table.items()}
        if dict(self.policy.sorted_dict) != expected_index:
            raise RuntimeError("LPC sorted eviction index differs from its current physical-page metadata")
        return {"policy": "official_LPC_LRUMLEvictor", "upstream_commit": UPSTREAM_COMMIT,
            "author_refresh_seconds": 5, "exp_scale_seconds": 100.0,
            "candidate_physical_pages": len(candidates), "physical_capacity": self.pool.num_gpu_blocks-1,
            "hybrid_group_hashes_deduplicated_by_physical_page": True,
            "score_source": "unchanged author AST", "fallback_to_lru": False,
            "prediction_model_in_engine_core": False,
            "author_auxiliary_index_generation_validation": True,
            "counters": dict(self.counters)}

    def close(self):
        if self.audit_stream:
            self.audit("shutdown", snapshot=self.snapshot())
            self.audit_stream.close()
            self.audit_stream = None
