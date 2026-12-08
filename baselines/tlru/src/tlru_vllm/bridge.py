"""Original-author two queues attached to vLLM 0.34.0's genuine page pool.

The author queue objects never contain KV tensors or their hashes. They decide
the exact physical IDs consumed by the native allocator. Native methods still
own hash removal, events, refcounts, block tables, skipped pages and GPU memory.
No label, session identity or future input is read by this policy.
"""
from __future__ import annotations

import atexit
from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import time

from .upstream import (DEFAULT_QHAT_TOKENS, DEFAULT_XI_TOKENS, UPSTREAM_COMMIT,
                       build_author_pool, queue_blocks, tokens_to_blocks)


class NativeTLRUBridge:
    def __init__(self, cache_manager, *, audit_path=None):
        if cache_manager.kv_cache_config.hisparse_host_num_blocks:
            raise ValueError("The baseline requires a single GPU block pool")
        if importlib.metadata.version("vllm") != "0.34.0":
            raise RuntimeError("TLRU native bridge requires vllm==0.34.0")
        if hasattr(cache_manager, "_tlru_native_bridge"):
            raise RuntimeError("TLRU is already installed")
        if not cache_manager.enable_caching:
            raise ValueError("The author's TLRU requires prefix caching")
        if getattr(cache_manager.coordinator, "enable_partial_hash_hits", False):
            raise ValueError("TLRU V4 bridge does not support fine-grained CoW")
        from vllm.v1.kv_cache_interface import AttentionSpec, CrossAttentionSpec, SlidingWindowSpec
        self.cache = cache_manager
        self.pool = cache_manager.block_pool
        self.managers = tuple(cache_manager.coordinator.single_type_managers)
        if not self.managers or any(not isinstance(m.kv_cache_spec, AttentionSpec)
                                   or isinstance(m.kv_cache_spec, CrossAttentionSpec)
                                   for m in self.managers):
            raise ValueError("TLRU V4 bridge supports decoder attention groups only")
        if any(m.dcp_world_size != 1 or m.pcp_world_size != 1 for m in self.managers):
            raise ValueError("TLRU first native bridge excludes DCP/PCP")
        if any(not block.is_null and block.ref_cnt != 0 for block in self.pool.blocks):
            raise ValueError("Install TLRU before any requests are admitted")
        # Parameters are the author's published enablement example, fixed for
        # every workload. This is not a model-specific millisecond calibration.
        self.xi_tokens = DEFAULT_XI_TOKENS
        self.qhat_tokens = DEFAULT_QHAT_TOKENS
        for key, expected in (("TLRU_XI_TOKENS", self.xi_tokens),
                              ("TLRU_QHAT_TOKENS", self.qhat_tokens)):
            if key in os.environ and int(os.environ[key]) != expected:
                raise ValueError(f"This frozen reproduction fixes {key}={expected}")
        self.group_parameters = [dict(group_id=index, block_size=int(m.block_size),
            xi_blocks=tokens_to_blocks(int(m.block_size), self.xi_tokens, self.qhat_tokens)[0],
            qhat_blocks=tokens_to_blocks(int(m.block_size), self.xi_tokens, self.qhat_tokens)[1])
            for index, m in enumerate(self.managers)]
        self.sparse_groups = tuple(index for index, m in enumerate(self.managers)
                                   if isinstance(m.kv_cache_spec, SlidingWindowSpec))
        self.full_groups = tuple(index for index in range(len(self.managers))
                                 if index not in self.sparse_groups)
        self.hybrid_recovery = bool(self.sparse_groups)
        if self.hybrid_recovery and not self.full_groups:
            raise ValueError("Hybrid TLRU recovery requires a dense Full group")
        self.alignment_tokens = int(self.managers[0].scheduler_block_size)
        if self.hybrid_recovery and any(m.use_eagle for m in self.managers):
            raise ValueError("Hybrid TLRU recovery does not support speculative lookahead")
        # The original implementation uses one conversion from its first group.
        # V4 requires the same token thresholds converted at each group's real
        # logical span. Only this dimensional compatibility adaptation is added.
        first = self.group_parameters[0]
        self.author = build_author_pool(num_gpu_blocks=self.pool.num_gpu_blocks,
            hash_block_size=int(self.pool.hash_block_size),
            tlru_xi_blocks=first["xi_blocks"], tlru_qhat_blocks=first["qhat_blocks"])
        if self.author.null_block.block_id != self.pool.null_block.block_id:
            raise ValueError("Native and author null block IDs differ")
        self.originals = {name: getattr(self.pool, name) for name in
                          ("get_new_blocks", "touch", "free_blocks", "reset_prefix_cache")}
        self.original_free = cache_manager.free
        self.context = None
        self.release_plan = None
        self.last_recovery_plan = None
        self.counters = Counter()
        self.reset_epoch = 0
        self.audit_path = str(audit_path or os.environ.get("TLRU_AUDIT_PATH", ""))
        if self.audit_path:
            self.audit_path = self.audit_path.replace("{pid}", str(os.getpid()))
            Path(self.audit_path).parent.mkdir(parents=True, exist_ok=True)
        self.pool.get_new_blocks = self.get_new_blocks
        self.pool.touch = self.touch
        self.pool.free_blocks = self.free_blocks
        self.pool.reset_prefix_cache = self.reset_prefix_cache
        cache_manager.free = self.free_request
        self.group_original_free = []
        for group_id, manager in enumerate(self.managers):
            original = manager.free
            self.group_original_free.append(original)
            def free_group(request_id, *, _manager=manager, _group_id=group_id,
                           _original=original):
                if self.context is not None:
                    raise RuntimeError("Nested TLRU release context")
                # Keep the full native block table including null placeholders.
                # Compacting the SWA list would move the author's TEL boundary.
                table = _manager.req_to_blocks.get(request_id, ())
                self.context = (_group_id, table)
                try:
                    return _original(request_id)
                finally:
                    self.context = None
            manager.free = free_group
        cache_manager._tlru_native_bridge = self
        self.assert_consistent()
        self.audit("installed", snapshot=self.snapshot())
        atexit.register(self.close)

    def audit(self, event, **fields):
        if self.audit_path:
            record = dict(event=event, timestamp=time.time(), pid=os.getpid(),
                          reset_epoch=self.reset_epoch, **fields)
            with open(self.audit_path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    def _match_refs(self, blocks):
        for block in blocks:
            if (not block.is_null and block.ref_cnt !=
                    self.author.blocks[block.block_id].ref_cnt):
                raise RuntimeError(f"Native/author TLRU reference drift on page {block.block_id}")

    def _request_hash(self, request, group_id, block_index):
        """Native manager block positions already use original-token spans."""
        span = int(self.managers[group_id].block_size)
        index = (block_index + 1) * span // self.pool.hash_block_size - 1
        if index < 0 or index >= len(request.block_hashes):
            return None
        return request.block_hashes[index]

    def _hybrid_release_plan(self, request):
        """Close the original dense B-prefix over real sparse dependencies.

        The author rule remains unchanged. This only prevents it declaring a
        necessary auxiliary state TEL-safe when the dense proof assumes the
        first B pages alone establish a valid restore point.
        """
        if not self.hybrid_recovery:
            return None
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
        primary = self.full_groups[0]
        manager = self.managers[primary]
        history = len(manager.req_to_blocks.get(request.request_id, ()))
        parameters = self.group_parameters[primary]
        boundary = max(0, history + parameters["qhat_blocks"] - parameters["xi_blocks"]) * manager.block_size
        common = dict(request_id=request.request_id, full_group=primary,
                      full_history_blocks=history, author_B_tokens=boundary,
                      computed_tokens=int(request.num_computed_tokens),
                      restore_tokens=None, critical_ids=set())
        if boundary == 0:
            common["restore_tokens"] = 0
            return common
        # Full groups retain their complete allocated prefix; verify its hash
        # residency once. Packed backing aliases do not change physical IDs.
        maximum = int(request.num_computed_tokens) // self.alignment_tokens * self.alignment_tokens
        full_blocks = {}
        for group_id in self.full_groups:
            m = self.managers[group_id]
            valid = []
            for index, block in enumerate(m.req_to_blocks.get(request.request_id, ())):
                if (index + 1) * m.block_size > maximum:
                    break
                h = self._request_hash(request, group_id, index)
                if block.is_null or h is None or not self.pool.cached_block_hash_to_block.contain(
                        make_block_hash_with_group_id(h, group_id), block.block_id):
                    maximum = min(maximum, index * m.block_size)
                    break
                valid.append(block)
            maximum = min(maximum, len(valid) * m.block_size)
            full_blocks[group_id] = valid
        start = (boundary + self.alignment_tokens - 1) // self.alignment_tokens * self.alignment_tokens
        # At fixed xi=4096 this scans at most the dense TEL-tail's aligned
        # candidates, not the full request. Each sparse check needs only its
        # actual native contiguous tail (2/2/2/16 pages in this V4 geometry).
        for candidate in range(start, maximum + 1, self.alignment_tokens):
            dependencies = set()
            for group_id in self.sparse_groups:
                m = self.managers[group_id]
                need = m._contiguous_blocks_for_hit(m.sliding_window, m.block_size, False)
                end = candidate // m.block_size
                group_blocks = []
                for index in range(max(0, end - need), end):
                    h = self._request_hash(request, group_id, index)
                    cached = None if h is None else self.pool.get_cached_block(h, [group_id])
                    if cached is None:
                        break
                    group_blocks.append(cached[0])
                if len(group_blocks) != min(need, end):
                    break
                dependencies.update(block.block_id for block in group_blocks)
            else:
                for group_id, blocks in full_blocks.items():
                    dependencies.update(block.block_id for block in
                        blocks[:candidate // self.managers[group_id].block_size])
                common.update(restore_tokens=candidate, critical_ids=dependencies)
                return common
        return common

    def _normal_hashless_native_order(self, values):
        """Mirror native scratch release order inside normal only.

        Safe-before-normal selection stays the unchanged author method. Dense
        ports retain their original author ordering; this adaptation concerns
        the hybrid managers' new native scratch-recycling lifecycle.
        """
        if not self.hybrid_recovery:
            return
        from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
        unhashed = [self.author.blocks[b.block_id] for b in values
                    if not b.is_null and b.ref_cnt == 0 and b.block_hash is None
                    and not self.author.blocks[b.block_id].is_tel_safe]
        for block in unhashed:
            self.author.free_block_queue.remove(block)
        # The pinned older author queue lacks prepend_n; execute the genuine
        # current-native operation on its identical intrusive queue fields.
        FreeKVCacheBlockQueue.prepend_n(self.author.free_block_queue, unhashed)
        self.counters["native_normal_hashless_prepend_pages"] += len(unhashed)

    def _restore_newly_freed_dependencies(self, values):
        if self.release_plan is None:
            return
        critical = self.release_plan["critical_ids"]
        uncertified = self.release_plan["restore_tokens"] is None
        # Rebuild just this release's normal batch in original suffix-first
        # order, preserving other normal entries and the unchanged safe queue.
        normal = []
        promoted = 0
        uncertified_promoted = 0
        for value in values:
            block = self.author.blocks[value.block_id]
            if value.is_null or block.ref_cnt != 0:
                continue
            if block.is_tel_safe and (block.block_id in critical or (uncertified and value.block_hash is not None)):
                self.author.tel_safe_queue.remove(block)
                block.is_tel_safe = False
                if uncertified:
                    uncertified_promoted += 1
                else:
                    promoted += 1
                normal.append(block)
            elif not block.is_tel_safe:
                self.author.free_block_queue.remove(block)
                normal.append(block)
        self.author.free_block_queue.append_n(normal)
        self.counters["hybrid_dependency_pages_removed_from_safe"] += promoted
        self.counters["hybrid_uncertified_cached_pages_retained_normal"] += uncertified_promoted

    def get_new_blocks(self, num_blocks):
        if self.pool.get_num_free_blocks() != self.author.get_num_free_blocks():
            raise RuntimeError("Native/author TLRU free page counts differ")
        safe_count = min(num_blocks, self.author.tel_safe_queue.num_free_blocks)
        # Selection runs the author's unchanged get_new_blocks method. The
        # mirror is cache-disabled solely because native vLLM owns all hashes.
        selected = self.author.get_new_blocks(num_blocks)
        native = [self.pool.blocks[block.block_id] for block in selected]
        if any(block.is_null or block.ref_cnt != 0 for block in native):
            raise RuntimeError("Author TLRU selected a live or null physical page")
        # Reorder just the chosen IDs, then execute genuine native allocation.
        # This is an operative allocator hook, not a shadow-score simulation.
        for block in native:
            self.pool.free_block_queue.remove(block)
        self.pool.free_block_queue.prepend_n(native)
        cached = sum(block.block_hash is not None for block in native)
        result = self.originals["get_new_blocks"](num_blocks)
        if [b.block_id for b in result] != [b.block_id for b in native]:
            raise RuntimeError("Native allocation did not use author-selected IDs")
        self._match_refs(result)
        self.counters["allocations"] += 1
        self.counters["allocated_physical_pages"] += num_blocks
        self.counters["allocated_from_tel_safe"] += safe_count
        self.counters["allocated_from_normal"] += num_blocks-safe_count
        self.counters["physical_cached_page_reuses"] += cached
        return result

    def touch(self, blocks):
        values = list(blocks)
        self.originals["touch"](values)
        self.author.touch([self.author.blocks[block.block_id] for block in values])
        self._match_refs(values)
        self.counters["touched_physical_references"] += len(values)

    def free_blocks(self, ordered_blocks, evict_first=False):
        values = list(ordered_blocks)
        mirrors = [self.author.blocks[block.block_id] for block in values]
        self._match_refs(values)
        if self.context is not None and self.context[1]:
            group_id, table = self.context
            history = len(table)
            # Native 0.34 drops the leading null prefix before reversing.
            # The suffix keeps its original positions under the author policy.
            trimmed = history - len(values)
            if trimmed < 0 or any(not block.is_null for block in table[:trimmed]):
                raise RuntimeError("Native group release omitted a physical block")
            parameters = self.group_parameters[group_id]
            self.author.tlru_xi_blocks = parameters["xi_blocks"]
            self.author.tlru_qhat_blocks = parameters["qhat_blocks"]
            safe_before = self.author.tel_safe_queue.num_free_blocks
            normal_before = self.author.free_block_queue.num_free_blocks
            self.author.free_blocks_tlru(mirrors, history)
            self._restore_newly_freed_dependencies(values)
            self.counters["completion_group_releases"] += 1
            self.counters["released_to_tel_safe"] += self.author.tel_safe_queue.num_free_blocks-safe_before
            self.counters["released_to_normal"] += self.author.free_block_queue.num_free_blocks-normal_before
        else:
            # Native skipped/SWA pages may become free before request release.
            # The author's ordinary free_blocks remains the rule at that point.
            self.author.free_blocks(mirrors)
            self.counters["ordinary_early_releases"] += 1
        self.originals["free_blocks"](values, evict_first=evict_first)
        self._normal_hashless_native_order(values)
        self._match_refs(values)
        self.counters["released_physical_references"] += len(values)

    def free_request(self, request):
        if self.release_plan is not None:
            raise RuntimeError("Nested TLRU request release")
        self.release_plan = self._hybrid_release_plan(request)
        if self.release_plan is not None:
            plan = self.release_plan
            self.last_recovery_plan = {k:v for k,v in plan.items() if k != "critical_ids"}
            self.last_recovery_plan["critical_physical_pages"] = len(plan["critical_ids"])
            self.counters["hybrid_release_plans"] += 1
            self.counters["hybrid_feasible_restore_points"] += plan["restore_tokens"] is not None
            self.counters["hybrid_no_feasible_restore_point"] += plan["restore_tokens"] is None
            dependency_before = self.counters["hybrid_dependency_pages_removed_from_safe"]
            uncertified_before = self.counters["hybrid_uncertified_cached_pages_retained_normal"]
            # A shared dependency can already be free in the author safe
            # queue. Its physical page must satisfy the same closure rule.
            for block_id in sorted(plan["critical_ids"]):
                block = self.author.blocks[block_id]
                if block.ref_cnt == 0 and block.is_tel_safe:
                    self.author.tel_safe_queue.remove(block)
                    block.is_tel_safe = False
                    self.author.free_block_queue.append_n([block])
                    self.counters["hybrid_existing_dependencies_removed_from_safe"] += 1
        try:
            result = self.original_free(request)
        finally:
            self.release_plan = None
        if self.hybrid_recovery:
            self.last_recovery_plan.update(
                restore_point_certified=plan["restore_tokens"] is not None,
                dependency_pages_removed_from_safe=self.counters["hybrid_dependency_pages_removed_from_safe"]-dependency_before,
                uncertified_cached_pages_retained_normal=self.counters["hybrid_uncertified_cached_pages_retained_normal"]-uncertified_before)
            self.audit("hybrid_recovery_qualification", **self.last_recovery_plan)
        self.counters["request_release_calls"] += 1
        self.audit("request_released", request_id=request.request_id,
                   computed_tokens=int(request.num_computed_tokens),
                   snapshot=self.snapshot(verify=False))
        return result

    def reset_prefix_cache(self):
        result = self.originals["reset_prefix_cache"]()
        if result:
            if not self.author.reset_prefix_cache():
                raise RuntimeError("Native reset succeeded but author reset failed")
            self.audit("cold_reset_completed", snapshot=self.snapshot())
            self.reset_epoch += 1
            self.counters.clear()
            self.last_recovery_plan = None
        return result

    def assert_consistent(self):
        self._match_refs(self.pool.blocks)
        expected = {block.block_id for block in self.pool.blocks
                    if not block.is_null and block.ref_cnt == 0}
        native = list(queue_blocks(self.pool.free_block_queue))
        normal = list(queue_blocks(self.author.free_block_queue))
        safe = list(queue_blocks(self.author.tel_safe_queue))
        native_ids = [block.block_id for block in native]
        ids = [block.block_id for block in normal+safe]
        if (len(ids) != len(set(ids)) or set(ids) != expected or
                len(native_ids) != len(set(native_ids)) or set(native_ids) != expected):
            raise RuntimeError("Native/author TLRU free-page census differs")
        if any(block.ref_cnt != 0 or block.is_null for block in normal+safe):
            raise RuntimeError("Author TLRU queued a live or null page")
        return True

    def snapshot(self, *, verify=True):
        if verify:
            self.assert_consistent()
        return dict(schema="flexkv.tlru.native.v1", method="tlru",
            upstream_commit=UPSTREAM_COMMIT, native_version="0.34.0",
            xi_tokens=self.xi_tokens, qhat_tokens=self.qhat_tokens,
            parameter_source="author_enablement_example_and_qhat_default",
            v4_millisecond_slo_calibration=False,
            group_parameters=self.group_parameters,
            mixed_group_adaptation="author_ceil_per_native_logical_group_span",
            hybrid_recovery_dependency_closure=self.hybrid_recovery,
            normal_hashless_order=("native_prepend_inside_normal_only" if self.hybrid_recovery else "unchanged_author"),
            last_recovery_plan=self.last_recovery_plan,
            total_physical_pages=self.pool.num_gpu_blocks,
            free_physical_pages=self.pool.get_num_free_blocks(),
            tel_safe_pages=self.author.tel_safe_queue.num_free_blocks,
            normal_pages=self.author.free_block_queue.num_free_blocks,
            physical_census_verified=verify, reset_epoch=self.reset_epoch,
            counters=dict(self.counters))

    def close(self):
        self.audit("shutdown", snapshot=self.snapshot())
