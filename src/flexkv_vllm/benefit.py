"""Experimental online total-prefix benefit feedback, using native metadata.

This is a past-snapshot, class-separable estimate, not an independent native
counterfactual trajectory or a prediction of GPU latency.  Only completed GPU
input observations are published to the objective.  No KV tensors are changed.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, deque
from copy import copy
from dataclasses import dataclass
import heapq
import math
import time
from types import SimpleNamespace

from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id


@dataclass
class PageVersion:
    generation: int
    physical_id: int
    region: str
    creator: str
    active: bool = True
    recency: int = 0
    block_hash: object = None
    end: int = 0
    group_id: int = -1
    confirmed: bool = False


@dataclass
class WindowEvent:
    region: str
    start: int
    end: int
    deltas: dict[int, float]
    weight: float = 1.0


class ReadOnlyCapacityPool:
    def __init__(self, native_pool, entries, capacity, active_cost):
        self.hash_block_size = native_pool.hash_block_size
        self.null_block = native_pool.null_block
        self.entries = entries
        self.capacity = capacity
        self.active_cost = active_cost

    def get_cached_block(self, block_hash, kv_cache_group_ids):
        if self.capacity < self.active_cost:
            return None
        result = []
        for group in kv_cache_group_ids:
            key = make_block_hash_with_group_id(block_hash, group)
            item = self.entries.get(key)
            if item is None or item[0] > self.capacity:
                return None
            result.append(item[1])
        return result


class TotalBenefitModel:
    """Maximize the sum of two GPU-confirmed native complete-prefix curves.

    The shared evidence clock counts completed INPUT tokens (including hits),
    never allocations, hashless churn, generated tokens or requests.  Its budget
    is one physical-pool capacity times the largest native full-prefix page
    span.  This hardware-scaled prediction horizon is explicit and experimental;
    it is not asserted to be optimal.  Expiration trims a request proportionally
    when the window boundary falls inside that request's input-token interval.

    Each request captures a pre-write shadow snapshot once.  Successful batch
    admission stages it; completed prefill publishes it.  A rejected admission
    or forgotten/preempted request publishes no future observation.
    """

    def __init__(self, cache_manager, capacity, regions, floor_total):
        self.cache = cache_manager
        self.capacity = int(capacity)
        self.regions = tuple(regions)
        if self.capacity <= 0 or len(self.regions) != 2:
            raise ValueError("total-prefix benefit requires two regions and positive capacity")
        self.floor_total = floor_total
        managers = self.cache.coordinator.single_type_managers
        # RSWAManager inherits FullAttentionManager but is a recycled window,
        # so only the non-window full-prefix managers define the token scale.
        full_spans = [int(m.block_size) for m in managers
                      if any(t.__name__ == "FullAttentionManager" for t in type(m).__mro__)
                      and not any(t.__name__ == "RSWAManager" for t in type(m).__mro__)]
        if not full_spans:
            # Small native test doubles may expose manager.spec instead.  Real
            # supported V4 layouts take the FullAttentionManager branch above.
            full_spans = [int(m.block_size) for m in managers
                          if "FullAttention" in type(getattr(m, "kv_cache_spec", None)).__name__]
        if not full_spans:
            raise ValueError("total-prefix benefit requires a native full-prefix cache group")
        self.full_prefix_span_tokens = max(full_spans)
        self.window_budget_tokens = self.capacity * self.full_prefix_span_tokens
        self.current: dict[int, PageVersion] = {}
        self.history = {r: {} for r in regions}
        self._inactive_heap = {r: [] for r in regions}
        self._generation = self._recency = 0
        self.pending_curves = {}
        self.admitted = {}
        self._admitted_prompts = {}
        self.clock = 0
        self.events = deque()
        self.steps = {r: {} for r in regions}
        self.optimal_intervals = []
        self.maximum_benefit = 0.0
        self.dirty = True
        self.counts = Counter()
        self.cpu_seconds = Counter()
        self.ledger = Counter()
        self.last_curve_points = self.last_candidate_count = 0
        self.last_active_cost = {r: 0 for r in regions}
        self.last_decision = {}
        self._compiled_bounds = None
        self._curve_indices = {r: ([], []) for r in regions}
        self._objective_intervals = []

    def _inactive(self, page):
        if page.confirmed and page.generation in self.history[page.region]:
            heapq.heappush(self._inactive_heap[page.region], (page.recency, page.generation))

    def allocated(self, physical_id, region, request_id):
        old = self.current.get(physical_id)
        if old is not None:
            old.active = False
            self._inactive(old)
        self._generation += 1
        self.current[physical_id] = PageVersion(self._generation, physical_id, region, request_id)

    def active(self, physical_id):
        page = self.current.get(physical_id)
        if page is not None:
            page.active = True

    def freed(self, physical_id):
        page = self.current.get(physical_id)
        if page is not None and page.active:
            self._recency += 1
            page.recency = self._recency
            page.active = False
            self._inactive(page)

    def retired(self, physical_id):
        # Native retirement invalidates the real hash.  A previously GPU-proven
        # version may remain past shadow evidence, with its old native recency.
        page = self.current.get(physical_id)
        if page is not None:
            page.active = False
            self._inactive(page)

    def _trim_history(self, region):
        entries, heap = self.history[region], self._inactive_heap[region]
        while len(entries) > self.capacity:
            if not heap:
                raise RuntimeError("Shadow active versions exceed native physical capacity")
            recency, generation = heapq.heappop(heap)
            page = entries.get(generation)
            if page is None or page.active or page.recency != recency:
                continue
            del entries[generation]
            self.counts["expired_shadow_versions"] += 1
        # Lazy heap invalidation is amortized and bounded, unlike re-sorting
        # the complete history after every GPU chunk confirmation.
        if len(heap) > 4 * self.capacity:
            heap[:] = [(p.recency, p.generation) for p in entries.values() if not p.active]
            heapq.heapify(heap)
            self.counts["inactive_heap_compactions"] += 1

    def confirm(self, request_id, records):
        """Accept only GPU-computed, complete, natively hashed input pages.

        records=(physical_id,generation,group,group_hash,hash_end,input_end).
        The bridge proves GPU completion through input_end.  Hashless temporary
        pages are neither retained nor used to advance the evidence clock.
        """
        started = time.perf_counter()
        touched = set()
        self.counts["confirm_calls"] += 1
        for physical_id, generation, group, block_hash, hash_end, input_end in records:
            if block_hash is None or hash_end > input_end:
                self.counts["unhashed_or_incomplete_records_ignored"] += 1
                continue
            page = self.current.get(physical_id)
            if page is None or page.generation != generation:
                raise RuntimeError("GPU-confirmed shadow page generation was reused")
            if page.confirmed and page.block_hash != block_hash:
                raise RuntimeError("Confirmed native page changed hash without allocation")
            is_new = not page.confirmed
            page.block_hash, page.end, page.group_id = block_hash, int(hash_end), int(group)
            page.confirmed = True
            self.history[page.region][generation] = page
            if is_new:
                self.counts["confirmed_hashed_page_versions"] += 1
                if not page.active:
                    self._inactive(page)
            touched.add(page.region)
        for region in touched:
            self._trim_history(region)
        self.cpu_seconds["confirm"] += time.perf_counter() - started

    def _entries(self, region, active_cost):
        entries = {}
        history = self.history[region].values()
        # Native active pages already consume active_cost physical slots.  They
        # are pinned; duplicates of their group hash add no shadow capacity.
        for page in history:
            if self.current.get(page.physical_id) is page and page.active:
                block = SimpleNamespace(block_id=page.generation, is_null=False, ref_cnt=0,
                    block_hash=page.block_hash, block_hash_num_tokens=page.end)
                entries[page.block_hash] = (active_cost, block)
        inactive_rank = 0
        ordered = sorted((p for p in history if not (self.current.get(p.physical_id) is p and p.active)),
                         key=lambda p: (p.recency, p.generation), reverse=True)
        for page in ordered:
            # The native lookup map may have several physical copies of one
            # group hash.  A hypothetical cache needs only the newest copy.
            if page.block_hash in entries:
                self.counts["duplicate_group_hash_versions_skipped"] += 1
                continue
            inactive_rank += 1
            threshold = active_cost + inactive_rank
            if threshold > self.capacity:
                break
            block = SimpleNamespace(block_id=page.generation, is_null=False, ref_cnt=0,
                block_hash=page.block_hash, block_hash_num_tokens=page.end)
            entries[page.block_hash] = (threshold, block)
        return entries

    def lookup_curve(self, request, region, active_cost, max_cache_hit_length=None):
        """Capture exact integer breakpoints within this fixed shadow snapshot.

        Native coordinator lookup enforces joint complete-prefix constraints of
        all V4 groups.  Binary interval subdivision has no percentage grid, but
        the snapshot itself is an approximate historical counterfactual.
        """
        request_id = request.request_id
        if request_id in self.admitted or request_id in self.pending_curves:
            return
        started = time.perf_counter()
        self.counts["lookup_curve_calls"] += 1
        if not self.cache.prefix_cache_lookup_enabled(request):
            self.pending_curves[request_id] = (region, {})
            self.counts["curves_generated"] += 1
            self.counts["skip_prefix_read_curves"] += 1
            self.cpu_seconds["lookup_curve"] += time.perf_counter() - started
            return
        active_cost = int(active_cost)
        self.last_active_cost[region] = active_cost
        entries = self._entries(region, active_cost)
        coordinator = copy(self.cache.coordinator)
        pool = ReadOnlyCapacityPool(self.cache.block_pool, entries, 0, active_cost)
        coordinator.block_pool = pool
        cache = {}

        def probe(capacity):
            if capacity not in cache:
                pool.capacity = capacity
                _, hit, _ = coordinator.find_longest_cache_hit(
                    request.block_hashes, min(request.num_prompt_tokens - 1, request.get_max_cache_hit_length(max_cache_hit_length)))
                cache[capacity] = int(hit)
                self.counts["native_oracle_lookups"] += 1
            return cache[capacity]

        changes = {}
        base, maximum = probe(0), probe(self.capacity)
        if base:
            changes[0] = float(base)
        intervals = [(0, self.capacity, base, maximum)]
        while intervals:
            low, high, left, right = intervals.pop()
            if right < left:
                raise RuntimeError("Native shadow prefix hit is not capacity-monotone")
            if left == right:
                continue
            if high == low + 1:
                changes[high] = float(right - left)
                continue
            middle = (low + high) // 2
            value = probe(middle)
            intervals.append((middle, high, value, right))
            intervals.append((low, middle, left, value))
        self.pending_curves[request_id] = (region, changes)
        self.last_curve_points = len(changes)
        self.counts["curves_generated"] += 1
        self.counts["curve_breakpoints"] += len(changes)
        self.cpu_seconds["lookup_curve"] += time.perf_counter() - started

    def admit(self, request_id, region, hits, prompt):
        if request_id in self.admitted:
            return
        if region not in self.regions or not 0 <= hits <= prompt or prompt <= 0:
            raise ValueError("invalid admitted input observation")
        event = self.pending_curves.pop(request_id, None)
        if event is None or event[0] != region:
            raise RuntimeError("Successful admission lacks its pre-write shadow curve")
        self.admitted[request_id] = event
        self._admitted_prompts[request_id] = int(prompt)
        self.ledger["observed_requests"] += 1
        self.ledger["hit_tokens"] += hits
        self.ledger["prompt_tokens"] += prompt

    def discard_curve(self, request_id):
        self.pending_curves.pop(request_id, None)

    def _adjust(self, region, deltas, factor):
        target = self.steps[region]
        for threshold, delta in deltas.items():
            value = target.get(threshold, 0.0) + factor * delta
            if abs(value) < 1e-9:
                target.pop(threshold, None)
            else:
                target[threshold] = value
        self.dirty = True

    def complete(self, request_id):
        event = self.admitted.pop(request_id, None)
        if event is None:
            return
        started = time.perf_counter()
        region, deltas = event
        prompt = self._admitted_prompts.pop(request_id)
        self.ledger["completed_requests"] += 1
        self.ledger["completed_input_tokens"] += prompt
        self.counts["window_update_calls"] += 1
        record = WindowEvent(region, self.clock, self.clock + prompt, dict(deltas))
        self.clock += prompt
        self.events.append(record)
        self._adjust(region, deltas, 1.0)
        cutoff = self.clock - self.window_budget_tokens
        while self.events:
            first = self.events[0]
            if first.end <= cutoff:
                self._adjust(first.region, first.deltas, -first.weight)
                self.events.popleft()
                self.counts["expired_window_events"] += 1
                continue
            if first.start < cutoff:
                weight = (first.end - cutoff) / (first.end - first.start)
                self._adjust(first.region, first.deltas, weight - first.weight)
                first.weight = weight
                self.counts["partial_window_trims"] += 1
            break
        self.cpu_seconds["window_update"] += time.perf_counter() - started

    def forget(self, request_id):
        self.pending_curves.pop(request_id, None)
        self.admitted.pop(request_id, None)
        self._admitted_prompts.pop(request_id, None)

    def _compile(self, lower, upper):
        started = time.perf_counter()
        a, b = self.regions
        for region in self.regions:
            running, thresholds, values = 0.0, [], []
            for threshold, delta in sorted(self.steps[region].items()):
                running += delta
                thresholds.append(threshold)
                values.append(running)
            self._curve_indices[region] = (thresholds, values)
        # B_A(q) increases at t; B_N(C-q) decreases at C-t+1.
        # Only these native integer boundaries can change the total objective.
        changes = Counter()
        for threshold, delta in self.steps[a].items():
            if 0 < threshold <= self.capacity:
                changes[threshold] += delta
        for threshold, delta in self.steps[b].items():
            point = self.capacity - threshold + 1
            if 0 < point <= self.capacity:
                changes[point] -= delta
        score = self._benefit(a, 0) + self._benefit(b, self.capacity)
        cursor, intervals = 0, []
        for point, delta in sorted(changes.items()):
            if abs(delta) < 1e-9:
                continue
            if max(cursor, lower) <= min(point - 1, upper):
                intervals.append((max(cursor, lower), min(point - 1, upper), score))
            score += delta
            cursor = point
        if max(cursor, lower) <= upper:
            intervals.append((max(cursor, lower), upper, score))
        self._objective_intervals = intervals
        self.maximum_benefit = max(score for _, _, score in intervals)
        self.optimal_intervals = [(lo, hi) for lo, hi, score in intervals
                                  if abs(score - self.maximum_benefit) <= 1e-9]
        self.last_candidate_count = len(intervals)
        self._compiled_bounds = (lower, upper)
        self.dirty = False
        self.counts["objective_compilations"] += 1
        self.cpu_seconds["compile_objective"] += time.perf_counter() - started

    def _benefit(self, region, capacity):
        thresholds, values = self._curve_indices[region]
        index = bisect_right(thresholds, capacity) - 1
        return values[index] if index >= 0 else 0.0

    def choose(self, current, lower, upper):
        started = time.perf_counter()
        self.counts["choose_calls"] += 1
        if not 0 <= lower <= current <= upper <= self.capacity:
            raise ValueError("Current hold quota must be within legal capacity bounds")
        if self.dirty or self._compiled_bounds != (lower, upper):
            self._compile(lower, upper)
        a, b = self.regions
        old = {a: self._benefit(a, current), b: self._benefit(b, self.capacity - current)}
        old_total = sum(old.values())
        positive = self.maximum_benefit > old_total + 1e-9
        if positive:
            options = [min(max(current, lo), hi) for lo, hi in self.optimal_intervals]
            chosen = min(options, key=lambda q: (abs(q - current), q))
        else:
            chosen = current
        new = {a: self._benefit(a, chosen), b: self._benefit(b, self.capacity - chosen)}
        signed = {r: new[r] - old[r] for r in self.regions}
        self.last_decision = dict(
            current_capacity_pages={a: current, b: self.capacity - current},
            chosen_capacity_pages={a: chosen, b: self.capacity - chosen},
            target_capacity_pages={a: chosen, b: self.capacity - chosen},
            current_estimated_saved_tokens_by_region=old,
            chosen_estimated_saved_tokens_by_region=new,
            estimated_saved_delta_by_region=signed,
            estimated_recipient_gain_tokens=sum(max(0.0, x) for x in signed.values()),
            estimated_donor_loss_tokens=sum(max(0.0, -x) for x in signed.values()),
            current_estimated_total_saved_tokens=old_total,
            chosen_estimated_total_saved_tokens=sum(new.values()),
            estimated_delta=sum(new.values()) - old_total,
            strict_positive_estimated_gain=positive,
            decision="positive_total_prefix_gain" if chosen != current else "hold",
            future_transition_cost_calibrated=False,
            future_transition_cost_tokens=None,
            max_transfer_applied=False)
        self.counts["positive_gain_decisions" if chosen != current else "hold_decisions"] += 1
        self.cpu_seconds["choose"] += time.perf_counter() - started
        return chosen

    def snapshot(self):
        return dict(model_schema="flexkv.vllm.total_utility_model.v3",
            experimental=True, objective="sum_of_two_complete_prefix_token_benefits",
            window_clock_input_tokens=self.clock, window_budget_input_tokens=self.window_budget_tokens,
            window_effective_input_tokens=min(self.clock, self.window_budget_tokens),
            window_clock_unit="GPU_completed_full_input_tokens",
            window_scale_full_prefix_span_tokens=self.full_prefix_span_tokens,
            window_scale_basis="usable_physical_pages_times_largest_native_full_prefix_page_span",
            window_scale_optimality_validated=False,
            physical_versions_created=self._generation, native_free_recency_events=self._recency,
            window_records=len(self.events),
            retained_shadow_versions={r: len(v) for r, v in self.history.items()},
            inactive_heap_entries={r: len(v) for r, v in self._inactive_heap.items()},
            maximum_estimated_hit_tokens=self.maximum_benefit,
            optimal_quota_intervals=self.optimal_intervals, candidate_count=self.last_candidate_count,
            last_curve_breakpoints=self.last_curve_points,
            pending_curves=len(self.pending_curves), admitted_pending_completion=len(self.admitted),
            counters=dict(self.counts), cpu_seconds=dict(self.cpu_seconds), ledger=dict(self.ledger),
            last_decision=dict(self.last_decision),
            future_transition_cost_calibrated=False,
            approximation="past_native_snapshot_not_independent_capacity_counterfactual; first-owner_class_separable",
            limitations=["candidate_capacities_do_not_have_independent_historical_native_trajectories",
                "shared_cross-owner_reuse_not_optimized_jointly",
                "cache_snapshot_curves_are_not_future_GPU_latency_or_SLO_predictions",
                "future_transition_recomputation_cost_not_calibrated"],
            retained_history_bound_per_region=self.capacity)
