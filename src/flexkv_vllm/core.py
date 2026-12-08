"""Engine-independent capacity decisions with bounded, causal reuse evidence.

Physical capacity is in usable native blocks. Evidence remains in logical input
tokens and must use an explicit, validated model-specific token window. No KV
pages, refcounts, hashes, queues or request scheduler state are modified here.
"""
from __future__ import annotations

from collections import Counter, deque
import math

from .config import FlexKVConfig


def lower_simplex_projection(values: dict[str, float], lower: float) -> dict[str, float]:
    """Project observed fractions onto the simplex with a per-label lower bound."""
    if not values or not 0 <= lower <= 1 / len(values):
        raise ValueError("infeasible lower simplex")
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("nonfinite ratio evidence")
    mass = 1 - len(values) * lower
    if mass <= 1e-15:
        return {r: 1 / len(values) for r in values}
    shifted = {r: v - lower for r, v in values.items()}
    running = theta = 0.0
    for rank, value in enumerate(sorted(shifted.values(), reverse=True), 1):
        running += value
        candidate = (running - mass) / rank
        if value > candidate:
            theta = candidate
    projected = {r: lower + max(v - theta, 0) for r, v in shifted.items()}
    recipient = max(projected, key=projected.__getitem__)
    projected[recipient] += 1 - sum(projected.values())
    return projected


def minimum_simplex_projection(values: dict[str, float],
                               minima: dict[str, float]) -> dict[str, float]:
    """Project onto label-specific minima; preserve the legacy symmetric path."""
    if not values or set(values) != set(minima):
        raise ValueError("minimum simplex labels must match")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in minima.values()):
        raise ValueError("invalid simplex minimum")
    mass = 1 - sum(minima.values())
    if mass < 0:
        raise ValueError("infeasible minimum simplex")
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("nonfinite ratio evidence")
    if len(set(minima.values())) == 1:
        return lower_simplex_projection(values, next(iter(minima.values())))
    if mass == 0:
        return dict(minima)
    shifted = {r: v - minima[r] for r, v in values.items()}
    running = theta = 0.0
    for rank, value in enumerate(sorted(shifted.values(), reverse=True), 1):
        running += value
        candidate = (running - mass) / rank
        if value > candidate:
            theta = candidate
    projected = {r: minima[r] + max(v - theta, 0) for r, v in shifted.items()}
    recipient = max(projected, key=lambda r: projected[r] - minima[r])
    projected[recipient] += 1 - sum(projected.values())
    return projected


def apportion(capacity: int, ratios: dict[str, float]) -> dict[str, int]:
    """Largest-remainder native block quotas in stable label order."""
    if capacity < 0 or not math.isclose(sum(ratios.values()), 1, abs_tol=1e-12):
        raise ValueError("invalid capacity or ratio sum")
    raw = {r: capacity * v for r, v in ratios.items()}
    result = {r: math.floor(v) for r, v in raw.items()}
    order = {r: i for i, r in enumerate(ratios)}
    remainder = capacity - sum(result.values())
    if not 0 <= remainder <= len(ratios):
        raise ValueError("inconsistent fractional quotas")
    winners = sorted(ratios, key=lambda r: (-(raw[r] - result[r]), order[r]))
    for region in winners[:remainder]:
        result[region] += 1
    return result


class CapacityController:
    """Choose legal capacity donors while retaining the native eviction policy."""

    def __init__(self, config: FlexKVConfig, capacity_blocks: int,
                 evidence_window_tokens: float):
        if capacity_blocks <= 0 or not math.isfinite(evidence_window_tokens) or evidence_window_tokens <= 0:
            raise ValueError("native capacity and evidence window must be positive")
        self.config = config
        self.regions = config.regions
        self.capacity_blocks = int(capacity_blocks)
        self.evidence_window_tokens = float(evidence_window_tokens)
        self.ratios = (dict(config.fixed_ratios) if config.mode == "fixed" and config.fixed_ratios
                       else {r: 1 / len(self.regions) for r in self.regions})
        if config.capacity_initial_agent_ratio is not None:
            self.ratios = dict(agent=config.capacity_initial_agent_ratio,
                               request=1.0 - config.capacity_initial_agent_ratio)
        self.counters: Counter[str] = Counter()
        self._window = deque()
        self._clock = 0.0
        self._saved = {r: 0.0 for r in self.regions}
        self._demand = {r: 0.0 for r in self.regions}
        self.last_target = dict(self.ratios)
        self.last_tier = "shared_global"

    def quotas(self) -> dict[str, int]:
        """Internal read-only quotas, recomputed only when their inputs change.

        Include ordered ratio values in the key: ties retain apportion's label
        order, and direct in-place ratio updates cannot leave a stale cache.
        """
        key = (self.capacity_blocks, tuple(self.ratios.items()))
        if getattr(self, "_quota_cache_key", None) != key:
            self._quota_cache_value = apportion(self.capacity_blocks, self.ratios)
            self._quota_cache_key = key
        return self._quota_cache_value

    def commit(self, region: str, count: float, hit: float, historical: float = 0):
        """Commit one GPU-confirmed complete input; the adapter gates request IDs."""
        if region not in self.regions or any(not math.isfinite(v) for v in (count, hit, historical)):
            raise ValueError("unknown region or nonfinite input evidence")
        if not 0 <= hit <= count or not 0 <= historical <= count:
            raise ValueError("input evidence exceeds the completed input")
        new_tokens = float(count - hit)
        weight = min(new_tokens, self.evidence_window_tokens)
        scale = weight / new_tokens if new_tokens else 1.0
        demand = float(count) * scale
        saved = float(max(hit, historical)) * scale
        remove = max(self._clock + weight - self.evidence_window_tokens, 0.0)
        while self._window and (
            remove > 0 or (self._window[0][0] == 0 and self._clock + weight >= self.evidence_window_tokens)
        ):
            old_weight, old_demand, old_saved = self._window.popleft()
            take = min(remove, old_weight)
            fraction = take / old_weight if old_weight else 1.0
            for r in self.regions:
                self._demand[r] = max(0.0, self._demand[r] - old_demand[r] * fraction)
                self._saved[r] = max(0.0, self._saved[r] - old_saved[r] * fraction)
            self._clock = max(0.0, self._clock - take)
            remove = max(0.0, remove - take)
            if take < old_weight:
                self._window.appendleft((old_weight-take,
                    {r: v*(1-fraction) for r, v in old_demand.items()},
                    {r: v*(1-fraction) for r, v in old_saved.items()}))
            else:
                self.counters["expired_evidence_records"] += 1
        if not self._window:
            self._demand = {r: 0.0 for r in self.regions}
            self._saved = {r: 0.0 for r in self.regions}
        if weight == 0 and self._window:
            self._window[-1][1][region] += demand
            self._window[-1][2][region] += saved
        else:
            self._window.append((weight,
                {r: demand if r == region else 0.0 for r in self.regions},
                {r: saved if r == region else 0.0 for r in self.regions}))
        self._clock += weight
        self._demand[region] += demand
        self._saved[region] += saved
        self.counters["committed_prefills"] += 1
        self.counters["new_input_tokens"] += new_tokens

    def refresh(self, used_by_region: dict[str, int]) -> dict[str, float]:
        """Refresh once per actual pressured allocation transaction."""
        self._validate_counts(used_by_region)
        self.counters["pressure_refreshes"] += 1
        if self.config.mode != "dynamic":
            return dict(self.ratios)
        source = self._saved
        total = sum(source.values())
        if total <= 0:
            source = used_by_region
            total = sum(source.values())
        observed = ({r: source[r]/total for r in self.regions} if total > 0 else
                    {r: 1/len(self.regions) for r in self.regions})
        target = lower_simplex_projection(observed, self.config.floor_total/len(self.regions))
        self.last_target = target
        tv = 0.5 * sum(abs(target[r]-self.ratios[r]) for r in self.regions)
        scale = min(1.0, self.config.max_transfer/tv) if tv else 1.0
        updated = {r: self.ratios[r] + scale*(target[r]-self.ratios[r]) for r in self.regions}
        if any(abs(updated[r]-self.ratios[r]) > 1e-15 for r in self.regions):
            self.counters["ratio_updates"] += 1
        self.ratios = updated
        return dict(self.ratios)

    def _validate_counts(self, values):
        if set(values) != set(self.regions) or any(not isinstance(v, int) or v < 0 for v in values.values()):
            raise ValueError("physical counts must cover all labels with nonnegative integers")
        if sum(values.values()) > self.capacity_blocks:
            raise ValueError("physical occupancy exceeds usable native capacity")

    def eligible_regions(self, incoming_region: str, used_by_region: dict[str, int],
                         evictable_by_region: dict[str, int], is_prefill: bool) -> tuple[str, ...]:
        """Return a fresh eligible union for this single physical page allocation."""
        if incoming_region not in self.regions:
            raise ValueError("unclassified incoming request")
        self._validate_counts(used_by_region)
        self._validate_counts(evictable_by_region)
        if any(evictable_by_region[r] > used_by_region[r] for r in self.regions):
            raise ValueError("evictable content exceeds resident ownership")
        all_free = tuple(r for r in self.regions if evictable_by_region[r] > 0)
        if self.config.mode == "lru":
            self.last_tier = "shared_global"
            return all_free
        quota = self.quotas()
        donors = tuple(r for r in self.regions if r != incoming_region
                       and evictable_by_region[r] > 0 and used_by_region[r] > quota[r])
        if is_prefill and used_by_region[incoming_region] < quota[incoming_region] and donors:
            self.last_tier = "restore_quota"
            self.counters["restore_quota_decisions"] += 1
            return donors
        self.last_tier = "shared_global"
        self.counters["shared_global_decisions"] += 1
        return all_free

    def snapshot(self) -> dict:
        return dict(schema="flexkv.vllm.capacity.v1", mode=self.config.mode,
            regions=list(self.regions), usable_physical_blocks=self.capacity_blocks,
            ratios=dict(self.ratios), quotas_blocks=dict(self.quotas()),
            evidence_window_tokens=self.evidence_window_tokens,
            evidence_clock_tokens=self._clock, evidence_records=len(self._window),
            saved_evidence=dict(self._saved), demand_evidence=dict(self._demand),
            last_target=dict(self.last_target), counters=dict(self.counters),
            minimum_semantics="allocation_priority_not_resident_floor_or_ceiling")


class EfficiencyCapacityController(CapacityController):
    """Two explicit capacity regions with local native-LRU victim selection.

    Author feedback is measured in hit tokens; its efficiency denominator is
    true resident physical ownership, including active pages, never heap size.
    The bridge publishes feedback only after final native batch scheduling.
    """

    QUEUES = {"agent": "agentic", "request": "text"}
    CONV_PREFIX = {"agent": "alfred_", "request": "text_ShareGPT-multi-turn_"}

    def __init__(self, config, capacity_blocks, evidence_window_tokens):
        from .unicache import AuthorHitTracker
        super().__init__(config, capacity_blocks, evidence_window_tokens)
        self.hit_tracker = AuthorHitTracker()
        self.last_efficiency = {r: 0.0 for r in self.regions}
        self.last_used = {r: 0 for r in self.regions}
        self.last_tier = "unpressured"
        self.activity = {r: 0 for r in self.regions}
        self.current_used = {r: 0 for r in self.regions}

    def set_activity(self, counts):
        self.activity = {r: int(counts.get(r, 0)) for r in self.regions}

    def observe_occupancy(self, used):
        self.current_used = dict(used)

    def capacity_debt(self, used=None):
        used = self.current_used if used is None else used
        quota = self.quotas()
        return {r: max(0, used[r] - quota[r]) for r in self.regions}

    def record_hit(self, request_id, region, hit_tokens, prompt_tokens):
        if region not in self.regions or not 0 <= hit_tokens <= prompt_tokens or prompt_tokens <= 0:
            raise ValueError("invalid classified hit feedback")
        if request_id not in self.hit_tracker.request_id_2_conv_key_map:
            self.hit_tracker.request_id_2_conv_key_map[request_id] = (
                "id_" + self.CONV_PREFIX[region] + request_id + "_turn_0")
        self.hit_tracker.update_hit_rates(request_id, int(hit_tokens), int(prompt_tokens))

    def commit(self, region, count, hit, historical=0):
        # GPU-complete accounting is separate from admission-time author
        # feedback. This controller uses neither the old evidence window nor
        # historical-prefix feedback for its target ratios.
        if region not in self.regions or not 0 <= hit <= count or historical != 0:
            raise ValueError("invalid complete input accounting")
        self.counters["committed_prefills"] += 1

    def hit_sums(self):
        return {r: float(sum(self.hit_tracker.tracked_hit_stats[self.QUEUES[r]]))
                for r in self.regions}

    def refresh(self, used_by_region):
        self._validate_counts(used_by_region)
        self.counters["pressure_refreshes"] += 1
        self.last_used = dict(used_by_region)
        hits = self.hit_sums()
        efficiency = {r: hits[r] / max(1, used_by_region[r]) for r in self.regions}
        self.last_efficiency = efficiency
        total = sum(efficiency.values())
        if total == 0:
            self.last_target = dict(self.ratios)
            return dict(self.ratios)
        observed = {r: efficiency[r] / total for r in self.regions}
        target = lower_simplex_projection(observed, self.config.floor_total / len(self.regions))
        self.last_target = target
        tv = 0.5 * sum(abs(target[r] - self.ratios[r]) for r in self.regions)
        scale = min(1.0, self.config.max_transfer / tv) if tv else 1.0
        updated = {r: self.ratios[r] + scale * (target[r] - self.ratios[r])
                   for r in self.regions}
        if any(abs(updated[r] - self.ratios[r]) > 1e-15 for r in self.regions):
            self.counters["ratio_updates"] += 1
        self.ratios = updated
        return dict(updated)

    def eligible_regions(self, incoming_region, used_by_region, evictable_by_region, is_prefill):
        if incoming_region not in self.regions:
            raise ValueError("unclassified incoming request")
        self._validate_counts(used_by_region)
        self._validate_counts(evictable_by_region)
        if any(evictable_by_region[r] > used_by_region[r] for r in self.regions):
            raise ValueError("evictable content exceeds resident ownership")
        quota = self.quotas()
        other = next(r for r in self.regions if r != incoming_region)
        excess = used_by_region[other] > quota[other] and evictable_by_region[other] > 0
        if used_by_region[incoming_region] < quota[incoming_region] and excess:
            self.last_tier = "restore_quota"
            self.counters["restore_quota_decisions"] += 1
            return (other,)
        # A class without pending/running requests may still have reusable
        # prefixes: user think time is not evidence that its cached capacity
        # is disposable. Inactivity alone never authorizes a cached donor.
        # Truly unused physical pages remain shared in the native bridge.
        if evictable_by_region[incoming_region] > 0:
            self.last_tier = "local_lru"
            self.counters["local_lru_decisions"] += 1
            return (incoming_region,)
        if excess:
            self.last_tier = "reclaim_other_excess"
            self.counters["reclaim_other_excess_decisions"] += 1
            return (other,)
        # No normal legal donor. The bridge must first search for a hashless
        # page; only unavoidable active-working-set pressure permits borrowing.
        self.last_tier = "no_normal_donor"
        self.counters["no_normal_donor_decisions"] += 1
        return ()

    def snapshot(self):
        tracker = self.hit_tracker
        return dict(schema="flexkv.vllm.efficiency_capacity.v1", mode=self.config.mode,
            capacity_feedback=self.config.capacity_feedback, idle_lending=self.config.idle_lending,
            idle_lending_semantics="unused_physical_pages_first; no_cached_reclaim_due_to_inactivity",
            cached_idle_reclaim_enabled=False,
            regions=list(self.regions), usable_physical_blocks=self.capacity_blocks,
            ratios=dict(self.ratios), quotas_blocks=dict(self.quotas()),
            last_target=dict(self.last_target), last_efficiency=dict(self.last_efficiency),
            last_refresh_used_physical_pages=dict(self.last_used), last_tier=self.last_tier,
            activity_by_region=dict(self.activity), capacity_debt_by_region=self.capacity_debt(),
            counters=dict(self.counters),
            feedback=dict(author_step=tracker.step_track,
                hit_tokens=tracker.global_hit_tokens_num, prompt_tokens=tracker.global_tokens,
                tracked_hit_sums_by_region=self.hit_sums(),
                history_lengths_by_region={r: len(tracker.tracked_hit_stats[self.QUEUES[r]])
                                          for r in self.regions},
                history_maxlen=500, inactive_class_decay=0.95),
            minimum_semantics="target_quota_with_explicit_active_pressure_exception",
            victim_selection="single_capacity_donor_then_its_native_queue_LRU")


class ConfirmedEfficiencyCapacityController(EfficiencyCapacityController):
    """Low-overhead feedback from completed, hash-confirmed prefixes.

    ``EfficiencyCapacityController`` intentionally mirrors the author's
    admission-time tracker.  That tracker is useful for reproducing the old
    path, but an admission can be preempted and its hit count is published
    before the corresponding input is known to have completed.  This variant
    keeps the same capacity and victim semantics while changing the evidence
    source:

    * only ``commit_confirmed`` calls add evidence;
    * each event is one completed input observation, so a long prompt cannot
      advance the age clock by thousands of newly allocated versions;
    * the FIFO is bounded by the usable native capacity and expires records
      incrementally, without scanning historical request records in
      ``refresh``;
    * ``saved`` is the number of reusable tokens whose native hash was still
      valid at completion.  No prompt tokens, generated tokens, or speculative
      pages enter the estimator.

    The inherited ``eligible_regions`` method still performs local native-LRU
    victim selection, unused-page sharing and quota-return behaviour. A class
    being inactive no longer permits reclaiming its within-quota cached pages.
    """

    def __init__(self, config, capacity_blocks, evidence_window_tokens):
        # Initialize the shared quota/donor state directly.  This avoids
        # constructing the admission-time author tracker (and its dependencies)
        # when the controller only consumes completion-confirmed evidence.
        CapacityController.__init__(self, config, capacity_blocks,
                                    evidence_window_tokens)
        self.last_efficiency = {r: 0.0 for r in self.regions}
        self.last_used = {r: 0 for r in self.regions}
        self.last_tier = "unpressured"
        self.activity = {r: 0 for r in self.regions}
        self.current_used = {r: 0 for r in self.regions}
        self.hit_tracker = None
        self._observation_tick = 0
        self._evidence_by_tick = {}
        self._saved_confirmed = {r: 0.0 for r in self.regions}
        self.effective_minimum_ratios = (
            dict(config.minimum_ratios) if config.minimum_ratios is not None
            else {r: config.floor_total / len(self.regions) for r in self.regions})
        # Sum-one minima define a single feasible allocation (e.g. 80/20).
        # Use it exactly, avoiding 1 - 0.8 falling just below the 0.2 minimum.
        if (config.minimum_ratios is not None
                and sum(self.effective_minimum_ratios.values()) == 1):
            self.ratios = dict(self.effective_minimum_ratios)
            self.last_target = dict(self.ratios)
        self.last_raw_target = dict(self.ratios)

    def observe_request(self, request_id):
        """Advance causal evidence time at the first native cache lookup."""
        self._observation_tick += 1
        tick = self._observation_tick
        self.counters["first_lookup_observations"] += 1
        expired_tick = tick - self.capacity_blocks
        old = self._evidence_by_tick.pop(expired_tick, None)
        if old is not None:
            for region, value in old.items():
                self._saved_confirmed[region] = max(
                    0.0, self._saved_confirmed[region] - value)
            self.counters["expired_confirmed_evidence_buckets"] += 1
        return tick

    def record_hit(self, request_id, region, hit_tokens, prompt_tokens):
        """Ignore admission-time feedback; completion is the commit point."""
        self.counters["unconfirmed_admission_feedback_ignored"] += 1

    def commit(self, region, count, hit, historical=0):
        # Keep the public CapacityController contract.  Callers that do not
        # provide completion hash evidence cannot update this estimator.
        self.commit_confirmed(region, count, hit, historical, reusable_tokens=0)

    def commit_confirmed(self, region, count, hit, historical=0,
                         reusable_tokens=0, observation_tick=None):
        if (region not in self.regions or not 0 <= hit <= count
                or not 0 <= historical <= count
                or not isinstance(reusable_tokens, int)
                or reusable_tokens < 0 or reusable_tokens > hit):
            raise ValueError("invalid confirmed input accounting")
        tick = self._observation_tick if observation_tick is None else int(observation_tick)
        if tick < 1 or tick > self._observation_tick:
            raise ValueError("completion refers to an unknown observation")
        value = float(reusable_tokens)
        cutoff = self._observation_tick - self.capacity_blocks
        if tick <= cutoff:
            self.counters["late_expired_confirmations"] += 1
        else:
            bucket = self._evidence_by_tick.setdefault(
                tick, {r: 0.0 for r in self.regions})
            bucket[region] += value
            self._saved_confirmed[region] += value
        self.counters["committed_prefills"] += 1
        self.counters["confirmed_reusable_tokens"] += reusable_tokens
        self.counters["completed_observations"] = self._observation_tick

    def refresh(self, used_by_region):
        self._validate_counts(used_by_region)
        self.counters["pressure_refreshes"] += 1
        self.last_used = dict(used_by_region)
        # Efficiency is measured only from completed, still-windowed reusable
        # hashes.  Resident physical ownership is the denominator, so a class
        # cannot gain quota merely by issuing a very long prompt.
        efficiency = {r: self._saved_confirmed[r] /
                      max(1, used_by_region[r]) for r in self.regions}
        self.last_efficiency = efficiency
        total = sum(efficiency.values())
        if total <= 0:
            self.last_raw_target = dict(self.ratios)
            self.last_target = dict(self.ratios)
            return dict(self.ratios)
        observed = {r: efficiency[r] / total for r in self.regions}
        self.last_raw_target = observed
        if self.config.minimum_ratios is None:
            target = lower_simplex_projection(
                observed, self.config.floor_total / len(self.regions))
        else:
            target = minimum_simplex_projection(observed, self.effective_minimum_ratios)
        constrained = False
        for region in self.regions:
            if observed[region] < self.effective_minimum_ratios[region] - 1e-12:
                self.counters[f"minimum_constraint_{region}_refreshes"] += 1
                constrained = True
        if constrained:
            self.counters["minimum_constraint_refreshes"] += 1
        self.last_target = target
        # Keep the same estimator, observations and local victim selection in
        # fixed/dynamic ablations. Only committing the target is disabled.
        if not self.config.capacity_adjustment_enabled:
            self.counters["capacity_adjustments_disabled"] += 1
            return dict(self.ratios)
        tv = 0.5 * sum(abs(target[r] - self.ratios[r])
                        for r in self.regions)
        scale = min(1.0, self.config.max_transfer / tv) if tv else 1.0
        updated = {r: self.ratios[r] + scale * (target[r] - self.ratios[r])
                   for r in self.regions}
        if any(abs(updated[r] - self.ratios[r]) > 1e-15
               for r in self.regions):
            self.counters["ratio_updates"] += 1
        self.ratios = updated
        return dict(updated)

    def snapshot(self):
        return dict(schema="flexkv.vllm.confirmed_efficiency_capacity.v1",
            mode=self.config.mode,
            capacity_feedback=self.config.capacity_feedback,
            capacity_adjustment_enabled=self.config.capacity_adjustment_enabled,
            initial_agent_ratio=self.config.capacity_initial_agent_ratio,
            idle_lending=self.config.idle_lending,
            idle_lending_semantics="unused_physical_pages_first; no_cached_reclaim_due_to_inactivity",
            cached_idle_reclaim_enabled=False,
            regions=list(self.regions),
            usable_physical_blocks=self.capacity_blocks,
            ratios=dict(self.ratios),
            quotas_blocks=dict(self.quotas()),
            last_target=dict(self.last_target),
            last_raw_target=dict(self.last_raw_target),
            effective_minimum_ratios=dict(self.effective_minimum_ratios),
            minimum_constraint_refreshes=self.counters["minimum_constraint_refreshes"],
            minimum_constraint_by_region={r: self.counters[f"minimum_constraint_{r}_refreshes"]
                                          for r in self.regions},
            last_efficiency=dict(self.last_efficiency),
            last_refresh_used_physical_pages=dict(self.last_used),
            last_tier=self.last_tier,
            activity_by_region=dict(self.activity),
            capacity_debt_by_region=self.capacity_debt(),
            counters=dict(self.counters),
            feedback=dict(observation_tick=self._observation_tick,
                evidence_buckets=len(self._evidence_by_tick),
                evidence_window_observations=self.capacity_blocks,
                confirmed_saved_tokens=dict(self._saved_confirmed)),
            minimum_semantics="target_quota_with_explicit_active_pressure_exception",
            victim_selection="single_capacity_donor_then_its_native_queue_LRU")


class TotalBenefitCapacityController(EfficiencyCapacityController):
    """Experimental total-prefix utility, preserving local-LRU donor rules.

    Target quotas are applied lazily by inherited capacity/idle-return rules;
    choosing a quota never clears, copies or moves physical cache content.
    There is no arbitrary percentage step cap.  Only strict positive estimated
    aggregate benefit can move the target; this is not a latency guarantee.
    """

    def __init__(self, config, capacity_blocks, evidence_window_tokens):
        CapacityController.__init__(self, config, capacity_blocks, evidence_window_tokens)
        self.last_efficiency = {r: 0.0 for r in self.regions}
        self.last_used = {r: 0 for r in self.regions}
        self.last_tier = "unpressured"
        self.activity = {r: 0 for r in self.regions}
        self.current_used = {r: 0 for r in self.regions}
        self.hit_tracker = None
        self.model = None

    def bind_native_model(self, cache):
        from .benefit import TotalBenefitModel
        self.model = TotalBenefitModel(cache, self.capacity_blocks, self.regions, self.config.floor_total)

    def record_hit(self, request_id, region, hit_tokens, prompt_tokens):
        if region not in self.regions or not 0 <= hit_tokens <= prompt_tokens or prompt_tokens <= 0:
            raise ValueError("invalid admission feedback")
        self.model.admit(request_id, region, hit_tokens, prompt_tokens)

    def refresh(self, used_by_region):
        self._validate_counts(used_by_region)
        self.counters["pressure_refreshes"] += 1
        self.last_used = dict(used_by_region)
        first, second = self.regions
        floor = self.config.floor_total / 2
        lower = apportion(self.capacity_blocks, {first: floor, second: 1 - floor})[first]
        upper = apportion(self.capacity_blocks, {first: 1 - floor, second: floor})[first]
        current = self.quotas()[first]
        chosen = self.model.choose(current, lower, upper)
        self.last_target = {first: chosen / self.capacity_blocks,
                            second: (self.capacity_blocks - chosen) / self.capacity_blocks}
        if not self.config.capacity_adjustment_enabled:
            self.counters["capacity_adjustments_disabled"] += 1
            return dict(self.ratios)
        if chosen != current:
            self.counters["ratio_updates"] += 1
            self.ratios = dict(self.last_target)
        return dict(self.ratios)

    def snapshot(self):
        ledger = self.model.ledger
        return dict(schema="flexkv.vllm.total_benefit_capacity.v3", mode=self.config.mode,
            capacity_feedback=self.config.capacity_feedback, idle_lending=self.config.idle_lending,
            idle_lending_semantics="unused_physical_pages_first; no_cached_reclaim_due_to_inactivity",
            cached_idle_reclaim_enabled=False,
            capacity_adjustment_enabled=self.config.capacity_adjustment_enabled,
            initial_agent_ratio=self.config.capacity_initial_agent_ratio,
            max_transfer_applied=False,
            future_transition_cost_calibrated=False,
            algorithm="GPU_confirmed_native_snapshot_total_prefix_utility_v3",
            regions=list(self.regions), usable_physical_blocks=self.capacity_blocks,
            ratios=dict(self.ratios), quotas_blocks=dict(self.quotas()),
            target_capacity_pages=apportion(self.capacity_blocks, self.last_target),
            estimated_delta=self.model.last_decision.get("estimated_delta", 0.0),
            last_decision=dict(self.model.last_decision),
            last_target=dict(self.last_target), last_tier=self.last_tier,
            counters=dict(self.counters),
            activity_by_region=dict(self.activity), capacity_debt_by_region=self.capacity_debt(),
            feedback=dict(observed_requests=ledger["observed_requests"],
                hit_tokens=ledger["hit_tokens"], prompt_tokens=ledger["prompt_tokens"],
                completed_requests=ledger["completed_requests"]),
            total_benefit=self.model.snapshot(),
            minimum_semantics="target_quota_and_return_priority_with_explicit_pressure_exception",
            victim_selection="single_capacity_donor_then_its_native_queue_LRU")

