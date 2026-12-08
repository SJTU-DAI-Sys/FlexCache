"""Bounded metadata for completed input prefixes, with no KV-page protection."""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from decimal import Decimal
from typing import Hashable, Iterable


@dataclass
class _Entry:
    owner: str
    stamp: int


class CompletedPrefixHistory:
    """Remember native prefix hashes only after GPU-confirmed complete prefill."""

    def __init__(self, capacity_entries: int, regions, floor_total: float = 0.4):
        self.regions = tuple(regions)
        if capacity_entries < 0 or not self.regions or len(set(self.regions)) != len(self.regions):
            raise ValueError("invalid history capacity or labels")
        if not 0 <= floor_total <= 1:
            raise ValueError("invalid metadata reservation")
        self.capacity_entries = int(capacity_entries)
        reserve = int(Decimal(self.capacity_entries)*Decimal(str(floor_total))/len(self.regions))
        self.reserve = {r: reserve for r in self.regions}
        self._entries: dict[Hashable, _Entry] = {}
        self._lru = {r: OrderedDict() for r in self.regions}
        self._stamp = 0
        self.counters: Counter[str] = Counter()

    def lookup(self, keys: Iterable[tuple[int, Hashable]]) -> int:
        """Lookups never refresh metadata retention and never touch physical KV."""
        self.counters["lookups"] += 1
        longest = max((end for end, key in keys if key in self._entries), default=0)
        self.counters["positive_lookups"] += longest > 0
        return longest

    def record(self, keys: Iterable[tuple[int, Hashable]], region: str,
               computed_input_tokens: int) -> int:
        if region not in self.regions or computed_input_tokens < 0:
            raise ValueError("unknown label or invalid confirmed input length")
        self.counters["record_calls"] += 1
        visited = 0
        for end, key in keys:
            if end <= 0:
                raise ValueError("input prefix boundaries must be positive")
            if end > computed_input_tokens:
                continue
            visited += 1
            if not self.capacity_entries:
                continue
            self._stamp += 1
            entry = self._entries.get(key)
            if entry:
                entry.stamp = self._stamp
                self._lru[entry.owner].move_to_end(key)
                self.counters["cross_label_refreshes"] += entry.owner != region
                continue
            if len(self._entries) == self.capacity_entries:
                self._evict(region)
            self._entries[key] = _Entry(region, self._stamp)
            self._lru[region][key] = None
            self.counters["new_entries"] += 1
        self.counters["recorded_keys"] += visited
        return visited

    def _evict(self, incoming):
        needs_reserve = len(self._lru[incoming]) < self.reserve[incoming]
        candidates = []
        for region, queue in self._lru.items():
            if not queue or (region != incoming and len(queue) <= self.reserve[region]):
                continue
            if needs_reserve and region == incoming:
                continue
            key = next(iter(queue))
            candidates.append((self._entries[key].stamp, region, key))
        if not candidates:
            queue = self._lru[incoming]
            if not queue:
                raise RuntimeError("metadata reservations have no replacement candidate")
            key = next(iter(queue))
            candidates.append((self._entries[key].stamp,incoming,key))
        _, region, key = min(candidates,key=lambda row:row[0])
        del self._lru[region][key]
        del self._entries[key]
        self.counters["evictions"] += 1

    def snapshot(self) -> dict:
        return dict(schema="flexkv.vllm.completed_prefix_history.v1",
            capacity_entries=self.capacity_entries, size_entries=len(self._entries),
            entries_by_region={r:len(q) for r,q in self._lru.items()},
            reserve_by_region=self.reserve, counters=dict(self.counters),
            owns_kv_pages=False, refresh_on_lookup=False,
            source="GPU_confirmed_complete_input_only")
