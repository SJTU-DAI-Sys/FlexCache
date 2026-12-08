# SPDX-License-Identifier: Apache-2.0
"""Official UniCache SimpleHYBRID policy, isolated from native vLLM imports.

The author classes below are verbatim source extractions, not a new score.
The adapter supplies a real monotonic clock and native physical-page metadata.
Both experimental UniCache arms instantiate exactly this one global policy.
"""
from __future__ import annotations

from collections import deque
from contextvars import ContextVar
from copy import copy
from enum import Enum
from functools import lru_cache
import heapq
import logging
import math
import os
import random
import time
from types import SimpleNamespace
from typing import Dict, List, Tuple, Union
import numpy as np

logger = logging.getLogger(__name__)
Evictor = object
# Select the author's timer abstraction, supplied with actual monotonic seconds.
# This does not run a virtual-time simulator or rescale time/model parameters.
_CLOCK = ContextVar("unicache_clock", default=time.monotonic)
_TRACKER = ContextVar("unicache_constructor_tracker")
GLOBAL_TIMER = SimpleNamespace(get_current_time=lambda: _CLOCK.get()())
GLOBAL_SIMULATOR_CONFIG = SimpleNamespace(
    simulator_enable_virtual_time=True, eviction_policy="SimpleHYBRID")
GLOBAL_ONLINE_OPT_HELPER = None

def get_global_output_simulator():
    return _TRACKER.get()



class TaskType(str, Enum):
    MULTI_TURN_TEXT = "multi_turn_text"
    MULTI_TURN_FILE = "multi_turn_file"
    MULTI_TURN_IMAGE = "multi_turn_image"
    MULTI_TURN_SEARCH = "multi_turn_search"
    MULTI_TURN_AGENTIC = "multi_turn_agentic"

    SINGLE_TURN = "single_turn"
    SINGLE_TURN_RANDOM = "single_turn_random"

    DEFAULT = "default"

@lru_cache(maxsize=8)
def _cached_lognorm_params(mu: float, sigma: float):
    """Cache lognormal parameters to avoid recomputation."""
    return mu, sigma, sigma * math.sqrt(2.0)

def _cached_lognorm_cdf(x: float, mu: float, sigma: float) -> float:
    """Compute CDF of lognormal distribution using fast erf-based approximation."""
    if x <= 0:
        return 0.0
    mu, sigma, denom = _cached_lognorm_params(mu, sigma)
    z = (math.log(x) - mu) / denom
    #  CDF
    return 0.5 * (1.0 + math.erf(z))

TASK_CONFIG = {
    TaskType.MULTI_TURN_TEXT: (4.77, 1.279, "text"),
    TaskType.MULTI_TURN_IMAGE: (4.4449, 1.09066, "image"),
    TaskType.MULTI_TURN_SEARCH: (4.961663, 1.13877, "search"),
    TaskType.MULTI_TURN_FILE: (5.07658, 1.06383, "file"),
    TaskType.MULTI_TURN_AGENTIC: (1.81, 1.092, "agentic"),
}
# === Cached helper functions ===
_INV_HALF_LIFE = 1.0 / 600
#  decay
_PRECOMPUTED_DECAY = [math.exp(-t * _INV_HALF_LIFE) for t in range(20000)]

class SimpleHYBRIDlockMetaData:

    def __init__(self,
                 content_hash: int,
                 num_hashed_tokens: int,
                 last_accessed: float,
                 access_count: int,
                 task_type: TaskType,
                 is_decode: bool,
                 next_use: int = None):
        self.content_hash = content_hash
        self.num_hashed_tokens = num_hashed_tokens
        self.last_accessed = last_accessed
        self.task_type = task_type
        self.is_decode = is_decode
        self.access_count = access_count
        self.next_use = next_use

    def _print(self):
        print(self.__repr__())

    def __repr__(self):
        return f"SimpleHYBRIDlockMetaData(content_hash={self.content_hash}, num_hashed_tokens={self.num_hashed_tokens}, last_accessed={self.last_accessed}, task_type={self.task_type}, is_decode={self.is_decode})"

    def calculate_priority(self, max_offset=None, alpha_balance=None):
        if GLOBAL_SIMULATOR_CONFIG.simulator_enable_virtual_time:
            cur_time = GLOBAL_TIMER.get_current_time()
        else:
            cur_time = time.time()
        if alpha_balance is None or not isinstance(alpha_balance, dict):
            raise ValueError("alpha_balance must be provided as a dict")
        if max_offset is None or max_offset == 0:
            max_offset = 1
        elapsed = cur_time - self.last_accessed
        e = int(elapsed)
        get_cdf = _cached_lognorm_cdf
        task_cfg = TASK_CONFIG.get(self.task_type)

        if task_cfg is not None:
            mu, sigma, alpha_key = task_cfg
            alpha = alpha_balance.get(alpha_key, 1.0)
            reuse_prob = 1.0 - get_cdf(e, mu, sigma)
            if os.getenv("SimpleHYBRID_Disable_HIT_EFFICIENCY", "0") == "0":
                return alpha * reuse_prob
            else:
                return reuse_prob
        if self.task_type == TaskType.SINGLE_TURN:
            alpha = alpha_balance.get("single", 1.0)
            offset_factor = 1.0 - self.num_hashed_tokens / (max_offset or 1)
            offset_factor = max(0.0, min(1.0, offset_factor))
            if os.getenv("SimpleHYBRID_Disable_Single_Time_Decay", "0") == "0":
                d = _PRECOMPUTED_DECAY[e] if e < len(
                    _PRECOMPUTED_DECAY) else math.exp(-elapsed *
                                                      _INV_HALF_LIFE)
                return offset_factor * alpha * d
            else:
                if os.getenv("SimpleHYBRID_Disable_HIT_EFFICIENCY",
                             "0") == "0":
                    return offset_factor * alpha
                else:
                    return offset_factor
        return None

class SimpleHYBRIDEvictor(Evictor):
    CLEANUP_THRESHOLD = 50

    def __init__(self):
        self.free_table: Dict[int, SimpleHYBRIDlockMetaData] = {}
        self.priority_queue: Dict[str, Union[deque, List[Tuple]]] = {
            "evict_first": [],
            "single": [],
            "text": [],
            "file": [],
            "image": [],
            "search": [],
            "agentic": [],
        }
        self.DECAY_QUEUES = [
            "single", "text", "file", "image", "search", "agentic"
        ]
        self.MULTI_TURN_QUEUES = ["text", "file", "image", "search", "agentic"]
        self.SINGLE_TURN_QUEUES = ["single"]
        self.alpha_single = 1.0
        self.alpha_text = 1.0
        self.alpha_file = 1.0
        self.alpha_image = 1.0
        self.alpha_search = 1.0
        self.alpha_agentic = 1.0
        self.alpha_balance = {
            "single": self.alpha_single,
            "text": self.alpha_text,
            "file": self.alpha_file,
            "image": self.alpha_image,
            "search": self.alpha_search,
            "agentic": self.alpha_agentic,
        }
        self.max_num_first_offset = 2048
        self.output_simulator = get_global_output_simulator()
        self._last_alpha_update_step = -1
        if GLOBAL_SIMULATOR_CONFIG.eviction_policy == "SimpleHYBRID-OPT":
            self.OPTHelper = GLOBAL_ONLINE_OPT_HELPER
            self.enable_hybrid_opt = True
        else:
            self.enable_hybrid_opt = False

    def _get_next_use(self, content_hash):
        return self.OPTHelper._get_next_use(content_hash)

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    def _select_queue_name(self, block: SimpleHYBRIDlockMetaData) -> str:
        if block.task_type == TaskType.MULTI_TURN_TEXT:
            return "text"

        if block.task_type == TaskType.MULTI_TURN_FILE:
            return "file"

        if block.task_type == TaskType.MULTI_TURN_IMAGE:
            return "image"

        if block.task_type == TaskType.MULTI_TURN_SEARCH:
            return "search"

        if block.task_type == TaskType.MULTI_TURN_AGENTIC:
            return "agentic"

        if block.task_type == TaskType.SINGLE_TURN:
            if block.is_decode:
                return "evict_first"
            else:
                return "single"

        if block.task_type == TaskType.SINGLE_TURN_RANDOM:
            return "evict_first"
        raise ValueError(f"Unknown task type: {block.task_type}")

    def evict(self) -> Tuple[int, int]:
        if self.enable_hybrid_opt:
            return self._opt_evict()
        else:
            return self._naive_evict()

    def _opt_evict(self) -> Tuple[int, int]:
        if len(self.free_table) == 0:
            raise ValueError("No usable cache memory left")

        # === Step 1. evict from evict_first ===
        q = self.priority_queue["evict_first"]
        while q:
            neg_next_use, neg_tokens, last_accessed, block_id, content_hash = heapq.heappop(
                q)
            if block_id not in self.free_table:
                continue
            block = self.free_table.get(block_id)
            if (block.content_hash == content_hash
                    and block.last_accessed == last_accessed):
                self.free_table.pop(block_id)
                logger.debug("Evicted block %d from evict_first", block_id)
                return block_id, content_hash
        # === Step 2. evict from decay queues ===
        candidates: Dict[str, int] = {}
        for name in self.DECAY_QUEUES:
            q = self.priority_queue[name]
            # find one candidate for each queue
            while q:
                if name in self.MULTI_TURN_QUEUES:
                    neg_next_use, last_accessed, neg_tokens, block_id, content_hash = heapq.heappop(
                        q)
                elif name in self.SINGLE_TURN_QUEUES:
                    neg_next_use, neg_tokens, access_count, last_accessed, block_id, content_hash = heapq.heappop(
                        q)
                else:
                    raise ValueError(f"Unknown queue name: {name}")
                block = self.free_table.get(block_id)
                if block and (block.last_accessed == last_accessed
                              and block.content_hash == content_hash):
                    candidates[name] = block_id
                    break

        if len(candidates) > 0:
            step = self.output_simulator.step_track
            if step % 10 == 0 and step != self._last_alpha_update_step:
                self.update_alpha_balance()
                self._last_alpha_update_step = step
            # first compare neg_next_use
            best_name, evicted_id, next_use, evicted_score, evicted_offset = None, None, -float(
                "inf"), float("inf"), 0
            if len(candidates) == 1:
                evicted_id = next(iter(candidates.values()))
                evicted_block = self.free_table.pop(evicted_id)
                return evicted_id, evicted_block.content_hash
            else:
                for name, block_id in candidates.items():
                    block = self.free_table[block_id]
                    score = block.calculate_priority(self.max_num_first_offset,
                                                     self.alpha_balance)
                    # 1. Prefer block with larger next_use
                    if block.next_use > next_use:
                        best_name, evicted_id, next_use, evicted_score, evicted_offset = name, block_id, block.next_use, score, block.num_hashed_tokens
                    elif block.next_use == next_use:
                        if score < evicted_score:
                            best_name, evicted_id, next_use, evicted_score, evicted_offset = name, block_id, block.next_use, score, block.num_hashed_tokens
                        elif score == evicted_score:
                            if block.num_hashed_tokens > evicted_offset:
                                best_name, evicted_id, next_use, evicted_score, evicted_offset = name, block_id, block.next_use, score, block.num_hashed_tokens
                # Evict the lowest-priority candidate
                evicted_block = self.free_table.pop(evicted_id)
                # Put the rest back into their queues
                for name, block_id in candidates.items():
                    if block_id == evicted_id:
                        continue
                    block = self.free_table[block_id]
                    if name in self.MULTI_TURN_QUEUES:
                        heapq.heappush(self.priority_queue[name], (
                            -block.next_use,
                            block.last_accessed,
                            -block.num_hashed_tokens,
                            block_id,
                            block.content_hash,
                        ))
                    elif name in self.SINGLE_TURN_QUEUES:
                        heapq.heappush(
                            self.priority_queue[name],
                            (
                                -block.next_use,
                                -block.num_hashed_tokens,
                                block.access_count,
                                block.last_accessed,
                                block_id,
                                block.content_hash,
                            ),
                        )
                    else:
                        raise ValueError(f"Unknown queue name: {name}")
            logger.debug(f"Evict block {evicted_id} from queue {best_name}")
            return evicted_id, evicted_block.content_hash

    def _naive_evict(self) -> Tuple[int, int]:
        if len(self.free_table) == 0:
            raise ValueError("No usable cache memory left")

        # === Step 1. evict from evict_first ===
        q = self.priority_queue["evict_first"]
        while q:
            neg_tokens, last_accessed, block_id, content_hash = heapq.heappop(
                q)
            if block_id not in self.free_table:
                continue
            block = self.free_table.get(block_id)
            if (block.content_hash == content_hash
                    and block.last_accessed == last_accessed):
                self.free_table.pop(block_id)
                logger.debug("Evicted block %d from evict_first", block_id)
                return block_id, content_hash

        # === Step 2. evict from decay queues ===
        candidates: Dict[str, int] = {}
        for name in self.DECAY_QUEUES:
            q = self.priority_queue[name]
            # find one candidate for each queue
            while q:
                if name in self.MULTI_TURN_QUEUES:
                    last_accessed, neg_tokens, block_id, content_hash = heapq.heappop(
                        q)
                elif name in self.SINGLE_TURN_QUEUES:
                    neg_tokens, access_count, last_accessed, block_id, content_hash = heapq.heappop(
                        q)
                else:
                    raise ValueError(f"Unknown queue name: {name}")
                block = self.free_table.get(block_id)
                if block and (block.last_accessed == last_accessed
                              and block.content_hash == content_hash):
                    candidates[name] = block_id
                    break
        if len(candidates) > 0:
            step = self.output_simulator.step_track
            if step % 10 == 0 and step != self._last_alpha_update_step:
                self.update_alpha_balance()
                self._last_alpha_update_step = step

            best_name, evicted_id, evicted_score, evicted_offset = None, None, float(
                "inf"), 0
            if len(candidates) == 1:
                evicted_id = next(iter(candidates.values()))
                evicted_block = self.free_table.pop(evicted_id)
                return evicted_id, evicted_block.content_hash
            else:
                for name, block_id in candidates.items():
                    block = self.free_table[block_id]
                    score = block.calculate_priority(self.max_num_first_offset,
                                                     self.alpha_balance)
                    if score < evicted_score:
                        best_name, evicted_id, evicted_score, evicted_offset = name, block_id, score, block.num_hashed_tokens
                    elif abs(score - evicted_score) <= 1e-9:
                        if block.num_hashed_tokens > evicted_offset:
                            best_name, evicted_id, evicted_score, evicted_offset = name, block_id, score, block.num_hashed_tokens
                # Evict the lowest-priority candidate
                evicted_block = self.free_table.pop(evicted_id)
                # Put the rest back into their queues
                for name, block_id in candidates.items():
                    if block_id == evicted_id:
                        continue

                    block = self.free_table[block_id]
                    if name in self.MULTI_TURN_QUEUES:
                        heapq.heappush(self.priority_queue[name], (
                            block.last_accessed,
                            -block.num_hashed_tokens,
                            block_id,
                            block.content_hash,
                        ))
                    elif name in self.SINGLE_TURN_QUEUES:
                        heapq.heappush(
                            self.priority_queue[name],
                            (
                                -block.num_hashed_tokens,
                                block.access_count,
                                block.last_accessed,
                                block_id,
                                block.content_hash,
                            ),
                        )
                    else:
                        raise ValueError(f"Unknown queue name: {name}")
            logger.debug(f"Evict block {evicted_id} from queue {best_name}")
            return evicted_id, evicted_block.content_hash
        raise ValueError(
            "[CacheManager] No usable cache memory left!\n"
            f"Free blocks: {len(self.free_table)}\n"
            f"Evict-first queue: {len(self.priority_queue['evict_first'])}\n"
            f"Single-turn queue: {len(self.priority_queue['single'])}\n"
            f"Text queue: {len(self.priority_queue['text'])}\n"
            f"File queue: {len(self.priority_queue['file'])}\n"
            f"Image queue: {len(self.priority_queue['image'])}\n"
            f"Search queue: {len(self.priority_queue['search'])}\n"
            f"Agentic queue: {len(self.priority_queue['agentic'])}\n")

    def _naive_add(self, block_id: int, content_hash: int,
                   num_hashed_tokens: int, last_accessed: float,
                   access_count: int, task_type: TaskType, is_decode: bool):

        self.free_table[block_id] = SimpleHYBRIDlockMetaData(
            content_hash, num_hashed_tokens, last_accessed, access_count,
            task_type, is_decode)
        block = self.free_table[block_id]
        queue_name = self._select_queue_name(block)
        logger.debug(
            f"Evictor add block_id { block_id},  task_type {task_type},  queue_name {queue_name}"
        )
        q = self.priority_queue[queue_name]
        if queue_name == "evict_first":
            heapq.heappush(
                q, (-num_hashed_tokens, last_accessed, block_id, content_hash))
        elif queue_name in self.MULTI_TURN_QUEUES:
            heapq.heappush(q, (
                last_accessed,
                -num_hashed_tokens,
                block_id,
                content_hash,
            ))
        elif queue_name in self.SINGLE_TURN_QUEUES:
            heapq.heappush(q, (
                -num_hashed_tokens,
                access_count,
                last_accessed,
                block_id,
                content_hash,
            ))
        else:
            raise NotImplementedError(f"Unknown queue: {queue_name}")

    def _opt_add(self, block_id: int, content_hash: int,
                 num_hashed_tokens: int, last_accessed: float,
                 access_count: int, task_type: TaskType, is_decode: bool):
        next_use = self._get_next_use(content_hash)
        self.free_table[block_id] = SimpleHYBRIDlockMetaData(
            content_hash, num_hashed_tokens, last_accessed, access_count,
            task_type, is_decode, next_use)
        block = self.free_table[block_id]
        queue_name = self._select_queue_name(block)
        logger.debug(
            f"Evictor add block_id { block_id},  task_type {task_type},  queue_name {queue_name}"
        )
        q = self.priority_queue[queue_name]
        if queue_name == "evict_first":
            heapq.heappush(q, (-next_use, -num_hashed_tokens, last_accessed,
                               block_id, content_hash))
        elif queue_name in self.MULTI_TURN_QUEUES:
            heapq.heappush(q, (
                -next_use,
                last_accessed,
                -num_hashed_tokens,
                block_id,
                content_hash,
            ))
        elif queue_name in self.SINGLE_TURN_QUEUES:
            heapq.heappush(q, (
                -next_use,
                -num_hashed_tokens,
                access_count,
                last_accessed,
                block_id,
                content_hash,
            ))
        else:
            raise NotImplementedError(f"Unknown queue: {queue_name}")

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float, access_count: int, task_type: TaskType,
            is_decode: bool):

        if self.enable_hybrid_opt:
            self._opt_add(block_id, content_hash, num_hashed_tokens,
                          last_accessed, access_count, task_type, is_decode)
        else:
            self._naive_add(block_id, content_hash, num_hashed_tokens,
                            last_accessed, access_count, task_type, is_decode)

    def update(self, block_id: int, last_accessed: float, task_type: TaskType,
               is_decode: bool):
        self.free_table[block_id].last_accessed = last_accessed
        self.free_table[block_id].access_count += 1
        self.free_table[block_id].task_type = task_type
        self.free_table[block_id].is_decode = is_decode

    def _cleanup_if_necessary(self):
        total_len = sum(len(q) for q in self.priority_queue.values())
        if total_len > SimpleHYBRIDEvictor.CLEANUP_THRESHOLD * len(
                self.free_table):
            self._cleanup()

    def _cleanup(self):
        new_queues = {
            "evict_first":
            [],  # Single-turn: DECODE / PREFILL_NOT_SHARED sorted by offset
            "single": [],  # Single-turn: PREFILL_SHARED
            "text": [],  # Multi-turn TEXT
            "file": [],  # Multi-turn FILE
            "image": [],  # Multi-turn Chat
            "search": [],  # Multi-turn SEARCH
            "agentic": [],  # Multi-turn Agentic
        }
        if self.enable_hybrid_opt:
            for block_id, block in self.free_table.items():
                queue_name = self._select_queue_name(block)
                if queue_name == "evict_first":
                    new_queues[queue_name].append(
                        (-block.next_use, -block.num_hashed_tokens,
                         block.last_accessed, block_id, block.content_hash))

                elif queue_name in self.MULTI_TURN_QUEUES:
                    # LRU
                    new_queues[queue_name].append((
                        -block.next_use,
                        block.last_accessed,
                        -block.num_hashed_tokens,
                        block_id,
                        block.content_hash,
                    ))
                elif queue_name in self.SINGLE_TURN_QUEUES:
                    new_queues[queue_name].append((
                        -block.next_use,
                        -block.num_hashed_tokens,
                        block.access_count,
                        block.last_accessed,
                        block_id,
                        block.content_hash,
                    ))
                else:
                    raise NotImplementedError(f"Unknown queue: {queue_name}")
        else:
            for block_id, block in self.free_table.items():
                queue_name = self._select_queue_name(block)
                if queue_name == "evict_first":
                    new_queues[queue_name].append(
                        (-block.num_hashed_tokens, block.last_accessed,
                         block_id, block.content_hash))

                elif queue_name in self.MULTI_TURN_QUEUES:
                    # LRU
                    new_queues[queue_name].append((
                        block.last_accessed,
                        -block.num_hashed_tokens,
                        block_id,
                        block.content_hash,
                    ))
                elif queue_name in self.SINGLE_TURN_QUEUES:
                    new_queues[queue_name].append((
                        -block.num_hashed_tokens,
                        block.access_count,
                        block.last_accessed,
                        block_id,
                        block.content_hash,
                    ))
                else:
                    raise NotImplementedError(f"Unknown queue: {queue_name}")

        self.priority_queue.clear()
        self.priority_queue.update(new_queues)

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError(
                "Attempting to remove block that's not in the evictor")
        self.free_table.pop(block_id)

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)

    def update_alpha_balance(self, smooth=0.1, eps=1e-3, T=0.2):
        """
        Dynamically update the priority weights (α) for different workload types
        based on online hit-token statistics.
        Args:
            smooth (float): Smoothing factor for exponential moving average. 
                            Closer to 1 → slower updates, more stability.
            eps (float): Small constant to avoid division by zero.
            T (float): Temperature factor controlling the sensitivity of balance 
                    adjustment. Smaller T → more sensitive changes.
        """
        # === 1️⃣ Check simulator attributes ===
        if not hasattr(self,
                       "output_simulator") or self.output_simulator is None:
            raise ValueError(
                "HYBRIDEvictor: output_simulator not set, cannot update α.")
        if not hasattr(self.output_simulator, "tracked_hit_stats"):
            raise ValueError("output_simulator missing tracked_hit_stats.")
        # === 2️⃣ Collect hit-token statistics ===
        # hit_stats: {queue_name: [hit_tokens, ...]}
        hit_stats = self.output_simulator.tracked_hit_stats
        total_hit = {q: float(np.sum(hits)) for q, hits in hit_stats.items()}
        total_all = sum(total_hit.values()) + eps
        # === 3️⃣ Compute cache occupancy ratio ===
        total_cache = len(self.free_table) + eps
        capacity_ratio = {
            q: len(self.priority_queue.get(q, [])) / total_cache
            for q in total_hit
        }
        hit_efficiency = {}
        valid_efficiency = {}  # ✅ 仅保留参与归一化的有效项
        for q in total_hit:
            hits = total_hit[q]
            cap = capacity_ratio.get(q, 0.0)
            if hits > 0 and cap > 0:
                eff = (hits / total_all) / (cap + eps)
                hit_efficiency[q] = eff
                valid_efficiency[q] = eff
            else:
                # 对无效队列保留当前 α，不纳入统计
                hit_efficiency[q] = 0.0

        # === 5️⃣ Normalize and temperature-scale ===
        if len(valid_efficiency) == 0:
            logger.warning(
                "[AlphaBalance] All queues have zero efficiency; skip update.")
            return

        eff_values = np.array(list(valid_efficiency.values()))
        mean_eff = np.mean(eff_values) + eps
        scaled = (eff_values / mean_eff)**(1 / T)

        # === 6️⃣ Compute adaptive clipping bounds ===
        mean_val = np.mean(scaled)
        std_val = np.std(scaled)
        lower = max(0.001, mean_val - 2 * std_val)
        upper = min(10.0, mean_val + 2 * std_val)

        # === 7️⃣ Smoothly update α (EMA-based) ===
        new_alpha = {}
        valid_keys = list(valid_efficiency.keys())
        for i, q in enumerate(valid_keys):
            prev = getattr(self, f"alpha_{q}", 1.0)
            val = scaled[i]
            updated = smooth * prev + (1 - smooth) * val
            updated = float(np.clip(updated, lower, upper))
            setattr(self, f"alpha_{q}", updated)
            new_alpha[q] = updated

        for q in total_hit:
            if q not in valid_efficiency:
                new_alpha[q] = getattr(self, f"alpha_{q}", 0)

        # === 8️⃣ Occasionally log the updates ===
        self.alpha_balance = new_alpha
        if random.random() < 0.1:
            msg = "[AlphaBalance] Updated (hit_token-based): " + ", ".join(
                f"{k}={v:.3f}" for k, v in new_alpha.items())
            msg += " | hit_eff=" + ", ".join(f"{k}={hit_efficiency[k]:.3f}"
                                             for k in hit_efficiency)
            msg += " | hit_token=" + ", ".join(f"{k}={total_hit[k]:.0f}"
                                               for k in total_hit)
            logger.info(msg)


class AuthorHitTracker:
    """Only the data fields required by the original update_hit_rates method."""
    def __init__(self):
        self.request_id_2_conv_key_map = {}
        self.request_id_2_hit_rate_map = {}
        self.request_id_2_hit_count_map = {}
        self.global_hit_tokens_num = self.global_tokens = self.step_track = 0
        self.DECAY_QUEUES = ["single", "text", "file", "image", "search", "agentic"]
        self.tracked_hit_stats = {q:deque(maxlen=500) for q in self.DECAY_QUEUES}


    def update_hit_rates(self, request_id: str, computed_token: int,
                             prompt_token: int) -> None:
            """
                Update the prefix cache hit rate for a specific request.
    
                This function records the cache performance of a new request during its prefilling phase.
                Each request is processed only once for hit rate tracking to avoid double counting.
                Called in vllm/core/scheduler.py
                Args:
                    request_id (str): Unique identifier assigned by vLLM for the request.
                    computed_token (int): Number of tokens that hit the KV cache (cache hits).
                    prompt_token (int): Total number of tokens in the prompt sequence.
    
            """
    
            if request_id not in self.request_id_2_hit_rate_map:
                # Compute the hit rate for the current request
                hit_rate = computed_token / prompt_token
                logger.debug(
                    "[Simulator] Request ID: {}, Hit Tokens: {}, Total Tokens: {}, Hit Rate: {:.2f}%"
                    .format(request_id, computed_token, prompt_token,
                            hit_rate * 100))
                # Update global counters for total hits and total tokens
                # Used to compute global hit rate = global_hit_tokens_num / global_tokens
                self.global_hit_tokens_num += computed_token
                self.global_tokens += prompt_token
    
                # Track the number of requests processed so far
                self.step_track += 1
                # Record mapping between request and its (hit, total) token pair
                self.request_id_2_hit_count_map[request_id] = (computed_token,
                                                               prompt_token)
    
                # Identify the workload type (e.g., ShareGPT, alfred, others)
                # for workload-aware statistics
                conv_key = self.request_id_2_conv_key_map[request_id]
                key_id = self.parser_conv_key(conv_key)[0]
                if key_id.startswith(
                    ("ShareGPT-multi-turn", "text_ShareGPT-multi-turn")):
                    active_queue = "text"
                elif key_id.startswith("image_ShareGPT-multi-turn"):
                    active_queue = "image"
                elif key_id.startswith("search_ShareGPT-multi-turn"):
                    active_queue = "search"
                elif key_id.startswith("file_ShareGPT-multi-turn"):
                    active_queue = "file"
                elif key_id.startswith("alfred_"):
                    active_queue = "agentic"
                else:
                    active_queue = "single"
                # Update the hit rate for the active queue
                logger.debug(f"key_id {key_id} | active_queue {active_queue}")
                self.tracked_hit_stats[active_queue].append(computed_token)
                decay_factor = 0.95
                for q in self.tracked_hit_stats.keys():
                    if q != active_queue and len(self.tracked_hit_stats[q]) > 0:
                        decayed = [
                            x * decay_factor for x in self.tracked_hit_stats[q]
                        ]
                        self.tracked_hit_stats[q].clear()
                        self.tracked_hit_stats[q].extend(decayed)
    
                # Store hit rate in per-request map
                self.request_id_2_hit_rate_map[request_id] = hit_rate
                session_id, turn = self.parser_conv_key(conv_key)
                logger.debug(
                    "[Simulator] Updated hit rate: request_id=%s, session=%s, turn=%s, hit_rate=%.2f%%",
                    request_id,
                    session_id,
                    turn,
                    hit_rate * 100,
                )

    def parser_conv_key(self, conv_key: str) -> tuple[str, int]:
            # Expected format: id_<some_id>_turn_<turn>
            # Safe even if id contains "_"
            if "_turn_" not in conv_key:
                raise ValueError(f"Invalid conversation key format: {conv_key}")
            id_part, turn_str = conv_key.rsplit("_turn_", 1)
            id_str = id_part.removeprefix("id_")
            return id_str, int(turn_str)


AUTHOR_SOURCE_SHA256 = {
    'UniCache/vllm/core/evictor.py': '9a57aa362e1bb30a9bbd7063a08c85dd0cdb0bf04acd6382b7071ae251304bc3',
    'UniCache/vllm/simulator/output_simulator.py': 'a5dadab71c555f66a73969c4603374b75edde8d52da8f31adb667016c1ebddf9',
    'UniCache/vllm/simulator/hybrid_utils.py': '438605bbcfcf7fcd62f53e3b7c4ec902b1367ad8cf50915cad9943c18f49e38c',
}

class _LengthOnly:
    def __init__(self, length): self.length = length
    def __len__(self): return self.length


class UniCachePolicy:
    """One global official evictor, optionally filtered by legal physical IDs.

    Protected heap entries remain present for the author's queue-length alpha
    inputs. Stale entries remain selectable so only native hash/time validity
    removes them. No per-region alpha, task queue or score is instantiated.
    """
    TASKS = tuple(task.value for task in TaskType if task is not TaskType.DEFAULT)
    _CONV_PREFIX = {
        TaskType.MULTI_TURN_TEXT: "text_ShareGPT-multi-turn_",
        TaskType.MULTI_TURN_FILE: "file_ShareGPT-multi-turn_",
        TaskType.MULTI_TURN_IMAGE: "image_ShareGPT-multi-turn_",
        TaskType.MULTI_TURN_SEARCH: "search_ShareGPT-multi-turn_",
        TaskType.MULTI_TURN_AGENTIC: "alfred_",
        TaskType.SINGLE_TURN: "Code-",
        TaskType.SINGLE_TURN_RANDOM: "apps_",
    }

    def __init__(self, clock=time.monotonic):
        for name in ("SimpleHYBRID_Disable_HIT_EFFICIENCY", "SimpleHYBRID_Disable_Single_Time_Decay"):
            if os.environ.get(name, "0") != "0":
                raise ValueError(f"Official UniCache baseline requires {name}=0")
        self.clock = clock
        self.hit_tracker = AuthorHitTracker()
        token = _TRACKER.set(self.hit_tracker)
        try:
            self.evictor = SimpleHYBRIDEvictor()
        finally:
            _TRACKER.reset(token)
        self.retained = {q:[] for q in self.evictor.priority_queue}
        self._native_alpha = self.evictor.update_alpha_balance
        self.evictor.update_alpha_balance = self._update_alpha
        self.evictions = 0
        self.restricted_evictions = 0
        self.alpha_updates = 0
        self.last_details = {}

    @staticmethod
    def task(task_type):
        task = TaskType(task_type)
        if task is TaskType.DEFAULT:
            raise ValueError("UniCache task type must come from explicit source metadata")
        return task

    def add(self, block_id, content_hash, num_hashed_tokens, last_accessed,
            access_count, task_type, is_decode):
        if block_id in self.evictor.free_table:
            self.evictor.remove(block_id)
        self.evictor.add(block_id, content_hash, num_hashed_tokens,
            last_accessed, access_count, self.task(task_type), bool(is_decode))

    def remove(self, block_id):
        if block_id in self.evictor.free_table:
            self.evictor.remove(block_id)

    def update(self, block_id, last_accessed, task_type, is_decode):
        self.evictor.update(block_id, last_accessed, self.task(task_type), bool(is_decode))

    def record_hit(self, request_id, task_type, hit_tokens, prompt_tokens):
        if not 0 <= hit_tokens <= prompt_tokens or prompt_tokens <= 0:
            raise ValueError("Invalid native request hit observation")
        if request_id not in self.hit_tracker.request_id_2_conv_key_map:
            self.hit_tracker.request_id_2_conv_key_map[request_id] = (
                "id_" + self._CONV_PREFIX[self.task(task_type)] + request_id + "_turn_0")
        self.hit_tracker.update_hit_rates(request_id, int(hit_tokens), int(prompt_tokens))

    @staticmethod
    def _entry_time(queue, entry):
        return entry[0] if queue in ("text", "file", "image", "search", "agentic") else entry[-3]

    def _set_mask(self, allowed_ids):
        e = self.evictor
        if allowed_ids is None:
            for q in e.priority_queue:
                if self.retained[q]:
                    e.priority_queue[q].extend(self.retained[q])
                    self.retained[q] = []
                    heapq.heapify(e.priority_queue[q])
            return
        allowed_ids = frozenset(allowed_ids)
        if not any(i in allowed_ids for i in e.free_table):
            raise RuntimeError("Capacity mask contains no legal UniCache page")
        for q in e.priority_queue:
            selectable, protected = [], []
            for entry in e.priority_queue[q] + self.retained[q]:
                block = e.free_table.get(entry[-2])
                valid = (block is not None and block.content_hash == entry[-1]
                    and block.last_accessed == self._entry_time(q, entry))
                (protected if valid and entry[-2] not in allowed_ids else selectable).append(entry)
            heapq.heapify(selectable)
            heapq.heapify(protected)
            e.priority_queue[q], self.retained[q] = selectable, protected

    def _update_alpha(self, *args, **kwargs):
        e = self.evictor
        queues = e.priority_queue
        e.priority_queue = {q:_LengthOnly(len(entries)+len(self.retained[q]))
            for q,entries in queues.items()}
        try:
            self._native_alpha(*args, **kwargs)
            self.alpha_updates += 1
        finally:
            e.priority_queue = queues

    def evict(self, allowed_ids=None):
        self._set_mask(allowed_ids)
        e = self.evictor
        token = _CLOCK.set(self.clock)
        try:
            result = e.evict()
        finally:
            _CLOCK.reset(token)
        self.evictions += 1
        self.restricted_evictions += allowed_ids is not None
        self.last_details = dict(alpha_balance=dict(e.alpha_balance),
            author_step=self.hit_tracker.step_track,
            last_alpha_update_step=e._last_alpha_update_step,
            restricted=allowed_ids is not None)
        return result

    def snapshot(self):
        e = self.evictor
        return dict(schema="flexkv.vllm.unicache.v1", policy="official_SimpleHYBRID",
            source_sha256=dict(AUTHOR_SOURCE_SHA256),
            clock="actual_monotonic_seconds_no_rescaling", free_pages=len(e.free_table),
            queue_lengths={q:len(entries)+len(self.retained[q]) for q,entries in e.priority_queue.items()},
            alpha_balance=dict(e.alpha_balance), max_num_first_offset=e.max_num_first_offset,
            author_step=self.hit_tracker.step_track, last_alpha_update_step=e._last_alpha_update_step,
            hit_tokens=self.hit_tracker.global_hit_tokens_num,
            prompt_tokens=self.hit_tracker.global_tokens,
            evictions=self.evictions, restricted_evictions=self.restricted_evictions,
            alpha_updates=self.alpha_updates,
            tracked_hit_sums={q:float(np.sum(hits)) for q,hits in self.hit_tracker.tracked_hit_stats.items()},
            metadata_semantics="native_group_logical_prefix_end_not_physical_page_token_count")


def build_policy(clock=time.monotonic):
    return UniCachePolicy(clock=clock)
