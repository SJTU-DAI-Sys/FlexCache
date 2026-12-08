"""Version-pinned native vLLM V1 capacity bridge; no model or kernel changes.

The bridge changes only which legal free page is taken under class capacity
pressure. Native hash removal, refcounts, page tables and scheduling stay native.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import atexit
import importlib.metadata
import msgspec
import os
import time
from pathlib import Path
from typing import Any

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.core.kv_cache_utils import get_group_id
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    CrossAttentionSpec,
    EncoderOnlyAttentionSpec,
    HiddenStateCacheSpec,
    UniformTypeKVCacheSpecs,
)

from .config import FlexKVConfig
from .core import (CapacityController, EfficiencyCapacityController,
                   ConfirmedEfficiencyCapacityController,
                   TotalBenefitCapacityController)
from .history import CompletedPrefixHistory
from .free_index import CachedFreeIndex
from .request_metadata import region_from_request
from .unicache import UniCachePolicy


def require_native_version() -> None:
    if importlib.metadata.version("vllm") != "0.34.0":
        raise RuntimeError("FlexKV native adapter requires official vllm==0.34.0")


def validate_execution_config(vllm_config: Any) -> None:
    """Reject execution paths whose asynchronous lifetime is not yet supported."""
    if vllm_config.scheduler_config.async_scheduling is not False:
        raise ValueError("FlexKV first native version requires async_scheduling=False")
    for attribute in ("speculative_config", "kv_transfer_config", "ec_transfer_config"):
        if getattr(vllm_config, attribute, None) is not None:
            raise ValueError(f"FlexKV first native version does not support {attribute}")
    if getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None:
        raise ValueError("FlexKV requires a single GPU block pool (HiSparse is unsupported)")
    parallel = vllm_config.parallel_config
    for attribute in ("pipeline_parallel_size", "decode_context_parallel_size", "prefill_context_parallel_size"):
        if getattr(parallel, attribute, 1) != 1:
            raise ValueError(f"FlexKV first native version requires {attribute}=1")
    if getattr(vllm_config.model_config, "is_encoder_decoder", False):
        raise ValueError("FlexKV first native version supports decoder-only models")


def validate_cache_geometry(cache_manager: Any) -> dict:
    """Verify ordinary or native packed attention layouts by physical slot.

    Packed descriptors alias a backing allocation, so their ``size`` values
    must not be summed. The native bucket layout establishes one equal-byte
    physical slot even when attention groups represent different token counts.
    """
    config = cache_manager.kv_cache_config
    if config.hisparse_host_num_blocks:
        raise ValueError("FlexKV requires a single GPU block pool")
    groups = config.kv_cache_groups
    tensors = config.kv_cache_tensors
    total = config.num_blocks
    if total != cache_manager.block_pool.num_gpu_blocks or total <= 1:
        raise ValueError("Inconsistent native shared-pool block capacity")
    if not groups or not tensors:
        raise ValueError("Native attention geometry requires groups and tensor layout")
    layers, details, known_specs = {}, [], {}
    for group_index, group in enumerate(groups):
        if getattr(group, "is_eagle_group", False):
            raise ValueError("Speculative/draft cache groups are not supported")
        wrapper = group.kv_cache_spec
        if isinstance(wrapper, UniformTypeKVCacheSpecs):
            if set(wrapper.kv_cache_specs) != set(group.layer_names):
                raise ValueError("Uniform attention group layer/spec set differs")
            children = wrapper.kv_cache_specs
        else:
            children = {name:wrapper for name in group.layer_names}
        for name in group.layer_names:
            spec = children[name]
            if not isinstance(spec, AttentionSpec) or isinstance(spec,
                    (CrossAttentionSpec, EncoderOnlyAttentionSpec, HiddenStateCacheSpec)):
                raise ValueError("Unsupported encoder, Mamba/state-space or hidden-state cache spec")
            page = int(spec.page_size_bytes)
            if name in layers or page <= 0 or int(spec.block_size) <= 0:
                raise ValueError("Invalid or repeated native attention layer")
            layers[name] = group_index
            if isinstance(wrapper, UniformTypeKVCacheSpecs) or name == group.layer_names[0]:
                known_specs[name] = spec
        details.append(dict(spec=type(wrapper).__name__, block_size=int(wrapper.block_size),
            representative_spec_page_bytes=(None if isinstance(wrapper, UniformTypeKVCacheSpecs)
                else int(wrapper.page_size_bytes))))
    # Since 0.34 every descriptor addresses the same backing allocation.
    # Group offsets restart at zero because a physical ID belongs to one group.
    size = tensors[0].size
    if size <= 0 or size % total or any(t.size != size or t.host_resident for t in tensors):
        raise ValueError("Expected one equal-slot GPU backing allocation")
    physical_bytes = size // total
    # The engine records its resolved layout. Metadata-only callers can
    # also pass the native planner output before the engine stamps that field.
    layout = KVCacheLayout[config.kv_cache_layout] if config.kv_cache_layout else None
    packed = (layout.is_block_outermost if layout is not None else
              all(t.block_stride == physical_bytes for t in tensors) and
              any(t.layer_stride < total * t.block_stride for t in tensors))
    # BHLNC interleaves heads across layers. Upstream permits this layout
    # only for uniform page sizes. A known representative distinguishes it
    # from BLHNC, where the layer stride is an entire page.
    head_interleaved = (layout == KVCacheLayout.BHLNC if layout is not None else
        packed and any(name in known_specs and tensor.layer_stride < known_specs[name].page_size_bytes
                       for tensor in tensors for name in tensor.layers))
    actual_pages, next_offset = {}, Counter()
    for tensor in tensors:
        names = tensor.layers
        if not names or any(name not in layers or name in actual_pages for name in names):
            raise ValueError("Unknown, missing or repeated native attention layer")
        group_index = layers[names[0]]
        if (any(layers[name] != group_index for name in names) or len(names) != len(set(names))
                or tensor.offset != next_offset[group_index]
                or min(tensor.layer_stride, tensor.block_stride) <= 0):
            raise ValueError("Invalid native group placement or stride")
        representative = known_specs[groups[group_index].layer_names[0]]
        if packed:
            if tensor.block_stride != physical_bytes:
                raise ValueError("Native block stride differs from the physical slot")
            width = representative.page_size_bytes if head_interleaved else tensor.layer_stride
            if head_interleaved and width % tensor.layer_stride:
                raise ValueError("Invalid head-interleaved native page stride")
            footprint = width
        else:
            if tensor.layer_stride % total:
                raise ValueError("Invalid layer-outer native layer stride")
            footprint = tensor.layer_stride // total
            if footprint % tensor.block_stride:
                raise ValueError("Invalid native block stride inside a layer")
            known = next((known_specs[name] for name in names if name in known_specs), None)
            width = known.page_size_bytes if known is not None else footprint
        if width <= 0 or width > footprint:
            raise ValueError("Invalid native layer page size")
        for name in names:
            if name in known_specs and known_specs[name].page_size_bytes != width:
                raise ValueError("Native tensor layout contradicts its layer spec")
            actual_pages[name] = width
        next_offset[group_index] += len(names) * (footprint if packed else tensor.layer_stride)
        if next_offset[group_index] > (physical_bytes if packed else size):
            raise ValueError("Native group exceeds its backing allocation")
    if not packed and max(next_offset.values()) != size:
        raise ValueError("Native layer regions differ from the backing allocation size")
    if actual_pages.keys() != layers.keys():
        raise ValueError("Attention tensor layout does not cover each native layer")
    for index, group in enumerate(groups):
        representative = details[index]["representative_spec_page_bytes"]
        if representative is not None and representative != actual_pages[group.layer_names[0]]:
            raise ValueError("Scheduler representative spec contradicts native descriptor")
        details[index]["layers"] = [dict(name=name, page_size_bytes=actual_pages[name])
            for name in group.layer_names]
    kind = "native_packed_attention" if packed else "native_ordinary_attention"
    return dict(kind=kind, cache_groups=details, native_total_blocks=total,
        usable_blocks=total-1, bytes_per_physical_slot=physical_bytes,
        usable_bytes=(total-1)*physical_bytes, tensor_descriptors=len(tensors),
        packed_tensor_sizes_are_aliases=packed,
        per_layer_bytes_source="native_tensor_layout",
        group_spec_semantics="native_scheduler_representative_or_full_worker_spec")


@dataclass
class RequestState:
    request_id: str
    region: str
    prompt_tokens: int
    first_hit_tokens: int | None = None
    # Native hash identities observed at the first lookup.  They are copied
    # before any new pages are written and revalidated at completion, so the
    # confirmed-feedback estimator never counts speculative or newly-created
    # pages as reusable evidence.
    first_hit_hashes: tuple = ()
    confirmed_reusable_tokens: int = 0
    feedback_observation_tick: int | None = None
    historical_tokens: int = 0
    input_keys: tuple = ()
    committed: bool = False
    confirmed_tokens: int = 0
    request: Any = None
    unicache_type: str | None = None
    last_scheduled: float | None = None
    scheduled_output_tokens: int = 0
    unicache_hit_recorded: bool = False
    client_request_id: str | None = None
    lookup_count: int = 0
    admission_count: int = 0


@dataclass
class UniCachePage:
    group_id: int
    num_hashed_tokens: int
    last_accessed: float
    access_count: int
    task_type: str
    is_decode: bool


@dataclass
class AllocationContext:
    request_id: str
    region: str
    is_prefill: bool
    refreshed: bool = False


class NativeCacheBridge:
    """Attach capacity accounting to an existing genuine native KVCacheManager.

    This independently constructible bridge is shared by GPU Scheduler use and
    CPU tests exercising the real native allocator. The caller must invoke
    ``confirm_processed`` only after an actual model result has been consumed.
    """

    def __init__(self, cache_manager: Any, config: FlexKVConfig):
        require_native_version()
        if config.mode == "lru" and not config.observe_lru:
            raise ValueError("LRU uses native Scheduler directly without a capacity bridge")
        if hasattr(cache_manager, "_flexkv_bridge"):
            raise RuntimeError("FlexKV bridge is already installed on this native cache")
        self.cache = cache_manager
        self.config = config
        self.regions = tuple(config.regions)
        self.pool = cache_manager.block_pool
        self.geometry = validate_cache_geometry(cache_manager)
        partial_hits = bool(getattr(cache_manager.coordinator, "enable_partial_hash_hits", False))
        if config.eviction_policy == "unicache" and partial_hits:
            raise ValueError("UniCache first native adapter does not support fine-grained partial-hit CoW")
        if config.capacity_feedback == "total_benefit" and partial_hits:
            raise ValueError("Total-benefit shadow does not support partial-hash aliases")
        self.geometry["native_partial_hash_hits_enabled"] = partial_hits
        self.block_size = int(self.pool.hash_block_size)
        if not cache_manager.enable_caching:
            raise ValueError("FlexKV capacity experiments require native prefix caching")
        self.capacity_blocks = self.pool.num_gpu_blocks - 1
        if self.capacity_blocks <= 0 or not self.pool.null_block.is_null:
            raise ValueError("Native pool must reserve its null block outside usable capacity")
        self.page_size_bytes = self.geometry["bytes_per_physical_slot"]
        window = (config.evidence_window_tokens if config.evidence_window_tokens is not None
                  else self.capacity_blocks*self.block_size)
        controller_type = (TotalBenefitCapacityController if config.mode == "efficiency_partition"
                           and config.capacity_feedback == "total_benefit" else
                           ConfirmedEfficiencyCapacityController if config.mode == "efficiency_partition"
                           and config.capacity_feedback == "confirmed_efficiency" else
                           EfficiencyCapacityController if config.mode == "efficiency_partition"
                           else CapacityController)
        self.controller = (None if config.mode in ("unicache", "lru") else
            controller_type(config, self.capacity_blocks, window))
        self.history = (CompletedPrefixHistory(self.capacity_blocks, self.regions, config.floor_total)
                        if config.history_enabled and self.controller is not None else None)
        self.policy = UniCachePolicy() if config.eviction_policy == "unicache" else None
        self.feedback = (self.controller if config.mode == "efficiency_partition" else self.policy)
        if isinstance(self.controller, TotalBenefitCapacityController):
            self.controller.bind_native_model(cache_manager)
        self.total_benefit = (self.controller.model
            if isinstance(self.controller, TotalBenefitCapacityController) else None)
        self._pending_unicache_hits: dict[str, tuple[str, int, int]] = {}
        self.page_metadata: dict[int, UniCachePage] = {}
        self.page_groups: dict[int, int] = {}
        self.used_by_group_region = Counter()
        self.evictable_by_group_region = Counter()
        self._allocation_group_id: int | None = None
        self._audit_sequence = 0
        self.states: dict[str, RequestState] = {}
        self.owners: dict[int, str] = {}
        self.used_by_region = {region:0 for region in self.regions}
        self.evictable_by_region = {region:0 for region in self.regions}
        self._evictable_owner: dict[int, str] = {}
        self.counters = Counter()
        self.reset_epoch = 0
        self.context: AllocationContext | None = None
        self._audit_stream = None
        self._audit_geometry_value = None
        self._audit_geometry_json = None
        # The native allocator calls the patched eviction hook for every
        # freshly allocated page, including brand-new hashless pages.  During
        # the verified contiguous-blank fast path the bridge synchronization
        # is provably a no-op; this flag lets the hook retain native metrics
        # and eviction behavior without repeating bridge dictionary probes.
        self._bulk_blank_allocation = False
        if config.audit_path:
            audit = Path(config.audit_path.format(pid=os.getpid()))
            audit.parent.mkdir(parents=True, exist_ok=True)
            self._audit_stream = audit.open("a", buffering=1024*1024)
        if any(not b.is_null and (b.ref_cnt or b.block_hash is not None) for b in self.pool.blocks):
            raise RuntimeError("Install FlexKV before the native cache serves requests")
        self._originals = {
            "get_computed_blocks":cache_manager.get_computed_blocks,
            "allocate_slots":cache_manager.allocate_slots,
            "free":cache_manager.free,
            "get_new_blocks":self.pool.get_new_blocks,
            "touch":self.pool.touch,
            "free_blocks":self.pool.free_blocks,
            "_maybe_evict_cached_block":self.pool._maybe_evict_cached_block,
            "reset_prefix_cache":self.pool.reset_prefix_cache,
        }
        cache_manager.get_computed_blocks = self.get_computed_blocks
        cache_manager.allocate_slots = self.allocate_slots
        cache_manager.free = self.free_request_blocks
        self.pool.get_new_blocks = self.get_new_blocks
        self.pool.touch = self.touch
        self.pool.free_blocks = self.free_blocks
        self.pool._maybe_evict_cached_block = self.maybe_evict_cached_block
        self.pool.reset_prefix_cache = self.reset_prefix_cache
        # Observe the group only around native allocation; do not change its
        # block sizing, request table, free order or retained window.
        self._group_allocate_originals = []
        for group_id, manager in enumerate(cache_manager.coordinator.single_type_managers):
            original = manager.allocate_new_blocks
            self._group_allocate_originals.append(original)
            def observe_group(*args, _group_id=group_id, _original=original, **kwargs):
                previous = self._allocation_group_id
                self._allocation_group_id = _group_id
                try:
                    return _original(*args, **kwargs)
                finally:
                    self._allocation_group_id = previous
            manager.allocate_new_blocks = observe_group
        cache_manager._flexkv_bridge = self
        # Partial-hash CoW can move hash identities without normal pool
        # eviction. Keep that uncommon path on the original queue projection.
        self._cached_free_index = (CachedFreeIndex(self.pool.free_block_queue,
            self.owners, self.regions)
            if type(self.controller) is ConfirmedEfficiencyCapacityController
            and not partial_hits else None)
        self._checkpoint("startup", verify=True)
        if self._audit_stream is not None:
            atexit.register(self.close)

    def _audit(self, event: str, **fields) -> None:
        allowed = {"startup", "before_cold_reset", "cold_reset_checkpoint", "shutdown"}
        if self._audit_stream is not None and (self.config.audit_events or event in allowed):
            self._audit_sequence += 1
            state = self.states.get(fields.get("request_id"))
            if state is not None:
                fields.setdefault("client_request_id", state.client_request_id)
                fields.setdefault("region", state.region)
            fields.setdefault("reset_epoch", self.reset_epoch)
            record = dict(event=event, sequence=self._audit_sequence,
                monotonic_s=time.monotonic(), wall_time_s=time.time(),
                **fields)
            # vLLM already depends on msgspec.  Its C encoder preserves the
            # complete JSON value while avoiding Python's repeated recursive
            # traversal and temporary dictionaries on the scheduler thread.
            encoded = msgspec.json.encode(record).decode()
            self._audit_stream.write(encoded+"\n")

    def _checkpoint(self, event: str, verify: bool = False) -> None:
        allowed = {"startup", "before_cold_reset", "cold_reset_checkpoint", "shutdown"}
        if self._audit_stream is not None and (self.config.audit_events or event in allowed):
            self._audit(event, snapshot=self.snapshot(verify=verify))
            self._audit_stream.flush()

    def close(self) -> None:
        if self._audit_stream is not None:
            try:
                self._checkpoint("shutdown", verify=True)
            finally:
                self._audit_stream.close()
                self._audit_stream = None

    def register_request(self, request: Any, region: str | None = None) -> RequestState:
        if getattr(request, "resumable", False) or getattr(request, "streaming_queue", None) is not None:
            raise ValueError("FlexKV first adapter does not support resumable/streaming input sessions")
        rid = request.request_id
        existing = self.states.get(rid)
        if existing is not None:
            if region is not None and existing.region != region:
                raise RuntimeError("Request classification changed after admission")
            return existing
        region = region if region is not None else region_from_request(request, regions=self.regions)
        if region not in self.regions:
            raise ValueError("Unclassified native request")
        state = RequestState(rid, region, int(request.num_prompt_tokens))
        state.request = request
        extra = getattr(getattr(request, "sampling_params", None), "extra_args", None) or {}
        if self.config.classifier_mode == "mlp":
            from .request_metadata import metadata_from_extra_args
            metadata = metadata_from_extra_args(extra, regions=self.regions)
            if metadata.label_source != "classifier" or metadata.classification_elapsed_ms is None:
                raise ValueError("Online cache control requires timed HTTP-frontend classifier metadata")
        state.client_request_id = extra.get("flexkv_client_request_id")
        state.unicache_type = extra.get("flexkv_unicache_type")
        if self.policy is not None:
            extra = getattr(getattr(request, "sampling_params", None), "extra_args", None) or {}
            task = extra.get("flexkv_unicache_type")
            if task is None:
                raise ValueError("UniCache requires explicit source task metadata flexkv_unicache_type")
            state.unicache_type = self.policy.task(task).value
        elif self.config.mode == "efficiency_partition":
            state.unicache_type = ("multi_turn_agentic" if region == "agent" else "multi_turn_text")
        self.states[rid] = state
        if self.config.mode == "efficiency_partition" and self.config.idle_lending:
            self.controller.set_activity(Counter(s.region for s in self.states.values()))
        self.counters["registered_requests"] += 1
        classification = {}
        if self.config.classifier_mode == "mlp":
            classification["classification"] = dict(
                region=metadata.region, label_source=metadata.label_source,
                probability=metadata.probability, features=metadata.features,
                elapsed_ms=metadata.classification_elapsed_ms,
                structural_features_ms=metadata.structural_features_ms,
                mlp_inference_ms=metadata.mlp_inference_ms,
                checkpoint_sha256=metadata.checkpoint_sha256)
        self._audit("request_registered", request_id=rid, prompt_tokens=state.prompt_tokens,
                    **classification)
        return state

    def note_scheduled(self, request_ids, now: float | None = None) -> None:
        """Record the author's per-sequence last access at native scheduling."""
        now = time.monotonic() if now is None else float(now)
        for rid in request_ids:
            state = self.states.get(rid)
            if state is not None:
                state.last_scheduled = now
                state.scheduled_output_tokens = int(state.request.num_output_tokens)

    def _seed_request_pages(self, state: RequestState) -> None:
        # UniCache/total-benefit tracker metadata is not consulted by the
        # confirmed-feedback local-LRU path. Physical ownership remains in
        # owners/page_groups and native refcounts/hashes remain authoritative.
        if self.policy is None and self.total_benefit is None:
            return
        for group_id, manager in enumerate(self.cache.coordinator.single_type_managers):
            for index, block in enumerate(manager.req_to_blocks.get(state.request_id, ())):
                if block.is_null:
                    continue
                end = (int(block.block_hash_num_tokens) if block.block_hash_num_tokens is not None
                    else (index+1)*manager.block_size)
                record = self.page_metadata.get(block.block_id)
                if record is None:
                    self.page_metadata[block.block_id] = UniCachePage(group_id, end,
                        state.last_scheduled if state.last_scheduled is not None else time.monotonic(),
                        0, state.unicache_type, end > state.prompt_tokens)
                elif record.group_id != group_id:
                    raise RuntimeError("One physical page unexpectedly belongs to multiple native groups")
                else:
                    record.num_hashed_tokens = end

    def _mark_request_pages(self, state: RequestState, only_ids=None) -> None:
        """Deferred author tracker update immediately before native release.

        Native V1 can release sparse/window pages between chunks. The same
        last-scheduled sequence metadata is applied when those pages leave the
        live table, while every logical end comes from its own native group.
        """
        if self.policy is None and self.total_benefit is None:
            return
        self._seed_request_pages(state)
        now = state.last_scheduled
        if now is None:
            # No successful schedule means no GPU access; do not invent one.
            return
        output_tokens = state.scheduled_output_tokens
        for group_id, manager in enumerate(self.cache.coordinator.single_type_managers):
            blocks = manager.req_to_blocks.get(state.request_id, ())
            decode_count = (output_tokens+manager.block_size-1)//manager.block_size
            decode_start = len(blocks)-decode_count
            for index, block in enumerate(blocks):
                if block.is_null or (only_ids is not None and block.block_id not in only_ids):
                    continue
                record = self.page_metadata[block.block_id]
                record.last_accessed = now
                record.task_type = state.unicache_type
                record.is_decode = bool(decode_count and index >= decode_start)
                if not record.is_decode:
                    record.access_count += 1
                if block.block_hash_num_tokens is not None:
                    record.num_hashed_tokens = int(block.block_hash_num_tokens)
                if self.policy is not None and block.block_id in self.policy.evictor.free_table:
                    # Mirrors the author's evictor.update path for a shared
                    # page that another sequence has already released.
                    self.policy.update(block.block_id, now, record.task_type, record.is_decode)

    def free_request_blocks(self, request: Any):
        state = self.states.get(request.request_id)
        if state is not None:
            self._mark_request_pages(state)
            if self.total_benefit is not None and not state.committed:
                self.total_benefit.confirm(state.request_id,
                    self._shadow_records(state, state.confirmed_tokens))
        previous = getattr(self, "_releasing_request", False)
        self._releasing_request = True
        try:
            return self._originals["free"](request)
        finally:
            self._releasing_request = previous

    def _input_keys(self, request: Any) -> tuple:
        # Native base hashes already include salts, LoRA and multimodal extras.
        # History contains logical input evidence and owns no physical KV pages.
        hashes = request.block_hashes
        count = int(request.num_prompt_tokens)//self.block_size
        return tuple(((index+1)*self.block_size, hashes[index])
                     for index in range(min(count, len(hashes))))

    def _lookup_hash_evidence(self, result, hit_tokens: int) -> tuple:
        """Capture only complete native hashes covered by the first hit.

        The returned records are cheap immutable metadata.  They are checked
        again at GPU completion; this method never walks the global cache
        history and never treats a newly allocated page as evidence.
        """
        if hit_tokens <= 0:
            return ()
        records = []
        for group_id, blocks in enumerate(result[0].blocks):
            manager = self.cache.coordinator.single_type_managers[group_id]
            for index, block in enumerate(blocks):
                if block.is_null or block.block_hash is None:
                    continue
                end = (int(block.block_hash_num_tokens)
                       if block.block_hash_num_tokens is not None
                       else (index + 1) * manager.block_size)
                # A hash at the first non-hit boundary is not reusable input
                # evidence for this request.
                if end <= hit_tokens:
                    records.append((group_id, block.block_id,
                                    block.block_hash, end))
        return tuple(records)

    def _confirmed_hash_tokens(self, state: RequestState) -> int:
        """Revalidate the full-prefix cache group after completed prefill.

        DeepSeek-V4 has sliding-window and compressed-state groups that keep
        only a local suffix.  Requiring each of those groups to contain a
        contiguous prefix from token zero incorrectly turns every long-prefix
        hit into a short hit.  The native coordinator's hit length is defined
        by its full-attention groups; sliding groups only need the local pages
        selected by that coordinator.  Recheck each full-attention group and
        take their common contiguous hashed prefix.
        """
        if not state.first_hit_hashes or state.confirmed_tokens <= 0:
            return 0
        by_group = {}
        for group_id, block_id, block_hash, end in state.first_hit_hashes:
            if end > state.confirmed_tokens:
                continue
            block = self.pool.blocks[block_id]
            if (block.block_hash == block_hash and not block.is_null):
                by_group.setdefault(group_id, set()).add(end)
        managers = self.cache.coordinator.single_type_managers
        full_groups = [group_id for group_id, manager in enumerate(managers)
                       if type(manager).__name__ == "FullAttentionManager"]
        # Generic fallback for cache layouts that do not expose full-attention
        # managers.  The widest native span is the closest equivalent to a
        # complete-prefix group; short sliding/compressed spans are excluded.
        if not full_groups:
            widest = max((manager.block_size for manager in managers), default=0)
            full_groups = [group_id for group_id, manager in enumerate(managers)
                           if manager.block_size == widest]
        contiguous_ends = []
        for group_id in full_groups:
            ends = by_group.get(group_id, set())
            block_size = int(self.cache.coordinator.single_type_managers[
                group_id].block_size)
            boundary = block_size
            while boundary <= state.first_hit_tokens and boundary in ends:
                boundary += block_size
            contiguous_ends.append(boundary - block_size)
        # Hybrid attention groups expose the same logical prefix through
        # multiple tables.  Count only the prefix confirmed in every group.
        return min(contiguous_ends, default=0)

    def get_computed_blocks(self, request: Any, max_cache_hit_length: int | None = None):
        state = self.register_request(request)
        first = state.first_hit_tokens is None
        if (first and isinstance(self.controller,
                                 ConfirmedEfficiencyCapacityController)):
            state.feedback_observation_tick = self.controller.observe_request(
                state.request_id)
        if self.total_benefit is not None and not state.unicache_hit_recorded:
            active_cost = self.used_by_region[state.region] - self.evictable_by_region[state.region]
            self.total_benefit.lookup_curve(request, state.region, active_cost, max_cache_hit_length)
        if first:
            state.input_keys = self._input_keys(request) if self.history is not None else ()
            # Lookup precedes native writes and cannot include this request's new cache.
            if self.history is not None and self.cache.prefix_cache_lookup_enabled(request):
                # History measures completed input, including its final token.
                # An explicit lookup cap can restrict which completed hashes count.
                limits = (request.num_prompt_tokens, request.prefix_cache_hit_limit, max_cache_hit_length)
                bound = min(value for value in limits if value is not None)
                state.historical_tokens = self.history.lookup(key for key in state.input_keys if key[0] <= bound)
        result = self._originals["get_computed_blocks"](request, max_cache_hit_length)
        if self.total_benefit is not None:
            cross_pages = sum(self.owners.get(block.block_id) != state.region
                for group in result[0].blocks for block in group if not block.is_null)
            self.counters["cross_owner_lookup_hit_pages"] += cross_pages
            self.counters["cross_owner_lookup_hit_requests"] += cross_pages > 0
        state.lookup_count += 1
        self._audit("lookup", request_id=state.request_id, lookup_ordinal=state.lookup_count,
            prompt_tokens=state.prompt_tokens, hit_tokens=int(result[1]),
            preemptions=int(getattr(request, "num_preemptions", 0)),
            group_hit_pages=[sum(not b.is_null for b in blocks) for blocks in result[0].blocks])
        if first:
            state.first_hit_tokens = int(result[1])
            if not 0 <= state.first_hit_tokens <= state.prompt_tokens:
                raise RuntimeError("Native input cache hit exceeds prompt length")
            state.first_hit_hashes = self._lookup_hash_evidence(
                result, state.first_hit_tokens)
            self.counters["first_hit_observations"] += 1
            self._audit("first_lookup", request_id=state.request_id, region=state.region,
                prompt_tokens=state.prompt_tokens, hit_tokens=state.first_hit_tokens,
                historical_tokens=state.historical_tokens,
                group_hit_pages=[sum(not b.is_null for b in blocks) for blocks in result[0].blocks],
                group_hit_block_ids=[[b.block_id for b in blocks if not b.is_null] for blocks in result[0].blocks],
                used_by_region=dict(self.used_by_region),
                used_by_group_region=self._group_census(self.used_by_group_region))
        return result

    def allocate_slots(self, request: Any, *args, **kwargs):
        state = self.register_request(request)
        if state.first_hit_tokens is None:
            raise RuntimeError("Native allocation preceded its first cache lookup")
        if self.context is not None:
            raise RuntimeError("Nested native allocation transaction")
        new_hit_tokens = kwargs.get("num_new_computed_tokens", args[1] if len(args) > 1 else 0)
        computed_before = int(request.num_computed_tokens)+int(new_hit_tokens)
        self.context = AllocationContext(state.request_id, state.region, computed_before < state.prompt_tokens)
        self.counters["allocation_transactions"] += 1
        try:
            self._seed_request_pages(state)
            result = self._originals["allocate_slots"](request, *args, **kwargs)
            if result is not None:
                self._seed_request_pages(state)
                state.admission_count += 1
                self._audit("admission", request_id=state.request_id, admission_ordinal=state.admission_count,
                    new_hit_tokens=int(new_hit_tokens), computed_before=computed_before,
                    num_computed_tokens=int(request.num_computed_tokens),
                    preemptions=int(getattr(request, "num_preemptions", 0)),
                    prompt_tokens=state.prompt_tokens)
                if self.feedback is not None and not state.unicache_hit_recorded:
                    # The author publishes feedback only after the entire
                    # scheduling batch has allocated its pages. Capture the
                    # first admission's native hit count without exposing it
                    # to subsequent evictions in this same batch.
                    feedback_class = (state.region if self.config.mode == "efficiency_partition"
                                      else state.unicache_type)
                    self._pending_unicache_hits.setdefault(state.request_id,
                        (feedback_class, int(new_hit_tokens), state.prompt_tokens))
            return result
        finally:
            self.context = None

    def publish_unicache_hits(self, scheduled_request_ids) -> None:
        """Publish first-admission feedback in the final native batch order.

        A request can allocate successfully and then be preempted out of this
        batch. Its unconsumed event is discarded so a later actual admission
        can be observed. The original request-level once-only guard is set
        only when feedback is published.
        """
        try:
            for request_id in scheduled_request_ids:
                event = self._pending_unicache_hits.pop(request_id, None)
                if event is None:
                    continue
                task_type, hit_tokens, prompt_tokens = event
                self.feedback.record_hit(request_id, task_type, hit_tokens, prompt_tokens)
                state = self.states.get(request_id)
                if state is not None:
                    state.unicache_hit_recorded = True
                key = ("efficiency_hit_observations" if self.config.mode == "efficiency_partition"
                       else "unicache_hit_observations")
                self.counters[key] += 1
        finally:
            self.discard_unicache_hits()

    def discard_unicache_hits(self) -> None:
        """Do not carry an unsuccessful scheduling batch's feedback forward."""
        if self.total_benefit is not None:
            for request_id in self._pending_unicache_hits:
                self.total_benefit.discard_curve(request_id)
        self._pending_unicache_hits.clear()

    def _shadow_records(self, state, confirmed_tokens):
        """Copy native metadata only inside an actually confirmed input range."""
        records = []
        if self.total_benefit is None or confirmed_tokens <= 0:
            return records
        started = time.perf_counter()
        for group, manager in enumerate(self.cache.coordinator.single_type_managers):
            for index, block in enumerate(manager.req_to_blocks.get(state.request_id, ())):
                if block.is_null or index * manager.block_size >= state.prompt_tokens:
                    continue
                end = (int(block.block_hash_num_tokens) if block.block_hash_num_tokens is not None
                       else (index + 1) * manager.block_size)
                input_end = min(end, state.prompt_tokens)
                if input_end > confirmed_tokens:
                    continue
                version = self.total_benefit.current.get(block.block_id)
                if version is None:
                    raise RuntimeError("Input native page lacks its shadow allocation generation")
                records.append((block.block_id, version.generation, group,
                    block.block_hash, end, input_end))
        self.total_benefit.cpu_seconds["collect_records"] += time.perf_counter() - started
        return records

    def _remove_evictable(self, block_id: int) -> None:
        previous = self._evictable_owner.pop(block_id, None)
        if previous is not None:
            self.evictable_by_region[previous] -= 1
            self.evictable_by_group_region[(self.page_groups[block_id], previous)] -= 1

    def _sync_block(self, block: Any) -> None:
        if block.is_null:
            return
        if self.total_benefit is not None and block.ref_cnt == 0:
            self.total_benefit.freed(block.block_id)
        bid = block.block_id
        if self.policy is not None and (block.ref_cnt or block.block_hash is None):
            self.policy.remove(bid)
        self._remove_evictable(bid)
        owner = self.owners.get(bid)
        if owner is None:
            if self.config.strict and (block.ref_cnt > 0 or block.block_hash is not None):
                raise RuntimeError("An allocated native page has no first-allocation owner")
            return
        if block.ref_cnt == 0:
            if block.block_hash is None:
                self.used_by_region[owner] -= 1
                self.used_by_group_region[(self.page_groups[bid], owner)] -= 1
                self.page_groups.pop(bid, None)
                del self.owners[bid]
                self.page_metadata.pop(bid, None)
            else:
                self._evictable_owner[bid] = owner
                self.evictable_by_region[owner] += 1
                self.evictable_by_group_region[(self.page_groups[bid], owner)] += 1
                if self.policy is not None:
                    record = self.page_metadata.get(bid)
                    if record is None:
                        raise RuntimeError("Native cached page lacks UniCache metadata")
                    current = self.policy.evictor.free_table.get(bid)
                    if current is None or current.content_hash != block.block_hash:
                        end = (int(block.block_hash_num_tokens)
                            if block.block_hash_num_tokens is not None else record.num_hashed_tokens)
                        self.policy.add(bid, block.block_hash, end, record.last_accessed,
                            record.access_count, record.task_type, record.is_decode)

    def maybe_evict_cached_block(self, block: Any):
        if self._bulk_blank_allocation:
            if (block.is_null or block.ref_cnt != 0 or block.block_hash is not None
                    or block.block_id in self.owners
                    or block.block_id in self._evictable_owner):
                raise RuntimeError("Bulk blank allocation received a non-blank native page")
            # Keep the native hook (including cache metrics) exactly once.
            # _sync_block would only repeat negative dictionary lookups for
            # this unowned, refcount-zero, hashless page.
            return self._originals["_maybe_evict_cached_block"](block)
        if self.total_benefit is not None:
            self.total_benefit.retired(block.block_id)
        if self._cached_free_index is not None and block.block_hash is not None:
            # Native popleft_n has already detached allocated pages; explicit
            # hash eviction may instead leave the page in place as hashless.
            self._cached_free_index.discard(block)
        result = self._originals["_maybe_evict_cached_block"](block)
        self._sync_block(block)
        return result

    def touch(self, blocks):
        values = tuple(blocks)
        simple_local = (type(self.controller) is ConfirmedEfficiencyCapacityController
            and self.policy is None and self.total_benefit is None
            and not self.page_metadata)
        if simple_local:
            result = self._originals["touch"](values)
            evictable_owner = self._evictable_owner
            owners = self.owners
            page_groups = self.page_groups
            by_region = self.evictable_by_region
            by_group_region = self.evictable_by_group_region
            strict = self.config.strict
            for block in values:
                if block.is_null:
                    continue
                bid = block.block_id
                previous = evictable_owner.pop(bid, None)
                if previous is not None:
                    by_region[previous] -= 1
                    by_group_region[(page_groups[bid], previous)] -= 1
                if strict and owners.get(bid) is None:
                    raise RuntimeError("An allocated native page has no first-allocation owner")
            return result
        for block in values:
                if not block.is_null and block.ref_cnt == 0:
                    # Original SimpleHybridBlockTracker.enable resets counters
                    # when a cached free page becomes active again.
                    record = self.page_metadata.get(block.block_id)
                    if record is not None:
                        record.access_count = 0
        result = self._originals["touch"](values)
        for block in values:
            if self.total_benefit is not None and not block.is_null:
                self.total_benefit.active(block.block_id)
            self._sync_block(block)
        return result

    def free_blocks(self, ordered_blocks, evict_first=False):
        values = tuple(ordered_blocks)
        simple_local = (type(self.controller) is ConfirmedEfficiencyCapacityController
            and self.policy is None and self.total_benefit is None
            and not self.page_metadata)
        if simple_local and not evict_first:
            # In pinned native free_blocks, prepend_n receives only hashless
            # pages. They have no cached-index entries. Avoid rechecking that
            # entire list in the generic index hook; cached append stays hooked.
            queue = self.pool.free_block_queue
            saved_prepend = queue.prepend_n
            if self._cached_free_index is not None:
                queue.prepend_n = self._cached_free_index.originals["prepend_n"]
            try:
                result = self._originals["free_blocks"](values, evict_first=evict_first)
            finally:
                queue.prepend_n = saved_prepend
            evictable_owner = self._evictable_owner
            owners = self.owners
            page_groups = self.page_groups
            used_by_region = self.used_by_region
            used_by_group_region = self.used_by_group_region
            evictable_by_region = self.evictable_by_region
            evictable_by_group_region = self.evictable_by_group_region
            strict = self.config.strict
            # Native decrements the complete input before bookkeeping. Apply
            # idempotent transitions from that final state: repeated physical
            # references require no auxiliary seen set or evictable churn.
            # Most sliding-window releases are one group/owner run, so publish
            # counters once per run instead of probing Counter for every page.
            last_key = None
            released = made_evictable = 0
            for block in values:
                if block.is_null:
                    continue
                bid = block.block_id
                owner = owners.get(bid)
                if owner is None:
                    if strict and (block.ref_cnt > 0 or block.block_hash is not None):
                        raise RuntimeError("An allocated native page has no first-allocation owner")
                    continue
                if block.ref_cnt != 0:
                    continue
                group = page_groups[bid]
                key = (group, owner)
                if key != last_key:
                    if last_key is not None:
                        if released:
                            used_by_region[last_key[1]] -= released
                            used_by_group_region[last_key] -= released
                        if made_evictable:
                            evictable_by_region[last_key[1]] += made_evictable
                            evictable_by_group_region[last_key] += made_evictable
                    last_key = key
                    released = made_evictable = 0
                if block.block_hash is None:
                    # A second reference finds no owner and is a no-op.
                    del page_groups[bid]
                    del owners[bid]
                    released += 1
                elif bid not in evictable_owner:
                    evictable_owner[bid] = owner
                    made_evictable += 1
            if last_key is not None:
                if released:
                    used_by_region[last_key[1]] -= released
                    used_by_group_region[last_key] -= released
                if made_evictable:
                    evictable_by_region[last_key[1]] += made_evictable
                    evictable_by_group_region[last_key] += made_evictable
            return result
        if self.total_benefit is not None and self.context is not None:
            state = self.states.get(self.context.request_id)
            if state is not None and not state.committed:
                # remove_skipped_blocks may already replace the table entries
                # by null. Capture these actual released page IDs explicitly.
                records = []
                for block in values:
                    if block.is_null:
                        continue
                    page = self.page_metadata.get(block.block_id)
                    version = self.total_benefit.current.get(block.block_id)
                    if page is None or version is None:
                        continue
                    end = block.block_hash_num_tokens or page.num_hashed_tokens
                    input_end = min(int(end), state.prompt_tokens)
                    if int(end) <= state.prompt_tokens and input_end <= state.confirmed_tokens:
                        records.append((block.block_id, version.generation, page.group_id,
                            block.block_hash, int(end), input_end))
                self.total_benefit.confirm(state.request_id, records)
        if ((self.policy is not None or self.total_benefit is not None)
                and self.context is not None and not getattr(self, "_releasing_request", False)):
            state = self.states.get(self.context.request_id)
            if state is not None and state.last_scheduled is not None:
                # Native remove_skipped_blocks replaces table entries by null
                # before calling the pool. Use the recorded native group/end
                # for those actual released IDs, rather than scanning a table
                # from which the corresponding page has already disappeared.
                for block in values:
                    if block.is_null:
                        continue
                    record = self.page_metadata.get(block.block_id)
                    if record is None:
                        raise RuntimeError("Released native sparse page lacks group metadata")
                    manager = self.cache.coordinator.single_type_managers[record.group_id]
                    table = manager.req_to_blocks.get(state.request_id, ())
                    decode_count = (state.scheduled_output_tokens+manager.block_size-1)//manager.block_size
                    index = (record.num_hashed_tokens+manager.block_size-1)//manager.block_size-1
                    record.last_accessed = state.last_scheduled
                    record.task_type = state.unicache_type
                    record.is_decode = bool(decode_count and index >= len(table)-decode_count)
                    if not record.is_decode:
                        record.access_count += 1
        result = self._originals["free_blocks"](values, evict_first=evict_first)
        for block in values:
            self._sync_block(block)
        return result

    def get_new_blocks(self, num_blocks: int):
        if num_blocks > self.pool.get_num_free_blocks():
            # Preserve the native failure before any page is mutated.
            return self._originals["get_new_blocks"](num_blocks)
        context = self.context
        if context is None:
            raise RuntimeError("Native page allocation outside a request transaction")
        result = []
        reclaimed = Counter()
        victim_samples = {}
        strict_local = self.config.mode == "efficiency_partition"
        borrowed = Counter()
        returned = Counter()
        borrow_samples = []
        borrow_initial_used = borrow_final_used = None
        local_projection = None
        local_rank = {}
        unscanned = None
        queue = self.pool.free_block_queue

        def first_local(donors):
            nonlocal local_projection, unscanned
            if (self._cached_free_index is not None
                    and sum(self.used_by_region.values()) == self.capacity_blocks
                    and len(donors) <= 1):
                # A fully owned pool has no hashless free page. The sole
                # donor's indexed head is exactly its native-queue LRU.
                self.counters["cached_free_index_lookups"] += 1
                return self._cached_free_index.first(donors[0]) if donors else None
            if local_projection is None:
                # Index only the native-order prefix needed for this choice.
                # A native get-new call only removes pages, so unconsumed
                # indexed entries retain their relative global LRU order.
                local_projection = {r: deque() for r in (*self.regions, None)}
                unscanned = queue.fake_free_list_head.next_free_block
                self.counters["local_queue_projection_builds"] += 1
            heads = []
            allowed = (*donors, None)
            for owner in allowed:
                entries = local_projection[owner]
                while entries and entries[0].ref_cnt:
                    entries.popleft()
                if entries:
                    heads.append(entries[0])
            if heads:
                # Every indexed page precedes the still-unscanned tail.
                return min(heads, key=lambda b: local_rank[b.block_id])
            scanned = 0
            while unscanned is not queue.fake_free_list_tail:
                node = unscanned
                if node is None or node.ref_cnt or node.is_null:
                    raise RuntimeError("Invalid native free queue projection")
                unscanned = node.next_free_block
                owner = None if node.block_hash is None else self.owners.get(node.block_id)
                if node.block_hash is not None and owner not in self.regions:
                    raise RuntimeError("Cached native queue page lacks its region")
                local_rank[node.block_id] = len(local_rank)
                local_projection[owner].append(node)
                scanned += 1
                if owner in allowed:
                    self.counters["local_queue_projection_scanned_pages"] += scanned
                    return node
            self.counters["local_queue_projection_scanned_pages"] += scanned
            return None

        remaining = num_blocks
        while remaining > 0:
            first = queue.fake_free_list_head.next_free_block
            if first is None or first is queue.fake_free_list_tail:
                raise RuntimeError("Native free queue unexpectedly empty")
            # A contiguous hashless prefix has no cache victim, owner or
            # capacity decision. Keep native page order and lifecycle hooks,
            # but let the native queue detach it in a single call. Stop before
            # the first cached page so feedback/donor selection stays causal.
            if (type(self.controller) is ConfirmedEfficiencyCapacityController
                    and self.policy is None and self.total_benefit is None
                    and first.block_hash is None):
                blanks = []
                node = first
                while (len(blanks) < remaining
                       and node is not queue.fake_free_list_tail
                       and node is not None and node.block_hash is None
                       and not node.is_null and node.ref_cnt == 0
                       and node.block_id not in self.owners):
                    blanks.append(node)
                    node = node.next_free_block
                if len(blanks) > 1:
                    if self._allocation_group_id is None:
                        raise RuntimeError("Native allocation lacked group context")
                    # A normal head allocation can consume the boundary of
                    # a previously built lazy projection. Save its successor
                    # before the native allocator clears detached node links.
                    if local_projection is not None:
                        for block in blanks:
                            if block is unscanned:
                                unscanned = block.next_free_block
                    # The scan has verified each page is hashless, unowned
                    # and free. Keep the original native hook (hash cleanup,
                    # metrics and refcounts), without another bridge callback
                    # and repeated owner probes for every blank page.
                    saved_hook = self.pool._maybe_evict_cached_block
                    self.pool._maybe_evict_cached_block = self._originals["_maybe_evict_cached_block"]
                    try:
                        allocated = self._originals["get_new_blocks"](len(blanks))
                    finally:
                        self.pool._maybe_evict_cached_block = saved_hook
                    owners = self.owners
                    groups = self.page_groups
                    region = context.region
                    group = self._allocation_group_id
                    for block, expected in zip(allocated, blanks, strict=True):
                        if block is not expected or block.ref_cnt != 1:
                            raise RuntimeError("Native allocator changed hashless page order")
                        owners[block.block_id] = region
                        groups[block.block_id] = group
                    # This blank-only segment contains no donor selection,
                    # feedback update or audit event. Publish its accounting
                    # before the next cached page can make a policy decision.
                    count = len(allocated)
                    self.used_by_region[context.region] += count
                    self.used_by_group_region[(self._allocation_group_id, context.region)] += count
                    self.counters["allocated_physical_pages"] += count
                    self.counters["reclaimed_cached_pages"] += 0
                    if strict_local and self.config.idle_lending:
                        self.controller.observe_occupancy(self.used_by_region)
                    result.extend(allocated)
                    remaining -= len(allocated)
                    continue
            pressure = first.block_hash is not None
            eligible = tuple(self.regions)
            if pressure:
                if not context.refreshed:
                    if self.controller is not None:
                        self.controller.refresh(dict(self.used_by_region))
                    context.refreshed = True
                    self.counters["pressure_transactions"] += 1
                    decision_audit = {}
                    if self.total_benefit is not None:
                        decision_audit["total_utility_decision"] = dict(
                            self.total_benefit.last_decision)
                    self._audit("ratio_refresh", request_id=context.request_id,
                        is_prefill=context.is_prefill, used_by_region=dict(self.used_by_region),
                        ratios=dict(self.controller.ratios) if self.controller is not None else None,
                        **decision_audit)
                if self.controller is not None:
                    eligible = self.controller.eligible_regions(context.region,
                        dict(self.used_by_region), dict(self.evictable_by_region), context.is_prefill)
            candidate = first
            active_borrow = False
            if pressure and strict_local:
                if sum(self.used_by_region.values()) < self.capacity_blocks:
                    # Active and cached pages are owned; only unowned,
                    # hashless free pages are absent from this exact ledger.
                    # Search only when one exists, so a full pool does not
                    # incur another native-queue projection on the hot path.
                    candidate = first_local(())
                    if candidate is None:
                        raise RuntimeError("Physical ownership ledger lost an unused native page")
                    self.counters["unused_pages_selected_before_cached_reclaim"] += 1
                elif self.owners.get(first.block_id) not in eligible:
                    candidate = first_local(eligible)
                if candidate is None:
                    if eligible:
                        raise RuntimeError("Capacity donor has no legal native free page")
                    quota = self.controller.quotas()
                    active = self.used_by_region[context.region] - self.evictable_by_region[context.region]
                    if (self.evictable_by_region[context.region] != 0 or
                        sum(self.used_by_region.values()) != self.capacity_blocks or
                        active < quota[context.region]):
                        raise RuntimeError("Active-pressure borrowing lacks native working-set pressure")
                    candidate = first
                    if self.owners.get(candidate.block_id) == context.region or candidate.ref_cnt:
                        raise RuntimeError("Active-pressure borrowing selected an invalid donor")
                    active_borrow = True
                if candidate is not first:
                    queue.remove(candidate)
                    queue.prepend_n([candidate])
                    self.counters["capacity_changed_native_victim" if candidate.block_hash is not None
                                  else "shared_hashless_reorders"] += 1
            elif pressure and self.policy is not None:
                restricted = not {r for r in self.regions if self.evictable_by_region[r] > 0}.issubset(eligible)
                allowed_ids = ({bid for bid,owner in self._evictable_owner.items() if owner in eligible}
                    if restricted else None)
                victim, victim_hash = self.policy.evict(allowed_ids)
                candidate = self.pool.blocks[victim]
                if candidate.ref_cnt or candidate.is_null or candidate.block_hash != victim_hash:
                    raise RuntimeError("Official UniCache selected an in-use or mismatched native page")
                if self.owners.get(victim) not in eligible:
                    raise RuntimeError("Official UniCache selected a capacity-protected page")
                self.counters["unicache_cached_evictions"] += 1
                self.counters["unicache_restricted_evictions"] += restricted
                if candidate is not first:
                    queue.remove(candidate)
                    queue.prepend_n([candidate])
                    self.counters["unicache_changed_native_victim"] += 1
            elif pressure and self.owners.get(first.block_id) not in eligible:
                candidate = first.next_free_block
                while candidate is not queue.fake_free_list_tail:
                    if candidate is None:
                        raise RuntimeError("Broken native free queue")
                    owner = self.owners.get(candidate.block_id)
                    if candidate.block_hash is None or owner in eligible:
                        break
                    candidate = candidate.next_free_block
                if candidate is queue.fake_free_list_tail:
                    raise RuntimeError("Capacity mask excluded every native legal page")
                # Only the selected page moves. Every skipped page stays in place.
                queue.remove(candidate)
                queue.prepend_n([candidate])
                self.counters["capacity_changed_native_victim"] += 1
            previous_owner = self.owners.get(candidate.block_id)
            cached = candidate.block_hash is not None
            if strict_local and self.config.idle_lending and cached and previous_owner != context.region:
                quota = self.controller.quotas()
                if (not active_borrow and self.used_by_region[previous_owner] > quota[previous_owner]
                      and self.controller.activity[context.region] > 0):
                    returned[previous_owner] += 1
                    self.counters["capacity_return_pages"] += 1
            if active_borrow:
                quota = self.controller.quotas()
                within_quota = self.used_by_region[previous_owner] <= quota[previous_owner]
                if not cached or self.evictable_by_region[context.region] != 0:
                    raise RuntimeError("Invalid active-pressure borrowing page")
                if borrow_initial_used is None:
                    borrow_initial_used = dict(self.used_by_region)
                borrowed[(previous_owner, self.page_groups[candidate.block_id])] += 1
                self.counters["active_pressure_borrow_pages"] += 1
                self.counters["active_pressure_borrow_below_quota_pages"] += within_quota
                self.counters[f"active_pressure_borrow_{previous_owner}_by_{context.region}"] += 1
                if len(borrow_samples) < 8:
                    borrow_samples.append(dict(block_id=candidate.block_id,
                        victim_region=previous_owner, victim_group=self.page_groups[candidate.block_id],
                        victim_used_before=self.used_by_region[previous_owner],
                        victim_quota=quota[previous_owner], own_evictable=0,
                        incoming_active=self.used_by_region[context.region],
                        incoming_quota=quota[context.region], victim_within_quota=within_quota))
            if cached:
                previous_group = self.page_groups[candidate.block_id]
                key = (previous_owner, previous_group)
                reclaimed[key] += 1
                victim_samples.setdefault(key, []).append(candidate.block_id) if len(victim_samples.get(key, ())) < 8 else None
                self.counters[f"reclaimed_{previous_owner}_by_{context.region}"] += 1
            if local_projection is not None and candidate is unscanned:
                unscanned = candidate.next_free_block
            block = self._originals["get_new_blocks"](1)[0]
            if block is not candidate or block.ref_cnt != 1:
                raise RuntimeError("Native allocator returned an unexpected/live page")
            # Native _maybe_evict resets cached metadata and removes its old owner.
            if block.block_id in self.owners:
                raise RuntimeError("Physical page reuse retained an old owner")
            self.owners[block.block_id] = context.region
            self.used_by_region[context.region] += 1
            if self._allocation_group_id is None:
                raise RuntimeError("Native allocation lacked group context")
            self.page_groups[block.block_id] = self._allocation_group_id
            if self.total_benefit is not None:
                self.total_benefit.allocated(block.block_id, context.region, context.request_id)
            self.used_by_group_region[(self._allocation_group_id, context.region)] += 1
            self.counters["allocated_physical_pages"] += 1
            self.counters["reclaimed_cached_pages"] += cached
            if strict_local and self.config.idle_lending:
                self.controller.observe_occupancy(self.used_by_region)
            if active_borrow:
                borrow_final_used = dict(self.used_by_region)
            result.append(block)
            remaining -= 1
        if borrowed:
            self._audit("active_pressure_borrow", request_id=context.request_id,
                incoming_region=context.region, incoming_group=self._allocation_group_id,
                borrowed_pages=sum(borrowed.values()),
                victim_regions_groups=[dict(victim_region=r, victim_group=g, pages=count)
                    for (r, g), count in sorted(borrowed.items())],
                used_before=borrow_initial_used, used_after=borrow_final_used,
                quota_by_region=self.controller.quotas(),
                own_evictable=0, hashless_pages_available=0,
                samples=borrow_samples,
                cumulative_borrow_pages=self.counters["active_pressure_borrow_pages"],
                cumulative_below_quota_pages=self.counters["active_pressure_borrow_below_quota_pages"])
        if returned:
            self._audit("idle_capacity_transfer", request_id=context.request_id,
                incoming_region=context.region, idle_lent_pages={},
                returned_capacity_pages=dict(returned), used_by_region=dict(self.used_by_region),
                quota_by_region=self.controller.quotas(),
                activity_by_region=dict(self.controller.activity),
                capacity_debt_by_region=self.controller.capacity_debt(self.used_by_region),
                semantics="capacity balances only; every borrower-owned local LRU page is eligible")
        if num_blocks:
            self._audit("allocation", request_id=context.request_id,
                is_prefill=context.is_prefill, incoming_region=context.region,
                incoming_group=self._allocation_group_id, allocated_pages=num_blocks,
                reclaimed_cached_pages=sum(reclaimed.values()),
                reclaimed=[dict(victim_region=region, victim_group=group, pages=count,
                    victim_block_ids_sample=victim_samples[(region, group)])
                    for (region, group), count in sorted(reclaimed.items())],
                bytes_per_physical_slot=self.page_size_bytes,
                used_by_region=dict(self.used_by_region),
                used_by_group_region=self._group_census(self.used_by_group_region))
        return result

    def confirm_processed(self, request: Any, processed_tokens: int) -> bool:
        state = self.states.get(request.request_id)
        if state is None:
            return False
        state.confirmed_tokens = max(state.confirmed_tokens, int(processed_tokens))
        if self.total_benefit is not None and not state.committed:
            self.total_benefit.confirm(state.request_id,
                self._shadow_records(state, state.confirmed_tokens))
        if state.committed or state.confirmed_tokens < state.prompt_tokens:
            return False
        if state.first_hit_tokens is None:
            raise RuntimeError("GPU-complete input lacks its first native lookup")
        if self.controller is not None:
            state.confirmed_reusable_tokens = self._confirmed_hash_tokens(state)
            if hasattr(self.controller, "commit_confirmed"):
                self.controller.commit_confirmed(
                    state.region, state.prompt_tokens, state.first_hit_tokens,
                    state.historical_tokens, state.confirmed_reusable_tokens,
                    observation_tick=state.feedback_observation_tick)
            else:
                self.controller.commit(state.region, state.prompt_tokens,
                    state.first_hit_tokens, state.historical_tokens)
        if self.total_benefit is not None:
            self.total_benefit.complete(state.request_id)
        if self.history is not None:
            self.history.record(state.input_keys, state.region, state.prompt_tokens)
        state.committed = True
        self.counters["committed_prefills"] += 1
        self._audit("confirmed_prefill", request_id=state.request_id, region=state.region,
            prompt_tokens=state.prompt_tokens, hit_tokens=state.first_hit_tokens,
            confirmed_reusable_tokens=state.confirmed_reusable_tokens,
            historical_tokens=state.historical_tokens, confirmed_tokens=state.confirmed_tokens)
        self._checkpoint("completed_prefill_checkpoint", verify=False)
        return True

    def forget_request(self, request_id: str, reason: str = "finished") -> None:
        state = self.states.pop(request_id, None)
        if self.total_benefit is not None:
            self.total_benefit.forget(request_id)
        if self.config.mode == "efficiency_partition" and self.config.idle_lending:
            self.controller.set_activity(Counter(s.region for s in self.states.values()))
        if state is not None:
            self.counters["forgotten_requests"] += 1
            self.counters["discarded_unconfirmed_requests"] += not state.committed
            self._audit("request_finished", request_id=request_id,
                client_request_id=state.client_request_id, region=state.region,
                reason=reason, prefill_committed=state.committed)
            self._checkpoint("request_finished_checkpoint", verify=not self.states)

    def reset_prefix_cache(self) -> bool:
        """Apply an explicit cold policy reset only after native flush succeeds."""
        self._checkpoint("before_cold_reset", verify=True)
        result = self._originals["reset_prefix_cache"]()
        if not result:
            return result
        self.discard_unicache_hits()
        self.owners.clear()
        if self._cached_free_index is not None:
            self._cached_free_index.clear()
        self._evictable_owner.clear()
        self.used_by_region = {region:0 for region in self.regions}
        self.evictable_by_region = {region:0 for region in self.regions}
        self.states.clear()
        self.page_metadata.clear()
        self.page_groups.clear()
        self.used_by_group_region.clear()
        self.evictable_by_group_region.clear()
        window = (self.config.evidence_window_tokens if self.config.evidence_window_tokens is not None
                  else self.capacity_blocks*self.block_size)
        controller_type = (TotalBenefitCapacityController if self.config.mode == "efficiency_partition"
                           and self.config.capacity_feedback == "total_benefit" else
                           ConfirmedEfficiencyCapacityController if self.config.mode == "efficiency_partition"
                           and self.config.capacity_feedback == "confirmed_efficiency" else
                           EfficiencyCapacityController if self.config.mode == "efficiency_partition"
                           else CapacityController)
        self.controller = (None if self.config.mode in ("unicache", "lru") else
            controller_type(self.config, self.capacity_blocks, window))
        self.history = (CompletedPrefixHistory(self.capacity_blocks, self.regions, self.config.floor_total)
                        if self.config.history_enabled and self.controller is not None else None)
        self.policy = UniCachePolicy() if self.config.eviction_policy == "unicache" else None
        self.feedback = (self.controller if self.config.mode == "efficiency_partition" else self.policy)
        if isinstance(self.controller, TotalBenefitCapacityController):
            self.controller.bind_native_model(self.cache)
        self.total_benefit = (self.controller.model
            if isinstance(self.controller, TotalBenefitCapacityController) else None)
        self.counters.clear()
        self.reset_epoch += 1
        self.counters["successful_cold_resets"] = self.reset_epoch
        self._audit("successful_cold_reset", reset_epoch=self.reset_epoch,
            policy="clear_ownership_request_snapshots_history_feedback_and_policy_counters")
        self._checkpoint("cold_reset_checkpoint", verify=True)
        return result

    def _group_census(self, counts) -> list:
        return [dict(group_id=g, region=r, pages=counts[(g, r)])
            for g in range(len(self.geometry["cache_groups"])) for r in self.regions]

    def snapshot(self, verify: bool = True) -> dict:
        if self.config.mode == "efficiency_partition" and self.config.idle_lending:
            self.controller.observe_occupancy(self.used_by_region)
        if verify:
            if self._cached_free_index is not None:
                self._cached_free_index.verify()
            actual_used = Counter()
            actual_free = Counter()
            actual_group_used = Counter()
            actual_group_free = Counter()
            for block in self.pool.blocks:
                if block.is_null:
                    continue
                owner = self.owners.get(block.block_id)
                if owner is None:
                    if block.ref_cnt or block.block_hash is not None:
                        raise RuntimeError("Native physical census found an unowned allocated page")
                    continue
                actual_used[owner] += 1
                group_id = self.page_groups[block.block_id]
                if block.block_hash is not None and get_group_id(block.block_hash) != group_id:
                    raise RuntimeError("Telemetry page group differs from native cached hash group")
                actual_group_used[(group_id, owner)] += 1
                if block.ref_cnt == 0:
                    if block.block_hash is None:
                        raise RuntimeError("A hashless free page retained category ownership")
                    actual_free[owner] += 1
                    actual_group_free[(group_id, owner)] += 1
            if actual_group_used != self.used_by_group_region or actual_group_free != self.evictable_by_group_region:
                raise RuntimeError("Native group census differs from incremental physical ownership")
            if any(actual_used[r] != self.used_by_region[r] or actual_free[r] != self.evictable_by_region[r]
                   for r in self.regions):
                raise RuntimeError("Native physical census differs from incremental ownership")
            if self.policy is not None:
                actual_ids = {block.block_id for block in self.pool.blocks
                    if not block.is_null and block.ref_cnt == 0 and block.block_hash is not None}
                if actual_ids != set(self.policy.evictor.free_table):
                    raise RuntimeError("UniCache free table differs from native physical refcount/hash census")
        occupied = sum(self.used_by_region.values())
        return dict(schema="flexkv.vllm.native_bridge.v1", enabled=True,
            mode=self.config.mode, eviction_policy=self.config.eviction_policy,
            native_version="0.34.0", regions=list(self.regions),
            geometry=dict(self.geometry, base_hash_block_size=self.block_size,
                evidence_window_basis="history_base_hash_budget",
                default_evidence_window_tokens=self.capacity_blocks*self.block_size,
                reserved_null_block_id=self.pool.null_block.block_id),
            physical=dict(used_by_region=dict(self.used_by_region),
                evictable_by_region=dict(self.evictable_by_region),
                active_by_region={r:self.used_by_region[r]-self.evictable_by_region[r] for r in self.regions},
                occupied_blocks=occupied, free_hashless_blocks=self.capacity_blocks-occupied,
                census_verified=verify,
                used_by_group_region=self._group_census(self.used_by_group_region),
                evictable_by_group_region=self._group_census(self.evictable_by_group_region)),
            controller=self.controller.snapshot() if self.controller is not None else None,
            history=self.history.snapshot() if self.history is not None else None,
            unicache=self.policy.snapshot() if self.policy is not None else None,
            live_request_states=len(self.states), cold_reset_epoch=self.reset_epoch,
            counters=dict(self.counters))


class FlexKVScheduler(Scheduler):
    """Native scheduler with only a request-scoped capacity bridge attached."""

    def __init__(self, vllm_config, *args, **kwargs):
        require_native_version()
        self.flexkv_config = FlexKVConfig.from_env()
        self.flexkv_bridge: NativeCacheBridge | None = None
        if self.flexkv_config.mode != "lru" or self.flexkv_config.observe_lru:
            validate_execution_config(vllm_config)
        super().__init__(vllm_config, *args, **kwargs)
        if self.flexkv_config.mode != "lru" or self.flexkv_config.observe_lru:
            self.flexkv_bridge = NativeCacheBridge(self.kv_cache_manager, self.flexkv_config)

    def add_request(self, request):
        if self.flexkv_bridge is not None:
            self.flexkv_bridge.register_request(request)
        return super().add_request(request)

    def schedule(self, throttle_prefills: bool = False):
        bridge = self.flexkv_bridge
        try:
            result = super().schedule(throttle_prefills)
        except BaseException:
            if bridge is not None:
                discard = getattr(bridge, "discard_unicache_hits", None)
                if discard is not None:
                    discard()
            raise
        if bridge is not None:
            publish = getattr(bridge, "publish_unicache_hits", None)
            if publish is not None:
                publish(result.num_scheduled_tokens)
            note = getattr(bridge, "note_scheduled", None)
            if note is not None:
                note(result.num_scheduled_tokens)
        return result

    def update_from_output(self, scheduler_output, model_runner_output):
        bridge = self.flexkv_bridge
        if bridge is None:
            return super().update_from_output(scheduler_output, model_runner_output)
        returned_ids = set(model_runner_output.req_ids)
        candidates = [request for rid in scheduler_output.num_scheduled_tokens
            if rid in returned_ids and (request := self.requests.get(rid)) is not None
            and not request.is_finished()]
        staged = {}
        if bridge.total_benefit is not None:
            for request in candidates:
                state = bridge.states.get(request.request_id)
                if state is not None and not state.committed:
                    confirmed = min(request.num_computed_tokens,
                        request.num_computed_tokens - request.num_in_flight_tokens
                        + scheduler_output.num_scheduled_tokens[request.request_id])
                    staged[request.request_id] = bridge._shadow_records(state, confirmed)
        result = super().update_from_output(scheduler_output, model_runner_output)
        for request in candidates:
            if bridge.total_benefit is not None and request.request_id in staged:
                bridge.total_benefit.confirm(request.request_id, staged[request.request_id])
            # _update_after_schedule increments both fields optimistically.
            # Only consuming a returned GPU result reduces in-flight tokens.
            confirmed = request.num_computed_tokens-request.num_in_flight_tokens
            bridge.confirm_processed(request, confirmed)
            if request.is_finished():
                bridge.forget_request(request.request_id, reason=str(request.status))
        return result

    def finish_requests(self, request_ids, finished_status):
        finished = super().finish_requests(request_ids, finished_status)
        if self.flexkv_bridge is not None:
            for request in finished:
                self.flexkv_bridge.forget_request(request.request_id, reason=str(finished_status))
        return finished

    def shutdown(self):
        try:
            return super().shutdown()
        finally:
            if self.flexkv_bridge is not None:
                self.flexkv_bridge.close()
