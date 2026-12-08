"""Small fixtures around the real vLLM 0.34 cache metadata implementation.

No KV tensors or model inference are faked here: these tests exercise the
official CPU cache metadata classes without allocating GPU tensors. Tests that
model a worker completion state say so explicitly.
"""
from __future__ import annotations

import os
from math import lcm
from pathlib import Path
from types import SimpleNamespace


def historical_package(relative):
    import pytest

    root = os.environ.get("FLEXCACHE_ORACLE_ROOT")
    if not root:
        pytest.skip("Optional historical snapshot oracle not set (FLEXCACHE_ORACLE_ROOT)")
    base = Path(root) / relative
    for name in ("agentkv_vllm", "flexkv_vllm"):
        if (base / name / "__init__.py").is_file():
            return base / name
    raise FileNotFoundError(f"No historical scheduler package under {base}")


def config_type(module):
    # Archived snapshots predate the public package rename.
    if hasattr(module, "AgentKVConfig"):
        return module.AgentKVConfig
    return module.FlexKVConfig


def native_api():
    import torch
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256_cbor
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import (
        get_request_block_hasher,
        init_none_hash,
    )
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        MLAAttentionSpec,
        SlidingWindowSpec,
        SlidingWindowMLASpec,
        UniformTypeKVCacheSpecs,
        KVCacheConfig,
        KVCacheGroupSpec,
        KVCacheTensor,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
    from vllm.v1.request import Request, RequestStatus

    # Engine startup normally installs these official registry entries. Do the
    # same for metadata-only tests, without creating/downloading a model.
    for spec, manager, base in (
        (FullAttentionSpec,FullAttentionManager,FullAttentionSpec),
        (MLAAttentionSpec,FullAttentionManager,FullAttentionSpec),
        (SlidingWindowSpec,SlidingWindowManager,SlidingWindowSpec),
        (SlidingWindowMLASpec,SlidingWindowManager,SlidingWindowMLASpec),
    ):
        KVCacheSpecRegistry.register(spec,manager,uniform_type_base_spec=base)
    init_none_hash(sha256_cbor)
    return SimpleNamespace(**locals())


def planner_config(num_blocks, *, layer_outer=False, retention=None):
    from vllm.v1.kv_cache_layout import KVCacheLayout
    layout = KVCacheLayout.LBHNC if layer_outer else KVCacheLayout.BLHNC
    return SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=num_blocks,
        prefix_cache_retention_interval=retention, get_resolved_kv_cache_layout=lambda: layout),
        attention_config=SimpleNamespace(hisparse_config=None), kv_transfer_config=None)


def make_manager(api, *, num_blocks=33, block_sizes=(16,), max_model_len=1024):
    groups = [
        api.KVCacheGroupSpec(
            layer_names=[f"test.layer.{index}"],
            kv_cache_spec=api.FullAttentionSpec(
                block_size=size,
                num_kv_heads=1,
                head_size=8,
                dtype=api.torch.float16,
            ),
        )
        for index, size in enumerate(block_sizes)
    ]
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
    config = get_kv_cache_config_from_groups(planner_config(num_blocks), groups,
                                              available_memory=1024*1024)
    return api.KVCacheManager(
        config,
        max_model_len=max_model_len,
        scheduler_block_size=lcm(*block_sizes),
        hash_block_size=min(block_sizes),
        enable_caching=True,
        log_stats=True,
    )


def packed_deepseek_geometry(api, *, num_blocks=33, max_model_len=1024,
                             production_spans=False, retention=None):
    """Use the real native worker planner and its scheduler normalization.

    Small dimensions keep this metadata-only while retaining the DeepSeek
    ingredients: MLA, compressed SWA, heterogeneous per-layer page sizes,
    aliased packed backing and differing logical group block spans.
    """
    from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups, _get_packed_kv_cache_groups
    vllm_config = planner_config(num_blocks, retention=retention)
    full_layers = {
        "full.main":api.MLAAttentionSpec(block_size=16,num_kv_heads=1,head_size=16,
            dtype=api.torch.float16,tokens_per_state=1),
        "full.index":api.MLAAttentionSpec(block_size=16,num_kv_heads=1,head_size=8,
            dtype=api.torch.float16,tokens_per_state=1),
    }
    sliding_layers = {
        "swa.main":api.SlidingWindowMLASpec(block_size=32,num_kv_heads=1,head_size=16,
            dtype=api.torch.float16,sliding_window=64,tokens_per_state=4),
        "swa.index":api.SlidingWindowMLASpec(block_size=32,num_kv_heads=1,head_size=8,
            dtype=api.torch.float16,sliding_window=64,tokens_per_state=4),
    }
    layer_sets = (full_layers,sliding_layers)
    if production_spans:
        # Same native cache spec families and logical block/compression spans
        # returned by the official DeepSeekV4 attention and compressor layers.
        # Dimensions need no model weights and no GPU tensors.
        layer_sets = (
            {"c4.main":api.MLAAttentionSpec(block_size=256,num_kv_heads=1,
                head_size=512,dtype=api.torch.uint8,tokens_per_state=4,alignment=512),
             "c4.index":api.MLAAttentionSpec(block_size=256,num_kv_heads=1,
                head_size=128,dtype=api.torch.uint8,tokens_per_state=4,alignment=512)},
            {"c128.main":api.MLAAttentionSpec(block_size=256,num_kv_heads=1,
                head_size=512,dtype=api.torch.uint8,tokens_per_state=128,alignment=512)},
            {"swa.main":api.SlidingWindowMLASpec(block_size=64,num_kv_heads=1,
                head_size=512,dtype=api.torch.uint8,sliding_window=128,alignment=512)},
            {"state4.main":api.SlidingWindowMLASpec(block_size=4,num_kv_heads=1,
                head_size=2048,dtype=api.torch.float32,sliding_window=8,alignment=512)},
            {"state128.main":api.SlidingWindowMLASpec(block_size=8,num_kv_heads=1,
                head_size=1024,dtype=api.torch.float32,sliding_window=128,alignment=512)},
        )
    if production_spans:
        # Also use the engine's actual DeepSeek grouping/padding stage, rather
        # than imposing our own separation of C4/C128 layers.
        all_layers = {name:spec for layers in layer_sets for name,spec in layers.items()}
        groups = _get_packed_kv_cache_groups(vllm_config, all_layers)
    else:
        groups = [
            api.KVCacheGroupSpec(list(layers),api.UniformTypeKVCacheSpecs.from_specs(layers))
            for layers in layer_sets
        ]
    assert all(group.kv_cache_spec is not None for group in groups)
    worker = get_kv_cache_config_from_groups(vllm_config,groups,available_memory=1024*1024)
    scheduler_config = generate_scheduler_kv_cache_config([worker])
    assert all(not isinstance(group.kv_cache_spec,api.UniformTypeKVCacheSpecs)
               for group in scheduler_config.kv_cache_groups)
    manager = api.KVCacheManager(scheduler_config,max_model_len=max_model_len,
        scheduler_block_size=(256 if production_spans else 32),
        hash_block_size=(4 if production_spans else 16),
        enable_caching=True,log_stats=True)
    return manager,worker,scheduler_config


def make_request(api, request_id, tokens, *, label="agent", hash_block_size=16,
                 max_tokens=4, cache_salt=None, metadata=None):
    extra_args = {} if metadata is None else dict(metadata)
    request = api.Request(
        request_id=request_id,
        prompt_token_ids=list(tokens),
        sampling_params=api.SamplingParams(max_tokens=max_tokens,extra_args=extra_args),
        pooling_params=None,
        cache_salt=cache_salt,
        block_hasher=api.get_request_block_hasher(hash_block_size,api.sha256_cbor),
    )
    # A label is useful to direct tests, but never enters the native hash.
    request.flexkv_test_label = label
    return request


def queue_blocks(pool):
    queue = pool.free_block_queue
    current = queue.fake_free_list_head.next_free_block
    result, seen = [], set()
    while current is not queue.fake_free_list_tail:
        assert current is not None and current.block_id not in seen
        assert not current.is_null and current.ref_cnt == 0
        seen.add(current.block_id)
        result.append(current)
        current = current.next_free_block
        assert len(result) <= pool.num_gpu_blocks
    assert len(result) == pool.get_num_free_blocks()
    return result


def assert_native_conservation(manager):
    pool = manager.block_pool
    real = [block for block in pool.blocks if not block.is_null]
    active = {block.block_id for block in real if block.ref_cnt > 0}
    cached = {block.block_id for block in real
              if block.ref_cnt == 0 and block.block_hash is not None}
    hashless = {block.block_id for block in real
                if block.ref_cnt == 0 and block.block_hash is None}
    queued = {block.block_id for block in queue_blocks(pool)}
    assert len(real) == pool.num_gpu_blocks-1
    assert len(active)+len(cached)+len(hashless)+1 == pool.num_gpu_blocks
    assert not (active & queued)
    assert queued == cached | hashless
    assert all(block.ref_cnt >= 0 for block in real)
    return dict(active=active,cached=cached,hashless=hashless,queued=queued,
                usable_blocks=len(real))


def allocate_prefill(manager, request, *, num_tokens=None):
    cached, hit, _boundary = manager.get_computed_blocks(request)
    new = request.num_prompt_tokens-hit if num_tokens is None else num_tokens
    blocks = manager.allocate_slots(
        request,
        num_new_tokens=new,
        num_new_computed_tokens=hit,
        new_computed_blocks=cached,
    )
    assert blocks is not None
    request.num_computed_tokens = hit+new
    return blocks, hit


def scheduler_shell(api,manager,bridge,requests):
    """Execute genuine scheduler lifecycle methods without building a model.

    Only independent subsystems (structured grammar, encoder cache, reporting)
    are empty stubs. Scheduling token counters, request status, cache allocation,
    preemption/freeing and update_from_output are the real official methods.
    Worker outputs are explicit test inputs, not claimed GPU executions.
    """
    from flexkv_vllm.scheduler import FlexKVScheduler
    from vllm.v1.core.sched.request_queue import SchedulingPolicy,create_request_queue
    scheduler = object.__new__(FlexKVScheduler)
    scheduler.flexkv_bridge = bridge
    scheduler.flexkv_config = bridge.config
    scheduler.kv_cache_manager = manager
    scheduler.requests = {r.request_id:r for r in requests}
    scheduler.running = list(requests)
    scheduler.waiting = create_request_queue(SchedulingPolicy.FCFS)
    scheduler.skipped_waiting = create_request_queue(SchedulingPolicy.FCFS)
    scheduler.policy = SchedulingPolicy.FCFS
    scheduler.has_mamba_layers = False
    scheduler.return_sampling_mask = False
    scheduler._kv_fetch_stages = None
    scheduler.num_spec_tokens = 0
    scheduler.is_mm_encoder_only = False
    scheduler._parked_reservations = {}
    scheduler._parked_reserved_blocks = 0
    scheduler.defer_block_free = False
    scheduler.enable_return_routed_experts = False
    scheduler._inflight_prefills = set(requests)
    scheduler.finished_req_ids = set()
    scheduler.reset_preempted_req_ids = set()
    scheduler.finished_req_ids_dict = None
    scheduler.grammar_compile_error_reqs = {}
    scheduler.encoder_cache_mismatch_reqs = set()
    scheduler._pending_encoder_input_ids = {}
    scheduler.vllm_config = SimpleNamespace(watermark_config=None)
    scheduler.perf_metrics = None
    scheduler.aux_output_connector = None
    scheduler.connector = None
    scheduler.ec_connector = None
    scheduler.recompute_kv_load_failures = True
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.max_model_len = manager.max_model_len
    scheduler.log_stats = False
    scheduler.structured_output_manager = SimpleNamespace(accept_tokens=lambda request, tokens: True)
    scheduler.encoder_cache_manager = SimpleNamespace(free=lambda _request:None)
    scheduler.make_stats = lambda *_args,**_kwargs:None
    for request in requests:
        request.status = api.RequestStatus.RUNNING
    return scheduler


def scheduled_frame(scheduler,counts):
    frame = SimpleNamespace(num_scheduled_tokens=dict(counts),
        total_num_scheduled_tokens=sum(counts.values()),has_structured_output_requests=False,
        scheduled_spec_decode_tokens={},num_invalid_spec_tokens={})
    # This is the real optimistic native update, not a hand-written increment.
    scheduler._update_after_schedule(frame)
    return frame


def returned_frame(scheduler,frame,outputs=None):
    from vllm.v1.outputs import ModelRunnerOutput
    ids = list(frame.num_scheduled_tokens)
    output = ModelRunnerOutput(req_ids=ids,
        sampled_token_ids=[list((outputs or {}).get(rid,[])) for rid in ids])
    return scheduler.update_from_output(frame,output)
