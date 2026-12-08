"""Integration regressions against the real official vLLM cache classes.

These are CPU metadata correctness tests. They do not measure model inference,
GPU performance, or a new cache simulator.
"""
from __future__ import annotations

import pytest

from native_support import (
    allocate_prefill,
    assert_native_conservation,
    make_manager,
    make_request,
    native_api,
    packed_deepseek_geometry,
    queue_blocks,
    scheduler_shell,
    scheduled_frame,
    returned_frame,
)


@pytest.fixture
def api():
    return native_api()


def configured_bridge(api, *, num_blocks=33, mode="fixed", fixed_ratios=None):
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge
    manager = make_manager(api,num_blocks=num_blocks)
    config = FlexKVConfig(mode=mode,fixed_ratios=fixed_ratios)
    return manager,NativeCacheBridge(manager,config)


def classified_request(api,rid,tokens,label="agent",*,max_tokens=32,cache_salt=None,
                       hash_block_size=16):
    from flexkv_vllm.request_metadata import prepare_metadata,metadata_to_extra_args
    metadata = metadata_to_extra_args(prepare_metadata(label=label))
    return make_request(api,rid,tokens,label=label,max_tokens=max_tokens,
                        cache_salt=cache_salt,metadata=metadata,hash_block_size=hash_block_size)


def complete_and_free(manager,bridge,request):
    blocks,hit = allocate_prefill(manager,request)
    assert bridge.confirm_processed(request,request.num_prompt_tokens)
    manager.free(request)
    bridge.forget_request(request.request_id)
    return blocks,hit


def test_bounded_prefix_lookup_preserves_native_limit(api):
    manager, bridge = configured_bridge(api)
    complete_and_free(manager, bridge, classified_request(api, "seed", range(64)))
    request = classified_request(api, "limited", [*range(64), 99])
    request.prefix_cache_hit_limit = 32
    assert manager.get_computed_blocks(request, max_cache_hit_length=16)[1] == 16
    assert manager.get_computed_blocks(request, max_cache_hit_length=48)[1] == 32
    assert bridge.states[request.request_id].first_hit_tokens == 16


def test_evict_first_cached_pages_keep_index_in_native_queue_order(api):
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge
    manager = make_manager(api)
    bridge = NativeCacheBridge(manager, FlexKVConfig(mode="efficiency_partition",
        capacity_feedback="confirmed_efficiency", history_enabled=False))
    blocks, _ = complete_and_free(manager, bridge, classified_request(api, "seed", range(64)))
    priority = list(blocks.blocks[0][1:3])
    pool = manager.block_pool
    pool.touch(priority)
    pool.free_blocks(iter(priority), evict_first=True)
    assert queue_blocks(pool)[:2] == priority
    bridge._cached_free_index.verify()
    assert_native_conservation(manager)


def test_native_active_shared_prefix_is_one_set_of_physical_pages(api):
    """Two active requests sharing an APC prefix must not double-count its pages."""
    manager = make_manager(api,num_blocks=13)
    first = make_request(api,"shared-first",range(48))
    first_blocks, first_hit = allocate_prefill(manager,first)
    assert first_hit == 0
    original = list(first_blocks.blocks[0])
    assert len(original) == 3
    second = make_request(api,"shared-second",[*range(48),900],label="request")
    cached, hit, _boundary = manager.get_computed_blocks(second)
    assert hit == 48
    assert list(cached.blocks[0]) == original
    second_blocks = manager.allocate_slots(second,1,num_new_computed_tokens=hit,
                                          new_computed_blocks=cached)
    assert second_blocks is not None
    assert all(block.ref_cnt == 2 for block in original)
    census = assert_native_conservation(manager)
    assert len(census["active"]) == 4  # 3 shared pages + 1 new suffix page.
    manager.free(first)
    assert all(block.ref_cnt == 1 for block in original)
    assert not ({block.block_id for block in original} &
                {block.block_id for block in queue_blocks(manager.block_pool)})
    manager.free(second)
    final = assert_native_conservation(manager)
    assert not final["active"]


def test_native_global_lru_reclaims_freed_tail_before_its_ancestor(api):
    """The original queue is the oracle for the all-eligible custom path."""
    manager = make_manager(api,num_blocks=5)
    requests = [make_request(api,f"seed-{i}",range(100*i,100*i+32))
                for i in range(2)]
    groups = []
    for request in requests:
        blocks,_ = allocate_prefill(manager,request)
        groups.append(list(blocks.blocks[0]))
        manager.free(request)
    queue = queue_blocks(manager.block_pool)
    assert [block.block_id for block in queue] == [
        groups[0][1].block_id,groups[0][0].block_id,
        groups[1][1].block_id,groups[1][0].block_id,
    ]
    incoming = make_request(api,"reclaim",range(1000,1016))
    blocks,hit = allocate_prefill(manager,incoming)
    assert hit == 0
    assert blocks.blocks[0][0].block_id == groups[0][1].block_id
    assert all(block.ref_cnt == 1 for block in blocks.blocks[0])
    assert_native_conservation(manager)


def test_native_hybrid_groups_share_capacity_and_exclude_null_page(api):
    """Group tables must not multiply the one physical BlockPool capacity."""
    manager = make_manager(api,num_blocks=17,block_sizes=(16,32))
    assert manager.num_kv_cache_groups == 2
    managers = manager.coordinator.single_type_managers
    assert all(item.block_pool is manager.block_pool for item in managers)
    before = assert_native_conservation(manager)
    assert before["usable_blocks"] == len(before["hashless"]) == 16
    request = make_request(api,"two-groups",range(64))
    blocks,hit = allocate_prefill(manager,request)
    assert hit == 0
    assert [len(group) for group in blocks.blocks] == [4,2]
    ids = [block.block_id for group in blocks.blocks for block in group]
    assert len(ids) == len(set(ids)) == 6
    after = assert_native_conservation(manager)
    assert len(after["active"]) == 6 and len(after["hashless"]) == 10
    manager.free(request)
    final = assert_native_conservation(manager)
    assert not final["active"] and len(final["cached"]) == 6


def test_bridge_shared_active_prefix_preserves_first_owner(api):
    manager,bridge = configured_bridge(api,num_blocks=13)
    first = classified_request(api,"owner-agent",range(48))
    first_blocks,_ = allocate_prefill(manager,first)
    assert bridge.confirm_processed(first,48)
    original_ids = {block.block_id for block in first_blocks.blocks[0]}
    second = classified_request(api,"borrow-request",[*range(48),999],"request")
    cached,hit,_ = manager.get_computed_blocks(second)
    assert hit == 48
    assert {block.block_id for block in cached.blocks[0]} == original_ids
    new = manager.allocate_slots(second,1,num_new_computed_tokens=hit,
                                 new_computed_blocks=cached)
    assert new is not None
    state = bridge.snapshot()
    assert state["physical"]["occupied_blocks"] == 4
    assert state["physical"]["used_by_region"] == {"agent":3,"request":1}
    assert all(bridge.owners[bid] == "agent" for bid in original_ids)
    manager.free(first)
    assert all(manager.block_pool.blocks[bid].ref_cnt == 1 for bid in original_ids)
    manager.free(second)
    final = bridge.snapshot()
    assert final["physical"]["active_by_region"] == {"agent":0,"request":0}
    # Native full cached pages remain resident; a hashless suffix is released.
    assert final["physical"]["used_by_region"] == {"agent":3,"request":0}
    assert_native_conservation(manager)


def test_bridge_partial_prefill_and_generated_output_do_not_enter_history(api):
    manager,bridge = configured_bridge(api,num_blocks=17)
    request = classified_request(api,"chunked",range(48),max_tokens=32)
    cached,hit,_ = manager.get_computed_blocks(request)
    assert hit == 0
    assert manager.allocate_slots(request,16,new_computed_blocks=cached) is not None
    # First synthetic worker completion confirms only one of three input pages.
    request.num_computed_tokens = 16
    assert not bridge.confirm_processed(request,16)
    assert bridge.snapshot()["history"]["size_entries"] == 0
    assert bridge.controller.snapshot()["counters"].get("committed_prefills",0) == 0
    assert manager.allocate_slots(request,32) is not None
    request.num_computed_tokens = 48
    # Native hashes already exist optimistically; no confirmation, no history.
    assert bridge.snapshot()["history"]["size_entries"] == 0
    assert bridge.confirm_processed(request,48)
    assert bridge.snapshot()["history"]["size_entries"] == 3
    assert not bridge.confirm_processed(request,48)
    for token in range(1000,1016):
        request.append_output_token_ids(token)
    assert manager.allocate_slots(request,16) is not None
    request.num_computed_tokens = 64
    assert not bridge.confirm_processed(request,64)
    final = bridge.snapshot()
    assert final["history"]["size_entries"] == 3
    assert final["controller"]["counters"]["committed_prefills"] == 1
    assert len(request.block_hashes) == 4  # native output page exists, history excludes it.
    assert_native_conservation(manager)


def test_bridge_multi_page_restore_rechecks_quota_after_each_native_allocation(api):
    manager,bridge = configured_bridge(api,num_blocks=11)
    request = classified_request(api,"old-request",range(1000,1064),"request")
    request_blocks,_ = complete_and_free(manager,bridge,request)
    agent = classified_request(api,"old-agent",range(2000,2096))
    agent_blocks,_ = complete_and_free(manager,bridge,agent)
    assert bridge.snapshot()["physical"]["used_by_region"] == {"agent":6,"request":4}
    native_order = [block.block_id for block in queue_blocks(manager.block_pool)]
    request_ids = {block.block_id for block in request_blocks.blocks[0]}
    agent_ids = {block.block_id for block in agent_blocks.blocks[0]}
    assert set(native_order[:4]) == request_ids
    incoming = classified_request(api,"new-request",range(3000,3048),"request")
    new,_ = allocate_prefill(manager,incoming)
    actual = [block.block_id for block in new.blocks[0]]
    # First reclaim restores R to q=5 from A; then shared global LRU resumes.
    assert actual[0] in agent_ids
    assert actual[1:] == native_order[:2]
    assert all(manager.block_pool.blocks[bid].ref_cnt == 1 for bid in actual)
    snapshot = bridge.snapshot()
    assert snapshot["physical"]["used_by_region"] == {"agent":5,"request":5}
    assert snapshot["controller"]["counters"].get("ratio_updates",0) == 0
    assert_native_conservation(manager)


def test_bridge_global_eligible_path_matches_original_native_lru_order(api):
    managers = [make_manager(api,num_blocks=9),make_manager(api,num_blocks=9)]
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge
    bridge = NativeCacheBridge(managers[1],FlexKVConfig(mode="fixed"))
    observed = []
    for index,manager in enumerate(managers):
        sequences = []
        for seed in range(6):
            request = classified_request(api,f"same-{seed}",range(seed*100,seed*100+32))
            blocks,_ = allocate_prefill(manager,request)
            sequences.append(tuple(block.block_id for block in blocks.blocks[0]))
            if index:
                bridge.confirm_processed(request,32)
            manager.free(request)
            if index:
                bridge.forget_request(request.request_id)
            assert_native_conservation(manager)
        observed.append((sequences,[block.block_id for block in queue_blocks(manager.block_pool)]))
    assert observed[0] == observed[1]


def test_bridge_fixed_and_dynamic_modes_change_real_pressure_victims(api):
    results = {}
    for mode in ("fixed","dynamic"):
        manager,bridge = configured_bridge(api,num_blocks=11,mode=mode)
        request = classified_request(api,f"{mode}-R",range(4000,4064),"request")
        request_pages,_ = complete_and_free(manager,bridge,request)
        agent = classified_request(api,f"{mode}-A",range(5000,5096))
        agent_pages,_ = complete_and_free(manager,bridge,agent)
        incoming = classified_request(api,f"{mode}-incoming",range(6000,6016),"request")
        pages,_ = allocate_prefill(manager,incoming)
        bid = pages.blocks[0][0].block_id
        original_region = ("request" if bid in {b.block_id for b in request_pages.blocks[0]} else "agent")
        assert bid in {b.block_id for b in (*request_pages.blocks[0],*agent_pages.blocks[0])}
        results[mode] = (original_region,bridge.controller.snapshot())
    assert results["fixed"][0] == "agent"  # R is below its fixed five-block quota.
    assert results["dynamic"][0] == "request"  # Residency cold-start selects q_R=4.
    assert results["fixed"][1]["counters"].get("ratio_updates",0) == 0
    assert results["dynamic"][1]["counters"]["ratio_updates"] == 1


def test_bridge_pressure_never_reclaims_active_native_pages(api):
    manager,bridge = configured_bridge(api,num_blocks=9)
    active = classified_request(api,"live-agent",range(7000,7096))
    active_pages,_ = allocate_prefill(manager,active)
    active_ids = {block.block_id for block in active_pages.blocks[0]}
    assert bridge.confirm_processed(active,96)
    cached = classified_request(api,"idle-request",range(8000,8032),"request")
    cached_pages,_ = complete_and_free(manager,bridge,cached)
    incoming = classified_request(api,"reclaimer",range(9000,9032),"request")
    allocated,_ = allocate_prefill(manager,incoming)
    assert {block.block_id for block in allocated.blocks[0]} == {
        block.block_id for block in cached_pages.blocks[0]}
    assert not active_ids & {block.block_id for block in allocated.blocks[0]}
    active_hashes = [block.block_hash for block in active_pages.blocks[0]]
    failure = classified_request(api,"cannot-fit",range(10000,10048),"request")
    no_hits,hit,_ = manager.get_computed_blocks(failure)
    assert hit == 0
    assert manager.allocate_slots(failure,48,new_computed_blocks=no_hits) is None
    assert [block.block_hash for block in active_pages.blocks[0]] == active_hashes
    assert all(manager.block_pool.blocks[bid].ref_cnt == 1 for bid in active_ids)
    assert bridge.snapshot()["physical"]["occupied_blocks"] == 8
    assert_native_conservation(manager)


def test_native_cold_reset_clears_policy_only_on_success(api):
    manager,bridge = configured_bridge(api,num_blocks=13,mode="dynamic")
    request = classified_request(api,"reset-live",range(11000,11048))
    allocate_prefill(manager,request)
    assert bridge.confirm_processed(request,48)
    before = bridge.snapshot()
    queue_before = [block.block_id for block in queue_blocks(manager.block_pool)]
    # Native reset refuses while request pages are pinned. No policy mutation.
    assert manager.reset_prefix_cache() is False
    assert bridge.snapshot() == before
    assert [block.block_id for block in queue_blocks(manager.block_pool)] == queue_before
    manager.free(request)
    bridge.forget_request(request.request_id)
    assert bridge.snapshot()["history"]["size_entries"] == 3
    assert manager.reset_prefix_cache() is True
    after = bridge.snapshot()
    assert after["physical"]["occupied_blocks"] == 0
    assert after["physical"]["free_hashless_blocks"] == 12
    assert after["history"]["size_entries"] == 0
    assert after["controller"]["evidence_records"] == 0
    assert after["controller"]["ratios"] == {"agent":.5,"request":.5}
    assert not bridge.states and not bridge.owners
    followup = classified_request(api,"after-reset",range(11000,11048))
    _blocks,hit,_ = manager.get_computed_blocks(followup)
    assert hit == bridge.states[followup.request_id].historical_tokens == 0
    assert_native_conservation(manager)


def test_history_remembers_completed_prefix_after_native_cache_eviction(api):
    manager,bridge = configured_bridge(api,num_blocks=13)
    request = classified_request(api,"computed-first",range(12000,12048))
    pages,_ = complete_and_free(manager,bridge,request)
    original_ids = {block.block_id for block in pages.blocks[0]}
    # A native cache invalidation removes residency, not evidence of past compute.
    manager.evict_blocks(original_ids)
    assert bridge.snapshot()["physical"]["occupied_blocks"] == 0
    followup = classified_request(api,"computed-return",range(12000,12048),"request")
    _cached,hit,_ = manager.get_computed_blocks(followup)
    assert hit == 0
    assert bridge.states[followup.request_id].historical_tokens == 48
    # Request labels do not change the native hash namespace.
    salted = classified_request(api,"other-tenant",range(12000,12048),
                                "request",cache_salt="another-tenant")
    manager.get_computed_blocks(salted)
    assert bridge.states[salted.request_id].historical_tokens == 0
    assert_native_conservation(manager)


def test_actual_native_schedule_is_optimistic_until_worker_output_is_consumed(api):
    manager,bridge = configured_bridge(api,num_blocks=17)
    request = classified_request(api,"real-chunked-lifecycle",range(13000,13048))
    cached,hit,_ = manager.get_computed_blocks(request)
    assert hit == 0
    assert manager.allocate_slots(request,16,new_computed_blocks=cached) is not None
    scheduler = scheduler_shell(api,manager,bridge,[request])
    first = scheduled_frame(scheduler,{request.request_id:16})
    assert request.num_computed_tokens == request.num_in_flight_tokens == 16
    assert bridge.snapshot()["history"]["size_entries"] == 0
    returned_frame(scheduler,first)
    assert request.num_in_flight_tokens == 0
    assert bridge.snapshot()["history"]["size_entries"] == 0
    assert manager.allocate_slots(request,32) is not None
    final = scheduled_frame(scheduler,{request.request_id:32})
    assert request.num_computed_tokens == 48 and request.num_in_flight_tokens == 32
    assert bridge.snapshot()["controller"]["counters"].get("committed_prefills",0) == 0
    returned_frame(scheduler,final,{request.request_id:[900]})
    assert request.num_in_flight_tokens == 0
    assert bridge.snapshot()["history"]["size_entries"] == 3
    assert bridge.controller.snapshot()["counters"]["committed_prefills"] == 1
    assert_native_conservation(manager)


def test_native_max_tokens_one_finishes_before_post_output_history_commit(api):
    manager,bridge = configured_bridge(api,num_blocks=13)
    request = classified_request(api,"finish-first-token",range(14000,14032),max_tokens=1)
    cached,hit,_ = manager.get_computed_blocks(request)
    assert hit == 0
    assert manager.allocate_slots(request,32,new_computed_blocks=cached) is not None
    scheduler = scheduler_shell(api,manager,bridge,[request])
    frame = scheduled_frame(scheduler,{request.request_id:32})
    returned_frame(scheduler,frame,{request.request_id:[901]})
    assert request.is_finished() and request.request_id not in scheduler.requests
    assert request.request_id not in bridge.states
    snapshot = bridge.snapshot()
    assert snapshot["history"]["size_entries"] == 2
    assert snapshot["controller"]["counters"]["committed_prefills"] == 1
    assert not any(snapshot["physical"]["active_by_region"].values())
    assert_native_conservation(manager)


def test_native_abort_before_worker_return_never_commits_optimistic_prefix(api):
    manager,bridge = configured_bridge(api,num_blocks=13)
    request = classified_request(api,"abort-in-flight",range(15000,15032))
    cached,_hit,_ = manager.get_computed_blocks(request)
    assert manager.allocate_slots(request,32,new_computed_blocks=cached) is not None
    scheduler = scheduler_shell(api,manager,bridge,[request])
    frame = scheduled_frame(scheduler,{request.request_id:32})
    scheduler.finish_requests(request.request_id,api.RequestStatus.FINISHED_ABORTED)
    assert request.is_finished() and request.request_id not in bridge.states
    returned_frame(scheduler,frame,{request.request_id:[902]})
    snapshot = bridge.snapshot()
    assert snapshot["history"]["size_entries"] == 0
    assert snapshot["controller"]["counters"].get("committed_prefills",0) == 0
    assert not any(snapshot["physical"]["active_by_region"].values())
    assert_native_conservation(manager)


def test_native_preemption_resume_keeps_first_observation_and_commits_once(api):
    manager,bridge = configured_bridge(api,num_blocks=17)
    request = classified_request(api,"preempt-resume",range(16000,16064))
    cached,hit,_ = manager.get_computed_blocks(request)
    assert hit == 0
    assert manager.allocate_slots(request,16,new_computed_blocks=cached) is not None
    scheduler = scheduler_shell(api,manager,bridge,[request])
    first = scheduled_frame(scheduler,{request.request_id:16})
    returned_frame(scheduler,first)
    state = bridge.states[request.request_id]
    assert not state.committed and state.first_hit_tokens == 0
    scheduler.running.clear()
    scheduler._preempt_request(request,0.)
    assert request.status is api.RequestStatus.PREEMPTED
    assert request.num_computed_tokens == 0 and request.num_preemptions == 1
    assert bridge.states[request.request_id] is state
    resumed,hit,_ = manager.get_computed_blocks(request)
    assert hit == 16
    assert state.first_hit_tokens == 0  # no relabel/recredit of resumed APC.
    assert manager.allocate_slots(request,48,num_new_computed_tokens=hit,
                                  new_computed_blocks=resumed) is not None
    request.num_computed_tokens = hit  # Native scheduler admission applies this.
    assert scheduler.waiting.pop_request() is request
    scheduler.running.append(request)
    request.status = api.RequestStatus.RUNNING
    final = scheduled_frame(scheduler,{request.request_id:48})
    returned_frame(scheduler,final,{request.request_id:[903]})
    assert state.committed and bridge.snapshot()["history"]["size_entries"] == 4
    assert bridge.controller.snapshot()["counters"]["committed_prefills"] == 1
    assert not bridge.confirm_processed(request,request.num_computed_tokens)
    assert bridge.counters["first_hit_observations"] == 1
    assert_native_conservation(manager)


def test_native_batch_confirms_only_requests_that_finished_their_prefill(api):
    manager,bridge = configured_bridge(api,num_blocks=17)
    first = classified_request(api,"batch-short",range(17000,17032))
    second = classified_request(api,"batch-long",range(18000,18048),"request")
    for request,chunk in ((first,32),(second,16)):
        cached,_hit,_ = manager.get_computed_blocks(request)
        assert manager.allocate_slots(request,chunk,new_computed_blocks=cached) is not None
    scheduler = scheduler_shell(api,manager,bridge,[first,second])
    frame = scheduled_frame(scheduler,{first.request_id:32,second.request_id:16})
    returned_frame(scheduler,frame,{first.request_id:[904]})
    assert bridge.states[first.request_id].committed
    assert not bridge.states[second.request_id].committed
    assert bridge.controller.snapshot()["counters"]["committed_prefills"] == 1
    assert manager.allocate_slots(second,32) is not None
    final = scheduled_frame(scheduler,{second.request_id:32})
    returned_frame(scheduler,final,{second.request_id:[905]})
    assert bridge.controller.snapshot()["counters"]["committed_prefills"] == 2
    assert bridge.snapshot()["history"]["size_entries"] == 5
    assert_native_conservation(manager)


@pytest.mark.parametrize("production_spans",[False,True])
def test_real_native_packed_geometry_counts_aliased_backing_once(api,production_spans):
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge
    manager,worker,native_config = packed_deepseek_geometry(
        api,num_blocks=65,production_spans=production_spans)
    bridge = NativeCacheBridge(manager,FlexKVConfig(mode="fixed"))
    snapshot = bridge.snapshot()
    geometry = snapshot["geometry"]
    stride = worker.kv_cache_tensors[0].block_stride
    assert stride > 0 and all(t.size == 65*stride for t in worker.kv_cache_tensors)
    assert len(worker.kv_cache_tensors) > 1
    assert geometry["kind"] == "native_packed_attention"
    assert geometry["packed_tensor_sizes_are_aliases"] is True
    assert geometry["bytes_per_physical_slot"] == stride
    assert geometry["usable_bytes"] == 64*stride
    assert geometry["usable_blocks"] == 64
    assert geometry["evidence_window_basis"] == "history_base_hash_budget"
    assert geometry["default_evidence_window_tokens"] == 64*(4 if production_spans else 16)
    assert not any(isinstance(g.kv_cache_spec,api.UniformTypeKVCacheSpecs)
                   for g in native_config.kv_cache_groups)
    assert sum(bridge.controller.snapshot()["quotas_blocks"].values()) == 64
    assert_native_conservation(manager)


@pytest.mark.parametrize("production_spans",[False,True])
def test_packed_native_mla_swa_sharing_abort_and_reset_preserve_physical_ownership(api,production_spans):
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge
    manager,_worker,_config = packed_deepseek_geometry(
        api,num_blocks=(257 if production_spans else 33),production_spans=production_spans)
    bridge = NativeCacheBridge(manager,FlexKVConfig(mode="dynamic"))
    length = 256 if production_spans else 64
    hash_size = 4 if production_spans else 16
    first = classified_request(api,"packed-first",range(20000,20000+length),hash_block_size=hash_size)
    blocks,hit = allocate_prefill(manager,first)
    assert hit == 0 and len(blocks.blocks) == (4 if production_spans else 2)
    ids = {b.block_id for group in blocks.blocks for b in group if not b.is_null}
    assert ids and len(ids) == sum(len(group) for group in blocks.blocks)
    assert bridge.confirm_processed(first,length)
    second = classified_request(api,"packed-cross-class",[*range(20000,20000+length),777],
                                "request",hash_block_size=hash_size)
    cached,hit,_ = manager.get_computed_blocks(second)
    assert hit == length
    shared = {b.block_id for group in cached.blocks for b in group if not b.is_null}
    assert shared <= ids
    assert manager.allocate_slots(second,1,num_new_computed_tokens=hit,
                                  new_computed_blocks=cached) is not None
    assert all(bridge.owners[bid] == "agent" for bid in shared)
    assert all(manager.block_pool.blocks[bid].ref_cnt == 2 for bid in shared)
    active_ids = {b.block_id for b in manager.block_pool.blocks if not b.is_null and b.ref_cnt}
    assert bridge.snapshot()["physical"]["occupied_blocks"] == len(active_ids)
    manager.free(second)  # native cancellation before second prefill completes
    bridge.forget_request(second.request_id,reason="aborted")
    assert bridge.controller.snapshot()["counters"]["committed_prefills"] == 1
    assert all(manager.block_pool.blocks[bid].ref_cnt == 1 for bid in shared)
    assert manager.reset_prefix_cache() is False
    manager.free(first)
    bridge.forget_request(first.request_id)
    assert_native_conservation(manager)
    assert manager.reset_prefix_cache() is True
    assert bridge.snapshot()["physical"]["occupied_blocks"] == 0
    assert bridge.snapshot()["history"]["size_entries"] == 0
    assert_native_conservation(manager)


@pytest.mark.parametrize("corruption",["size","stride","offset","duplicate_layer","missing_layer"])
def test_native_packed_invalid_layout_is_rejected_before_installing_wrappers(api,corruption):
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge
    manager,_worker,_config = packed_deepseek_geometry(api)
    tensors = manager.kv_cache_config.kv_cache_tensors
    if corruption == "size":
        tensors[0].size += 1
    elif corruption == "stride":
        tensors[0].block_stride += 1
    elif corruption == "offset":
        tensors[0].offset = 1
    elif corruption == "duplicate_layer":
        tensors[1].layers.append(tensors[0].layers[0])
    else:
        tensors[-1].layers.clear()
    original_allocate = manager.allocate_slots
    with pytest.raises(ValueError):
        NativeCacheBridge(manager,FlexKVConfig(mode="fixed"))
    assert manager.allocate_slots == original_allocate
    assert not hasattr(manager,"_flexkv_bridge")
    assert_native_conservation(manager)


def test_native_ordinary_full_and_sliding_groups_share_one_equal_byte_pool(api):
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge
    groups = [api.KVCacheGroupSpec(["plain.full"],api.FullAttentionSpec(block_size=16,
        num_kv_heads=1,head_size=8,dtype=api.torch.float16)),
        api.KVCacheGroupSpec(["plain.swa"],api.SlidingWindowSpec(block_size=32,
        num_kv_heads=1,head_size=4,dtype=api.torch.float16,sliding_window=64))]
    assert groups[0].kv_cache_spec.page_size_bytes == groups[1].kv_cache_spec.page_size_bytes
    config = api.KVCacheConfig(num_blocks=17,kv_cache_groups=groups,
        kv_cache_tensors=[api.KVCacheTensor(size=17*512,layers=group.layer_names,
            layer_stride=17*512, block_stride=512) for group in groups])
    manager = api.KVCacheManager(config,max_model_len=1024,scheduler_block_size=32,
        hash_block_size=16,enable_caching=True,log_stats=True)
    bridge = NativeCacheBridge(manager,FlexKVConfig(mode="fixed"))
    request = classified_request(api,"ordinary-hybrid",range(21000,21064))
    blocks,_hit = allocate_prefill(manager,request)
    assert [len(group) for group in blocks.blocks] == [4,2]
    assert bridge.snapshot()["physical"]["occupied_blocks"] == 6
    assert bridge.snapshot()["geometry"]["usable_bytes"] == 16*512
    assert bridge.confirm_processed(request,64)
    manager.free(request)
    assert_native_conservation(manager)


def test_native_single_uniform_group_preserves_heterogeneous_ordinary_layer_bytes(api):
    from types import SimpleNamespace as NS
    from native_support import planner_config
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
    from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge
    layers = {f"ordinary.mla.{i}":api.MLAAttentionSpec(block_size=16,
        num_kv_heads=1,head_size=head,dtype=api.torch.float16) for i,head in enumerate((8,16))}
    groups = [api.KVCacheGroupSpec(list(layers),api.UniformTypeKVCacheSpecs.from_specs(layers))]
    worker = get_kv_cache_config_from_groups(planner_config(17, layer_outer=True),groups,available_memory=1_000_000)
    config = generate_scheduler_kv_cache_config([worker])
    assert not isinstance(config.kv_cache_groups[0].kv_cache_spec,api.UniformTypeKVCacheSpecs)
    assert all(t.layer_stride == 17 * t.block_stride for t in config.kv_cache_tensors)
    manager = api.KVCacheManager(config,max_model_len=1024,scheduler_block_size=16,
        hash_block_size=16,enable_caching=True,log_stats=True)
    bridge = NativeCacheBridge(manager,FlexKVConfig(mode="fixed"))
    geometry = bridge.snapshot()["geometry"]
    assert geometry["bytes_per_physical_slot"] == 16*2*(8+16)
    assert {layer["page_size_bytes"] for layer in geometry["cache_groups"][0]["layers"]} == {256,512}
    assert_native_conservation(manager)


@pytest.mark.parametrize("unsupported",["async","speculative","remote_kv","encoder_cache_transfer",
    "pipeline","decode_parallel","prefill_parallel","encoder_decoder"])
def test_unsupported_execution_modes_fail_before_native_serving(api,unsupported):
    from types import SimpleNamespace as NS
    from flexkv_vllm.scheduler import validate_execution_config
    config = NS(scheduler_config=NS(async_scheduling=False),speculative_config=None,
        kv_transfer_config=None,ec_transfer_config=None,parallel_config=NS(
            pipeline_parallel_size=1,decode_context_parallel_size=1,prefill_context_parallel_size=1),
        model_config=NS(is_encoder_decoder=False))
    if unsupported == "async":
        config.scheduler_config.async_scheduling = True
    elif unsupported == "speculative":
        config.speculative_config = NS()
    elif unsupported == "remote_kv":
        config.kv_transfer_config = NS()
    elif unsupported == "encoder_cache_transfer":
        config.ec_transfer_config = NS()
    elif unsupported == "pipeline":
        config.parallel_config.pipeline_parallel_size = 2
    elif unsupported == "decode_parallel":
        config.parallel_config.decode_context_parallel_size = 2
    elif unsupported == "prefill_parallel":
        config.parallel_config.prefill_context_parallel_size = 2
    else:
        config.model_config.is_encoder_decoder = True
    with pytest.raises(ValueError):
        validate_execution_config(config)


@pytest.mark.parametrize("streaming_input",["resumable","streaming_queue"])
def test_native_streaming_input_is_rejected_without_rejecting_streaming_output(api,streaming_input):
    from collections import deque
    manager,bridge = configured_bridge(api)
    normal = classified_request(api,"ordinary-stream-output",range(22000,22032))
    assert bridge.register_request(normal).request_id == normal.request_id
    request = classified_request(api,"changing-input",range(23000,23032))
    if streaming_input == "resumable":
        request.resumable = True
    else:
        request.streaming_queue = deque()
    with pytest.raises(ValueError,match="streaming input"):
        manager.get_computed_blocks(request)
    assert request.request_id not in bridge.states
    assert not bridge.owners and not bridge.snapshot()["physical"]["occupied_blocks"]
    assert_native_conservation(manager)


def test_actual_packed_mla_swa_scheduler_preemption_preserves_confirmed_input_semantics(api):
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge
    manager,_worker,_config = packed_deepseek_geometry(api,num_blocks=65)
    bridge = NativeCacheBridge(manager,FlexKVConfig(mode="dynamic"))
    request = classified_request(api,"packed-real-preempt",range(24000,24128))
    cached,hit,_ = manager.get_computed_blocks(request)
    assert hit == 0 and manager.allocate_slots(request,32,new_computed_blocks=cached) is not None
    scheduler = scheduler_shell(api,manager,bridge,[request])
    first = scheduled_frame(scheduler,{request.request_id:32})
    returned_frame(scheduler,first)
    assert bridge.snapshot()["history"]["size_entries"] == 0
    scheduler.running.clear()
    scheduler._preempt_request(request,0.)
    assert not assert_native_conservation(manager)["active"]
    state = bridge.states[request.request_id]
    assert not state.committed and state.first_hit_tokens == 0
    resumed,hit,_ = manager.get_computed_blocks(request)
    assert hit == 32
    assert manager.allocate_slots(request,96,num_new_computed_tokens=hit,new_computed_blocks=resumed) is not None
    request.num_computed_tokens = hit
    assert scheduler.waiting.pop_request() is request
    scheduler.running.append(request)
    request.status = api.RequestStatus.RUNNING
    final = scheduled_frame(scheduler,{request.request_id:96})
    assert bridge.snapshot()["history"]["size_entries"] == 0
    returned_frame(scheduler,final,{request.request_id:[906]})
    assert state.committed and state.first_hit_tokens == 0
    assert bridge.snapshot()["history"]["size_entries"] == 8
    assert bridge.controller.snapshot()["counters"]["committed_prefills"] == 1
    assert bridge.counters["first_hit_observations"] == 1
    assert_native_conservation(manager)
