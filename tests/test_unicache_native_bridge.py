"""Real native-vLLM cache integration for both global UniCache variants.

Only model worker results are explicit inputs. Page tables, sharing, refcounts,
prefix keys, allocator, reset and scheduler lifecycle methods are official.
"""
from __future__ import annotations

from copy import deepcopy

import pytest

from native_support import (allocate_prefill,assert_native_conservation,make_manager,
    make_request,native_api,packed_deepseek_geometry,queue_blocks,scheduler_shell,
    scheduled_frame,returned_frame)
from unicache_author_reference import Oracle,metadata_record


@pytest.fixture
def api(): return native_api()


def create(api,*,mode="unicache",num_blocks=33,packed=False,production_spans=False):
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.scheduler import NativeCacheBridge
    manager = (packed_deepseek_geometry(api,num_blocks=num_blocks,production_spans=production_spans)[0]
               if packed else make_manager(api,num_blocks=num_blocks))
    bridge = NativeCacheBridge(manager,FlexKVConfig(mode=mode,eviction_policy="unicache"))
    return manager,bridge


def request(api,rid,tokens,region="agent",*,max_tokens=32,hash_size=16,task=None):
    from flexkv_vllm.request_metadata import prepare_metadata,metadata_to_extra_args
    extra = metadata_to_extra_args(prepare_metadata(label=region))
    extra["flexkv_unicache_type"] = task or (
        "multi_turn_agentic" if region == "agent" else "multi_turn_text")
    return make_request(api,rid,tokens,label=region,max_tokens=max_tokens,
                        hash_block_size=hash_size,metadata=extra)


def complete(manager,bridge,req,*,now=1000.,free=True):
    blocks,hit = allocate_prefill(manager,req)
    bridge.publish_unicache_hits([req.request_id])
    bridge.note_scheduled([req.request_id],now=now)
    assert bridge.confirm_processed(req,req.num_prompt_tokens)
    if free:
        manager.free(req)
        bridge.forget_request(req.request_id)
    return blocks,hit


def assert_policy_census(manager,bridge):
    native = assert_native_conservation(manager)
    expected = {block.block_id for block in manager.block_pool.blocks
        if not block.is_null and not block.ref_cnt and block.block_hash is not None}
    assert set(bridge.policy.evictor.free_table) == expected
    assert not native["active"] & expected
    assert manager.block_pool.null_block.block_id not in expected
    assert bridge.snapshot()["physical"]["census_verified"]
    return native


def official_current_policy(bridge,clock):
    oracle = Oracle(clock)
    for bid,record in bridge.policy.evictor.free_table.items():
        r = metadata_record(record)
        oracle.policy.add(bid,r["content_hash"],r["num_hashed_tokens"],r["last_accessed"],
            r["access_count"],r["task_type"],r["is_decode"])
    tracker = bridge.policy.hit_tracker
    oracle.stats.tracked_hit_stats = deepcopy(tracker.tracked_hit_stats)
    oracle.stats.step_track = tracker.step_track
    oracle.policy.alpha_balance = dict(bridge.policy.evictor.alpha_balance)
    for q,value in oracle.policy.alpha_balance.items(): setattr(oracle.policy,f"alpha_{q}",value)
    oracle.policy._last_alpha_update_step = bridge.policy.evictor._last_alpha_update_step
    return oracle


def test_native_global_unicache_has_no_capacity_feedback_and_matches_author_victim(api):
    manager,bridge = create(api,num_blocks=9)
    bridge.policy.clock = lambda:1000.
    ordinary = request(api,"ordinary-old",range(1000,1064),"request")
    complete(manager,bridge,ordinary,now=970.)
    agent = request(api,"agent-new",range(2000,2064))
    complete(manager,bridge,agent,now=994.)
    state = bridge.snapshot()
    assert state["controller"] is None and state["history"] is None
    oracle = official_current_policy(bridge,lambda:1000.)
    expected = oracle.policy.evict()
    native_head = queue_blocks(manager.block_pool)[0].block_id
    assert bridge.owners[native_head] == "request"
    assert bridge.owners[expected[0]] == "agent"  # Original type-time model changes LRU.
    incoming = request(api,"native-global-victim",range(3000,3016),"request")
    blocks,_ = allocate_prefill(manager,incoming)
    assert blocks.blocks[0][0].block_id == expected[0]
    assert bridge.policy.evictor.alpha_balance == oracle.policy.alpha_balance
    assert bridge.snapshot()["unicache"]["restricted_evictions"] == 0
    assert_policy_census(manager,bridge)


def test_native_true_free_request_marks_schedule_time_task_and_access_count(api):
    manager,bridge = create(api,num_blocks=13)
    first = request(api,"first-owner",range(4000,4048))
    pages,_ = complete(manager,bridge,first,now=100.)
    bids = {block.block_id for block in pages.blocks[0]}
    assert all(bridge.policy.evictor.free_table[bid].last_accessed == 100. for bid in bids)
    assert all(bridge.policy.evictor.free_table[bid].access_count == 1 for bid in bids)
    second = request(api,"next-reader",[*range(4000,4048),999],"request")
    cached,hit,_ = manager.get_computed_blocks(second)
    assert hit == 48
    assert manager.allocate_slots(second,1,num_new_computed_tokens=hit,new_computed_blocks=cached) is not None
    assert all(bid not in bridge.policy.evictor.free_table for bid in bids)
    bridge.publish_unicache_hits([second.request_id])
    bridge.note_scheduled([second.request_id],now=120.)
    second.num_computed_tokens = 49
    bridge.confirm_processed(second,49)
    manager.free(second)  # Official signature takes Request, not request_id.
    bridge.forget_request(second.request_id)
    assert all(bridge.owners[bid] == "agent" for bid in bids)
    for bid in bids:
        record = bridge.policy.evictor.free_table[bid]
        assert record.last_accessed == 120.
        assert record.task_type == "multi_turn_text"
        assert record.access_count == 1  # Native cached→active resets tracker count.
    assert_policy_census(manager,bridge)


def test_unicache_stats_record_only_after_successful_allocation_once_per_request(api):
    manager,bridge = create(api,num_blocks=5,mode="dynamic")
    active = request(api,"occupies-all",range(5000,5064))
    complete(manager,bridge,active,free=False)
    waiting = request(api,"allocation-must-fail",range(6000,6032),"request")
    cached,hit,_ = manager.get_computed_blocks(waiting)
    assert hit == 0
    assert bridge.policy.hit_tracker.step_track == 1
    assert manager.allocate_slots(waiting,32,new_computed_blocks=cached) is None
    assert bridge.policy.hit_tracker.step_track == 1
    assert not bridge.states[waiting.request_id].unicache_hit_recorded
    manager.free(active)
    bridge.forget_request(active.request_id)
    assert manager.allocate_slots(waiting,16,new_computed_blocks=cached) is not None
    # Allocation captures feedback; the completed native batch publishes it.
    assert bridge.policy.hit_tracker.step_track == 1
    assert not bridge.states[waiting.request_id].unicache_hit_recorded
    waiting.num_computed_tokens = 16
    bridge.publish_unicache_hits([waiting.request_id])
    assert bridge.policy.hit_tracker.step_track == 2
    assert bridge.states[waiting.request_id].unicache_hit_recorded
    bridge.note_scheduled([waiting.request_id],now=1001.)
    assert not bridge.confirm_processed(waiting,16)
    assert manager.allocate_slots(waiting,16) is not None
    assert bridge.policy.hit_tracker.step_track == 2
    waiting.num_computed_tokens = 32
    bridge.publish_unicache_hits([waiting.request_id])
    bridge.note_scheduled([waiting.request_id],now=1002.)
    assert bridge.confirm_processed(waiting,32)
    manager.free(waiting)
    bridge.forget_request(waiting.request_id)
    assert bridge.policy.hit_tracker.request_id_2_hit_count_map[waiting.request_id] == (0,32)
    assert bridge.controller.snapshot()["counters"]["committed_prefills"] == 2
    assert_policy_census(manager,bridge)


def test_native_quota_mask_is_rechecked_each_page_with_one_global_author_policy(api):
    manager,bridge = create(api,num_blocks=11,mode="fixed")
    bridge.policy.clock = lambda:1000.
    ordinary = request(api,"low-share",range(7000,7064),"request")
    r,_ = complete(manager,bridge,ordinary,now=0.)
    agent = request(api,"high-share",range(8000,8096))
    a,_ = complete(manager,bridge,agent,now=1000.)
    r_ids = {block.block_id for block in r.blocks[0]}
    a_ids = {block.block_id for block in a.blocks[0]}
    incoming = request(api,"restore-then-share",range(9000,9048),"request")
    pages,_ = allocate_prefill(manager,incoming)
    victims = [block.block_id for block in pages.blocks[0]]
    assert victims[0] in a_ids
    assert set(victims[1:]) <= r_ids
    snapshot = bridge.snapshot()
    assert snapshot["physical"]["used_by_region"] == {"agent":5,"request":5}
    assert snapshot["unicache"]["evictions"] == 3
    assert snapshot["unicache"]["restricted_evictions"] == 1
    assert snapshot["controller"]["counters"].get("ratio_updates",0) == 0
    assert bridge.policy.evictor.output_simulator is bridge.policy.hit_tracker
    assert_policy_census(manager,bridge)


@pytest.mark.parametrize("region",["agent","request"])
def test_one_category_endpoint_dynamic_mask_degenerates_to_global_unicache(api,region):
    trajectories = []
    for mode in ("unicache","dynamic"):
        manager,bridge = create(api,num_blocks=9,mode=mode)
        bridge.policy.clock = lambda:1000.
        events = []
        for i in range(12):
            req = request(api,f"{region}-{i}",range(10000+i*100,10032+i*100),region)
            blocks,hit = complete(manager,bridge,req,now=990.+i/10.)
            events.append((hit,[b.block_id for b in blocks.blocks[0]],
                [b.block_id for b in queue_blocks(manager.block_pool)],dict(bridge.policy.evictor.alpha_balance)))
            assert_policy_census(manager,bridge)
        trajectories.append(events)
        assert bridge.policy.restricted_evictions == 0
    assert trajectories[0] == trajectories[1]


@pytest.mark.parametrize("mode",["unicache","dynamic"])
def test_native_reset_success_clears_all_author_and_optional_capacity_state(api,mode):
    manager,bridge = create(api,num_blocks=13,mode=mode)
    req = request(api,"reset-active",range(12000,12048))
    complete(manager,bridge,req,free=False)
    before = bridge.snapshot()
    assert manager.reset_prefix_cache() is False
    assert bridge.snapshot() == before
    manager.free(req)
    bridge.forget_request(req.request_id)
    old_policy = bridge.policy
    assert old_policy.hit_tracker.step_track == 1 and old_policy.evictor.free_table
    assert manager.reset_prefix_cache() is True
    state = bridge.snapshot()
    assert bridge.policy is not old_policy
    assert not bridge.states and not bridge.page_metadata and not bridge.owners
    assert state["unicache"]["author_step"] == state["unicache"]["evictions"] == 0
    assert set(state["unicache"]["alpha_balance"].values()) == {1.}
    assert not any(state["unicache"]["queue_lengths"].values())
    if mode == "dynamic":
        assert state["controller"]["ratios"] == {"agent":.5,"request":.5}
        assert state["controller"]["evidence_records"] == state["history"]["size_entries"] == 0
    else:
        assert state["controller"] is state["history"] is None
    again = request(api,"reset-same-input",range(12000,12048))
    _blocks,hit,_ = manager.get_computed_blocks(again)
    assert hit == 0
    assert_policy_census(manager,bridge)


@pytest.mark.parametrize("production_spans",[False,True])
def test_native_packed_group_metadata_uses_logical_ends_and_releases_swa_pages(api,production_spans):
    manager,bridge = create(api,num_blocks=(513 if production_spans else 65),
                            mode="dynamic",packed=True,production_spans=production_spans)
    length = 512 if production_spans else 192
    chunk = 256 if production_spans else 96
    hash_size = 4 if production_spans else 16
    req = request(api,"packed-unicache-chunks",range(13000,13000+length),hash_size=hash_size)
    cached,_hit,_ = manager.get_computed_blocks(req)
    assert manager.allocate_slots(req,chunk,new_computed_blocks=cached) is not None
    req.num_computed_tokens = chunk
    bridge.publish_unicache_hits([req.request_id])
    bridge.note_scheduled([req.request_id],now=100.)
    assert not bridge.confirm_processed(req,chunk)
    releases = []
    real_free = bridge._originals["free_blocks"]
    def observe_native_release(values, evict_first=False):
        values = tuple(values)
        # Observe the actual release boundary; the very same transaction may
        # immediately reuse these pages, so final free-table size is no oracle.
        releases.extend((block.block_id,deepcopy(bridge.page_metadata[block.block_id]))
                        for block in values if not block.is_null)
        return real_free(values, evict_first=evict_first)
    bridge._originals["free_blocks"] = observe_native_release
    assert manager.allocate_slots(req,length-chunk) is not None
    # Sliding groups null out already-used slots before native free_blocks.
    # Their cached metadata must still be marked with the old schedule time.
    assert releases
    assert all(record.last_accessed == 100. for _bid,record in releases)
    assert all(record.task_type == "multi_turn_agentic" for _bid,record in releases)
    assert all(record.num_hashed_tokens <= chunk for _bid,record in releases)
    req.num_computed_tokens = length
    bridge.publish_unicache_hits([req.request_id])
    bridge.note_scheduled([req.request_id],now=110.)
    assert bridge.confirm_processed(req,length)
    for group_id,native_manager in enumerate(manager.coordinator.single_type_managers):
        for index,block in enumerate(native_manager.req_to_blocks[req.request_id]):
            if block.is_null: continue
            record = bridge.page_metadata[block.block_id]
            assert record.group_id == group_id
            expected = block.block_hash_num_tokens or (index+1)*native_manager.block_size
            assert record.num_hashed_tokens == expected
    manager.free(req)
    bridge.forget_request(req.request_id)
    assert_policy_census(manager,bridge)
    assert bridge.snapshot()["unicache"]["author_step"] == 1


@pytest.mark.parametrize("mode",["unicache","dynamic"])
def test_real_native_max_one_output_and_abort_preserve_author_and_history_lifecycles(api,mode):
    manager,bridge = create(api,num_blocks=17,mode=mode)
    req = request(api,"native-finish-first",range(15000,15032),max_tokens=1)
    cached,_hit,_ = manager.get_computed_blocks(req)
    assert manager.allocate_slots(req,32,new_computed_blocks=cached) is not None
    scheduler = scheduler_shell(api,manager,bridge,[req])
    frame = scheduled_frame(scheduler,{req.request_id:32})
    bridge.publish_unicache_hits(frame.num_scheduled_tokens)
    bridge.note_scheduled(frame.num_scheduled_tokens,now=100.)
    returned_frame(scheduler,frame,{req.request_id:[908]})
    assert req.is_finished() and req.request_id not in bridge.states
    assert bridge.counters["committed_prefills"] == 1
    assert all(r.last_accessed == 100. for r in bridge.policy.evictor.free_table.values())
    aborted = request(api,"native-unconfirmed-abort",range(16000,16064))
    cached,_hit,_ = manager.get_computed_blocks(aborted)
    assert manager.allocate_slots(aborted,16,new_computed_blocks=cached) is not None
    scheduler = scheduler_shell(api,manager,bridge,[aborted])
    frame = scheduled_frame(scheduler,{aborted.request_id:16})
    bridge.publish_unicache_hits(frame.num_scheduled_tokens)
    bridge.note_scheduled(frame.num_scheduled_tokens,now=120.)
    scheduler.finish_requests(aborted.request_id,api.RequestStatus.FINISHED_ABORTED)
    returned_frame(scheduler,frame,{aborted.request_id:[909]})
    assert bridge.counters["committed_prefills"] == 1
    assert bridge.policy.hit_tracker.step_track == 2  # Author admission stats count both.
    if bridge.history is not None: assert bridge.history.snapshot()["size_entries"] == 2
    assert_policy_census(manager,bridge)


@pytest.mark.parametrize("mode",["unicache","dynamic"])
def test_native_deepseek_unhashed_partial_page_never_becomes_unicache_candidate(api,mode):
    # The real hybrid coordinator requires a common 256-token boundary. A
    # shorter prompt is fully processed but produces no resident APC hash.
    # Do not manufacture a partial hash entry just to exercise a scorer offset.
    manager,bridge = create(api,num_blocks=257,mode=mode,packed=True,production_spans=True)
    req = request(api,"partial-244-not-256",range(17000,17244),hash_size=4)
    pages,_hit = allocate_prefill(manager,req)
    full_page = pages.blocks[0][0]
    assert manager.coordinator.single_type_managers[0].block_size == 256
    assert full_page.block_hash_num_tokens is None and full_page.block_hash is None
    bridge.publish_unicache_hits([req.request_id])
    bridge.note_scheduled([req.request_id],now=200.)
    bridge.confirm_processed(req,244)
    manager.free(req)
    bridge.forget_request(req.request_id)
    assert full_page.block_id not in bridge.policy.evictor.free_table
    assert full_page.block_id not in bridge.page_metadata
    assert_policy_census(manager,bridge)


@pytest.mark.parametrize("mode",["unicache","dynamic"])
def test_native_deepseek_packed_cached_pressure_preserves_global_pool_census(api,mode):
    manager,bridge = create(api,num_blocks=193,mode=mode,packed=True,production_spans=True)
    bridge.policy.clock = lambda:1000.
    for index in range(16):
        region = "agent" if index%2 else "request"
        req = request(api,f"packed-pressure-{index}",
            range(20000+index*1000,20512+index*1000),region,hash_size=4)
        cached,_hit,_ = manager.get_computed_blocks(req)
        assert manager.allocate_slots(req,256,new_computed_blocks=cached) is not None
        req.num_computed_tokens = 256
        bridge.publish_unicache_hits([req.request_id])
        bridge.note_scheduled([req.request_id],now=900.+index)
        assert not bridge.confirm_processed(req,256)
        assert manager.allocate_slots(req,256) is not None
        req.num_computed_tokens = 512
        bridge.publish_unicache_hits([req.request_id])
        bridge.note_scheduled([req.request_id],now=900.+index+.5)
        assert bridge.confirm_processed(req,512)
        manager.free(req)
        bridge.forget_request(req.request_id)
        assert_policy_census(manager,bridge)
    assert bridge.policy.evictions > 0
    assert bridge.policy.hit_tracker.step_track == 16
    assert not any(bridge.snapshot()["physical"]["active_by_region"].values())


def test_native_batch_feedback_waits_for_final_schedule_and_preserves_its_order(api):
    manager,bridge = create(api,num_blocks=17)
    requests = [request(api,f"batch-{index}",range(30000+index*100,30032+index*100))
                for index in range(3)]
    for req in requests:
        cached,_hit,_ = manager.get_computed_blocks(req)
        assert manager.allocate_slots(req,16,new_computed_blocks=cached) is not None
        assert bridge.policy.hit_tracker.step_track == 0
        assert not bridge.states[req.request_id].unicache_hit_recorded
    # Native scheduling may drop an admitted request and reorder the batch.
    scheduled = [requests[1].request_id,requests[0].request_id]
    bridge.publish_unicache_hits(scheduled)
    tracker = bridge.policy.hit_tracker
    assert tracker.step_track == 2
    assert list(tracker.request_id_2_hit_count_map) == scheduled
    assert not bridge.states[requests[2].request_id].unicache_hit_recorded
    assert not bridge._pending_unicache_hits
    # Publishing again cannot count a request twice or resurrect the dropped one.
    bridge.publish_unicache_hits([req.request_id for req in requests])
    assert tracker.step_track == 2
    assert list(tracker.request_id_2_hit_count_map) == scheduled
    for req in requests:
        manager.free(req)
        bridge.forget_request(req.request_id)
    assert_policy_census(manager,bridge)
