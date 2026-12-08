"""Check observational LRU against untouched native V1 and exact causal logs."""
from collections import Counter
import json

import pytest

from native_support import (native_api, make_manager, make_request, allocate_prefill,
    queue_blocks, assert_native_conservation, packed_deepseek_geometry)


def classified(api, rid, tokens, region, *, hash_size=16):
    from flexkv_vllm.request_metadata import metadata_to_extra_args, prepare_metadata
    args = metadata_to_extra_args(prepare_metadata(label=region))
    args.update(flexkv_client_request_id="client-"+rid,
        flexkv_unicache_type="multi_turn_agentic" if region == "agent" else "multi_turn_text")
    return make_request(api,rid,tokens,hash_block_size=hash_size,metadata=args)


@pytest.mark.parametrize("packed",[False,True])
def test_observed_lru_retains_unmodified_native_hits_allocation_and_free_order(tmp_path, packed):
    from flexkv_vllm.scheduler import NativeCacheBridge
    from flexkv_vllm.config import FlexKVConfig
    api = native_api()
    managers = [(packed_deepseek_geometry(api,num_blocks=257,production_spans=True)[0]
                 if packed else make_manager(api,num_blocks=17)) for _ in range(2)]
    bridge = NativeCacheBridge(managers[1],FlexKVConfig(mode="lru",observe_lru=True,
        history_enabled=False,audit_path=str(tmp_path/"cache.jsonl")))
    observations=[]
    for side,manager in enumerate(managers):
        steps=[]
        # Native cache is pressured; some later prompts have identical prefixes.
        for i,base in enumerate([0,1000,2000,3000,0,4000,1000,5000,6000,7000]):
            region="request" if i%3==0 else "agent"
            tokens=list(range(base,base+(512 if packed else 64)))
            request=classified(api,f"request-{i}",tokens,region,hash_size=4 if packed else 16)
            blocks,hit=allocate_prefill(manager,request)
            if side:
                bridge.publish_unicache_hits([request.request_id])
                bridge.note_scheduled([request.request_id],now=1000.+i)
                bridge.confirm_processed(request,len(tokens))
            steps.append((hit,blocks.get_block_ids()))
            manager.free(request)
            if side:
                bridge.forget_request(request.request_id)
                snap=bridge.snapshot(verify=True)
                assert snap["controller"] is None and snap["history"] is None and snap["unicache"] is None
                assert sum(row["pages"] for row in snap["physical"]["used_by_group_region"]) == snap["physical"]["occupied_blocks"]
            assert_native_conservation(manager)
            steps.append([b.block_id for b in queue_blocks(manager.block_pool)])
        observations.append(steps)
    assert observations[0]==observations[1]
    bridge.close()
    events=[json.loads(line) for line in (tmp_path/"cache.jsonl").read_text().splitlines()]
    allocations=[e for e in events if e["event"]=="allocation"]
    assert sum(e["reclaimed_cached_pages"] for e in allocations)>0
    for e in allocations:
        assert e["client_request_id"] == "client-"+e["request_id"]
        assert e["incoming_group"] is not None
        assert sum(row["pages"] for row in e["reclaimed"]) == e["reclaimed_cached_pages"]
        assert isinstance(e["wall_time_s"],float)
    # Only actual new allocations carry victim records; native free/touch do not.
    assert not any(e["event"]=="reclaim" for e in events)
    assert len([e for e in events if e["event"]=="lookup"])==10
    assert len([e for e in events if e["event"]=="admission"])==10


def test_admission_retry_logs_latest_lookup_but_preserves_author_once_only_hit(tmp_path):
    from flexkv_vllm.scheduler import NativeCacheBridge
    from flexkv_vllm.config import FlexKVConfig
    api=native_api()
    manager=make_manager(api,num_blocks=9)
    bridge=NativeCacheBridge(manager,FlexKVConfig(mode="unicache",eviction_policy="unicache",
        history_enabled=False,audit_path=str(tmp_path/"cache.jsonl")))
    req=classified(api,"repeat-lookups",range(1000,1064),"agent")
    manager.get_computed_blocks(req)
    allocate_prefill(manager,req)
    bridge.publish_unicache_hits([req.request_id])
    bridge.note_scheduled([req.request_id],now=1000.)
    bridge.confirm_processed(req,64)
    manager.free(req)
    bridge.forget_request(req.request_id)
    assert bridge.policy.hit_tracker.step_track==1
    bridge.close()
    events=[json.loads(line) for line in (tmp_path/"cache.jsonl").read_text().splitlines()]
    lookup=[e for e in events if e["event"]=="lookup"]
    assert [e["lookup_ordinal"] for e in lookup]==[1,2]
    assert len([e for e in events if e["event"]=="first_lookup"])==1
    assert len([e for e in events if e["event"]=="admission"])==1
