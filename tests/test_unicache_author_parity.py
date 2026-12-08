"""Compare the actual port with unmodified pinned author code, not new formulas."""
from __future__ import annotations

import ast
from copy import deepcopy
import math
from pathlib import Path
import random

import pytest

from unicache_author_reference import Oracle, metadata_record, named, source_tree


class Clock:
    def __init__(self,value=1000.): self.value = value
    def __call__(self): return self.value


def pair():
    from flexkv_vllm.unicache import UniCachePolicy
    clock = Clock()
    return clock,Oracle(clock),UniCachePolicy(clock=clock)


def compare_stats(oracle,port):
    left,right = oracle.stats,port.hit_tracker
    for name in ("global_hit_tokens_num","global_tokens","step_track",
                 "request_id_2_hit_count_map","request_id_2_hit_rate_map"):
        assert getattr(left,name) == getattr(right,name)
    assert {q:list(v) for q,v in left.tracked_hit_stats.items()} == {
        q:list(v) for q,v in right.tracked_hit_stats.items()}


def compare_policy(oracle,port):
    left,right = oracle.policy,port.evictor
    assert set(left.free_table) == set(right.free_table)
    for bid in left.free_table:
        assert metadata_record(left.free_table[bid]) == metadata_record(right.free_table[bid])
    assert left.alpha_balance == right.alpha_balance
    assert left._last_alpha_update_step == right._last_alpha_update_step
    assert left.max_num_first_offset == right.max_num_first_offset
    for q in left.priority_queue:
        # The author updates alpha after popping one candidate per queue.
        # Comparing final heap contents also detects accidental stale cleanup.
        assert sorted(left.priority_queue[q]) == sorted(right.priority_queue[q]+port.retained[q])


def test_runtime_author_policy_and_hit_method_asts_are_exact_copies():
    import flexkv_vllm.unicache as module
    actual = ast.parse(Path(module.__file__).read_text())
    expected = source_tree("vllm/core/evictor.py")
    names = {"_cached_lognorm_params","_cached_lognorm_cdf","TASK_CONFIG",
             "_INV_HALF_LIFE","_PRECOMPUTED_DECAY","SimpleHYBRIDlockMetaData","SimpleHYBRIDEvictor"}
    for name in names:
        ref = next(n for n in expected.body if named(n) == name)
        got = next(n for n in actual.body if named(n) == name)
        assert ast.dump(got,include_attributes=False) == ast.dump(ref,include_attributes=False),name
    ref_host = next(n for n in source_tree("vllm/simulator/output_simulator.py").body if named(n) == "OutputSimulator")
    got_host = next(n for n in actual.body if named(n) == "AuthorHitTracker")
    for name in ("update_hit_rates","parser_conv_key"):
        ref = deepcopy(next(n for n in ref_host.body if named(n) == name))
        got = deepcopy(next(n for n in got_host.body if named(n) == name))
        # Moving an enclosing class changes indentation inside its literal
        # docstring only. Exclude documentation, retaining every executable AST.
        for node in (ref,got):
            if ast.get_docstring(node) is not None:
                node.body.pop(0)
        assert ast.dump(got,include_attributes=False) == ast.dump(ref,include_attributes=False),name


def test_author_hit_feedback_repeats_inactive_decay_and_bounded_deques_exactly():
    clock,oracle,port = pair()
    tasks = list(oracle.TaskType)
    tasks.remove(oracle.TaskType.DEFAULT)
    for index in range(1107):
        task = tasks[index%len(tasks)] if index<107 else oracle.TaskType.MULTI_TURN_AGENTIC
        hit = (index*37)%513
        oracle.record_hit(str(index),task,hit,1024)
        port.record_hit(str(index),task,hit,1024)
    # Same request may be observed on another chunk/resumption, only once counts.
    oracle.record_hit("1106",oracle.TaskType.MULTI_TURN_TEXT,0,1024)
    port.record_hit("1106",oracle.TaskType.MULTI_TURN_TEXT,0,1024)
    compare_stats(oracle,port)
    assert len(port.hit_tracker.tracked_hit_stats["agentic"]) == 500
    assert port.hit_tracker.step_track == 1107


@pytest.mark.parametrize("elapsed",[0.,.9,1.,6.,30.,118.,1000.,25000.])
def test_unrestricted_victims_alpha_and_stale_heaps_match_official_at_actual_seconds(elapsed):
    clock,oracle,port = pair()
    T = oracle.TaskType
    tasks = [T.MULTI_TURN_TEXT,T.MULTI_TURN_AGENTIC,T.SINGLE_TURN,
             T.MULTI_TURN_FILE,T.MULTI_TURN_SEARCH,T.MULTI_TURN_IMAGE,T.SINGLE_TURN_RANDOM]
    for i in range(30):
        task = tasks[i%len(tasks)]
        args = (i,10000+i,(1+i%8)*256,clock.value-elapsed-i%3,1+i%4,task,i%2==0)
        oracle.policy.add(*args)
        port.add(*args)
    # Remove and reuse physical IDs. Old heap entries must remain equally stale.
    for i in (0,5,11):
        oracle.policy.remove(i)
        port.remove(i)
        args = (i,20000+i,512,clock.value-elapsed-2.5,3,T.MULTI_TURN_AGENTIC,False)
        oracle.policy.add(*args)
        port.add(*args)
    for i in range(40):
        task = tasks[i%len(tasks)]
        oracle.record_hit(str(i),task,i*16,1024)
        port.record_hit(str(i),task,i*16,1024)
    compare_stats(oracle,port)
    compare_policy(oracle,port)
    while oracle.policy.free_table:
        assert oracle.policy.evict() == port.evict()
        compare_policy(oracle,port)


def test_author_metadata_update_heap_behavior_is_preserved_without_unsolicited_repair():
    clock,oracle,port = pair()
    T = oracle.TaskType
    for i in range(4):
        args = (i,100+i,256*(i+1),clock.value-10.,1,T.MULTI_TURN_TEXT,False)
        oracle.policy.add(*args)
        port.add(*args)
    oracle.policy.update(0,clock.value,T.MULTI_TURN_AGENTIC,False)
    port.update(0,clock.value,T.MULTI_TURN_AGENTIC,False)
    compare_policy(oracle,port)
    for i in range(3):
        assert oracle.policy.evict() == port.evict()
    # Upstream update changes metadata without reinserting into a new heap.
    # Preserve its explicit error when no remaining valid heap entry exists.
    with pytest.raises(ValueError): oracle.policy.evict()
    with pytest.raises(ValueError): port.evict()


def test_type_time_model_is_not_silently_rescaled_or_replaced_by_lru():
    clock,oracle,port = pair()
    T = oracle.TaskType
    # Same age and offset: short-return Agent evidence expires sooner under
    # the author's parameters than text, unlike an undifferentiated LRU tie.
    oracle.policy.add(1,101,256,clock.value-30.,1,T.MULTI_TURN_AGENTIC,False)
    oracle.policy.add(2,102,256,clock.value-30.,1,T.MULTI_TURN_TEXT,False)
    port.add(1,101,256,clock.value-30.,1,T.MULTI_TURN_AGENTIC,False)
    port.add(2,102,256,clock.value-30.,1,T.MULTI_TURN_TEXT,False)
    a = oracle.policy.free_table[1].calculate_priority(2048,oracle.policy.alpha_balance)
    b = oracle.policy.free_table[2].calculate_priority(2048,oracle.policy.alpha_balance)
    assert a < b
    assert oracle.policy.evict() == port.evict() == (1,101)


def test_single_decode_and_single_random_preserve_author_evict_first_precedence():
    clock,oracle,port = pair()
    T = oracle.TaskType
    entries = [(1,101,256,clock.value,1,T.MULTI_TURN_AGENTIC,False),
               (2,102,512,clock.value,1,T.SINGLE_TURN,True),
               (3,103,768,clock.value,1,T.SINGLE_TURN_RANDOM,False)]
    for args in entries:
        oracle.policy.add(*args)
        port.add(*args)
    assert oracle.policy.evict() == port.evict() == (3,103)
    assert oracle.policy.evict() == port.evict() == (2,102)
    assert oracle.policy.evict() == port.evict() == (1,101)


def test_mask_preserves_global_queue_occupancy_alpha_and_protected_metadata():
    clock,oracle,port = pair()
    T = oracle.TaskType
    for i in range(12):
        task = T.MULTI_TURN_AGENTIC if i<9 else T.MULTI_TURN_TEXT
        args = (i,500+i,256*(i+1),clock.value-20.-i,1,task,False)
        oracle.policy.add(*args)
        port.add(*args)
    for i in range(10):
        task = T.MULTI_TURN_AGENTIC if i<5 else T.MULTI_TURN_TEXT
        oracle.record_hit(str(i),task,512 if i<5 else 256,1024)
        port.record_hit(str(i),task,512 if i<5 else 256,1024)
    protected_before = metadata_record(port.evictor.free_table[8])
    # Allowed-only heads: A index7 and text index11. Both original queues
    # contain protected pages. Reference alpha sees full original queue length
    # minus the one head popped per category, exactly as author _naive_evict.
    reference = deepcopy(oracle.policy)
    original_lengths = {q:len(v) for q,v in reference.priority_queue.items()}
    reference.priority_queue = {q:[entry for entry in entries if entry[-2] in {7,11}]
                               for q,entries in reference.priority_queue.items()}
    import heapq
    for entries in reference.priority_queue.values(): heapq.heapify(entries)
    native_alpha = reference.update_alpha_balance
    def reference_alpha():
        queues = reference.priority_queue
        popped = {"agentic","text"}
        class Length:
            def __init__(self,n): self.n=n
            def __len__(self): return self.n
        reference.priority_queue = {q:Length(n-(q in popped)) for q,n in original_lengths.items()}
        try: native_alpha()
        finally: reference.priority_queue = queues
    reference.update_alpha_balance = reference_alpha
    expected = reference.evict()
    actual = port.evict(allowed_ids={7,11})
    assert actual == expected and actual[0] in {7,11}
    assert port.evictor.alpha_balance == reference.alpha_balance
    assert port.evictor._last_alpha_update_step == reference._last_alpha_update_step == 10
    assert metadata_record(port.evictor.free_table[8]) == protected_before
    assert len(port.evictor.free_table) == 11
    # Removing the mask must restore protected valid entries, not lose pages.
    remaining = set(port.evictor.free_table)
    victims = [port.evict()[0] for _ in range(len(remaining))]
    assert set(victims) == remaining and len(victims) == len(set(victims))
    assert not port.evictor.free_table and not any(port.retained.values())


@pytest.mark.parametrize("variable",["SimpleHYBRID_Disable_HIT_EFFICIENCY","SimpleHYBRID_Disable_Single_Time_Decay"])
def test_official_baseline_rejects_author_ablation_environment_flags(monkeypatch,variable):
    from flexkv_vllm.unicache import UniCachePolicy
    monkeypatch.setenv(variable,"1")
    with pytest.raises(ValueError): UniCachePolicy()
