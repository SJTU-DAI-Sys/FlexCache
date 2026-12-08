#!/usr/bin/env python3
"""Freeze an explicit recurring-native-window cache-partition mechanism microbenchmark.
No body, token vector or classifier value is changed. Repetitions are disclosed in
new transport IDs and replay_instance metadata; no independent-sample claim is made.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import argparse
import array, gzip, hashlib, importlib.util, json, sys

sys.dont_write_bytecode = True
from source_inputs import audited_inputs

BENCHMARKS = Path(__file__).resolve().parents[1]
CANDIDATE = 'alternating_hotsets_2880'
GENERATION_TOKENS = 16
PHASE_N = 720
RATE = 3.0


def read(p): return json.loads(Path(p).read_text())
def rows(p):
    with (gzip.open(p, 'rt') if str(p).endswith('.gz') else Path(p).open()) as f:
        return [json.loads(l) for l in f if l.strip()]
def serial(v): return json.dumps(v, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def artifact(p):
    p=Path(p).resolve(strict=True)
    return dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: f.write(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def windows(data,region):
    out={}
    for r in data:
        if r['region']==region: out.setdefault(r['session_id'],[]).append(r)
    return out

def exact_subset(items,target):
    dp={0:[]}
    for i,(_,w) in enumerate(items):
        for n,inds in list(dp.items()):
            if n+len(w)<=target and n+len(w) not in dp: dp[n+len(w)]=inds+[i]
    assert target in dp, target
    return [items[i] for i in dp[target]]

def stats(w):
    vals=[r['expected_prompt_tokens'] for r in w]
    return dict(requests=len(w),minimum=min(vals),maximum=max(vals),mean=sum(vals)/len(vals))

def round_robin(ws):
    return [w[i] for i in range(max(map(len,ws))) for w in ws if i<len(w)]

def merge(a,b):
    i=j=0;out=[]
    while i<len(a) or j<len(b):
        if i<len(a) and (j==len(b) or i*len(b)<=j*len(a)):
            out.append(a[i]);i+=1
        else: out.append(b[j]);j+=1
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-receipt", required=True, type=Path)
    parser.add_argument("--ordinary-receipt", required=True, type=Path)
    parser.add_argument("--agent-input", required=True, type=Path, help="Directory with requests.jsonl, native_token_ids.jsonl.gz and classifications.json")
    parser.add_argument("--ordinary-input", required=True, type=Path, help="Directory with the same three files for ordinary traffic")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    ROOT = args.output.resolve()
    AGENT_RECEIPT = args.agent_receipt.resolve(strict=True)
    ORD_RECEIPT = args.ordinary_receipt.resolve(strict=True)
    AGENT_INPUT = args.agent_input.resolve(strict=True)
    ORD_INPUT = args.ordinary_input.resolve(strict=True)

    if (ROOT/'design.json').exists(): raise FileExistsError('frozen design exists')
    inputs = {'agent': audited_inputs(AGENT_RECEIPT, AGENT_INPUT, need_checks=True),
              'request': audited_inputs(ORD_RECEIPT, ORD_INPUT, need_checks=True)}
    source = {r: {x['request_id']: x for x in rows(paths['trace'])} for r, paths in inputs.items()}
    source_tokens = {r: {x['request_id']: array.array('I', x['token_ids']) for x in rows(paths['native_token_ids'])} for r, paths in inputs.items()}
    source_cls = {r: read(paths['classifications'])['classifications'] for r, paths in inputs.items()}
    source_checks = {r: {x['request_id']: x for x in rows(paths['checks'])} for r, paths in inputs.items()}
    ag=windows(source['agent'].values(),'agent'); ow=windows(source['request'].values(),'request')
    # Hot Agent: shortest maximum prompt among audited full six-or-more-turn windows
    # whose length divides576, so one complete native trajectory can recur exactly.
    eligible=[(sid,w) for sid,w in ag.items() if len(w)>=6 and 576%len(w)==0 and max(r['expected_prompt_tokens'] for r in w)<=32752]
    hot_ag_sid,hot_ag=min(eligible,key=lambda x:(max(r['expected_prompt_tokens'] for r in x[1]),x[0]))
    assert len(hot_ag)==6 and max(r['expected_prompt_tokens'] for r in hot_ag)<10000
    # Cold Agent: whole6..24-turn windows ordered by descending maximum prompt length.
    # DP only meets144; no measured outcome is used for selection.
    ag_candidates=sorted([(sid,w) for sid,w in ag.items() if sid!=hot_ag_sid and 6<=len(w)<=24 and max(r['expected_prompt_tokens'] for r in w)<=32752],key=lambda x:(-max(r['expected_prompt_tokens'] for r in x[1]),x[0]))
    cold_ag=exact_subset(ag_candidates,144)
    wild=[(sid,w) for sid,w in ow.items() if w[0]['source_family']=='wildchat' and len(w)==6]
    assert len(wild)==61
    # Smallest native prompt maxima form a compact two-window ordinary hotset.
    wild.sort(key=lambda x:(max(r['expected_prompt_tokens'] for r in x[1]),x[0]))
    hot_ord=wild[:2]
    # Largest native prompt maxima outsidehotset give24-window cold pressure.
    cold_ord=sorted(wild[2:],key=lambda x:(-max(r['expected_prompt_tokens'] for r in x[1]),x[0]))[:24]
    assert len(cold_ord)==24
    source_map={}; all_output=[]; all_cls={}; token_records=[]; session_records=[]; instance_count=Counter();phase_records=[]
    def instantiate(region,sid,window,phase,role):
        instance_count[(region,sid)]+=1;instance=instance_count[(region,sid)]
        short=hashlib.sha256(sid.encode()).hexdigest()[:16]
        new_sid=f'osc_p{phase:02d}_{region}_{short}_i{instance:03d}'
        result=[];previous=None
        for turn,row in enumerate(window):
            old_id=row['request_id'];new_id=f'{new_sid}:{turn:04d}'
            out=dict(row,request_id=new_id,session_id=new_sid,turn=turn,predecessor_request_id=previous,
                     mechanism_source_request_id=old_id,mechanism_source_session_id=sid,
                     replay_instance=instance,mechanism_phase_index=phase,mechanism_role=role)
            previous=new_id
            cls=source_cls[region][old_id];tokens=source_tokens[region][old_id];check=source_checks[region][old_id]
            assert cls['classification']['region']==region and cls['classification']['label_source']=='classifier'
            assert check['token_vector_exact'] and check['label_exact'] and check['eight_features_exact'] and check['probability_exact']
            assert cls['wire_body_sha256']==row['wire_body_sha256']==check['wire_body_sha256']
            assert cls['source_body_sha256']==row['source_body_sha256']
            assert cls['rendered_token_ids_sha256']==row['rendered_token_ids_sha256']==check['native_token_ids_sha256']
            assert cls['prompt_tokens']==row['expected_prompt_tokens']==len(tokens)
            all_cls[new_id]=cls
            source_map[new_id]=dict(source_region=region,source_request_id=old_id,source_session_id=sid,
                                   replay_instance=instance,phase=phase,role=role,
                                   source_receipt=artifact(AGENT_RECEIPT if region=='agent' else ORD_RECEIPT))
            token_records.append(dict(request_id=new_id,token_ids=list(tokens)))
            result.append(out)
        session_records.append(dict(session_id=new_sid,source_session_id=sid,replay_instance=instance,
                                    phase=phase,role=role,region=region,request_ids=[r['request_id'] for r in result],source_request_ids=[r['request_id'] for r in window]))
        return result
    for phase in range(4):
        ordinary_hot=(phase%2==0)
        if ordinary_hot:
            ag_windows=[instantiate('agent',sid,w,phase,'cold_round_robin') for sid,w in cold_ag]
            a=round_robin(ag_windows)
            hot_windows=[instantiate('request',sid,w,phase,'hot_contiguous') for _ in range(48) for sid,w in hot_ord]
            o=[r for w in hot_windows for r in w]
        else:
            hot_windows=[instantiate('agent',hot_ag_sid,hot_ag,phase,'hot_contiguous') for _ in range(576//len(hot_ag))]
            a=[r for w in hot_windows for r in w]
            owindows=[instantiate('request',sid,w,phase,'cold_round_robin') for sid,w in cold_ord]
            o=round_robin(owindows)
        assert len(a)==(144 if ordinary_hot else 576) and len(o)==(576 if ordinary_hot else 144)
        mixed=merge(a,o);assert len(mixed)==PHASE_N
        for row in mixed:
            i=len(all_output);row.update(ready_s=i/RATE,schedule_position=i,schedule_phase_index=phase,
                                       source_phase_slot=phase,schedule_phase=('ordinary_hot_agent_cold' if ordinary_hot else 'agent_hot_ordinary_cold'))
            all_output.append(row)
        phase_records.append(dict(index=phase,label=('ordinary_hot_agent_cold' if ordinary_hot else 'agent_hot_ordinary_cold'),
            request_count=720,agent_request_count=len(a),ordinary_request_count=len(o),
            agent_native_prompt_tokens=sum(r['expected_prompt_tokens'] for r in a),
            ordinary_native_prompt_tokens=sum(r['expected_prompt_tokens'] for r in o),
            planned_start_s=phase*PHASE_N/RATE,planned_end_s=(phase+1)*PHASE_N/RATE))
    assert len(all_output)==len(set(r['request_id'] for r in all_output))==2880
    folder=ROOT/'inputs'/CANDIDATE;folder.mkdir(parents=True,exist_ok=False)
    trace=folder/'requests.jsonl'
    with trace.open('x') as f:
        for r in all_output:f.write(serial(r)+'\n')
    tokens=folder/'native_token_ids.jsonl.gz'
    with tokens.open('xb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:
            for r in token_records:f.write((serial(r)+'\n').encode())
    classifications=folder/'classifications.json'
    save(classifications,dict(schema='flexcache.frozen_classifications.v1',provenance=dict(
        method='Exact unchanged per-source-request classifier records remapped to explicit replay instance transport IDs',
        source_receipts={r:artifact(AGENT_RECEIPT if r=='agent' else ORD_RECEIPT) for r in inputs},
        explicit_repeated_native_windows=True,independent_sample_claim=False),classifications=all_cls))
    replay_path=BENCHMARKS / 'replay_http.py'
    spec=importlib.util.spec_from_file_location('oscillation_replay',replay_path);replay=importlib.util.module_from_spec(spec);sys.modules[spec.name]=replay;spec.loader.exec_module(replay)
    parsed,input_hash=replay.load_trace(trace)
    plan=folder/'rps_3/plan.json'
    save(plan,dict(schema=replay.PLAN_SCHEMA,seed=20261115,input_sha256=input_hash,
        context_inventory_sha256=replay.digest(replay.context_inventory(parsed),sorted_keys=True),requests=2880,generation_tokens=16,
        releases=[dict(request_id=r['request_id'],planned_release_s=i/RATE) for i,r in enumerate(all_output)]))
    replay.load_plan(plan,parsed,input_sha256=input_hash)
    selection=folder/'selection.json'
    save(selection,dict(schema='flexkv.explicit_replay_window_selection.v1',candidate=CANDIDATE,source_request_map=source_map,
        windows=session_records,complete_frozen_source_windows=True,independent_request_samples=False,
        hot_agent=dict(session_id=hot_ag_sid,**stats(hot_ag)),hot_ordinary=[dict(session_id=s,**stats(w)) for s,w in hot_ord],
        cold_agent=[dict(session_id=s,**stats(w)) for s,w in cold_ag],cold_ordinary=[dict(session_id=s,**stats(w)) for s,w in cold_ord]))
    arts={k:artifact(p) for k,p in [('trace',trace),('native_token_ids',tokens),('classifications',classifications),('plan',plan),('selection',selection)]}
    unique_src=Counter(region for region,sid in {(v['source_region'],v['source_request_id']) for v in source_map.values()})
    design=dict(schema='flexkv.dynamic_partition_oscillation_design.v1',status='frozen_cpu_only',
        frozen_utc=datetime.now(timezone.utc).isoformat(),constructor=artifact(__file__),candidate=CANDIDATE,
        requests=2880,class_counts=dict(agent=1440,request=1440),rate_req_s=RATE,generation_tokens=16,
        planned_phase_boundaries_s=[240.,480.,720.],phases=phase_records,
        goal='Controlled recurring-business mechanism microbenchmark: observe multiple real target-ratio reversals',
        body_changes=False,manual_ratio_schedule=False,ratio_feedback_forced=False,cache_reset_between_phases=False,
        warmup_counted=False,measurement_cold_start=True,
        source_native_receipts={r:artifact(AGENT_RECEIPT if r=='agent' else ORD_RECEIPT) for r in inputs},
        independent_sample_claim=False,explicit_native_window_recurrence=True,
        unique_source_requests=dict(unique_src),unique_replayed_source_windows=len({x['source_session_id'] for x in session_records}),
        hot_agent=dict(session_id=hot_ag_sid,**stats(hot_ag)),hot_ordinary=[dict(session_id=s,**stats(w)) for s,w in hot_ord],
        cold_agent=[dict(session_id=s,**stats(w)) for s,w in cold_ag],cold_ordinary=[dict(session_id=s,**stats(w)) for s,w in cold_ord],
        scheduling='Each720-request phase stable144:576 rationalclassmerge; lowshare class=allcompletecoldwindows roundrobin; highshareclass=smallhotsetcompletewindowscontiguousrecurrence; phases3/4explicitlyreplaybusinessofphases1/2.',
        runtime_geometry_pending=True,
        input_maximum_prompt_tokens=max(r['expected_prompt_tokens'] for r in all_output),
        input_minimum_max_model_len=max(r['expected_prompt_tokens'] for r in all_output)+16,
        controller_constants=dict(initial_ratios=dict(agent=.5,request=.5),minimum_ratios=dict(agent=.2,request=.2),max_transfer=.1),
        controller=dict(mode='efficiency_partition',capacity_feedback='confirmed_efficiency',capacity_adjustment_enabled=True,idle_lending=True),
        nonrepresentative_mechanism_microbenchmark=True,
        limitations=['Explicit repeated source windows are recurring access patterns, not independent samples or a real-world frequency estimate.',
                    'RuntimeKVcapacity,prefillchunks,andmaxinflightmustbefrozenbytherunnerafterhybridlayoutCPUvalidation; inputdoesnotdeclarethemeasuredcapacity.',
                    'ActualcapacitymustbevalidatedbyvLLM startup; no assumedratio/SLOoutcomeisreported.',
                    'No imposedquotaschedule, resultinterpolation, or phaseresets; alltargetratioscome fromactualcontroller events.'],
        input_artifacts=arts,gpu_started=False)
    save(ROOT/'design.json',design)
    save(ROOT/'build_receipt.json',dict(schema='flexkv.dynamic_partition_oscillation_build.v1',status='constructed_pending_audit',
        design=artifact(ROOT/'design.json'),candidate=CANDIDATE,requests=2880,class_counts=dict(agent=1440,request=1440),artifacts=arts,gpu_started=False))
    # Full source equality / predecessor / scheduling / token hashes audit.
    byid={r['request_id']:r for r in all_output};seen=set();source_native_hashes={}
    for row in all_output:
        rid=row['request_id'];m=source_map[rid];old=source[m['source_region']][m['source_request_id']]
        assert row['body']==old['body']
        assert all(row[k]==old[k] for k in ('wire_body_sha256','source_body_sha256','rendered_token_ids_sha256','expected_prompt_tokens'))
        assert all_cls[rid]==source_cls[m['source_region']][m['source_request_id']]
        pred=row['predecessor_request_id']
        if pred:assert pred in seen and byid[pred]['session_id']==row['session_id'] and byid[pred]['turn']==row['turn']-1
        assert row['expected_prompt_tokens']+GENERATION_TOKENS<=32768
        seen.add(rid)
    for r in token_records:
        rid=r['request_id'];m=source_map[rid];old=source_tokens[m['source_region']][m['source_request_id']]
        assert r['token_ids']==list(old)
        expected_hash=byid[rid]['rendered_token_ids_sha256']
        assert hashlib.sha256(serial(r['token_ids']).encode()).hexdigest()==expected_hash
    check=dict(schema='flexkv.dynamic_partition_oscillation_input_audit.v1',status='passed',requests=2880,
        class_counts=dict(agent=1440,request=1440),candidate=CANDIDATE,all_native_vectors_exact=True,all_bodies_unchanged=True,
        all_classifier_records_exact=True,source_single_turn_agent_count=0,no_hermes_or_toolace=True,
        complete_source_windows=True,replay_instances_explicit=True,independent_sample_claim=False,
        no_duplicate_transport_ids=True,no_context_cropping=True,predecessor_order_valid=True,release_i_over_3=True,
        max_prompt_tokens=max(r['expected_prompt_tokens'] for r in all_output),generation_tokens=16,max_model_len_satisfied=True,
        source_labels='actual audited three-layer MLP classifications; no explicit labels',source_native_receipts=design['source_native_receipts'],
        design=artifact(ROOT/'design.json'),build_receipt=artifact(ROOT/'build_receipt.json'),artifacts=arts,gpu_started=False)
    save(ROOT/'audit/input_audit.json',check)
    print(serial(dict(status='constructed_and_audited',candidate=CANDIDATE,requests=2880,class_counts=check['class_counts'],
        maximum_prompt_tokens=check['max_prompt_tokens'],unique_source_requests=dict(unique_src),hot_agent=design['hot_agent'],phases=phase_records)))

if __name__=='__main__':main()
