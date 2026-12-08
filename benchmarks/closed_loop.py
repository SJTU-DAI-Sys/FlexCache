"""Closed-loop capacity replay: fixed HTTP slots, one request per session."""
from __future__ import annotations

import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time


async def replay_closed(records, *, http, output, base_url, model, policy,
                        max_inflight=16, timeout_s=1800, drain_timeout_s=7200,
                        headers=None, input_sha256=None, frozen_protocol_sha256=None,
                        input_manifest_sha256=None, input_manifest_verified=False,
                        plan=None, request_worker=None):
    http.endpoint(base_url)
    if (type(max_inflight) is not int or max_inflight < 1 or policy not in http.POLICIES
            or not http.finite_nonnegative(timeout_s) or timeout_s <= 0
            or not http.finite_nonnegative(drain_timeout_s) or drain_timeout_s <= 0):
        raise http.ReplayInputError("Invalid closed-loop policy, slots, or timeout")
    if plan is None or plan.input_sha256 != input_sha256 or set(plan.release_s) != {r.request_id for r in records}:
        raise http.ReplayInputError("Closed-loop ordering plan must bind every frozen request")
    phases = sorted({r.schedule_phase_index for r in records if r.schedule_phase_index is not None})
    if (not phases or any(r.schedule_phase_index is None for r in records)
            or phases != list(range(len(phases)))):
        raise http.ReplayInputError("Phase-gated replay requires contiguous phase indices on every request")
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    payloads = {r.request_id: http.prepare_payload(r, model=model) for r in records}
    pending = sorted(records, key=lambda r: (r.schedule_phase_index, plan.release_s[r.request_id], r.ordinal))
    origin = time.monotonic()
    origin_wall = time.time()
    started = http.utc()
    protocol = dict(schema=http.SCHEMA, created_utc=started, input_sha256=input_sha256,
        origin_monotonic_s=origin, origin_wall_time_s=origin_wall,
        origin_clock_pair_uncertainty_s=time.monotonic()-origin,
        frozen_protocol_sha256=frozen_protocol_sha256, input_manifest_sha256=input_manifest_sha256,
        input_manifest_verified=input_manifest_verified,
        replay_source_sha256=hashlib.sha256(Path(http.__file__).read_bytes()).hexdigest(),
        closed_loop_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        requests=len(records), sessions=len({r.session_id for r in records}),
        model=model if model == "flexkv-benchmark" else "<model>",
        replay_mode="phase_gated_closed_loop", plan_sha256=plan.sha256, plan_seed=plan.seed,
        source_plan_role="nominal ordering and provenance only; no external arrival clock",
        base_url="<endpoint>", policy=policy, max_inflight=max_inflight, max_inflight_per_session=1,
        timeout_s=timeout_s, drain_timeout_s=drain_timeout_s, drain_deadline_s=drain_timeout_s,
        ready_definition="admission clock after acquiring one of the fixed HTTP slots",
        effective_ready="admission clock; unadmitted records have not arrived",
        ttft="first meaningful output - actual POST send; same endpoint as open-loop replay",
        ready_ttft="first meaningful output - admission clock",
        planned_ttft="not applicable: no external planned arrival clock",
        duration="last terminal completed_s - scheduling origin 0; includes admission, HTTP and drain",
        concurrency="work-conserving fixed global slots; at most one request per session",
        priority="earliest nominal source-plan release, then source ordinal, among eligible requests",
        eligibility="initial turn or complete successful predecessor; no artificial think time",
        session_failure="failed predecessor blocks all dependent turns; other sessions continue",
        unadmitted_backlog="unadmitted records are not arrived requests and have no ready latency",
        connections="one connection and one POST attempt per admitted request; no automatic retries",
        generation="frozen fixed16 body and historical context; generated text does not feed subsequent turns",
        source_labels="class and source remain offline; neutral IDs and visible user turn shared by every method",
        slo_goodput="successful first outputs meeting POST or admission TTFT limit / complete replay wall time",
        interpretation="fixed-concurrency closed-loop capacity/SLO experiment; distinct from external open-loop traffic",
        phase_gate="phase k+1 opens only after every phase k request has completed successfully; no cross-phase admission",
        phase_indices=phases, phase_gate_wait_in_full_wall=True,
        sensitive_fields="no raw body, generated text, HTTP error body or headers saved")
    http.atomic_json(output/"protocol.json", protocol)
    results, active, active_sessions, timing_by_id, live = {}, {}, set(), {}, {}
    executor = ThreadPoolExecutor(max_workers=max_inflight, thread_name_prefix="closed-http")
    worker = request_worker or http.perform_request
    stream = (output/"requests.jsonl").open("x")
    drain_exceeded = False
    admission_count = 0
    current_phase = None
    phase_boundaries = []
    aborted_by_failure = False

    def timing(record, admission=None):
        predecessor = results.get(record.predecessor_request_id)
        return dict(ready_s=admission, static_ready_s=None, effective_ready_s=admission,
            effective_t_ready_s=admission, eligible_observed_s=admission,
            concurrency_acquired_s=admission, admission_s=admission,
            nominal_source_release_s=plan.release_s[record.request_id],
            nominal_plan_ordinal=record.ordinal,
            nominal_source_predecessor_gap_s=record.predecessor_gap_s,
            predecessor_completed_s=predecessor["completed_s"] if predecessor else None,
            predecessor_gap_s=None, planned_release_s=None, planned_ttft_ms=None,
            replay_mode="phase_gated_closed_loop", plan_sha256=plan.sha256,
            schedule_phase_index=record.schedule_phase_index,
            phase_gate_opened_s=(phase_boundaries[-1]["opened_s"] if phase_boundaries
                                 and phase_boundaries[-1]["phase_index"] == record.schedule_phase_index else None),
            schedule_delay_ms=0. if admission is not None else None,
            dependency_wait_ms=None, intentional_gap_wait_ms=0. if admission is not None else None,
            dependency_release_delay_ms=None, concurrency_wait_ms=0. if admission is not None else None,
            scheduler_delay_ms=0. if admission is not None else None,
            release_observed_s=admission)

    def record_result(record, result):
        nonlocal aborted_by_failure
        if record.request_id in results:
            return
        result["planned_release_s"] = result["planned_ttft_ms"] = None
        result["terminal_observed_s"] = time.monotonic()-origin
        results[record.request_id] = result
        if result["status"] != "success":
            aborted_by_failure = True
        stream.write(http.dumps(result)+"\n")
        stream.flush()
        counts = Counter(r["status"] for r in results.values())
        http.atomic_json(output/"progress.json", dict(schema=http.SCHEMA,
            status="running", replay_mode="phase_gated_closed_loop", updated_utc=http.utc(),
            planned_requests=len(records), input_requests=len(records), admitted_requests=admission_count,
            terminal_requests=len(results),
            successful_requests=counts["success"], failed_requests=counts["error"],
            skipped_dependency_requests=counts["skipped_dependency"],
            drain_timeout_requests=counts["drain_timeout"], inflight=len(active),
            unadmitted_requests=len(pending), replay_elapsed_s=time.monotonic()-origin))

    async def one(record, admission, sequence):
        values = timing(record, admission)
        values["admission_sequence"] = sequence
        values["actual_dispatch_ordinal"] = sequence
        timing_by_id[record.request_id] = values
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(executor, lambda: worker(record, payloads[record.request_id],
            base_url=base_url, timeout_s=timeout_s, headers=headers or {}, origin=origin,
            drain_deadline_s=drain_timeout_s, timing=values, live_results=live))

    try:
        while pending or active:
            if time.monotonic()-origin >= drain_timeout_s:
                drain_exceeded = True
                break
            unfinished_phases = [record.schedule_phase_index for record in pending]
            unfinished_phases += [record.schedule_phase_index for record in active.values()]
            next_phase = min(unfinished_phases)
            if next_phase != current_phase:
                if current_phase is not None:
                    prior_rows = [results[r.request_id] for r in records if r.schedule_phase_index == current_phase]
                    if any(row["status"] != "success" for row in prior_rows):
                        raise RuntimeError("A failed phase cannot release its successor")
                    phase_boundaries[-1]["last_completed_s"] = max(row["completed_s"] for row in prior_rows)
                    phase_boundaries[-1]["all_successful"] = True
                current_phase = next_phase
                phase_boundaries.append(dict(phase_index=current_phase, opened_s=time.monotonic()-origin,
                    requests=sum(r.schedule_phase_index == current_phase for r in records),
                    last_completed_s=None, all_successful=False))
                http.atomic_json(output/"phase_gate.json", phase_boundaries)
            # Admission is centralized. Waiting records are only a worklist,
            # never asynchronously released/arrived requests waiting on slots.
            index = 0
            while index < len(pending):
                record = pending[index]
                if aborted_by_failure:
                    pending.pop(index)
                    result = http.base_result(record)
                    result.update(timing(record), status="skipped_dependency", error_type="phase_failed",
                                  completed_s=time.monotonic()-origin)
                    record_result(record, result)
                    continue
                if record.schedule_phase_index != current_phase:
                    index += 1
                    continue
                predecessor = results.get(record.predecessor_request_id)
                if predecessor is not None and predecessor["status"] != "success":
                    pending.pop(index)
                    result = http.base_result(record)
                    result.update(timing(record), status="skipped_dependency",
                        error_type="preceding_turn_failed", completed_s=time.monotonic()-origin)
                    record_result(record, result)
                    continue
                eligible = record.predecessor_request_id is None or predecessor is not None
                if eligible and record.session_id not in active_sessions and len(active) < max_inflight:
                    pending.pop(index)
                    admission = time.monotonic()-origin
                    admission_count += 1
                    task = asyncio.create_task(one(record, admission, admission_count), name=record.request_id)
                    active[task] = record
                    active_sessions.add(record.session_id)
                    continue
                index += 1
            if not active:
                if pending:
                    raise RuntimeError("Closed-loop worklist has no eligible request; invalid predecessor graph")
                break
            remaining = drain_timeout_s-(time.monotonic()-origin)
            done, _ = await asyncio.wait(active, timeout=max(0., remaining), return_when=asyncio.FIRST_COMPLETED)
            if not done:
                drain_exceeded = True
                break
            for task in done:
                record = active.pop(task)
                active_sessions.remove(record.session_id)
                result = task.result()
                record_result(record, result)
        if drain_exceeded:
            for task in active:
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)
            all_unfinished = [*active.values(), *pending]
            active.clear(); pending.clear()
            for record in all_unfinished:
                result = dict(live.get(record.request_id) or http.base_result(record))
                result.update(timing_by_id.get(record.request_id, timing(record)),
                    status="drain_timeout", error_type="drain_timeout", completed_s=time.monotonic()-origin)
                record_result(record, result)
    finally:
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)
        executor.shutdown(wait=True, cancel_futures=True)
        stream.close()
    duration = max(r["completed_s"] for r in results.values())
    rows = list(results.values())
    if phase_boundaries:
        final_rows = [r for r in rows if r["schedule_phase_index"] == phase_boundaries[-1]["phase_index"]]
        phase_boundaries[-1]["last_completed_s"] = max(r["completed_s"] for r in final_rows)
        phase_boundaries[-1]["all_successful"] = (len(final_rows) == phase_boundaries[-1]["requests"]
                                                  and all(r["status"] == "success" for r in final_rows))
    http.atomic_json(output/"phase_gate.json", phase_boundaries)
    summary = dict(schema=http.SCHEMA, started_utc=started, completed_utc=http.utc(),
        input_sha256=input_sha256, frozen_protocol_sha256=frozen_protocol_sha256,
        origin_monotonic_s=origin, origin_wall_time_s=origin_wall,
        origin_clock_pair_uncertainty_s=protocol["origin_clock_pair_uncertainty_s"],
        policy=policy, replay_wall_s=duration, replay_elapsed_s=time.monotonic()-origin,
        replay_mode="phase_gated_closed_loop", plan_sha256=plan.sha256, plan_seed=plan.seed,
        phase_boundaries=phase_boundaries, phase_gate_failed=aborted_by_failure,
        first_planned_arrival_s=None, first_admission_s=min(r["admission_s"] for r in rows if r.get("admission_s") is not None),
        drain_deadline_s=drain_timeout_s, drain_timed_out=drain_exceeded,
        **http.aggregate(rows, duration_s=duration))
    summary["stream_audit_passed"] = len(rows) == len(records) and summary["successful_requests"] == len(records)
    summary["performance_comparison_valid"] = summary["stream_audit_passed"]
    summary["cache_analysis_ready"] = summary["stream_audit_passed"] and summary["cache_usage_requests"] == len(records)
    summary["failure_denominator_policy"] = "retain every terminal row and complete wall time; failed runs are diagnostic only"
    summary["by_region"] = {region: http.aggregate([r for r in rows if r["source_region"] == region], duration_s=duration)
                            for region in ("agent", "request")}
    summary["by_schedule_phase"] = {phase: http.aggregate([r for r in rows if r["schedule_phase"] == phase], duration_s=duration)
        for phase in sorted({r["schedule_phase"] for r in rows if r["schedule_phase"] is not None})}
    summary["requests_sha256"] = hashlib.sha256((output/"requests.jsonl").read_bytes()).hexdigest()
    summary["input_requests"] = len(records)
    summary["admitted_requests"] = admission_count
    summary["capacity_experiment"] = True
    summary["capacity_scope"] = "observed throughput at the recorded fixed concurrency, not a sweep-derived peak"
    http.atomic_json(output/"summary.json", summary)
    http.atomic_json(output/"progress.json", dict(status="completed" if summary["stream_audit_passed"] else "failed",
        replay_mode="phase_gated_closed_loop", terminal_requests=len(results), successful_requests=summary["successful_requests"],
        inflight=0, unadmitted_requests=0, replay_elapsed_s=summary["replay_elapsed_s"]))
    return summary
