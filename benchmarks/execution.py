"""Derive a timing-only execution contract without changing frozen prompts."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


SERVER_DEFAULTS = dict(tp_size=8, devices="0,1,2,3,4,5,6,7",
    kv_cache_memory_bytes_per_gpu=8*1024**3, max_model_len=131072,
    max_num_seqs=128, max_num_batched_tokens=8192, block_size=256,
    kv_cache_dtype="fp8", enforce_eager=True, enable_prefix_caching=True,
    enable_chunked_prefill=True, async_scheduling=False,
    gpu_memory_utilization=.8, compilation_config=None,
    prefix_cache_retention_interval=None)
SERVER_OVERRIDES = {"kv_cache_memory_bytes_per_gpu", "max_num_seqs",
    "max_num_batched_tokens", "enforce_eager", "async_scheduling",
    "gpu_memory_utilization", "compilation_config", "prefix_cache_retention_interval"}


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False)+"\n")


def server_settings(path=None, *, methods):
    settings = dict(SERVER_DEFAULTS)
    provided = json.loads(Path(path).read_text()) if path else {}
    if not isinstance(provided, dict) or set(provided)-SERVER_OVERRIDES:
        raise ValueError("Unsupported shared server settings; policy/model/output overrides are forbidden")
    settings.update(provided)
    for key in ("kv_cache_memory_bytes_per_gpu", "max_num_seqs", "max_num_batched_tokens"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("enforce_eager", "async_scheduling"):
        if type(settings[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    utilization = settings["gpu_memory_utilization"]
    if (isinstance(utilization, bool) or not isinstance(utilization, (int, float))
            or not math.isfinite(utilization) or not 0 < utilization <= 1):
        raise ValueError("gpu_memory_utilization must be finite in (0,1]")
    if settings["compilation_config"] is not None and not isinstance(settings["compilation_config"], dict):
        raise ValueError("compilation_config must be a vLLM configuration object")
    retention = settings["prefix_cache_retention_interval"]
    if retention is not None and (type(retention) is not int or retention < 0 or retention % 256):
        raise ValueError("prefix_cache_retention_interval must be None, zero, or a positive multiple of 256")
    if settings["async_scheduling"] and any(method != "lru" for method in methods):
        raise ValueError("The validated FlexCache/TLRU/LPC schedulers require synchronous scheduling; async is LRU calibration only")
    if settings["max_num_batched_tokens"] < 256:
        raise ValueError("The current V4 cache geometry requires a batch-token budget of at least 256")
    return settings


def recorded_geometry(geometry):
    record = dict(geometry)
    config = record.get("compilation_config")
    if config is not None:
        # Native compilation settings may include arbitrary host paths.
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        record["compilation_config"] = {"sha256": hashlib.sha256(canonical).hexdigest()}
    return record


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive finite")
    return float(value)


def derive_contract(root, output, replay, *, parent_plan=None, arrival_rate_multiplier=None,
                    target_arrival_rps=None, request_limit=None, calibration=False,
                    geometry=None, closed_loop=False):
    """Preserve every selected request's complete body and token fingerprints.

    Rate uses N/(last planned release-first planned release), explicitly a
    count/span metric rather than the inverse mean interarrival interval.
    Scaling both gaps and timestamps allows lawful acceleration as well as
    slowing without bypassing the replay adapter's causal-gap validation.
    """
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    parent_trace = root/"data/requests.jsonl"
    parent_manifest_path = root/"manifest.json"
    parent_protocol_path = root/"protocol.json"
    parent_manifest = json.loads(parent_manifest_path.read_text())
    records, original_sha = replay.load_trace(parent_trace)
    if closed_loop:
        phases = {record.schedule_phase_index for record in records}
        if None in phases or sorted(phases) != list(range(len(phases))):
            raise ValueError("Formal phase-gated replay requires contiguous phase indices on all requests")
    plan_path = Path(parent_plan) if parent_plan else root/"plans/seed_0.json"
    source_plan = replay.load_plan(plan_path, records, input_sha256=original_sha)
    if closed_loop and (arrival_rate_multiplier is not None or target_arrival_rps is not None or request_limit is not None):
        raise ValueError("Closed-loop capacity replay preserves all frozen inputs and has no arrival-rate setting")
    if arrival_rate_multiplier is not None and target_arrival_rps is not None:
        raise ValueError("Select either an arrival-rate multiplier or target arrival rate")
    if request_limit is not None:
        if not calibration or type(request_limit) is not int or not 1 <= request_limit <= len(records):
            raise ValueError("A trace-prefix limit is allowed only for explicit calibration")
        records = records[:request_limit]
    selected_ids = {record.request_id for record in records}
    first = min(source_plan.release_s[r.request_id] for r in records)
    last = max(source_plan.release_s[r.request_id] for r in records)
    original_span = last-first
    if target_arrival_rps is not None:
        target_arrival_rps = positive(target_arrival_rps, "target_arrival_rps")
        if original_span <= 0:
            raise ValueError("A positive source arrival span is needed for target-rate calibration")
        multiplier = target_arrival_rps/(len(records)/original_span)
    else:
        multiplier = positive(1. if arrival_rate_multiplier is None else arrival_rate_multiplier,
                              "arrival_rate_multiplier")
    factor = 1./multiplier
    by_id = {}
    for line in parent_trace.open():
        row = json.loads(line)
        if row["request_id"] in selected_ids:
            by_id[row["request_id"]] = row
    trace_path = output/"requests.jsonl"
    releases = []
    with trace_path.open("x") as stream:
        for record in records:
            row = deepcopy(by_id[record.request_id])
            if not closed_loop:
                row["ready_s"] = (source_plan.release_s[record.request_id]-first)*factor
                row["predecessor_gap_s"] = record.predecessor_gap_s*factor
            # Every non-timing field, including source evidence and full body,
            # stays byte-equivalent under the existing canonical JSON encoder.
            for key in set(row)-{"ready_s", "predecessor_gap_s"}:
                if row[key] != by_id[record.request_id][key]:
                    raise RuntimeError("Execution preparation changed a nontiming request field")
            stream.write(replay.dumps(row)+"\n")
            releases.append(dict(request_id=record.request_id,
                planned_release_s=source_plan.release_s[record.request_id] if closed_loop else row["ready_s"]))
    if closed_loop:
        # Preserve source trace bytes exactly. Its nominal timing is audited
        # metadata only; the closed-loop scheduler never uses it as a clock.
        trace_path.write_bytes(parent_trace.read_bytes())
    derived, input_sha = replay.load_trace(trace_path)
    inventory_sha = replay.digest(replay.context_inventory(derived), sorted_keys=True)
    expected_inventory = replay.digest(replay.context_inventory(records), sorted_keys=True)
    if inventory_sha != expected_inventory:
        raise RuntimeError("Execution preparation changed frozen context inventory")
    plan = dict(schema=replay.PLAN_SCHEMA, seed=source_plan.seed, input_sha256=input_sha,
        context_inventory_sha256=inventory_sha, requests=len(derived), generation_tokens=16,
        releases=releases)
    execution_plan = output/"plan.json"
    save(execution_plan, plan)
    frozen_plan = replay.load_plan(execution_plan, derived, input_sha256=input_sha)
    new_span = max(frozen_plan.release_s.values())-min(frozen_plan.release_s.values())
    transform = dict(schema="flexcache.execution_timing_transform.v1",
        parent_manifest_sha256=file_sha(parent_manifest_path), parent_input_sha256=original_sha,
        parent_plan_sha256=source_plan.sha256,
        requests=len(derived), parent_requests=parent_manifest["requests"], calibration=calibration,
        selection="trace prefix" if request_limit is not None else "all frozen requests",
        body_messages_tools_and_token_fingerprints_changed=False,
        context_inventory_sha256=inventory_sha, parent_selected_context_inventory_sha256=expected_inventory,
        parent_first_release_s=first, parent_last_release_s=last,
        parent_selected_arrival_span_s=original_span,
        arrival_rate_multiplier=multiplier, time_scale=factor,
        target_arrival_rps=target_arrival_rps,
        arrival_rate_definition="selected request count / (last planned release - first planned release)",
        realized_arrival_rps=len(derived)/new_span if new_span else None,
        arrival_span_s=new_span, first_release_rebased_to_zero=True,
        timing_fields_changed=["ready_s", "predecessor_gap_s"],
        same_session_gaps_scaled_with_release_times=True,
        class_counts=dict(Counter(r.source_region for r in derived)),
        classification_truth_transmitted=False)
    if closed_loop:
        transform.update(schema="flexcache.closed_loop_source_contract.v1",
            clock="no external arrival clock", source_plan_role="priority ordering and provenance only",
            arrival_rate_multiplier=None, time_scale=None, target_arrival_rps=None,
            realized_arrival_rps=None, arrival_span_s=None, nominal_source_span_s=new_span,
            first_release_rebased_to_zero=False, timing_fields_changed=[],
            same_session_gaps_scaled_with_release_times=False,
            request_input_bytes_unchanged=input_sha == original_sha)
    transform_path = output/"timing_transform.json"
    save(transform_path, transform)
    protocol = json.loads(parent_protocol_path.read_text())
    retry_contract = protocol.get("transport", {}).get("automatic_POST_retries",
                                                    protocol.get("automatic_POST_retries"))
    if retry_contract is not False or protocol.get("generation", {}).get("max_tokens") != 16:
        raise ValueError("Source protocol must explicitly preserve fixed16 output and no POST retries")
    protocol.update(schema="flexcache.controlled_rag_execution.v2", timing_transform=transform,
                    experiment_scope="calibration" if calibration else "formal_single_replay",
                    requires_gap_aware_adapter=True,
                    transport={**protocol.get("transport", {}), "automatic_POST_retries": False})
    if closed_loop:
        protocol.update(schema="flexcache.phase_gated_capacity_input.v1", main_replay_mode="phase_gated_closed_loop",
            experiment_scope="fixed_concurrency_capacity_slo", external_arrival_clock=False,
            no_artificial_thinktime=True, planned_latency_applicable=False,
            replay_mode="phase_gated_closed_loop", methods=list(replay.POLICIES),
            actual_arrival_contract="fixed concurrency within current phase; next phase opens only after all prior-phase requests complete successfully",
            source_plan_role="nominal ordering and provenance only; never an external arrival clock",
            pending_and_phase_gate_wait="unadmitted work is not an arrived request; all phase/drain time stays in full replay wall denominator",
            phase_gate_enabled=True, phase_indices=sorted(phases))
    if geometry:
        geometry = recorded_geometry(geometry)
        protocol["inference"] = {**protocol.get("inference", {}),
            "kv_cache_bytes_per_gpu": geometry["kv_cache_memory_bytes_per_gpu"],
            "shared_server_geometry": geometry}
        protocol["common_execution_geometry"] = dict(geometry)
    protocol_path = output/"protocol.json"
    save(protocol_path, protocol)
    def artifact(path):
        return dict(path=str(path.relative_to(output)), sha256=file_sha(path), bytes=Path(path).stat().st_size)
    manifest = dict(schema="flexcache.frozen_execution_input.v2", requests=len(derived),
        class_counts=transform["class_counts"],
        parent_manifest_sha256=file_sha(parent_manifest_path), calibration=calibration,
        shared_serving_revision=protocol.get("shared_serving_revision"))
    manifest["artifacts"] = {}
    manifest["artifacts"].update({"requests.jsonl": artifact(trace_path),
        "plans/seed_0.json": artifact(execution_plan), "protocol.json": artifact(protocol_path),
        "timing_transform.json": artifact(transform_path)})
    manifest_path = output/"manifest.json"
    save(manifest_path, manifest)
    return dict(trace=trace_path, plan=execution_plan, manifest=manifest_path,
        protocol=protocol_path, transform=transform_path, records=derived,
        input_sha256=input_sha, release=frozen_plan, timing=transform)
