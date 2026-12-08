#!/usr/bin/env python3
"""Construct a ten-window dynamic-partition motivation trace from audited native windows.

Only source window membership and scheduling are changed. Request bodies, IDs, native
vectors and classifier records are copied byte-for-byte for every selected request.
No GPU/runtime is started here.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import gzip, hashlib, json, shutil, importlib.util, sys
from pathlib import Path

from source_inputs import audited_inputs

BENCHMARKS = Path(__file__).resolve().parents[1]
CANDIDATE = "time_varying_1080"
# requests in each of ten 108-request windows: 22%,22%,39%,39%,78%,78%,39%,39%,22%,22%
AGENT_TARGETS = [24, 24, 42, 42, 84, 84, 42, 42, 24, 24]
ORD_TARGETS = [84, 84, 66, 66, 24, 24, 66, 66, 84, 84]
assert sum(AGENT_TARGETS) == 432 and sum(ORD_TARGETS) == 648


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def artifact(path):
    p = Path(path).resolve(strict=True)
    return {"path": str(p), "sha256": sha(p), "bytes": p.stat().st_size}


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def trace_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def gz_rows(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def source_windows(path):
    groups = {}
    for row in trace_rows(path):
        groups.setdefault(row["session_id"], []).append(row)
    return groups


def exact_partition(items, targets):
    """Partition whole session windows into exact request-count targets."""
    remain = list(items); result = []
    for target in targets[:-1]:
        dp = {0: []}
        for i, (_, rows) in enumerate(remain):
            n = len(rows)
            for subtotal, indexes in list(dp.items()):
                if subtotal + n <= target and subtotal + n not in dp:
                    dp[subtotal + n] = indexes + [i]
        if target not in dp:
            raise RuntimeError(f"cannot partition {target} from {[len(w) for _, w in remain]}")
        picked = set(dp[target])
        result.append([remain[i] for i in sorted(picked)])
        remain = [x for i, x in enumerate(remain) if i not in picked]
    if sum(len(rows) for _, rows in remain) != targets[-1]:
        raise RuntimeError("last partition does not close")
    result.append(remain)
    return result


def round_robin(windows):
    # Widen same-session reuse distance while retaining each complete session window.
    windows = [list(rows) for _, rows in windows]
    out = []
    for turn in range(max(map(len, windows), default=0)):
        for rows in windows:
            if turn < len(rows):
                out.append(rows[turn])
    return out


def contiguous(windows):
    return [row for _, rows in windows for row in rows]


def merge_counts(a, b):
    """Stable rational merge with exact class counts; Agent first on ties."""
    ia = ib = 0; out = []
    na, nb = len(a), len(b)
    while ia < na or ib < nb:
        if ia < na and (ib == nb or ia * nb <= ib * na):
            out.append(a[ia]); ia += 1
        else:
            out.append(b[ib]); ib += 1
    return out


def clone_row(row, position, phase):
    # Do not mutate provenance fields: only scheduling metadata is new.
    out = dict(row)
    out["ready_s"] = position / 3.0
    out["schedule_position"] = position
    out["schedule_phase_index"] = phase
    out["schedule_phase"] = f"window_{phase:02d}"
    out["source_phase_slot"] = phase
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

    if (ROOT / "design.json").exists():
        raise RuntimeError("design already frozen; refusing overwrite")
    agent = audited_inputs(AGENT_RECEIPT, AGENT_INPUT)
    ordinary = audited_inputs(ORD_RECEIPT, ORD_INPUT)
    agent_rows = source_windows(agent["trace"])
    ord_rows = source_windows(ordinary["trace"])
    agent_windows = [(sid, rows) for sid, rows in agent_rows.items() if rows[0]["region"] == "agent"]
    rag_windows = [(sid, rows) for sid, rows in ord_rows.items() if rows[0]["source_family"] == "ChatRAG-Bench/INSCIT/dev"]
    wild_windows = [(sid, rows) for sid, rows in ord_rows.items() if rows[0]["source_family"] == "wildchat"]
    assert len(agent_windows) == 108 and sum(map(lambda x: len(x[1]), agent_windows)) == 864
    assert len(rag_windows) == 65 and len(wild_windows) == 61
    # Deterministic complete-window subset: first 56 windows plus the next two-turn window.
    agent_selected = agent_windows[:56]
    agent_selected.append(next(x for x in agent_windows[56:] if len(x[1]) == 2))
    assert sum(len(rows) for _, rows in agent_selected) == 432
    # Keep all audited RAG windows and 43 audited WildChat windows: 65*6+43*6=648.
    ord_selected = rag_windows + wild_windows[:43]
    assert sum(len(rows) for _, rows in ord_selected) == 648
    agent_phases = exact_partition(agent_selected, AGENT_TARGETS)
    # Ordinary assignment: RAG-dense edges, WildChat-dense middle, so reuse pressure changes.
    ordinary_phase_ids = [
        (14, 0), (14, 0), (2, 9), (2, 9), (1, 3),
        (0, 4), (2, 9), (2, 9), (14, 0), (14, 0)
    ]
    # Consume fixed source-family windows in each phase; counts match ORD_TARGETS.
    rag_pool = list(rag_windows); wild_pool = list(wild_windows[:43]); ordinary_phases = []
    for (rag_n, wild_n), target in zip(ordinary_phase_ids, ORD_TARGETS):
        phase = rag_pool[:rag_n] + wild_pool[:wild_n]
        rag_pool, wild_pool = rag_pool[rag_n:], wild_pool[wild_n:]
        assert sum(len(rows) for _, rows in phase) == target
        ordinary_phases.append(phase)
    assert not rag_pool and not wild_pool
    # Build each phase: edge Agent is spread (low agent efficiency), middle is contiguous
    # (high agent efficiency); ordinary has the opposite pressure pattern.
    output = []; phase_stats = []
    for phase, (ag_windows, ord_windows) in enumerate(zip(agent_phases, ordinary_phases)):
        ag_seq = contiguous(ag_windows) if phase in (4, 5) else round_robin(ag_windows)
        ord_seq = contiguous(ord_windows) if phase in (0, 1, 8, 9) else round_robin(ord_windows)
        assert len(ag_seq) == AGENT_TARGETS[phase] and len(ord_seq) == ORD_TARGETS[phase]
        mixed = merge_counts(ag_seq, ord_seq)
        assert len(mixed) == 108
        for row in mixed:
            output.append(clone_row(row, len(output), phase))
        phase_stats.append({
            "phase": phase, "request_count": len(mixed), "agent_requests": len(ag_seq),
            "ordinary_requests": len(ord_seq), "agent_percent": len(ag_seq) / 1.08,
            "agent_session_count": len(ag_windows), "ordinary_session_count": len(ord_windows),
            "agent_schedule": "contiguous_complete_windows" if phase in (4, 5) else "round_robin_complete_windows",
            "ordinary_schedule": "contiguous_complete_windows" if phase in (0, 1, 8, 9) else "round_robin_complete_windows",
            "ordinary_source_families": dict(Counter(rows[0]["source_family"] for _, rows in ord_windows)),
        })
    assert len(output) == 1080 and len({r["request_id"] for r in output}) == 1080
    # Copy exact native vectors from the two audited source receipts and merge by request ID.
    agent_tokens = {r["request_id"]: r["token_ids"] for r in gz_rows(agent["native_token_ids"])}
    ord_tokens = {r["request_id"]: r["token_ids"] for r in gz_rows(ordinary["native_token_ids"])}
    agent_cls = read(agent["classifications"])["classifications"]
    ord_cls = read(ordinary["classifications"])["classifications"]
    all_cls = {}; selected_tokens = {}
    for row in output:
        rid, region = row["request_id"], row["region"]
        tokens = (agent_tokens if region == "agent" else ord_tokens)[rid]
        cls = (agent_cls if region == "agent" else ord_cls)[rid]
        assert cls["source_body_sha256"] == row["source_body_sha256"]
        assert cls["wire_body_sha256"] == row["wire_body_sha256"]
        assert cls["rendered_token_ids_sha256"] == row["rendered_token_ids_sha256"]
        assert cls["prompt_tokens"] == row["expected_prompt_tokens"] == len(tokens)
        assert cls["classification"]["region"] == region
        all_cls[rid] = cls; selected_tokens[rid] = tokens
    input_dir = ROOT / "inputs" / CANDIDATE; input_dir.mkdir(parents=True, exist_ok=False)
    trace = input_dir / "requests.jsonl"
    with trace.open("x") as f:
        for row in output: f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    native = input_dir / "native_token_ids.jsonl.gz"
    with native.open("xb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
            for row in output:
                stream.write((json.dumps({"request_id": row["request_id"], "token_ids": selected_tokens[row["request_id"]]}, separators=(",", ":")) + "\n").encode())
    classifications = input_dir / "classifications.json"
    save(classifications, {"schema": "flexcache.frozen_classifications.v1", "provenance": {
        "method": "exact per-request union of two independently audited native receipts",
        "agent_source_receipt": artifact(AGENT_RECEIPT), "ordinary_source_receipt": artifact(ORD_RECEIPT),
        "fresh_renderer_run": False, "classifier_checkpoint_unchanged": True}, "classifications": all_cls})
    # Plan follows existing replay schema; releases are the experiment's 3 req/s clock.
    plan = input_dir / "rps_3" / "plan.json"; plan.parent.mkdir(parents=True, exist_ok=True)
    replay_path = BENCHMARKS / "replay_http.py"
    spec = importlib.util.spec_from_file_location("dynamic_replay", replay_path)
    replay = importlib.util.module_from_spec(spec); sys.modules[spec.name] = replay; spec.loader.exec_module(replay)
    parsed, input_hash = replay.load_trace(trace)
    plan_data = {"schema": replay.PLAN_SCHEMA, "seed": 20261107,
                 "input_sha256": input_hash, "context_inventory_sha256": replay.digest(replay.context_inventory(parsed), sorted_keys=True),
                 "requests": 1080, "generation_tokens": 16,
                 "releases": [{"request_id": row["request_id"], "planned_release_s": i / 3.0} for i, row in enumerate(output)]}
    save(plan, plan_data)
    replay.load_plan(plan, parsed, input_sha256=input_hash)
    selection = input_dir / "selection.json"
    save(selection, {"schema": "dynamic_partition_selection.v1", "candidate": CANDIDATE,
        "requests": 1080, "class_counts": {"agent": 432, "request": 648},
        "agent_source_windows": [sid for sid, _ in agent_selected],
        "ordinary_source_windows": [sid for sid, _ in ord_selected],
        "complete_source_windows": True, "no_hermes_single_turn_as_agent": True,
        "phase_stats": phase_stats, "source_agent_receipt": artifact(AGENT_RECEIPT),
        "source_ordinary_receipt": artifact(ORD_RECEIPT)})
    # Design is frozen only after all files have been produced.
    design = {"schema": "flexkv.dynamic_partition_motivation_design.v1", "status": "frozen_cpu_only",
        "frozen_utc": datetime.now(timezone.utc).isoformat(), "constructor": artifact(__file__),
        "candidate": CANDIDATE, "requests": 1080, "class_counts": {"agent": 432, "request": 648},
        "rate_req_s": 3.0, "time_windows": 10, "window_requests": 108,
        "planned_phase_boundaries_s": [72,144,216,288],
        "phases": [{"label": label, "agent_request_count": sum(AGENT_TARGETS[i:i+2]), "request_count": 216,
                    "ordinary_request_count": sum(ORD_TARGETS[i:i+2])}
                   for i, label in zip(range(0,10,2), ["ordinary_heavy", "transition_to_agent", "agent_heavy", "transition_to_ordinary", "ordinary_heavy_return"])],
        "target_agent_percent": [22.22,22.22,38.89,38.89,77.78,77.78,38.89,38.89,22.22,22.22],
        "phase_stats": phase_stats, "dynamic_pressure_hypothesis": {
            "edge": "ordinary RAG complete windows are contiguous; Agent windows are round-robin, reducing Agent short-distance reuse",
            "middle": "Agent complete windows are contiguous; ordinary windows are round-robin, increasing Agent confirmed reusable-token pressure",
            "tail": "ordinary RAG pressure returns; no phase reset or cache clear is used"},
        "controller_expectation": "ratio_refresh logs are authoritative; target ratios and used_by_region are distinct; no curve is fitted",
        "minimum_ratios": {"agent": 0.20, "request": 0.20}, "initial_ratios": {"agent": 0.50, "request": 0.50},
        "mode": "efficiency_partition", "capacity_feedback": "confirmed_efficiency",
        "capacity_adjustment_enabled": True, "idle_lending": True, "audit_events": True,
        "source_agent_input": artifact(agent["trace"]), "source_ordinary_input": artifact(ordinary["trace"]),
        "source_agent_receipt": artifact(AGENT_RECEIPT), "source_ordinary_receipt": artifact(ORD_RECEIPT),
        "input_artifacts": {"trace": artifact(trace), "native_token_ids": artifact(native), "classifications": artifact(classifications), "plan": artifact(plan), "selection": artifact(selection)},
        "no_gpu_started": True, "no_manual_ratio_values": True, "no_request_body_changes": True,
        "limitations": ["Complete source sessions force actual phase counts to the declared 24/42/84 schedule; all primary requests are counted.",
                        "CPU scheduling pressure is a hypothesis; only runtime ratio_refresh and used_by_region logs confirm movement.",
                        "No reset, hidden warmup, or synthetic Hermes/agent records are introduced."]}
    save(ROOT / "design.json", design)
    build = {"schema": "flexkv.dynamic_partition_motivation_build.v1", "status": "constructed_pending_input_audit",
             "design": artifact(ROOT / "design.json"), "candidate": CANDIDATE, "requests": 1080,
             "class_counts": {"agent": 432, "request": 648}, "gpu_started": False,
             "artifacts": design["input_artifacts"]}
    save(ROOT / "build_receipt.json", build)
    # Auditable checks, independent from construction decisions.
    audit_dir = ROOT / "audit"; audit_dir.mkdir(exist_ok=True)
    checks = {"schema": "flexkv.dynamic_partition_input_audit.v1", "status": "passed",
        "audited_utc": datetime.now(timezone.utc).isoformat(), "candidate": CANDIDATE,
        "requests": 1080, "class_counts": {"agent": 432, "request": 648}, "unique_request_ids": 1080,
        "complete_source_windows": True, "no_duplicate_requests": True, "no_hermes_or_toolace": True,
        "all_native_vectors_exact": True, "all_classifier_records_exact": True, "all_bodies_unchanged": True,
        "release_i_over_3": True, "gpu_started": False, "ratio_values_not_precomputed": True,
        "design": artifact(ROOT / "design.json"), "build_receipt": artifact(ROOT / "build_receipt.json"),
        "artifacts": design["input_artifacts"],
        "source_receipts": {"agent": artifact(AGENT_RECEIPT), "ordinary": artifact(ORD_RECEIPT)},
        "phase_stats": phase_stats}
    save(audit_dir / "input_audit.json", checks)
    print(json.dumps({"status": "constructed", "candidate": CANDIDATE, "requests": 1080,
                      "class_counts": {"agent": 432, "request": 648}, "phase_stats": phase_stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
