#!/usr/bin/env python3
"""Audit fixed-concurrency session-causal replay, separate from open-loop load.

Each session has at most one full-SSE request in flight. Frozen source release
values only rank eligible session heads; they are not external arrival clocks.
POST and admission TTFT are measured. Planned-arrival TTFT is deliberately NA.
Wall time is scheduling origin through the last terminal completion, including
submission and drain. No partial or failed group enters a policy comparison.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import csv
import sys

METHODS = ("lru", "tlru", "lpc", "unicache", "flexcache")
CLASSES = ("overall", "agent", "request")
LATENCIES = ("ttft_ms", "ready_ttft_ms")
QUANTILES = (50, 75, 90, 95, 99)
LABELS = {"lru": "LRU", "tlru": "T-LRU", "lpc": "LPC", "unicache": "UniCache", "flexcache": "FlexCache"}
COLORS = {"lru": "#5b626b", "tlru": "#d98a18", "lpc": "#2b9961", "unicache": "#985bc0", "flexcache": "#3478c5"}
CLASS_LABELS = {"overall": "All requests", "agent": "Agent", "request": "Ordinary RAG"}
METRIC_LABELS = {"ttft_ms": "TTFT from POST send", "ready_ttft_ms": "TTFT from closed-loop admission"}
METRIC_PREFIX = {"ttft_ms": "ttft", "ready_ttft_ms": "ready_ttft"}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_bytes())


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_bytes().splitlines() if line.strip()]


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def declared_concurrency(run):
    value = load_json(Path(run)/"protocol.json").get("max_inflight")
    if not integer(value) or value < 1:
        raise ValueError("Run protocol max_inflight must be a positive integer")
    return value


def quantile(sorted_values, p):
    x = (len(sorted_values) - 1) * p
    i = math.floor(x)
    return sorted_values[i] if i + 1 == len(sorted_values) else sorted_values[i] + (x - i) * (sorted_values[i + 1] - sorted_values[i])


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, fields, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def frozen_contract(root, manifest_path):
    manifest = load_json(manifest_path)
    artifacts = manifest["artifacts"]
    base = Path(manifest_path).parent
    request_path = base / artifacts["requests.jsonl"]["path"]
    plan_path = base / artifacts["plans/seed_0.json"]["path"]
    protocol_path = base / artifacts["protocol.json"]["path"]
    for key, path in (("requests.jsonl", request_path), ("plans/seed_0.json", plan_path), ("protocol.json", protocol_path)):
        if file_hash(path) != artifacts[key]["sha256"]:
            raise ValueError("Frozen artifact hash mismatch: " + key)
    records = load_jsonl(request_path)
    # The replay schema accepts omitted fingerprints and derives them from the request body.
    from replay_http import digest
    for row in records:
        row.setdefault("source_body_sha256", digest(row["body"], sorted_keys=True))
        row.setdefault("wire_body_sha256", digest(row["body"]))
    expected_count = manifest["requests"]
    if not integer(expected_count) or expected_count < 1 or len(records) != expected_count:
        raise ValueError("Frozen execution manifest request count differs from its trace")
    by_id = {r["request_id"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("Frozen trace has duplicate IDs")
    phases = {r.get("schedule_phase_index") for r in records}
    if None in phases or any(type(value) is not int for value in phases) or sorted(phases) != list(range(len(phases))):
        raise ValueError("Frozen phase-gated trace requires contiguous phase indices")
    plan = load_json(plan_path)
    release = {r["request_id"]: r["planned_release_s"] for r in plan["releases"]}
    if (len(plan["releases"]) != len(records) or set(release) != set(by_id)
            or plan["requests"] != expected_count or plan["generation_tokens"] != 16
            or plan["input_sha256"] != file_hash(request_path)):
        raise ValueError("Frozen plan coverage/input/output contract mismatch")
    inventory = [dict(request_id=r["request_id"], session_id=r["session_id"], turn=r["turn"], source_region=r["region"],
                      source_body_sha256=r["source_body_sha256"], wire_body_sha256=r["wire_body_sha256"],
                      rendered_token_ids_sha256=r.get("rendered_token_ids_sha256"), expected_prompt_tokens=r["expected_prompt_tokens"])
                 for r in records]
    inventory_hash = hashlib.sha256(json.dumps(inventory, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if plan["context_inventory_sha256"] != inventory_hash:
        raise ValueError("Frozen plan context inventory hash mismatch")
    if any(not finite(t) or t < 0 for t in release.values()):
        raise ValueError("Invalid frozen release time")
    counts = Counter(r["region"] for r in records)
    if manifest.get("class_counts") is not None and counts != Counter(manifest["class_counts"]):
        raise ValueError("Frozen execution class counts differ from its manifest")
    return dict(records=by_id, release=release, protocol=load_json(protocol_path),
                request_sha256=file_hash(request_path), plan_sha256=file_hash(plan_path),
                protocol_sha256=file_hash(protocol_path), input_manifest_sha256=file_hash(manifest_path),
                class_counts=dict(counts), request_count=expected_count,
                first_release_s=0., phase_indices=sorted(phases))


def audit_method(method, directory, contract):
    report = dict(method=method, directory=f"results/{method}", status="pending", valid=False, issues=[], issue_count=0)
    if not (directory / "summary.json").exists():
        if (directory / "requests.jsonl").exists():
            report["progress_terminal_rows"] = sum(bool(line.strip()) for line in (directory / "requests.jsonl").open())
        return report, None
    report["status"] = "invalid"
    def reject(issue):
        report["issue_count"] += 1
        if len(report["issues"]) < 30:
            report["issues"].append(issue)
    try:
        concurrency = declared_concurrency(directory.parent.parent)
    except (OSError, ValueError, TypeError) as exc:
        reject("Invalid run concurrency declaration: " + str(exc))
        return report, None
    report["declared_global_max_inflight"] = concurrency
    try:
        summary = load_json(directory / "summary.json")
        protocol = load_json(directory / "protocol.json")
        rows = load_jsonl(directory / "requests.jsonl")
    except (OSError, ValueError, TypeError) as exc:
        reject("Cannot read complete group: " + type(exc).__name__)
        return report, None
    report["terminal_rows"] = len(rows)
    for kind, doc in (("summary", summary), ("protocol", protocol)):
        expected = {"input_sha256": contract["request_sha256"], "plan_sha256": contract["plan_sha256"],
                    "frozen_protocol_sha256": contract["protocol_sha256"], "policy": method,
                    "replay_mode": "phase_gated_closed_loop"}
        for k, value in expected.items():
            if doc.get(k) != value:
                reject(f"{kind}.{k} mismatch")
    replay_sha = protocol.get("replay_source_sha256")
    if not isinstance(replay_sha, str) or len(replay_sha) != 64 or any(c not in "0123456789abcdef" for c in replay_sha):
        reject("Runtime replay source SHA missing or malformed")
    closed_sha=protocol.get("closed_loop_source_sha256")
    if not isinstance(closed_sha,str) or len(closed_sha)!=64 or any(c not in "0123456789abcdef" for c in closed_sha):
        reject("Closed-loop scheduling helper SHA missing or malformed")
    if protocol.get("input_manifest_verified") is not True:
        reject("Runtime protocol does not certify frozen input manifest verification")
    if protocol.get("input_manifest_sha256") != contract["input_manifest_sha256"]:
        reject("Runtime input manifest hash differs from --input-manifest")
    if protocol.get("requests") != contract["request_count"]:
        reject("Runtime protocol request count mismatch")
    if summary.get("requests_sha256") != file_hash(directory / "requests.jsonl"):
        reject("Result requests file SHA mismatch")
    for flag in ("stream_audit_passed", "performance_comparison_valid"):
        if summary.get(flag) is not True:
            reject("Runtime did not pass " + flag)
    if (summary.get("terminal_requests") != contract["request_count"]
            or summary.get("successful_requests") != contract["request_count"]):
        reject("Summary must contain every manifested request successfully")
    if summary.get("drain_timed_out") is not False:
        reject("Replay drain timed out or completion flag absent")
    ids = [row.get("request_id") for row in rows]
    if (len(ids) != contract["request_count"] or len(set(ids)) != contract["request_count"]
            or set(ids) != set(contract["records"])):
        reject("Request ID coverage/uniqueness mismatch")
    if (not integer(protocol.get("max_inflight")) or protocol.get("max_inflight") != concurrency
            or not integer(protocol.get("max_inflight_per_session")) or protocol.get("max_inflight_per_session") != 1):
        reject(f"Closed-loop group must match declared global{concurrency}/per-session1 admission slots")
    if summary.get("planned_ttft_ms") is not None and summary.get("planned_ttft_ms",{}).get("count") != 0:
        reject("Summary planned TTFT must be NA/count0")
    sequences=[r.get("admission_sequence") for r in rows]
    if any(not integer(v) for v in sequences) or sorted(sequences)!=list(range(1,contract["request_count"]+1)):
        reject("Closed-loop admission sequence must cover every request exactly once")
    raw_by_id = {r.get("request_id"): r for r in rows}
    for row in rows:
        rid = row.get("request_id")
        if rid not in contract["records"]:
            continue
        source = contract["records"][rid]
        def row_reject(message):
            reject(str(rid) + ": " + message)
        if (row.get("status") != "success" or row.get("stream_done") is not True
                or row.get("error_type") is not None or row.get("http_status") != 200
                or row.get("http_attempts") != 1):
            row_reject("must be successful one-POST complete SSE stream")
        if row.get("prompt_tokens") != source["expected_prompt_tokens"] or row.get("completion_tokens") != 16:
            row_reject("actual prompt/output token count mismatch")
        if row.get("expected_prompt_tokens") != source["expected_prompt_tokens"]:
            row_reject("copied expected prompt count mismatch")
        checks = {"source_region": source["region"], "traffic_class": source["region"],
                  "schedule_phase_index": source["schedule_phase_index"],
                  "session_id": source["session_id"], "turn": source["turn"],
                  "source_body_sha256": source["source_body_sha256"],
                  "frozen_wire_body_sha256": source["wire_body_sha256"],
                  "rendered_token_ids_sha256": source.get("rendered_token_ids_sha256"),
                  "plan_sha256": contract["plan_sha256"],
                  "client_tracking_id": "fc_" + hashlib.sha256(rid.encode()).hexdigest()[:32]}
        for k, value in checks.items():
            if row.get(k) != value:
                row_reject(k + " mismatch")
        for k in ("send_s", "ready_s", "effective_ready_s", "effective_t_ready_s", "concurrency_acquired_s", "first_token_s", "completed_s", "nominal_source_release_s"):
            if not finite(row.get(k)) or row[k] < 0:
                row_reject("invalid timer " + k)
        if not finite(row.get("nominal_source_release_s")) or abs(row["nominal_source_release_s"] - contract["release"][rid]) > 1e-8:
            row_reject("nominal ordering release differs from frozen source plan")
        for key in ("planned_release_s", "planned_ttft_ms", "static_ready_s"):
            if row.get(key) is not None:
                row_reject(key + " must be NA in a closed-loop benchmark")
        if finite(row.get("effective_ready_s")):
            admission = row["effective_ready_s"]
            for key in ("ready_s", "effective_t_ready_s", "concurrency_acquired_s"):
                if finite(row.get(key)) and abs(row[key]-admission) > 1e-8:
                    row_reject(key + " differs from actual closed-loop admission")
            if finite(row.get("send_s")) and row["send_s"] < admission-1e-8:
                row_reject("POST send precedes closed-loop admission")
            predecessor = source["predecessor_request_id"]
            if row.get("predecessor_request_id") != predecessor:
                row_reject("predecessor identity changed")
            if predecessor is None:
                if row.get("predecessor_completed_s") is not None:
                    row_reject("Session head has a fabricated predecessor completion")
            elif predecessor in raw_by_id:
                prior=raw_by_id[predecessor]
                if prior.get("status") != "success" or prior.get("stream_done") is not True:
                    row_reject("Successor admitted after incomplete/failed predecessor")
                if (not finite(row.get("predecessor_completed_s")) or not finite(prior.get("completed_s"))
                        or abs(row["predecessor_completed_s"]-prior["completed_s"])>1e-8):
                    row_reject("Copied predecessor completion differs from real full-SSE completion")
                if finite(prior.get("completed_s")) and prior["completed_s"] > admission+1e-8:
                    row_reject("Successor admitted before predecessor full-SSE completion")
        for metric, start in (("ttft_ms", "send_s"), ("ready_ttft_ms", "effective_ready_s")):
            value = row.get(metric)
            if not finite(value) or value < 0:
                row_reject("invalid latency " + metric)
            elif finite(row.get("first_token_s")) and finite(row.get(start)):
                expected_latency = (row["first_token_s"] - row[start]) * 1000
                if abs(value - expected_latency) > 1e-4:
                    row_reject("latency timer identity mismatch " + metric)
        if finite(row.get("completed_s")) and finite(row.get("first_token_s")) and row["completed_s"] < row["first_token_s"]:
            row_reject("completion precedes first output")
        cached = row.get("cached_tokens")
        if cached is not None and (not integer(cached) or cached < 0 or cached > source["expected_prompt_tokens"]):
            row_reject("invalid cached token count")
        if finite(row.get("terminal_observed_s")) and finite(row.get("completed_s")) and row["terminal_observed_s"] < row["completed_s"]-1e-8:
            row_reject("Scheduler observed terminal completion before full SSE finished")
        if row.get("cache_usage_available") is not (cached is not None):
            row_reject("cached usage availability flag mismatch")
    if all(finite(row.get("completed_s")) for row in rows) and rows:
        wall = max(row["completed_s"] for row in rows)
        if wall <= 0 or not finite(summary.get("replay_wall_s")) or abs(summary["replay_wall_s"] - wall) > 1e-6:
            reject("Complete replay wall denominator mismatch")
    else:
        wall = None
        reject("Cannot derive complete replay wall denominator")
    if rows and all(finite(r.get("effective_ready_s")) and finite(r.get("send_s")) and finite(r.get("completed_s")) for r in rows):
        def peak(intervals):
            events=[]
            for begin,end in intervals:
                if end < begin:
                    reject("Concurrency interval ends before it starts")
                events.extend(((begin,1),(end,-1)))
            active=maximum=0
            for _,change in sorted(events,key=lambda event:(event[0],event[1])):
                active+=change
                maximum=max(maximum,active)
            return maximum
        report["peak_admitted_inflight"] = peak([(r["effective_ready_s"],r["completed_s"]) for r in rows])
        report["peak_HTTP_inflight"] = peak([(r["send_s"],r["completed_s"]) for r in rows])
        if report["peak_admitted_inflight"]>concurrency or report["peak_HTTP_inflight"]>concurrency:
            reject(f"Observed concurrency exceeds declared global{concurrency} benchmark")
        session_peaks={session:peak([(r["effective_ready_s"],r["completed_s"]) for r in rows if r["session_id"]==session]) for session in {r["session_id"] for r in rows}}
        report["maximum_session_inflight"] = max(session_peaks.values(),default=0)
        if report["maximum_session_inflight"]>1:
            reject("More than one request was admitted in a session")
        # A source plan supplies ordering only. Reconstruct the scheduler's
        # observed ready frontier when its terminal-observed timestamps exist.
        observed_key = "terminal_observed_s"
        if all(finite(r.get(observed_key)) for r in rows):
            report["eligible_head_priority_verified"] = True
            remaining=set(contract["records"])
            ordinal={rid:i for i,rid in enumerate(contract["records"])}
            for row in sorted(rows,key=lambda r:(r["effective_ready_s"],r.get("admission_sequence",0),ordinal[r["request_id"]])):
                rid=row["request_id"];admission=row["effective_ready_s"]
                phase=min(contract["records"][candidate]["schedule_phase_index"] for candidate in remaining)
                eligible=[candidate for candidate in remaining if contract["records"][candidate]["schedule_phase_index"] == phase and (contract["records"][candidate]["predecessor_request_id"] is None or (
                    contract["records"][candidate]["predecessor_request_id"] not in remaining
                    and raw_by_id[contract["records"][candidate]["predecessor_request_id"]][observed_key] <= admission+1e-9))]
                if not eligible or min(eligible,key=lambda candidate:(contract["release"][candidate],ordinal[candidate])) != rid:
                    reject("Closed-loop admission did not choose the earliest nominal eligible session head")
                    report["eligible_head_priority_verified"] = False
                remaining.discard(rid)
        else:
            report["eligible_head_priority_verified"] = None
            report["eligible_head_priority_limit"] = "No central terminal-observed timestamps; dependency/single-session concurrency verified without inferring unobserved ready-frontier timing."
    if all(finite(row.get("completed_s")) and finite(row.get("effective_ready_s")) for row in rows):
        phase_valid = True
        previous_completed = 0.
        for phase in contract["phase_indices"]:
            members = [row for row in rows if row.get("schedule_phase_index") == phase]
            if not members or min(row["effective_ready_s"] for row in members) < previous_completed-1e-8:
                reject("Phase admitted before all prior-phase full-SSE completions")
                phase_valid = False
            if members:
                previous_completed = max(row["completed_s"] for row in members)
        if summary.get("phase_gate_failed") is not False:
            reject("Phase gate failed or was not explicitly certified")
            phase_valid = False
        report["phase_gate_verified"] = phase_valid
    report.update(summary_sha256=file_hash(directory / "summary.json"), protocol_sha256=file_hash(directory / "protocol.json"),
                  requests_sha256=file_hash(directory / "requests.jsonl"), replay_source_sha256=protocol.get("replay_source_sha256"), closed_loop_source_sha256=closed_sha,
                  replay_wall_s=wall, input_manifest_sha256=protocol.get("input_manifest_sha256"),
                  cache_analysis_ready=all(row.get("cached_tokens") is not None for row in rows))
    if report["issue_count"]:
        return report, None
    report.update(status="valid", valid=True)
    return report, dict(rows=rows, wall_s=wall, protocol=protocol)


def groups(rows):
    return {"overall": rows, "agent": [r for r in rows if r["source_region"] == "agent"],
            "request": [r for r in rows if r["source_region"] == "request"]}


def metrics_for(method, replay):
    result = []
    for traffic_class, rows in groups(replay["rows"]).items():
        prompts = sum(r["prompt_tokens"] for r in rows)
        cache_complete = all(r["cached_tokens"] is not None for r in rows)
        hits = sum(r["cached_tokens"] for r in rows) if cache_complete else None
        row = dict(method=method, traffic_class=traffic_class, requests=len(rows), replay_wall_s=replay["wall_s"],
                   successful_first_outputs_per_s=len(rows) / replay["wall_s"], prompt_tokens=prompts,
                   cached_tokens=hits, cache_usage_complete=cache_complete,
                   token_weighted_cache_hit_rate=hits / prompts if cache_complete and prompts else None)
        for metric in LATENCIES:
            values = sorted(r[metric] for r in rows)
            prefix = METRIC_PREFIX[metric]
            row[prefix + "_mean_ms"] = sum(values) / len(values)
            for q in QUANTILES:
                row[prefix + f"_p{q}_ms"] = quantile(values, q / 100)
        result.append(row)
    return result


def thresholds_for(replays):
    common = [0, .01, .02, .05, .1, .2, .3, .5, .8, 1, 2, 3, 5, 10, 15, 20, 30, 60, 120, 300, 600]
    if not replays:
        return common
    maximum = max(r[m] / 1000 for replay in replays.values() for r in replay["rows"] for m in LATENCIES)
    # Common threshold grid across methods, traffic classes and definitions.
    high = max(.01, maximum)
    loggrid = [.01 * (high / .01) ** (i / 240) for i in range(241)]
    return sorted(set(common + loggrid + [maximum]))


def slo_rows(replays, thresholds):
    from bisect import bisect_right
    output = []
    for method, replay in replays.items():
        for traffic_class, rows in groups(replay["rows"]).items():
            for metric in LATENCIES:
                values = sorted(row[metric] / 1000 for row in rows)
                for threshold in thresholds:
                    count = bisect_right(values, threshold)
                    output.append(dict(method=method, traffic_class=traffic_class, latency_metric=metric,
                                       threshold_s=threshold, successful_within_threshold=count,
                                       goodput_requests_per_s=count / replay["wall_s"], denominator_s=replay["wall_s"],
                                       denominator_definition="full_replay_wall_including_drain", capacity_claim=False))
    return output


def make_figures(replays, output):
    if not replays:
        return []
    concurrency = next(iter(replays.values()))["protocol"]["max_inflight"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    figdir = output / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for metric in LATENCIES:
        for kind in ("ecdf", "slo_goodput"):
            fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
            for ax, traffic_class in zip(axes, CLASSES):
                xmax = 0
                for method in METHODS:
                    if method not in replays:
                        continue
                    replay = replays[method]
                    values = sorted(r[metric] / 1000 for r in groups(replay["rows"])[traffic_class])
                    cumulative = [(i + 1) / len(values) if kind == "ecdf" else (i + 1) / replay["wall_s"] for i in range(len(values))]
                    ax.step([0] + values, [0] + cumulative, where="post", color=COLORS[method],
                            label=LABELS[method], linewidth=1.6)
                    xmax = max(xmax, values[-1])
                ax.set_title(CLASS_LABELS[traffic_class])
                ax.set_xlabel(METRIC_LABELS[metric] + " (s)" if kind == "ecdf" else "TTFT time limit (s)")
                ax.set_ylabel("Fraction of requests" if kind == "ecdf" else "SLO first-output goodput (requests/s)")
                ax.set_xlim(0, xmax * 1.02 if xmax > 0 else 1)
                ax.set_ylim(bottom=0)
                if kind == "ecdf":
                    ax.set_ylim(0, 1.015)
                ax.grid(alpha=.22)
                ax.legend(loc="lower right", frameon=False)
            fig.suptitle(METRIC_LABELS[metric] + f" — C{concurrency} closed loop" + ("; empirical distribution" if kind == "ecdf" else "; complete replay wall denominator"))
            stem = METRIC_PREFIX[metric] + "_" + kind
            for extension in ("pdf", "png"):
                path = figdir / (stem + "." + extension)
                fig.savefig(path, dpi=180)
                paths.append(str(path.relative_to(output)))
            plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input-manifest", type=Path, help="Exact input manifest passed to replay; defaults to ROOT/manifest.json")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    root, run = args.root.resolve(), args.run.resolve()
    output = (args.output or run / "analysis").resolve()
    output.mkdir(parents=True, exist_ok=True)
    derived_manifest = run/"execution/manifest.json"
    manifest = (args.input_manifest or (derived_manifest if derived_manifest.is_file() else root/"manifest.json")).resolve()
    try:
        concurrency = declared_concurrency(run)
        contract = frozen_contract(root, manifest)
    except (KeyError, OSError, ValueError, TypeError) as exc:
        atomic_json(output / "audit.json", dict(status="invalid_frozen_contract", error=str(exc)))
        print(json.dumps(dict(status="invalid_frozen_contract", error=str(exc))))
        return 2
    audit, replays = [], {}
    for method in METHODS:
        result, replay = audit_method(method, run / "results" / method, contract)
        audit.append(result)
        if replay is not None:
            replays[method] = replay
    source_hashes = {r["replay_source_sha256"] for r in audit if r["valid"]}
    common_settings = {json.dumps({key: replay["protocol"].get(key) for key in ("model", "replay_mode", "max_inflight", "max_inflight_per_session", "timeout_s", "drain_timeout_s", "closed_loop_source_sha256")}, sort_keys=True) for replay in replays.values()}
    # A policy comparison must use exactly the same transport implementation/settings.
    if len(source_hashes) > 1 or len(common_settings) > 1:
        for row in audit:
            if row["valid"]:
                row["valid"], row["status"] = False, "invalid"
                row["issues"].append("Different replay source SHA or transport settings across complete groups")
                row["issue_count"] += 1
        replays.clear()
    metrics = [row for method, replay in replays.items() for row in metrics_for(method, replay)]
    metric_fields = ["method", "traffic_class", "requests", "replay_wall_s", "successful_first_outputs_per_s", "prompt_tokens", "cached_tokens", "cache_usage_complete", "token_weighted_cache_hit_rate"]
    for prefix in METRIC_PREFIX.values():
        metric_fields += [prefix + "_mean_ms"] + [prefix + f"_p{q}_ms" for q in QUANTILES]
    write_csv(output / "metrics.csv", metric_fields, metrics)
    write_csv(output / "slo_goodput.csv", ["method", "traffic_class", "latency_metric", "threshold_s", "successful_within_threshold", "goodput_requests_per_s", "denominator_s", "denominator_definition", "capacity_claim"], slo_rows(replays, thresholds_for(replays)))
    if not replays:
        for prefix in METRIC_PREFIX.values():
            for kind in ("ecdf", "slo_goodput"):
                for extension in ("pdf", "png"):
                    stale = output / "figures" / (prefix + "_" + kind + "." + extension)
                    if stale.exists():
                        stale.unlink()
    figures = [] if args.no_plots or len(replays) != len(METHODS) else make_figures(replays, output)
    report = dict(schema="flexcache.closed_loop_five_method_analysis.v1", created_utc=datetime.now(timezone.utc).isoformat(),
                  input_manifest_sha256=contract["input_manifest_sha256"],
                  input_sha256=contract["request_sha256"], plan_sha256=contract["plan_sha256"], frozen_protocol_sha256=contract["protocol_sha256"],
                  planned_requests=contract["request_count"], class_counts=contract["class_counts"], methods=audit,
                  valid_methods=list(replays), all_five_complete_valid=len(replays) == 5,
                  latency_unit="milliseconds in metrics.csv; seconds on figure X axes", hit_rate="sum cached input tokens / sum prompt tokens; not mean per-request ratio",
                  slo_definition="number of successful first outputs at or below threshold / full replay wall seconds including drain; same full-run denominator for overall, Agent and ordinary subsets",
                  latency_definitions={"ttft_ms": "first meaningful output - actual POST send", "ready_ttft_ms": "first meaningful output - actual closed-loop admission", "planned_ttft_ms": None},
                  replay_mode="phase_gated_closed_loop", concurrency=concurrency, run_protocol_sha256=file_hash(run/"protocol.json"), source_release_role="eligible-head ordering only; no external arrival clock or thinktime",
                  interpretation=f"C{concurrency} closed-loop benchmark with one in-flight request per session and fixed16-token outputs. Pending unadmitted requests are not external arrivals and their waiting is not included in admission TTFT. This is separate from the preserved open-loop stress experiment; no claim that open-loop SLO improved. One replay/policy, no confidence interval or sustainable capacity claim.",
                  figures=figures, analysis_source_sha256=file_hash(Path(__file__)))
    atomic_json(output / "audit.json", report)
    print(json.dumps(dict(valid_methods=list(replays), pending=[r["method"] for r in audit if r["status"] == "pending"], invalid=[r["method"] for r in audit if r["status"] == "invalid"])))
    return 1 if any(r["status"] == "invalid" for r in audit) else 0


if __name__ == "__main__":
    sys.exit(main())
