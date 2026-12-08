#!/usr/bin/env python3
"""Report variable-size fixed-hotset groups with frozen real ratios and counts.

Example (CPU only):
    python benchmarks/report_fixed_hotset.py --root ./results/attempt01

Only runs/agent_request_XXX/results/POLICY/requests.jsonl is measured. Warmup
records and historical reports are never discovered. Incomplete arms remain in
the tables with their missing-request counts, but are excluded from figures of
performance. Use --validation for separate reporter verification artifacts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


METHODS = ("lru", "tlru", "lpc", "unicache", "flexcache")
GROUPS = tuple(f"agent_request_{ratio:03d}" for ratio in range(0, 101, 10))
FROZEN_GROUP_COUNTS = {}
FROZEN_GROUP_RATIOS = {}
FROZEN_INPUT_BINDINGS = {}
PARENT_REPORT_SHA256 = '2a65b7d19dbd317550fe5ec9ebf5d0b8867d06c858defc81d51d0fbcca8c2148'
CLASSES = ("overall", "request", "agent")
STATISTICS = ("mean", "median", "p90", "p95", "p99")
LATENCIES = ("ttft", "ready_ttft", "e2e")
STATES = {"pending": "未开始", "running": "进行中", "complete": "完成", "failed": "失败", "invalid": "审计未通过"}
COLORS = {"lru": "#4b5563", "tlru": "#2563eb", "lpc": "#d97706", "unicache": "#9333ea", "flexcache": "#059669"}
CSV_FIELDS = [
    "group", "method", "traffic_class", "validation_only", "result_state",
    "arm_valid", "group_comparison_valid", "expected_requests", "terminal_requests",
    "successful_requests", "failed_requests", "error_requests", "skipped_dependency_requests",
    "drain_timeout_requests", "missing_requests", "success_fraction_of_expected",
    "replay_wall_s", "successful_requests_per_s", "completion_tokens_per_s",
    "prompt_tokens_per_s", "prompt_tokens", "completion_tokens", "cached_tokens",
    "cache_usage_requests", "cache_usage_complete", "token_weighted_cache_hit_rate",
    "agent_request_percent", "agent_input_token_percent", "ratio_source", "max_inflight",
    "replay_mode", "paired_with_lru_valid", "lru_ttft_median_speedup", "lru_ttft_p90_speedup", "lru_throughput_ratio",
    *[f"{metric}_{stat}_ms" for metric in LATENCIES for stat in STATISTICS],
    *[f"{metric}_sample_count" for metric in LATENCIES],
    "audit_errors", "raw_requests_path", "raw_requests_sha256",
]
REQUEST_FIELDS = [
    "group", "method", "validation_only", "request_id", "session_id", "turn",
    "traffic_class", "source_family", "schedule_phase", "schedule_phase_index",
    "status", "error_type", "http_status", "http_attempts", "stream_done",
    "send_s", "first_token_s", "completed_s", "effective_ready_s",
    "ttft_ms", "ready_ttft_ms", "e2e_ms", "prompt_tokens", "completion_tokens",
    "cached_tokens", "cache_usage_available", "expected_prompt_tokens",
]


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def nonnegative(value):
    return finite(value) and value >= 0


def token_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def source_class(row):
    # Frozen workloads use region; replay terminal rows use source_region.
    return row.get("source_region", row.get("traffic_class", row.get("region")))


def close(left, right, *, abs_tol=1e-4):
    return finite(left) and finite(right) and math.isclose(left, right, rel_tol=1e-8, abs_tol=abs_tol)


def quantile(values, probability):
    """Linear interpolation at (n-1)*p, identical to the frozen HTTP replay."""
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower = math.floor(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (position - lower) * (values[upper] - values[lower])


def distribution(values):
    """A missing success sample makes the entire metric unavailable.

    This keeps mean/median/tails on the same successful-request cohort. The
    sample count makes a missing metric visible instead of silently dropping it.
    """
    valid = [value for value in values if nonnegative(value)]
    result = dict(sample_count=len(valid), **{stat: None for stat in STATISTICS})
    if valid and len(valid) == len(values):
        result.update(mean=statistics.fmean(valid), median=quantile(valid, .5),
                      p90=quantile(valid, .9), p95=quantile(valid, .95), p99=quantile(valid, .99))
    return result


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def atomic_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_jsonl_snapshot(path, *, finalized=False):
    """Read one immutable byte snapshot, tolerating only an unfinished last line."""
    raw = path.read_bytes()
    rows, warnings = [], []
    lines = raw.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("record must be a JSON object")
            rows.append(row)
        except (ValueError, UnicodeDecodeError):
            if not finalized and index == len(lines) - 1 and not line.endswith(b"\n"):
                warnings.append("unfinished_last_line_excluded")
                break
            raise ValueError(f"{path}:{index + 1}: invalid JSON record") from None
    return rows, sha256(raw), warnings


def load_inventory(run, expected_requests):
    """Use the complete frozen execution trace to count each class, including cold phases."""
    path = run / "execution" / "requests.jsonl"
    inventory = dict(expected_requests=expected_requests, source=None, requests_sha256=None,
                     plan_source=None, plan_sha256=None,
                     by_class={}, by_id={}, agent_request_percent=None,
                     agent_input_token_percent=None, errors=[], runner_status=None,
                     runner_status_sha256=None, foreign_gpu_detected=False, foreign_gpu_sha256=None)
    status_path = run / "status.json"
    if status_path.is_file():
        status_raw = status_path.read_bytes()
        inventory["runner_status"] = json.loads(status_raw)
        inventory["runner_status_sha256"] = sha256(status_raw)
    foreign_path = run / "foreign_gpu_processes.json"
    if foreign_path.is_file():
        inventory["foreign_gpu_detected"] = True
        inventory["foreign_gpu_sha256"] = sha256(foreign_path.read_bytes())
    if not path.is_file():
        return inventory
    # A trace contains full prompts and can be very large. Retain only the
    # compact identity/usage inventory, never prompts, responses or headers.
    rows, trace_hash = [], hashlib.sha256()
    fields = ("request_id", "source_region", "session_id", "turn", "expected_prompt_tokens", "source_body_sha256")
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            trace_hash.update(line)
            if not line.strip():
                continue
            try:
                source = json.loads(line)
                row = {field: source.get(field) for field in fields}
                row["source_region"] = source_class(source)
                rows.append(row)
            except (ValueError, TypeError):
                raise ValueError(f"{path}:{number}: invalid frozen trace") from None
    inventory.update(source=str(path), requests_sha256=trace_hash.hexdigest())
    execution_manifest = read_json(run / "execution" / "manifest.json")
    plan_path = run / "execution" / "plan.json"
    if plan_path.is_file():
        inventory.update(plan_source=str(plan_path), plan_sha256=sha256(plan_path.read_bytes()))
    else:
        inventory["errors"].append("missing_frozen_execution_plan")
    plan_artifact = ((execution_manifest or {}).get("artifacts") or {}).get("plans/seed_0.json")
    if not isinstance(plan_artifact, dict):
        inventory["errors"].append("missing_execution_plan_artifact")
    else:
        artifact_path = plan_artifact.get("path")
        if not isinstance(artifact_path, str) or Path(artifact_path).resolve() != plan_path.resolve():
            inventory["errors"].append("execution_plan_artifact_path_mismatch")
        if not inventory["plan_sha256"] or plan_artifact.get("sha256") != inventory["plan_sha256"]:
            inventory["errors"].append("execution_plan_artifact_sha256_mismatch")
    binding = FROZEN_INPUT_BINDINGS.get(run.name)
    if binding:
        if inventory["requests_sha256"] != binding["requests_sha256"]:
            inventory["errors"].append("execution_trace_differs_from_frozen_dataset")
        if not execution_manifest or execution_manifest.get("parent_manifest_sha256") != binding["manifest_sha256"]:
            inventory["errors"].append("execution_parent_manifest_differs_from_frozen_dataset")
        transform = read_json(run / "execution" / "timing_transform.json")
        if not transform or transform.get("parent_plan_sha256") != binding["plan_sha256"]:
            inventory["errors"].append("execution_parent_plan_differs_from_frozen_dataset")
    if len(rows) != expected_requests:
        inventory["errors"].append(f"frozen_trace_count={len(rows)} expected={expected_requests}")
    ids = [row.get("request_id") for row in rows]
    if any(not isinstance(rid, str) or not rid for rid in ids) or len(set(ids)) != len(ids):
        inventory["errors"].append("frozen_trace_ids_missing_or_duplicated")
    inventory["by_id"] = {row.get("request_id"): row for row in rows}
    counts = Counter(source_class(row) for row in rows)
    inventory["by_class"] = {traffic_class: counts[traffic_class] for traffic_class in CLASSES[1:]}
    if set(counts) - {"agent", "request"}:
        inventory["errors"].append("unknown_frozen_traffic_class")
    if rows:
        inventory["agent_request_percent"] = 100 * counts["agent"] / len(rows)
        try:
            intended_percent = FROZEN_GROUP_RATIOS.get(run.name, int(run.name.rsplit("_", 1)[1]))
            if not close(inventory["agent_request_percent"], intended_percent):
                inventory["errors"].append("group_name_request_ratio_mismatch")
        except ValueError:
            pass
    if rows and all(token_count(row.get("expected_prompt_tokens")) for row in rows):
        total = sum(row["expected_prompt_tokens"] for row in rows)
        agent = sum(row["expected_prompt_tokens"] for row in rows if row.get("source_region") == "agent")
        inventory["agent_input_token_percent"] = 100 * agent / total if total else None
    return inventory


def canonical_latencies(row):
    first, send, completed, ready = (row.get(key) for key in
                                    ("first_token_s", "send_s", "completed_s", "effective_ready_s"))
    def elapsed(start, end):
        return (end - start) * 1000 if nonnegative(start) and nonnegative(end) and end >= start else None
    return dict(ttft_ms=elapsed(send, first), ready_ttft_ms=elapsed(ready, first),
                e2e_ms=elapsed(send, completed))


def check_row(row, inventory):
    """Return concise audit failures without exposing request or generated text."""
    errors = []
    rid = row.get("request_id")
    if not isinstance(rid, str) or not rid:
        errors.append("missing_request_id")
    traffic_class = source_class(row)
    if traffic_class not in ("agent", "request"):
        errors.append("unknown_traffic_class")
    if row.get("status") not in ("success", "error", "skipped_dependency", "drain_timeout"):
        errors.append("unknown_terminal_status")
    if not nonnegative(row.get("completed_s")):
        errors.append("invalid_completed_s")
    frozen = inventory["by_id"].get(rid)
    if inventory["by_id"]:
        if frozen is None:
            errors.append("request_not_in_frozen_trace")
        else:
            for key in ("source_region", "session_id", "turn", "expected_prompt_tokens", "source_body_sha256"):
                if key in frozen and row.get(key) != frozen[key]:
                    errors.append("frozen_mismatch_" + key)
    if row.get("status") == "success":
        if row.get("stream_done") is not True or row.get("http_status") != 200:
            errors.append("success_without_complete_http200_stream")
        if row.get("http_attempts") != 1:
            errors.append("success_not_exactly_one_post")
        if row.get("error_type") is not None:
            errors.append("success_with_error_type")
        if not token_count(row.get("prompt_tokens")) or row.get("completion_tokens") != 16:
            errors.append("invalid_success_usage")
        if row.get("prompt_tokens") != row.get("expected_prompt_tokens"):
            errors.append("prompt_token_mismatch")
        meaningful = [row.get(key) for key in ("first_content_s", "first_reasoning_s", "first_tool_delta_s")
                      if nonnegative(row.get(key))]
        if not meaningful or not close(row.get("first_token_s"), min(meaningful), abs_tol=1e-7):
            errors.append("first_token_not_first_meaningful_output")
        for key, value in canonical_latencies(row).items():
            if value is None or not close(row.get(key), value):
                errors.append("invalid_timer_" + key)
        if nonnegative(row.get("first_token_s")) and nonnegative(row.get("completed_s")):
            if row["first_token_s"] > row["completed_s"]:
                errors.append("first_token_after_completion")
        cached = row.get("cached_tokens")
        if cached is not None and (not token_count(cached) or not token_count(row.get("prompt_tokens"))
                                   or cached > row["prompt_tokens"]):
            errors.append("invalid_cached_tokens")
        if row.get("cache_usage_available") != (cached is not None):
            errors.append("cache_usage_flag_mismatch")
    return errors


def load_arm(run, group, method, inventory, validation=False):
    directory = run / "results" / method
    raw_path, summary_path, protocol_path = (directory / name for name in
                                             ("requests.jsonl", "summary.json", "protocol.json"))
    arm = dict(group=group, method=method, directory=str(directory), rows=[], summary=None,
               protocol=None, wall_s=None, raw_sha256=None, warnings=[], audit_errors=[],
               result_state="pending", arm_valid=False, group_comparison_valid=False,
               validation_only=validation)
    if not any(path.is_file() for path in (raw_path, summary_path, protocol_path)):
        runner = inventory["runner_status"] or {}
        if runner.get("state") == "running" and runner.get("method") == method:
            arm["result_state"] = "running"
        return arm
    arm["result_state"] = "running"
    try:
        arm["summary"] = read_json(summary_path)
        arm["protocol"] = read_json(protocol_path)
        summary, protocol = arm["summary"], arm["protocol"]
        if raw_path.is_file():
            arm["rows"], arm["raw_sha256"], arm["warnings"] = read_jsonl_snapshot(raw_path, finalized=summary is not None)
        elif summary is not None:
            arm["audit_errors"].append("summary_without_raw_requests")
        rows = arm["rows"]
        errors = Counter(error for row in rows for error in check_row(row, inventory))
        arm["audit_errors"].extend(f"{error}:{count}" for error, count in sorted(errors.items()))
        ids = [row.get("request_id") for row in rows]
        if len(set(ids)) != len(ids):
            arm["audit_errors"].append("duplicate_request_ids")
        if len(rows) > inventory["expected_requests"]:
            arm["audit_errors"].append("more_terminal_rows_than_expected")
        arm["audit_errors"].extend(inventory["errors"])
        if protocol is not None:
            if protocol.get("policy") != method:
                arm["audit_errors"].append("protocol_policy_mismatch")
            if protocol.get("requests") != inventory["expected_requests"]:
                arm["audit_errors"].append("protocol_request_count_mismatch")
            if protocol.get("replay_mode") != "phase_gated_closed_loop":
                arm["audit_errors"].append("not_phase_gated_closed_loop")
            if protocol.get("max_inflight_per_session") != 1:
                arm["audit_errors"].append("unexpected_session_concurrency")
        if summary is not None:
            if protocol is None:
                arm["audit_errors"].append("missing_protocol")
            if summary.get("policy") != method:
                arm["audit_errors"].append("summary_policy_mismatch")
            if summary.get("requests_sha256") != arm["raw_sha256"]:
                arm["audit_errors"].append("raw_requests_sha256_mismatch")
            wall = summary.get("replay_wall_s")
            completed = [row["completed_s"] for row in rows if nonnegative(row.get("completed_s"))]
            if not finite(wall) or wall <= 0 or not completed or not close(wall, max(completed), abs_tol=1e-6):
                arm["audit_errors"].append("invalid_full_replay_wall")
            else:
                arm["wall_s"] = wall
            successful = [row for row in rows if row.get("status") == "success"]
            expected_counts = dict(terminal_requests=len(rows), successful_requests=len(successful),
                                   failed_requests=sum(row.get("status") == "error" for row in rows),
                                   skipped_dependency_requests=sum(row.get("status") == "skipped_dependency" for row in rows),
                                   drain_timeout_requests=sum(row.get("status") == "drain_timeout" for row in rows))
            for key, value in expected_counts.items():
                if summary.get(key) != value:
                    arm["audit_errors"].append("summary_mismatch_" + key)
            for field in ("input_sha256", "plan_sha256", "replay_mode"):
                if protocol is not None and summary.get(field) != protocol.get(field):
                    arm["audit_errors"].append("summary_protocol_mismatch_" + field)
            for metric in ("ttft", "ready_ttft"):
                computed = distribution([canonical_latencies(row)[metric + "_ms"] for row in successful])
                published = summary.get(metric + "_ms") or {}
                for stat, published_key in (("mean", "mean"), ("median", "p50"), ("p90", "p90"), ("p95", "p95"), ("p99", "p99")):
                    if computed[stat] is not None and not close(computed[stat], published.get(published_key)):
                        arm["audit_errors"].append("summary_quantile_mismatch_" + metric + "_" + stat)
            if len(rows) != inventory["expected_requests"]:
                arm["audit_errors"].append("finalized_trace_incomplete")
            all_successful = len(successful) == inventory["expected_requests"]
            passed_flags = all(summary.get(key) is True for key in ("stream_audit_passed", "performance_comparison_valid"))
            if summary.get("drain_timed_out") is not False or summary.get("phase_gate_failed") is not False:
                passed_flags = False
            arm["arm_valid"] = all_successful and passed_flags and not arm["audit_errors"]
            arm["result_state"] = "complete" if arm["arm_valid"] else "failed"
        if arm["audit_errors"]:
            arm["result_state"] = "invalid"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        arm["result_state"] = "invalid"
        arm["audit_errors"].append(f"{type(exc).__name__}: {exc}")
    return arm


def check_group(arms, inventory):
    """Compare bindings and frozen per-request content across the five policies."""
    finalized = [arm for arm in arms if arm["summary"] is not None and arm["protocol"] is not None]
    errors = []
    status = inventory["runner_status"]
    if inventory["foreign_gpu_detected"]:
        errors.append("foreign_gpu_processes_detected_entire_group_excluded")
    if status is None and finalized:
        errors.append("missing_runner_status")
    elif status is not None:
        if status.get("state") in ("failed", "interrupted"):
            errors.append("runner_state_" + status["state"] + "_entire_group_excluded")
        if status.get("state") == "completed" and set(status.get("completed_methods", [])) != set(METHODS):
            errors.append("completed_runner_missing_lifecycle_audited_methods")
        for arm in arms:
            if arm["arm_valid"] and arm["method"] not in status.get("completed_methods", []):
                arm["arm_valid"] = False
                arm["result_state"] = "running"
                arm["warnings"].append("awaiting_runner_lifecycle_teardown_audit")
    if finalized and inventory["source"] is None:
        errors.append("missing_frozen_execution_trace")
    for key in ("input_sha256", "plan_sha256", "model", "max_inflight", "replay_mode", "requests"):
        values = {json.dumps(arm["protocol"].get(key), sort_keys=True) for arm in finalized}
        if len(values) > 1:
            errors.append("cross_method_protocol_mismatch_" + key)
    for key in ("input_sha256", "plan_sha256"):
        if any(not arm["protocol"].get(key) for arm in finalized):
            errors.append("missing_protocol_binding_" + key)
    if inventory["requests_sha256"]:
        if any(arm["protocol"].get("input_sha256") != inventory["requests_sha256"] for arm in finalized):
            errors.append("protocol_input_not_frozen_execution_trace")
    if finalized:
        if not inventory.get("plan_sha256"):
            errors.append("missing_frozen_execution_plan")
        elif any(arm["protocol"].get("plan_sha256") != inventory["plan_sha256"] for arm in finalized):
            errors.append("protocol_plan_not_frozen_execution_plan")
    signatures = []
    for arm in finalized:
        signatures.append({row.get("request_id"): tuple(row.get(key) for key in
                           ("source_region", "expected_prompt_tokens", "source_body_sha256", "frozen_wire_body_sha256"))
                           for row in arm["rows"]})
    # Compare common IDs while a failed arm may still lack terminal records.
    if signatures:
        reference = signatures[0]
        for signature in signatures[1:]:
            if any(signature[rid] != reference[rid] for rid in set(signature) & set(reference)):
                errors.append("cross_method_request_content_mismatch")
                break
    comparison_valid = (len(arms) == len(METHODS) and all(arm["arm_valid"] for arm in arms)
                        and not errors and status is not None and status.get("state") == "completed")
    for arm in arms:
        arm["group_comparison_valid"] = comparison_valid
        if errors:
            arm["audit_errors"].extend(errors)
            arm["arm_valid"] = False
            arm["result_state"] = "invalid"
    return errors


def metrics_for(arm, inventory, traffic_class):
    rows = [row for row in arm["rows"] if traffic_class == "overall"
            or source_class(row) == traffic_class]
    successful = [row for row in rows if row.get("status") == "success"]
    expected = inventory["expected_requests"] if traffic_class == "overall" else inventory["by_class"].get(traffic_class)
    prompt_complete = all(token_count(row.get("prompt_tokens")) for row in successful)
    completion_complete = all(token_count(row.get("completion_tokens")) for row in successful)
    cached = [row for row in successful if token_count(row.get("cached_tokens"))
              and token_count(row.get("prompt_tokens")) and row["cached_tokens"] <= row["prompt_tokens"]]
    cache_complete = bool(successful) and len(cached) == len(successful) and prompt_complete
    prompts = sum(row["prompt_tokens"] for row in successful) if prompt_complete else None
    completions = sum(row["completion_tokens"] for row in successful) if completion_complete else None
    hits = sum(row["cached_tokens"] for row in cached) if cache_complete else None
    wall = arm["wall_s"]
    protocol = arm["protocol"] or {}
    record = dict(group=arm["group"], method=arm["method"], traffic_class=traffic_class,
        validation_only=arm["validation_only"], result_state=arm["result_state"],
        arm_valid=arm["arm_valid"], group_comparison_valid=arm["group_comparison_valid"],
        expected_requests=expected, terminal_requests=len(rows), successful_requests=len(successful),
        failed_requests=len(rows) - len(successful), error_requests=sum(row.get("status") == "error" for row in rows),
        skipped_dependency_requests=sum(row.get("status") == "skipped_dependency" for row in rows),
        drain_timeout_requests=sum(row.get("status") == "drain_timeout" for row in rows),
        missing_requests=max(0, expected - len(rows)) if expected is not None else None,
        success_fraction_of_expected=len(successful) / expected if expected else None,
        replay_wall_s=wall, successful_requests_per_s=len(successful) / wall if wall else None,
        completion_tokens_per_s=completions / wall if wall and completions is not None else None,
        prompt_tokens_per_s=prompts / wall if wall and prompts is not None else None,
        prompt_tokens=prompts, completion_tokens=completions, cached_tokens=hits,
        cache_usage_requests=len(cached), cache_usage_complete=cache_complete,
        token_weighted_cache_hit_rate=hits / prompts if hits is not None and prompts else None,
        agent_request_percent=inventory["agent_request_percent"],
        agent_input_token_percent=inventory["agent_input_token_percent"],
        ratio_source="frozen_execution_trace" if inventory["source"] else "unavailable",
        max_inflight=protocol.get("max_inflight"), replay_mode=protocol.get("replay_mode"),
        audit_errors="; ".join(arm["audit_errors"]),
        raw_requests_path=str(Path(arm["directory"]) / "requests.jsonl") if arm["raw_sha256"] else None,
        raw_requests_sha256=arm["raw_sha256"])
    for metric in LATENCIES:
        result = distribution([canonical_latencies(row)[metric + "_ms"] for row in successful])
        record.update({f"{metric}_{stat}_ms": result[stat] for stat in STATISTICS})
        record[metric + "_sample_count"] = result["sample_count"]
    return record


def per_request(arms):
    for arm in arms:
        for row in arm["rows"]:
            yield dict({key: row.get(key) for key in REQUEST_FIELDS}, group=arm["group"],
                       method=arm["method"], validation_only=arm["validation_only"],
                       traffic_class=source_class(row),
                       **canonical_latencies(row))


def fmt(value, digits=2):
    if value is None:
        return "—"
    return f"{value:,.{digits}f}" if finite(value) else str(value)


def add_lru_comparisons(rows):
    lookup = {(row["group"], row["method"], row["traffic_class"]): row for row in rows}
    for row in rows:
        baseline = lookup[row["group"], "lru", row["traffic_class"]]
        paired = row["arm_valid"] and baseline["arm_valid"]
        row["paired_with_lru_valid"] = paired
        for output_key, metric, lower_is_better in (
            ("lru_ttft_median_speedup", "ttft_median_ms", True),
            ("lru_ttft_p90_speedup", "ttft_p90_ms", True),
            ("lru_throughput_ratio", "successful_requests_per_s", False)):
            numerator, denominator = ((baseline.get(metric), row.get(metric)) if lower_is_better
                                      else (row.get(metric), baseline.get(metric)))
            row[output_key] = (numerator / denominator if paired and nonnegative(numerator)
                               and finite(denominator) and denominator > 0 else None)


def markdown_table(rows, *, include_group=True, include_class=False):
    columns = [("group", "分组")] if include_group else []
    columns += [("method", "方法")]
    if include_class:
        columns += [("traffic_class", "请求类别")]
    columns += [("result_state", "状态"), ("successful_requests", "成功"),
        ("failed_requests", "失败"), ("missing_requests", "缺失"),
        ("ttft_mean_ms", "TTFT均值ms"), ("ttft_median_ms", "TTFT median ms"),
        ("ttft_p90_ms", "TTFT P90 ms"), ("ttft_p95_ms", "TTFT P95 ms"),
        ("ttft_p99_ms", "TTFT P99 ms"), ("e2e_mean_ms", "E2E均值ms"),
        ("successful_requests_per_s", "成功req/s"), ("token_weighted_cache_hit_rate", "缓存命中率")]
    lines = ["| " + " | ".join(label for _, label in columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key)
            if key == "result_state":
                value = STATES[value]
            elif key == "token_weighted_cache_hit_rate":
                value = fmt(100 * value) + "%" if value is not None else "—"
            elif key.endswith("_ms") or key.endswith("_per_s"):
                value = fmt(value)
            elif value is None:
                value = "—"
            cells.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def make_markdown(output, rows, groups, validation, figures=()):
    overall = [row for row in rows if row["traffic_class"] == "overall"]
    complete = sum(row["arm_valid"] for row in overall)
    title = "报表脚本验证（不属于正式性能实验）" if validation else f"{len(groups)}组×五方法固定热集性能实验"
    notes = [
        "统计直接来自各组 results/<method>/requests.jsonl；warmup 不计入。每组正式分母按冻结数据清单确定，包含冷建和所有后续阶段；不同组不再固定1200请求。",
        "TTFT 为首次有效 content、reasoning 或工具调用增量到实际 POST send 的时间差，沿用 replay 定义；E2E 为 completed_s − send_s。CSV 另列 admission TTFT，未使用 planned TTFT。",
        "均值、median、P90、P95、P99 使用同一批成功请求；分位数在 (n−1)×p 处线性插值。失败包括 error、skipped_dependency 和 drain_timeout；缺失单列。",
        "吞吐为成功完成请求数除以从调度原点到最后终态的整段 replay wall，包含排队、阶段切换、冷建和 drain；分层指标共用整段时长。",
        "缓存命中率为成功请求的 Σcached_tokens / Σprompt_tokens；只在全部成功请求都有合法缓存用量时计算，缺失用量不补零。",
        "X轴比例按请求数定义（ratio_basis=request_count），另录 Agent 输入 token 占比。未跨组平均分位数，也未将不同混合比例合并成整体延迟。",
        "性能图只绘制五方法全部完成、逐请求与 runner 生命周期审计通过的组；检测到外部 GPU 进程或 runner 失败/中断时整组排除。完整五方法比较还要求组内输入、plan、模型和并发一致。",
        "相对 LRU 的 median/P90 加速比为同组 LRU延迟/方法延迟，吞吐倍率为同组 方法吞吐/LRU吞吐；只有双方都通过审计才计算。",
        "每组每方法单seed、单次运行；图中为观测值，无误差条、跨重复运行置信区间或可持续峰值吞吐声明。",
    ]
    if validation:
        notes[0] = "本目录只验证报表功能，所有表格和图片均为验证产物，不纳入新的55次正式实验。"
    lines = [f"# {title}", "", f"已通过审计：{complete}/{len(overall)} 个方法运行。", ""]
    lines += [f"- {note}" for note in notes]
    lines += ["", "所有延迟单位均为毫秒；`—` 表示不可得。完整字段见 metrics.csv；逐请求重算指标见 per_request_metrics.csv；原始路径及 SHA256 见 report_audit.json。", ""]
    lines += markdown_table(overall)
    lines += ["", "分层表位于 groups/<group>.md；同组相对LRU倍率见 paired_lru_metrics.csv；PNG 与 PDF 图位于 figures/。", ""]
    atomic_text(output / "summary.md", "\n".join(lines))
    for group in groups:
        subset = [row for row in rows if row["group"] == group]
        group_lines = [f"# {title} / {group}", "", "正式分母包含冷建阶段；缓存用量缺失记为不可得。分层 req/s 的分母仍为该方法完整 replay wall。", ""]
        if validation:
            group_lines[2] = "本页为报表验证产物，不纳入正式实验。"
        group_image = output / "figures" / f"{group}_comparison.png"
        if str(group_image) in figures:
            group_lines += [f"![五方法完整组对比](../figures/{group}_comparison.png)", "",
                            f"[下载PDF](../figures/{group}_comparison.pdf)", ""]
        group_lines += markdown_table([row for row in subset if row["traffic_class"] == "overall"], include_group=False)
        group_lines += ["", "## 同组相对 LRU", "", "倍率大于1表示该方法更优；不比较不同请求比例之间的倍率。", "",
                        "| 方法 | TTFT median加速比 | TTFT P90加速比 | 吞吐倍率 |", "| --- | --- | --- | --- |"]
        for row in subset:
            if row["traffic_class"] == "overall":
                group_lines.append("| " + " | ".join([row["method"], *[fmt(row[key], 3) for key in
                    ("lru_ttft_median_speedup", "lru_ttft_p90_speedup", "lru_throughput_ratio")]]) + " |")
        group_lines += ["", "## 普通请求与 Agent 请求", ""]
        group_lines += markdown_table([row for row in subset if row["traffic_class"] != "overall"], include_group=False, include_class=True)
        group_lines += ["", "## E2E 与 admission TTFT", "", "| 方法 | 请求类别 | E2E median ms | E2E P90 ms | E2E P95 ms | E2E P99 ms | admission TTFT均值ms | admission TTFT median ms | admission TTFT P90 ms |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for row in subset:
            group_lines.append("| " + " | ".join([row["method"], row["traffic_class"], *[fmt(row[key]) for key in
                ("e2e_median_ms", "e2e_p90_ms", "e2e_p95_ms", "e2e_p99_ms", "ready_ttft_mean_ms", "ready_ttft_median_ms", "ready_ttft_p90_ms")]]) + " |")
        atomic_text(output / "groups" / (group + ".md"), "\n".join(group_lines) + "\n")


def make_figures(output, rows, groups, validation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 180})
    directory = output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    saved = []
    suffix = " | REPORTER VALIDATION ONLY" if validation else ""
    lookup = {(row["group"], row["method"], row["traffic_class"]): row for row in rows}

    def save(fig, name):
        for extension in ("png", "pdf"):
            path = directory / f"{name}.{extension}"
            temporary = directory / f".{name}.tmp.{extension}"
            fig.savefig(temporary, bbox_inches="tight", facecolor="white")
            temporary.replace(path)
            saved.append(str(path))
        plt.close(fig)

    def plot_lines(ax, key, *, traffic_class="overall", scale=1):
        any_values = False
        for method in METHODS:
            x, y = [], []
            for index, group in enumerate(groups):
                row = lookup[group, method, traffic_class]
                x.append(FROZEN_GROUP_RATIOS[group])
                value = row.get(key)
                value = value * scale if row["group_comparison_valid"] and finite(value) else float("nan")
                y.append(value)
                any_values |= math.isfinite(value)
            ax.plot(x, y, color=COLORS[method], marker="o", markersize=4, linewidth=1.7, label=method.upper())
        ax.set_xlabel("Agent share of requests (%)")
        positions = [FROZEN_GROUP_RATIOS[group] for group in groups]
        ax.set_xticks(positions)
        padding = max(3, (max(positions) - min(positions)) * .04)
        ax.set_xlim(min(positions) - padding, max(positions) + padding)
        ax.grid(axis="y", color="#e5e7eb", linewidth=.7)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        if not any_values:
            ax.text(.5, .5, "No complete audited groups", ha="center", va="center", transform=ax.transAxes, color="#6b7280")

    # A compact view remains useful while only one complete request mix exists.
    for group in groups:
        group_rows = [lookup[group, method, "overall"] for method in METHODS]
        chart_name = f"{group}_comparison"
        if not all(row["group_comparison_valid"] for row in group_rows):
            for extension in ("png", "pdf"):
                (directory / f"{chart_name}.{extension}").unlink(missing_ok=True)
            continue
        fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.8), constrained_layout=True)
        metrics = [
            ("ttft_mean_ms", "TTFT mean", "Milliseconds (lower is better)", 1, 1),
            ("ttft_median_ms", "TTFT median", "Milliseconds (lower is better)", 1, 1),
            ("ttft_p90_ms", "TTFT P90", "Milliseconds (lower is better)", 1, 1),
            ("successful_requests_per_s", "Completed throughput", "Requests / full replay second (higher is better)", 1, 3),
            ("token_weighted_cache_hit_rate", "Prefix cache hit rate", "Cached input tokens / input tokens (%)", 100, 2),
        ]
        for ax, (key, title, xlabel, scale, digits) in zip(axes.flat, metrics):
            values = [row.get(key) * scale if finite(row.get(key)) else None for row in group_rows]
            y = np.arange(len(METHODS))
            bars = ax.barh(y, [value if value is not None else 0 for value in values],
                           color=[COLORS[method] for method in METHODS], height=.63)
            ax.set_yticks(y, [method.upper() for method in METHODS], fontsize=9)
            ax.invert_yaxis()
            ax.set_title(title, fontsize=12, loc="left", pad=10)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.grid(axis="x", color="#e5e7eb", linewidth=.7)
            ax.set_axisbelow(True)
            upper = 100 if scale == 100 else max([value for value in values if value is not None] or [1]) * 1.22
            ax.set_xlim(0, upper if upper > 0 else 1)
            for bar, value in zip(bars, values):
                label = "NA" if value is None else f"{value:,.{digits}f}" + ("%" if scale == 100 else "")
                ax.annotate(label, (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                            xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=9)
        axes[1, 2].axis("off")
        share = group_rows[0]["agent_request_percent"]
        expected = group_rows[0]["expected_requests"]
        notes = (f"Agent request share: {share:.4f}%\n"
                 f"All 5 methods: {expected:,}/{expected:,} successful\n\n"
                 "All formal phases included, including cold build.\n"
                 "Warmup excluded; full replay wall denominator.\n"
                 "Cache usage unavailable = NA.\n\n"
                 "Single seed, single replay; no error bars.")
        axes[1, 2].text(.02, .96, notes, ha="left", va="top", transform=axes[1, 2].transAxes,
                        fontsize=10, linespacing=1.55, color="#374151")
        fig.suptitle(f"Five-policy comparison | Agent requests {share}%" + suffix, fontsize=15)
        save(fig, chart_name)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, [
        ("ttft_mean_ms", "TTFT mean"), ("ttft_median_ms", "TTFT median"),
        ("ttft_p90_ms", "TTFT P90"), ("ttft_p95_ms", "TTFT P95"),
        ("ttft_p99_ms", "TTFT P99"), ("e2e_mean_ms", "E2E mean")]):
        plot_lines(ax, key)
        ax.set_title(title)
        ax.set_ylabel("Latency (ms)")
    axes[0, 0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Formal request latency, all phases included" + suffix, fontsize=15)
    save(fig, "latency_by_agent_request_share")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7), constrained_layout=True)
    for ax, key, title, ylabel, scale in [
        (axes[0], "successful_requests_per_s", "Successful completed requests", "Requests / full replay second", 1),
        (axes[1], "completion_tokens_per_s", "Output token throughput", "Output tokens / full replay second", 1),
        (axes[2], "token_weighted_cache_hit_rate", "Token-weighted prefix cache hit rate", "Cached input tokens / input tokens (%)", 100)]:
        plot_lines(ax, key, scale=scale)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=9)
    axes[2].set_ylim(0, 100)
    fig.suptitle("Full-wall throughput and prefix cache reuse" + suffix, fontsize=15)
    save(fig, "throughput_and_cache_hit_rate")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7), constrained_layout=True)
    for ax, key, title in (
        (axes[0], "lru_ttft_median_speedup", "TTFT median speedup: LRU / method"),
        (axes[1], "lru_ttft_p90_speedup", "TTFT P90 speedup: LRU / method"),
        (axes[2], "lru_throughput_ratio", "Throughput ratio: method / LRU")):
        plot_lines(ax, key)
        ax.axhline(1, color="#6b7280", linestyle="--", linewidth=1, zorder=0)
        ax.set_title(title)
        ax.set_ylabel("Ratio to LRU (higher is better)")
    axes[0].legend(fontsize=9)
    fig.suptitle("Paired within the same request mix; single seed, single replay, no error bars" + suffix, fontsize=13)
    save(fig, "relative_to_lru")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for row_index, traffic_class in enumerate(("request", "agent")):
        for col, (key, title) in enumerate((("ttft_mean_ms", "TTFT mean"), ("ttft_median_ms", "TTFT median"), ("ttft_p90_ms", "TTFT P90"))):
            ax = axes[row_index, col]
            plot_lines(ax, key, traffic_class=traffic_class)
            ax.set_title(f"{traffic_class.upper()}: {title}")
            ax.set_ylabel("Latency (ms)")
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Latency by source traffic class, all phases included" + suffix, fontsize=15)
    save(fig, "latency_by_traffic_class")

    from matplotlib.colors import ListedColormap
    codes = {"pending": 0, "running": 1, "complete": 2, "failed": 3, "invalid": 4}
    background = ["#f3f4f6", "#dbeafe", "#d1fae5", "#fee2e2", "#fed7aa"]
    matrix = np.array([[codes[lookup[group, method, "overall"]["result_state"]] for method in METHODS] for group in groups])
    fig, ax = plt.subplots(figsize=(10, max(3.5, len(groups) * .55 + 1.4)), constrained_layout=True)
    ax.imshow(matrix, cmap=ListedColormap(background), vmin=-.5, vmax=4.5, aspect="auto")
    ax.set_xticks(range(len(METHODS)), [method.upper() for method in METHODS])
    ax.set_yticks(range(len(groups)), [f"{FROZEN_GROUP_RATIOS[group]:.4f}%" for group in groups])
    ax.set_ylabel("Agent share of requests")
    ax.set_title("Run completeness: successful / expected; failures shown separately" + suffix, pad=15)
    for group_index, group in enumerate(groups):
        for method_index, method in enumerate(METHODS):
            row = lookup[group, method, "overall"]
            label = f"{row['successful_requests']}/{row['expected_requests']}"
            if row["failed_requests"]:
                label += f"; failed={row['failed_requests']}"
            label += "\n" + row["result_state"]
            ax.text(method_index, group_index, label, ha="center", va="center", fontsize=9, color="#111827")
    ax.set_xticks(np.arange(-.5, len(METHODS), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(groups), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)
    save(fig, "run_completeness")
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "attempt01")
    parser.add_argument("--output", type=Path, help="Default: ROOT/reports")
    parser.add_argument("--groups", nargs="+", help="Default: main ratio groups from dataset manifest")
    parser.add_argument("--dataset-manifest", type=Path, required=True, help="Immutable rebuilt suite_manifest.json")
    parser.add_argument("--validation", action="store_true", help="Mark every artifact as reporter validation; never formal results")
    parser.add_argument("--no-plots", action="store_true", help="Write tables/audit only")
    parser.add_argument("--require-complete", action="store_true", help="Exit 2 unless all selected groups have five valid runs")
    args = parser.parse_args(argv)
    dataset = read_json(args.dataset_manifest)
    if not dataset or not dataset.get("groups"):
        parser.error("Dataset manifest must include frozen ratio groups")
    for item in dataset["groups"]:
        name = item["group"]
        if item.get("group_kind") == "anchor":
            continue
        group_manifest = args.dataset_manifest.parent / item["manifest"]["path"]
        if sha256(group_manifest.read_bytes()) != item["manifest"]["sha256"]:
            parser.error(f"Frozen input manifest changed: {name}")
        frozen = read_json(group_manifest)
        artifacts = frozen["artifacts"]
        for key in ("requests.jsonl", "plans/seed_0.json"):
            artifact = artifacts[key]
            if sha256((group_manifest.parent / artifact["path"]).read_bytes()) != artifact["sha256"]:
                parser.error(f"Frozen input artifact changed: {name}/{key}")
        FROZEN_INPUT_BINDINGS[name] = dict(manifest_sha256=item["manifest"]["sha256"],
            requests_sha256=artifacts["requests.jsonl"]["sha256"],
            plan_sha256=artifacts["plans/seed_0.json"]["sha256"])
        FROZEN_GROUP_COUNTS[name] = item["requests"]
        FROZEN_GROUP_RATIOS[name] = item["true_agent_request_percent"]
    if args.groups is None:
        args.groups = list(FROZEN_GROUP_COUNTS)
    if set(args.groups) - set(FROZEN_GROUP_COUNTS):
        parser.error("Only groups explicitly bound to the dataset manifest can be reported")
    if len(set(args.groups)) != len(args.groups):
        parser.error("duplicate group")
    root = args.root.resolve()
    if not root.is_dir():
        parser.error("--root must already exist")
    output = (args.output or root / "reports").resolve()
    output.mkdir(parents=True, exist_ok=True)
    previous = read_json(output / "report_audit.json")
    if previous is not None and previous.get("validation_only") != args.validation:
        parser.error("formal and validation reports must use different output directories")
    groups = sorted(args.groups, key=lambda group: int(group.rsplit("_", 1)[1]))
    arms, inventories, group_errors = [], {}, {}
    for group in groups:
        run = root / "runs" / group
        inventory = load_inventory(run, FROZEN_GROUP_COUNTS[group])
        inventories[group] = inventory
        group_arms = [load_arm(run, group, method, inventory, args.validation) for method in METHODS]
        group_errors[group] = check_group(group_arms, inventory)
        arms.extend(group_arms)
    rows = [metrics_for(arm, inventories[arm["group"]], traffic_class) for arm in arms for traffic_class in CLASSES]
    add_lru_comparisons(rows)
    write_csv(output / "metrics.csv", CSV_FIELDS, rows)
    write_csv(output / "overall_metrics.csv", CSV_FIELDS, [row for row in rows if row["traffic_class"] == "overall"])
    write_csv(output / "class_metrics.csv", CSV_FIELDS, [row for row in rows if row["traffic_class"] != "overall"])
    paired_fields = ["group", "method", "traffic_class", "validation_only", "result_state", "paired_with_lru_valid",
                     "lru_ttft_median_speedup", "lru_ttft_p90_speedup", "lru_throughput_ratio"]
    write_csv(output / "paired_lru_metrics.csv", paired_fields, rows)
    write_csv(output / "per_request_metrics.csv", REQUEST_FIELDS, per_request(arms))
    inventory_rows = [dict(group=group, expected_requests=inventory["expected_requests"],
        expected_agent_requests=inventory["by_class"].get("agent"), expected_ordinary_requests=inventory["by_class"].get("request"),
        agent_request_percent=inventory["agent_request_percent"], agent_input_token_percent=inventory["agent_input_token_percent"],
        ratio_basis="request_count", frozen_execution_trace=inventory["source"],
        frozen_execution_trace_sha256=inventory["requests_sha256"], audit_errors="; ".join(inventory["errors"]),
        frozen_execution_plan=inventory["plan_source"], frozen_execution_plan_sha256=inventory["plan_sha256"],
        runner_state=(inventory["runner_status"] or {}).get("state"),
        runner_status_sha256=inventory["runner_status_sha256"], foreign_gpu_detected=inventory["foreign_gpu_detected"],
        foreign_gpu_sha256=inventory["foreign_gpu_sha256"],
        validation_only=args.validation) for group, inventory in inventories.items()]
    write_csv(output / "group_inventory.csv", list(inventory_rows[0]), inventory_rows)
    for group in groups:
        write_csv(output / "groups" / (group + ".csv"), CSV_FIELDS, [row for row in rows if row["group"] == group])
    figures = [] if args.no_plots else make_figures(output, rows, groups, args.validation)
    make_markdown(output, rows, groups, args.validation, figures)
    source_measurements = []
    for arm in arms:
        sources = {}
        for name in ("requests.jsonl", "summary.json", "protocol.json"):
            path = Path(arm["directory"]) / name
            if path.is_file():
                sources[name] = dict(path=str(path), sha256=arm["raw_sha256"] if name == "requests.jsonl" else sha256(path.read_bytes()))
        source_measurements.append({key: arm[key] for key in ("group", "method", "result_state", "arm_valid", "group_comparison_valid", "warnings", "audit_errors")}
                                   | dict(sources=sources))
    valid = sum(arm["arm_valid"] for arm in arms)
    all_complete = valid == len(arms) and all(arm["group_comparison_valid"] for arm in arms)
    audit = dict(schema="flexkv.performance_11x5_report.v1", created_utc=datetime.now(timezone.utc).isoformat(),
        root=str(root), output=str(output), validation_only=args.validation,
        source_script_sha256=sha256(Path(__file__).read_bytes()), groups=groups, methods=list(METHODS),
        expected_requests_per_group_method={g:FROZEN_GROUP_COUNTS[g] for g in groups},
        dataset_manifest_path=str(args.dataset_manifest.resolve()), dataset_manifest_sha256=sha256(args.dataset_manifest.read_bytes()),
        parent_report_sha256=PARENT_REPORT_SHA256, valid_arms=valid, expected_arms=len(arms),
        all_selected_comparisons_complete_valid=all_complete, raw_measurement_sources=source_measurements,
        cross_method_audit_errors=group_errors, figures=figures,
        group_runner_audits={group: dict(
            execution_plan_path=inventory["plan_source"], execution_plan_sha256=inventory["plan_sha256"],
            runner_status_path=str(root / "runs" / group / "status.json"),
            runner_state=(inventory["runner_status"] or {}).get("state"),
            lifecycle_completed_methods=(inventory["runner_status"] or {}).get("completed_methods", []),
            runner_status_sha256=inventory["runner_status_sha256"],
            foreign_gpu_processes_path=str(root / "runs" / group / "foreign_gpu_processes.json"),
            foreign_gpu_detected=inventory["foreign_gpu_detected"], foreign_gpu_sha256=inventory["foreign_gpu_sha256"])
            for group, inventory in inventories.items()},
        definitions=dict(ttft="first meaningful content/reasoning/tool output minus POST send, milliseconds",
            e2e="terminal HTTP completion minus POST send, milliseconds",
            ready_ttft="first meaningful output minus closed-loop admission, milliseconds",
            cohort="all successful terminal requests; missing metric makes that entire metric unavailable",
            failed_requests="all non-success terminal rows, including errors, skipped dependencies and drain timeouts",
            missing_requests="expected frozen request count minus observed terminal rows",
            quantile="linear interpolation at (n-1)*p; median=P50", ratio_basis="request_count",
            throughput="successful completed requests / full replay wall from scheduling origin through last terminal row",
            class_throughput="class successful completed requests / same full replay wall as overall",
            cache_hit_rate="sum successful cached input tokens / sum successful prompt tokens; complete usage required",
            warmup="excluded by exact formal results path selection", cold_build="all formal phases retained",
            planned_latency="not used in closed-loop benchmark", across_group_quantiles="not aggregated",
            paired_lru="same group/class only; median and P90 are LRU latency / method latency; throughput is method / LRU",
            figure_eligibility="five-method groups fully completed and audited, including runner lifecycle; foreign GPU processes or failed/interrupted runner exclude entire group",
            repetitions="single seed, single observed replay per group/method; no error bars, repeat-derived confidence interval or peak capacity claim"))
    write_json(output / "report_audit.json", audit)
    print(json.dumps(dict(status="complete" if all_complete else "partial", validation_only=args.validation,
                          valid_arms=valid, expected_arms=len(arms), output=str(output)), ensure_ascii=False))
    return 2 if args.require_complete and not all_complete else 0


if __name__ == "__main__":
    raise SystemExit(main())
