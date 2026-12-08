#!/usr/bin/env python3
"""Validate release-plan GPU units and report complete-wall goodput, not capacity."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    x = (len(values) - 1) * q
    i = math.floor(x)
    return values[i] + (x - i) * (values[min(i + 1, len(values) - 1)] - values[i])


def write_csv(path, records):
    records = list(records)
    if not records:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def verify(unit, experiment, original):
    path = Path(unit["result_dir"])
    protocol = json.loads((path / "protocol.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    plan_path = Path(experiment["plans"][unit["plan_index"]]["frozen_path"])
    plan = json.loads(plan_path.read_text())
    assert sha(plan_path) == unit["plan_sha256"] == experiment["plans"][unit["plan_index"]]["sha256"]
    releases = {r["request_id"]: r["planned_release_s"] for r in plan["releases"]}
    actual = rows(path / "requests.jsonl")
    by_id = {r["request_id"]: r for r in actual}
    assert len(by_id) == len(actual) == len(original) and by_id.keys() == original.keys()
    assert protocol["plan_sha256"] == summary["plan_sha256"] == unit["plan_sha256"]
    assert protocol["input_sha256"] == summary["input_sha256"] == experiment["frozen_input_sha256"]
    assert protocol["replay_mode"] == summary["replay_mode"] == unit["mode"]
    assert sha(path / "requests.jsonl") == summary["requests_sha256"] == unit["requests_sha256"]
    for rid, record in by_id.items():
        source = original[rid]
        assert record["source_region"] == source["region"]
        assert record["frozen_wire_body_sha256"] == digest(source["body"])
        assert record["rendered_token_ids_sha256"] == source["rendered_token_ids_sha256"]
        assert record["planned_release_s"] == releases[rid]
        if record["status"] != "success":
            continue
        expected_ready = releases[rid]
        if unit["mode"] == "causal" and source["predecessor_request_id"]:
            predecessor = by_id[source["predecessor_request_id"]]
            assert predecessor["status"] == "success"
            expected_ready = max(expected_ready, predecessor["completed_s"] + source["predecessor_gap_s"])
        assert math.isclose(record["effective_ready_s"], expected_ready, abs_tol=1e-6)
        assert record["prompt_tokens"] == source["expected_prompt_tokens"]
        assert record["completion_tokens"] == 16 and record["stream_done"]
        assert record["http_attempts"] == 1 and record["http_status"] == 200
        assert record["send_s"] + 1e-5 >= expected_ready
        for key, start in (("ttft_ms", record["send_s"]), ("ready_ttft_ms", expected_ready),
                           ("planned_ttft_ms", releases[rid])):
            assert math.isclose(record[key], 1000 * (record["first_token_s"] - start), abs_tol=1e-3)
    wall = max(r["completed_s"] for r in actual) - min(releases.values())
    assert math.isclose(wall, summary["replay_wall_s"], abs_tol=1e-3)
    return actual, wall, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    experiment = json.loads((args.run / "protocol.json").read_text())
    selection = json.loads((args.run / "selection.json").read_text())
    source = args.root / "data/requests.jsonl"
    assert sha(source) == experiment["frozen_input_sha256"]
    original = {r["request_id"]: r for r in rows(source)}
    metrics, curves, verified, plot_data, feedback_diagnostics = [], [], [], [], []
    for unit in selection["units"]:
        actual, wall, summary = verify(unit, experiment, original)
        all_success = all(r["status"] == "success" for r in actual)
        verified.append(dict(method=unit["method"], plan_index=unit["plan_index"],
            terminal_requests=len(actual), all_successful=all_success,
            status_counts=dict(Counter(r["status"] for r in actual)),
            plan_sha256=unit["plan_sha256"], compiler_changes=len(unit["compiler_cache_changed_files"])))
        native_snapshot = json.loads((Path(unit["result_dir"]) / "native_snapshot.json").read_text())
        feedback_diagnostics.append(dict(method=unit["method"], plan_index=unit["plan_index"],
            execution_order=unit.get("execution_order"),
            config=experiment["configs"][unit["method"]],
            native_controller=native_snapshot.get("controller"),
            native_counters=native_snapshot.get("counters"),
            compiler_cache_changed_files=unit["compiler_cache_changed_files"]))
        for region in ("all", "agent", "request"):
            subset = [r for r in actual if region == "all" or r["source_region"] == region]
            good = [r for r in subset if r["status"] == "success"]
            known = bool(good) and all(r.get("cached_tokens") is not None for r in good)
            prompt = sum(r["prompt_tokens"] for r in good)
            cached = sum(r["cached_tokens"] for r in good) if known else None
            metric = dict(method=unit["method"], plan_index=unit["plan_index"], mode=unit["mode"],
                region=region, execution_order=unit.get("execution_order"),
                capacity_feedback=experiment["configs"][unit["method"]].get("capacity_feedback"),
                compiler_changed_files=len(unit["compiler_cache_changed_files"]),
                planned=len(subset), successful=len(good), failed=len(subset)-len(good),
                comparison_valid=all_success, prompt_tokens=prompt, cached_tokens=cached,
                hit_rate_pct=100 * cached / prompt if prompt and known else None, replay_wall_s=wall)
            for key in ("ttft_ms", "ready_ttft_ms", "planned_ttft_ms", "client_wait_ms", "concurrency_wait_ms"):
                values = [r[key] for r in good if r.get(key) is not None]
                metric[key + "_mean"] = sum(values) / len(values) if values else None
                for percentile in (50, 90, 95, 99):
                    metric[f"{key}_p{percentile}"] = quantile(values, percentile / 100)
            metrics.append(metric)
            for key in ("ttft_ms", "ready_ttft_ms", "planned_ttft_ms"):
                for threshold in range(100, 30001, 100):
                    count = sum(r[key] <= threshold for r in good)
                    curves.append(dict(method=unit["method"], plan_index=unit["plan_index"], mode=unit["mode"],
                        region=region, metric=key, threshold_ms=threshold, within_limit=count,
                        planned=len(subset), replay_wall_s=wall, goodput_requests_s=count / wall,
                        fraction_of_planned=count / len(subset) if subset else None,
                        capacity_claim=False, comparison_valid=all_success))
            plot_data.append((unit, region, good, metric))
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "metrics.csv", metrics)
    write_csv(out / "slo_goodput.csv", curves)
    comparisons = []
    comparison_keys = ["hit_rate_pct", "cached_tokens", "replay_wall_s"]
    comparison_keys += [f"{metric}_{stat}" for metric in
        ("ttft_ms", "ready_ttft_ms", "planned_ttft_ms", "client_wait_ms", "concurrency_wait_ms")
        for stat in ("mean", "p50", "p90", "p95", "p99")]
    for item in metrics:
        for reference in metrics:
            if (item["method"] == reference["method"] or item["plan_index"] != reference["plan_index"]
                    or item["region"] != reference["region"]):
                continue
            for key in comparison_keys:
                value, base = item.get(key), reference.get(key)
                if value is None or base is None:
                    continue
                comparisons.append(dict(method=item["method"], reference=reference["method"],
                    plan_index=item["plan_index"], region=item["region"], metric=key,
                    value=value, reference_value=base, delta=value-base,
                    relative_change_pct=100*(value-base)/base if base else None,
                    comparison_valid=item["comparison_valid"] and reference["comparison_valid"],
                    compiler_changes_method=item["compiler_changed_files"],
                    compiler_changes_reference=reference["compiler_changed_files"]))
    for item in curves:
        if item["threshold_ms"] not in (1000, 2000, 5000, 10000, 20000, 30000):
            continue
        for reference in curves:
            if (item["method"] == reference["method"] or item["plan_index"] != reference["plan_index"]
                    or item["region"] != reference["region"] or item["metric"] != reference["metric"]
                    or item["threshold_ms"] != reference["threshold_ms"]):
                continue
            value, base = item["goodput_requests_s"], reference["goodput_requests_s"]
            unit_index = {(u["method"], u["plan_index"]): u for u in selection["units"]}
            comparisons.append(dict(method=item["method"], reference=reference["method"],
                plan_index=item["plan_index"], region=item["region"],
                metric=f"{item['metric']}_goodput_le_{item['threshold_ms']}ms", value=value,
                reference_value=base, delta=value-base,
                relative_change_pct=100*(value-base)/base if base else None,
                comparison_valid=item["comparison_valid"] and reference["comparison_valid"],
                compiler_changes_method=len(unit_index[(item["method"],item["plan_index"])]["compiler_cache_changed_files"]),
                compiler_changes_reference=len(unit_index[(reference["method"],reference["plan_index"])]["compiler_cache_changed_files"])))
    write_csv(out / "pairwise_comparisons.csv", comparisons)
    (out / "feedback_diagnostics.json").write_text(json.dumps(feedback_diagnostics, ensure_ascii=False, indent=2)+"\n")
    report = dict(schema="flexkv.revision_analysis.v1", verified_units=verified,
        completed_units=len(verified), planned_units=experiment["planned_units"],
        all_planned_units_complete=len(verified) == experiment["planned_units"],
        capacity_claim=False, estimand="One frozen planned workload, complete-wall threshold goodput",
        limitations=["Fixed-context independent requests are not a dependent Agent execution.",
            "A frozen external release plan does not fix internal GPU scheduling or actual POST order.",
            "Full-wall goodput includes all planned gaps and draining; not sustainable serving capacity.",
            "One seed is exploratory; paired repeated plans are needed for a stable conclusion.",
            "New total-benefit feedback is exploratory; a positive predicted hit benefit is not a guarantee of lower GPU latency.",
            "Methods execute in the recorded fixed order; shared compiler caches and measurement-time JIT changes limit small latency claims.",
            "TTFT includes POST-to-first-output; ready TTFT also includes client concurrency waiting."],
        new_feedback_deployed=experiment.get("new_feedback_deployed", False),
        method_order=experiment.get("method_order", experiment["methods"]),
        interpretation="Report failures and compiler changes; never silently select the best retry or seed")
    (out / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if not args.no_plots and plot_data:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for index in sorted({u["plan_index"] for u in selection["units"]}):
            for region in ("all", "agent", "request"):
                selected = [p for p in plot_data if p[0]["plan_index"] == index and p[1] == region]
                fig, ax = plt.subplots(figsize=(6, 4))
                for unit, _, good, _metric in selected:
                    values = sorted(r["ready_ttft_ms"] / 1000 for r in good)
                    if values:
                        ax.step(values, [(i + 1) / len(values) for i in range(len(values))],
                                where="post", label=unit["method"])
                ax.set(xlabel="Time to first output from eligibility (s)", ylabel="Cumulative fraction",
                       title=f"{region} / plan {index}")
                ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(out / f"plan_{index:02d}_{region}_ready_ttft_ecdf.pdf")
                plt.close(fig)
                fig, ax = plt.subplots(figsize=(6, 4))
                for unit, _, good, _metric in selected:
                    values = sorted(r["ttft_ms"] / 1000 for r in good)
                    if values:
                        ax.step(values, [(i + 1) / len(values) for i in range(len(values))],
                                where="post", label=unit["method"])
                ax.set(xlabel="POST-to-first-output time (s)", ylabel="Cumulative fraction",
                       title=f"{region} / plan {index}")
                ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(out / f"plan_{index:02d}_{region}_ttft_ecdf.pdf")
                plt.close(fig)
                fig, ax = plt.subplots(figsize=(6, 4))
                for unit, _, _good, _metric in selected:
                    matching = [c for c in curves if c["method"] == unit["method"] and c["plan_index"] == index
                                and c["region"] == region and c["metric"] == "ready_ttft_ms"]
                    ax.plot([c["threshold_ms"] / 1000 for c in matching],
                            [c["goodput_requests_s"] for c in matching], label=unit["method"])
                ax.set(xlabel="First-output time limit (s)", ylabel="Full-replay goodput (requests/s)",
                       title=f"{region} / plan {index}")
                ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(out / f"plan_{index:02d}_{region}_ready_slo_goodput.pdf")
                plt.close(fig)
                fig, ax = plt.subplots(figsize=(6, 4))
                for unit, _, _good, _metric in selected:
                    matching = [c for c in curves if c["method"] == unit["method"] and c["plan_index"] == index
                                and c["region"] == region and c["metric"] == "ttft_ms"]
                    ax.plot([c["threshold_ms"] / 1000 for c in matching],
                            [c["goodput_requests_s"] for c in matching], label=unit["method"])
                ax.set(xlabel="POST-to-first-output limit (s)", ylabel="Full-replay goodput (requests/s)",
                       title=f"{region} / plan {index}")
                ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(out / f"plan_{index:02d}_{region}_slo_goodput.pdf")
                plt.close(fig)

    print(json.dumps(dict(output=str(out), units=len(verified), complete=report["all_planned_units_complete"])))


if __name__ == "__main__":
    main()
