#!/usr/bin/env python3
"""CPU-only fixed-target native KV replay; never a latency/SLO model.

The native vLLM manager and the frozen minimum-ratio policy are real. Tensor
shapes are metadata surrogates that reproduce an audited packed native geometry;
no model weights, GPU tensors, decode, queueing, or concurrent requests are run.
"""
from __future__ import annotations

import argparse
import array
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent.parent.resolve()
SOURCE = Path(os.environ.get("FLEXCACHE_SOURCE_ROOT", str(BASE / "src"))).resolve()



def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    path = Path(path)
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read_geometry(path):
    if path.suffix in (".jsonl", ".gz"):
        for event in read_jsonl(path):
            value = event.get("snapshot", {}).get("geometry")
            if value:
                return value
        raise ValueError(f"No snapshot geometry in {path}")
    value = json.loads(path.read_text())
    return value.get("geometry", value.get("snapshot", {}).get("geometry", value))


def read_classifications(path):
    if path.suffix in (".jsonl", ".gz"):
        rows = list(read_jsonl(path))
        result = {}
        for row in rows:
            rid = row["request_id"]
            if rid in result:
                raise ValueError(f"Duplicate classification request ID: {rid}")
            result[rid] = row
        return result, {}
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Classifications must be request-ID-keyed JSON or request-ID-keyed JSONL rows")
    return value.get("classifications", value), value.get("provenance", {})


def build_manager(api, geometry, validate_cache_geometry):
    from native_support import planner_config
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
    from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
    groups = []
    windows = {1: 128, 2: 128, 3: 8, 4: 128}
    if len(geometry["cache_groups"]) != 5:
        raise ValueError("Only the frozen audited five-group production geometry is supported")
    for index, group in enumerate(geometry["cache_groups"]):
        specs = {}
        for layer in group["layers"]:
            kwargs = dict(block_size=group["block_size"], num_kv_heads=1,
                          head_size=1, dtype=api.torch.uint8,
                          page_size_padded=layer["page_size_bytes"],
                          # Preserve the observed padding when replaying a
                          # recording made with an earlier native planner.
                          block_stride_alignment=geometry["bytes_per_physical_slot"])
            if index:
                kwargs["sliding_window"] = windows[index]
            specs[layer["name"]] = getattr(api, group["spec"])(**kwargs)
        groups.append(api.KVCacheGroupSpec(list(specs), api.UniformTypeKVCacheSpecs.from_specs(specs)))
    num_blocks = geometry["native_total_blocks"]
    worker = get_kv_cache_config_from_groups(planner_config(num_blocks, retention=4096), groups,
                                             available_memory=geometry["usable_bytes"])
    config = generate_scheduler_kv_cache_config([worker])
    manager = api.KVCacheManager(config, max_model_len=131072,
        scheduler_block_size=256, hash_block_size=4,
        enable_caching=True, log_stats=False)
    observed = validate_cache_geometry(manager)
    for key in ("cache_groups", "native_total_blocks", "usable_blocks",
                "bytes_per_physical_slot", "usable_bytes"):
        if observed[key] != geometry[key]:
            raise AssertionError(f"Native geometry differs at {key}")
    return manager, observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--native-token-ids", type=Path, required=True)
    parser.add_argument("--classifications", type=Path, required=True)
    parser.add_argument("--agent-share", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefill-chunk-tokens", type=int, choices=(1024, 2048, 4096), default=4096,
                        help="CPU native prefill allocation chunk; retention interval remains 4096 tokens")
    parser.add_argument("--limit", type=int, help="Optional positive prefix limit for smoke checks")
    parser.add_argument("--config", type=Path, default=BASE / "configs/flexcache.json")
    parser.add_argument("--geometry-json", type=Path, required=True,
                        help="Audited geometry JSON or startup cache JSONL")
    args = parser.parse_args()
    started = time.monotonic()
    if not 0 <= args.agent_share <= 1:
        parser.error("--agent-share must be between zero and one")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.out.exists():
        parser.error("Output already exists; refusing overwrite: " + str(args.out))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(SOURCE), str(BASE / "tests")]
    from native_support import native_api, make_request, assert_native_conservation
    from flexkv_vllm.scheduler import NativeCacheBridge, validate_cache_geometry
    from flexkv_vllm.config import FlexKVConfig
    from flexkv_vllm.request_metadata import RequestMetadata, metadata_to_extra_args, prepare_metadata_from_preprocessed
    from flexkv_vllm.classifier import get_classifier
    from flexkv_vllm.classifier_assets.derived_input import DerivedInputExtractor

    api = native_api()
    rows = list(read_jsonl(args.trace))
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("Empty trace")
    ids = [row["request_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Trace request IDs must be unique")
    wanted = set(ids)
    classifications, classification_provenance = read_classifications(args.classifications)
    missing = wanted - classifications.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} classifications, example {next(iter(missing))}")
    tokens = {}
    for record in read_jsonl(args.native_token_ids):
        rid = record["request_id"]
        if rid in wanted:
            if rid in tokens:
                raise ValueError(f"Duplicate native token ID: {rid}")
            tokens[rid] = array.array("I", record["token_ids"])
    if wanted - tokens.keys():
        raise ValueError(f"Missing {len(wanted - tokens.keys())} native token sequences")
    geometry_path = args.geometry_json
    geometry = read_geometry(geometry_path)
    manager, observed = build_manager(api, geometry, validate_cache_geometry)
    config = json.loads(args.config.read_text())
    config.update(audit_path=None, audit_events=False, floor_total=0.0,
        capacity_initial_agent_ratio=args.agent_share, capacity_feedback="confirmed_efficiency",
        capacity_adjustment_enabled=False,
        minimum_ratios={"agent": 0.0, "request": 0.0})
    policy_config = FlexKVConfig(**config)
    bridge = NativeCacheBridge(manager, policy_config)
    initial_ratios = dict(bridge.controller.ratios)
    initial_quotas = dict(bridge.controller.quotas())
    if initial_ratios != {"agent": args.agent_share, "request": 1.0 - args.agent_share}:
        raise AssertionError("Initial target share was changed")
    by_id = {row["request_id"]: row for row in rows}
    seen = set()
    for row in rows:
        pred = row.get("predecessor_request_id")
        if pred is not None:
            if pred not in seen or by_id[pred]["session_id"] != row["session_id"]:
                raise AssertionError("Continuation predecessor is missing, out of order, or in another session")
            if by_id[pred]["turn"] >= row["turn"]:
                raise AssertionError("Continuation turn is not increasing")
        seen.add(row["request_id"])
    records = []
    extractor = None
    retimed = 0
    replay_started = time.monotonic()
    for ordinal, row in enumerate(rows):
        rid = row["request_id"]
        entry = classifications[rid]
        classified = entry.get("classification", entry)
        expected = row["expected_prompt_tokens"]
        if len(tokens[rid]) != expected:
            raise ValueError(f"Native token count differs from trace for {rid}")
        classified_tokens = entry.get("prompt_tokens", classified["features"][6])
        if classified_tokens != expected or classified["features"][6] != expected:
            raise ValueError(f"Frozen classifier token count differs for {rid}")
        for binding in ("source_body_sha256", "rendered_token_ids_sha256"):
            if binding in entry and entry[binding] != row.get(binding):
                raise ValueError(f"Frozen classifier binding {binding} differs for {rid}")
        if classified.get("elapsed_ms") is None:
            # Earlier captures kept the decision but omitted timing. Re-run the same
            # frontend on its original inputs and verify the decision before replay.
            if extractor is None:
                extractor = DerivedInputExtractor()
            prompt, _ = extractor.render(row["body"])
            measured = prepare_metadata_from_preprocessed(row["body"], prompt, list(tokens[rid]), classifier=get_classifier())
            if (measured.region != classified["region"] or measured.checkpoint_sha256 != classified["checkpoint_sha256"]
                    or measured.features != tuple(classified["features"])
                    or abs(measured.probability - classified["probability"]) > 1e-6):
                raise ValueError(f"Recomputed classification differs from frozen input for {rid}")
            metadata = metadata_to_extra_args(measured)
            retimed += 1
        else:
            metadata = metadata_to_extra_args(RequestMetadata(
                classified["region"], classified["label_source"],
                tuple(classified["features"]), classified["probability"],
                classified["checkpoint_sha256"], classification_elapsed_ms=classified["elapsed_ms"],
                structural_features_ms=classified.get("structural_features_ms"),
                mlp_inference_ms=classified.get("mlp_inference_ms")))
        request = make_request(api, rid, tokens[rid], hash_block_size=4,
                               metadata=metadata, max_tokens=16)
        before = dict(bridge.counters)
        controller_before = dict(bridge.controller.counters)
        ratio_before = dict(bridge.controller.ratios)
        # Match the native scheduler: sparse SWA retention pins this detected
        # shared-prefix junction. Dropping the third return value suppresses
        # cross-request reuse even when native geometry and tokens are exact.
        cached, hit, request.shared_prefix_boundary = manager.get_computed_blocks(request)
        chunks = 0
        while request.num_computed_tokens < request.num_prompt_tokens:
            extra_hit = hit if chunks == 0 else 0
            chunk = min(args.prefill_chunk_tokens, request.num_prompt_tokens - request.num_computed_tokens - extra_hit)
            blocks = manager.allocate_slots(request, chunk,
                num_new_computed_tokens=extra_hit,
                new_computed_blocks=cached if chunks == 0 else None)
            if blocks is None:
                raise RuntimeError(f"Native allocation failed: {rid}, computed={request.num_computed_tokens}, chunk={chunk}")
            request.num_computed_tokens += extra_hit + chunk
            manager.cache_blocks(request, request.num_computed_tokens)
            bridge.confirm_processed(request, request.num_computed_tokens)
            chunks += 1
        confirmed = bridge.states[rid].confirmed_reusable_tokens
        manager.free(request)
        bridge.forget_request(rid)
        controller = bridge.controller.snapshot()
        if ratio_before != initial_ratios or controller["ratios"] != initial_ratios:
            raise AssertionError("Disabled dynamic target changed during replay")
        if controller["quotas_blocks"] != initial_quotas:
            raise AssertionError("Fixed target quota changed during replay")
        if controller["counters"].get("ratio_updates", 0) != 0:
            raise AssertionError("Unexpected ratio update")
        records.append(dict(ordinal=ordinal, request_id=rid,
            source_region=row.get("region"), region=classified["region"],
            source_family=row.get("source_family"), session_id=row.get("session_id"),
            turn=row.get("turn"), predecessor_request_id=row.get("predecessor_request_id"),
            is_continuation=row.get("predecessor_request_id") is not None,
            prompt_tokens=expected, cached_tokens=hit,
            confirmed_reusable_tokens=confirmed,
            shared_prefix_boundary=request.shared_prefix_boundary,
            ratios_before=ratio_before,
            ratios=dict(controller["ratios"]), raw_target=dict(controller["last_raw_target"]),
            target=dict(controller["last_target"]), quotas_blocks=dict(controller["quotas_blocks"]),
            used_by_region=dict(bridge.used_by_region),
            minimum_constraint_refreshes=controller["minimum_constraint_refreshes"],
            minimum_constraint_by_region=dict(controller["minimum_constraint_by_region"]),
            counter_delta={key: value - before.get(key, 0)
                for key, value in bridge.counters.items() if value != before.get(key, 0)},
            controller_counter_delta={key: value - controller_before.get(key, 0)
                for key, value in bridge.controller.counters.items()
                if value != controller_before.get(key, 0)}))
        if ordinal % 100 == 0:
            assert_native_conservation(manager)
            print(json.dumps(dict(progress=ordinal + 1,
                replay_elapsed_s=time.monotonic() - replay_started)), flush=True)
    assert_native_conservation(manager)
    final_snapshot = bridge.snapshot(verify=True)
    summary = {}
    for region in ("all", "agent", "request"):
        selected = [record for record in records if region == "all" or record["region"] == region]
        prompt = sum(record["prompt_tokens"] for record in selected)
        hit = sum(record["cached_tokens"] for record in selected)
        summary[region] = dict(requests=len(selected), prompt_tokens=prompt,
            cached_tokens=hit, token_hit_rate=hit / prompt if prompt else 0,
            confirmed_reusable_tokens=sum(record["confirmed_reusable_tokens"] for record in selected))
    continuation_summary = {}
    for region in ("all", "agent", "request"):
        selected = [r for r in records if r["is_continuation"] and (region == "all" or r["source_region"] == region)]
        prompt = sum(r["prompt_tokens"] for r in selected)
        hit = sum(r["cached_tokens"] for r in selected)
        continuation_summary[region] = dict(requests=len(selected), prompt_tokens=prompt,
            cached_tokens=hit, token_hit_rate=hit / prompt if prompt else 0)
    capacity = observed["usable_blocks"]
    occupancy = {}
    for region in ("agent", "request"):
        values = [r["used_by_region"][region] for r in records]
        quota = initial_quotas[region]
        occupancy[region] = dict(target_blocks=quota, min_blocks=min(values), max_blocks=max(values),
            mean_blocks=sum(values) / len(values), above_target_requests=sum(v > quota for v in values),
            mean_fraction=sum(values) / len(values) / capacity)
    result = dict(schema="flexcache.fixed_target_native_metadata_replay.v1",
        status="complete", classifications_retimed=retimed, source=str(SOURCE), trace=str(args.trace.resolve()),
        replay_script=str(Path(__file__).resolve()), replay_script_sha256=sha256(__file__),
        lifecycle_correction="retain_native_shared_prefix_boundary; no_mamba_chunk_split_for_five_MLA_SWA_groups",
        prefill_chunk_tokens=args.prefill_chunk_tokens,
        lifecycle=dict(prefill_chunk_tokens=args.prefill_chunk_tokens,
            prefix_cache_retention_interval_tokens=4096,
            completion="Each prompt completes through native chunks before the next request"),
        runtime_environment={"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                             "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")},
        native_token_ids=str(args.native_token_ids.resolve()),
        classifications=str(args.classifications.resolve()),
        classification_provenance=classification_provenance,
        geometry_source=str(geometry_path.resolve()), geometry=observed,
        request_order_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        bindings={"trace_sha256": sha256(args.trace),
                  "native_token_ids_sha256": sha256(args.native_token_ids),
                  "classifications_sha256": sha256(args.classifications),
                  "geometry_source_sha256": sha256(geometry_path),
                  "prefill_chunk_tokens": args.prefill_chunk_tokens},
        source_sha256={name: sha256((BASE if name.startswith("tests/") else SOURCE) / name) for name in
            ("flexkv_vllm/config.py", "flexkv_vllm/core.py", "flexkv_vllm/scheduler.py", "tests/native_support.py")},
        config=policy_config.to_dict(), summary=summary, continuation_summary=continuation_summary,
        fixed_target_audit=dict(passed=True, target_ratios=initial_ratios, target_quotas=initial_quotas,
            checked_requests=len(records), ratio_updates=0,
            source_classifier_disagreements=sum(r["region"] != r["source_region"] for r in records),
            occupancy=occupancy), records=records,
        final_policy_snapshot=final_snapshot,
        replay_elapsed_s=time.monotonic() - replay_started,
        elapsed_s=time.monotonic() - started,
        limitations=["CPU-only sequential native metadata replay; no latency or SLO prediction.",
            "Real native cache and policy code; audited packed group/page/byte/slot geometry is reproduced with metadata tensor shape surrogates.",
            "Each prefill completes before the next request; no concurrency, queueing, worker timing, or generated output tokens.",
            "Completion is explicitly modeled after all prompt chunks; no real GPU completion is claimed.",
            "Frozen audited classifier outputs are replayed; source labels never replace MLP predictions.",
            "Fixed target quotas are not hard resident limits; native active-pressure exceptions and unused-page lending remain enabled."])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(output=str(args.out.resolve()), summary=summary,
        minimum_constraint_by_region=final_snapshot["controller"]["minimum_constraint_by_region"],
        final_ratios=final_snapshot["controller"]["ratios"],
        replay_elapsed_s=result["replay_elapsed_s"], elapsed_s=result["elapsed_s"]), indent=2))


if __name__ == "__main__":
    main()
