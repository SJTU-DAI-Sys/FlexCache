#!/usr/bin/env python3
"""Prepare a common replay contract, then serve each selected vLLM policy in turn."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.error

import analyze_five
import replay_http as replay
import runtime_support as runtime
from execution import derive_contract, file_sha, recorded_geometry, save, server_settings

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from flexkv_vllm.classifier import verify_checkpoint
from flexkv_vllm.config import FlexKVConfig
from flexkv_vllm.launch import build_command, check_free_port
from flexkv_vllm.launch import parser as serve_parser

MODEL_NAME = "flexkv-benchmark"
DEFAULT_INPUT = HERE / "fixtures/smoke.jsonl"


def plan_for(trace, destination):
    records, sha = replay.load_trace(trace)
    plan = dict(schema=replay.PLAN_SCHEMA, seed=0, requests=len(records), input_sha256=sha,
                context_inventory_sha256=replay.digest(replay.context_inventory(records), sorted_keys=True),
                generation_tokens=16, releases=[dict(request_id=r.request_id, planned_release_s=r.ready_s)
                                                for r in records])
    save(destination, plan)
    replay.load_plan(destination, records, input_sha256=sha)
    return records


def prepare_input(args, out, geometry):
    if args.input_root:
        root = args.input_root.resolve(strict=True)
        manifest = json.loads((root / "manifest.json").read_text())
        for path, keys in ((root / "data/requests.jsonl", ("data/requests.jsonl", "requests.jsonl")),
                           (root / "protocol.json", ("protocol.json",))):
            if not any(manifest.get("artifacts", {}).get(key, {}).get("sha256") == file_sha(path) for key in keys):
                raise ValueError(f"Source manifest does not match {path}")
    else:
        root = out / "input"
        (root / "data").mkdir(parents=True)
        (root / "plans").mkdir()
        trace = root / "data/requests.jsonl"
        shutil.copyfile(args.input or DEFAULT_INPUT, trace)
        records = plan_for(trace, root / "plans/seed_0.json")
        save(root / "manifest.json", dict(requests=len(records), artifacts={}))
        save(root / "protocol.json", dict(generation=dict(max_tokens=16),
                                          transport=dict(automatic_POST_retries=False)))
    execution = derive_contract(root, out / "execution", replay, parent_plan=args.plan,
                                geometry=geometry, closed_loop=True)
    # Reuse the analyzer's actual admission and provenance contract in CPU preflight.
    analyze_five.frozen_contract(root, execution["manifest"])
    for r in execution["records"]:
        replay.prepare_payload(r, model=MODEL_NAME)
    warm_rows = runtime.make_warmup(runtime.rows(execution["trace"]))
    warm_trace = out / "warmup.jsonl"
    warm_trace.write_text("".join(replay.dumps(row) + "\n" for row in warm_rows))
    plan_for(warm_trace, out / "warmup_plan.json")
    return execution


def prepare_arm(method, args, geometry, out):
    server = out / "services" / method / "server"
    server.mkdir(parents=True)
    config = FlexKVConfig(mode="lru")
    packages = [ROOT / "src"]
    extra_env = {}
    display_env = {}
    config_file = server.parent / "config.json"
    if method in ("flexcache", "unicache"):
        config = FlexKVConfig.from_file(args.config)
        if method == "unicache":
            config = FlexKVConfig(mode="unicache", eviction_policy="unicache", history_enabled=False,
                                  classifier_mode="mlp", classifier_checkpoint=config.classifier_checkpoint)
        elif config.mode != "efficiency_partition":
            raise ValueError("The flexcache benchmark arm requires mode=efficiency_partition")
        checkpoint = server.parent / "weights/request_classifier.pt"
        checkpoint.parent.mkdir()
        shutil.copyfile(config.classifier_checkpoint, checkpoint)
        verify_checkpoint(checkpoint)
        config = replace(config, classifier_checkpoint="weights/request_classifier.pt",
                         audit_path="server/cache_{pid}.jsonl", audit_events=True)
        save(config_file, config.to_dict())
        extra_env["FLEXKV_CONFIG"] = str(config_file)
        display_env["FLEXKV_CONFIG"] = "config.json"
    native = serve_parser().parse_args(["serve", "--run-dir", str(server), "--model", args.model,
                                        "--port", str(args.port), "--served-model-name", MODEL_NAME])
    native.tp_size = geometry["tp_size"]
    for key in ("max_model_len", "max_num_batched_tokens", "max_num_seqs", "gpu_memory_utilization", "enforce_eager"):
        setattr(native, key, geometry[key])
    native.native_args = ["--kv-cache-memory-bytes", str(geometry["kv_cache_memory_bytes_per_gpu"])]
    native.prefix_cache_retention_interval = geometry["prefix_cache_retention_interval"]
    if geometry["compilation_config"] is not None:
        native.native_args += ["--compilation-config", json.dumps(geometry["compilation_config"])]
    if method in ("lpc", "tlru"):
        packages.insert(0, ROOT / "baselines" / method / "src")
        audit_env = method.upper() + "_AUDIT_PATH"
        extra_env[audit_env] = str(server / (method + "_{pid}.jsonl"))
        display_env[audit_env] = "server/" + method + "_{pid}.jsonl"
    extra_env["PYTHONPATH"] = os.pathsep.join(str(path) for path in packages)
    display_env["PYTHONPATH"] = os.pathsep.join(str(path.relative_to(ROOT)) for path in packages)

    def arm_command(*, for_display):
        command = build_command(native, config, for_display=for_display)
        if geometry["async_scheduling"]:
            command[command.index("--no-async-scheduling")] = "--async-scheduling"
        if method == "tlru":
            command.extend(["--scheduler-cls", "tlru_vllm.scheduler.TLRUScheduler"])
        elif method == "lpc":
            command.extend(["--scheduler-cls", "lpc_vllm.scheduler.LPCScheduler",
                            "--middleware", "lpc_vllm.middleware.LPCMetadataMiddleware"])
            command = [command[0], "-m", "lpc_vllm.launch", "--status-dir",
                       "server" if for_display else str(server), "--", *command]
        return command

    save(server.parent / "launch.json",
         dict(command=arm_command(for_display=True), environment=display_env, method=method))
    return dict(command=arm_command(for_display=False), environment=extra_env, method=method)


def replay_unit(method, args, out, execution, url, *, warmup, server_tree=None):
    unit = out / "services" / method / "warmup" if warmup else out / "results" / method
    trace = out / "warmup.jsonl" if warmup else execution["trace"]
    plan = out / "warmup_plan.json" if warmup else execution["plan"]
    unit.parent.mkdir(exist_ok=True)
    runtime.reset_cache(url)
    _, before = runtime.http(url, "/metrics")
    before_counts = runtime.native_request_counts(before)
    command = [sys.executable, str(HERE / "replay_http.py"), "--input", str(trace), "--plan", str(plan),
               "--policy", method, "--base-url", url + "/v1", "--model", MODEL_NAME, "--output", str(unit),
               "--mode", "fixed_context" if warmup else "phase_gated_closed_loop", "--manifest", str(execution["manifest"]),
               "--protocol", str(execution["protocol"]), "--max-inflight",
               str(args.warmup_max_inflight if warmup else args.max_inflight)]
    if warmup:
        command.append("--allow-unmanifested-input")
    telemetry = runtime.Telemetry(unit.with_suffix(".telemetry.jsonl"), url)
    telemetry.start()
    try:
        with unit.with_suffix(".client.log").open("x") as client_log:
            with subprocess.Popen(command, stdout=client_log, stderr=subprocess.STDOUT) as client:
                try:
                    while client.poll() is None:
                        if server_tree is not None:
                            server_tree.observe()
                            if server_tree.process.poll() is not None:
                                raise RuntimeError(f"{method} server exited during replay; see {unit}")
                        try:
                            client.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            continue
                    if client.returncode:
                        raise RuntimeError(f"{method} replay failed; see {client_log.name}")
                finally:
                    if client.poll() is None:
                        client.terminate()
                        try:
                            client.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            client.kill()
                            client.wait()
    finally:
        telemetry.stop()
    _, after = runtime.http(url, "/metrics")
    (unit / "metrics_before.txt").write_bytes(before)
    (unit / "metrics_after.txt").write_bytes(after)
    verification = runtime.validate_unit(unit, trace)
    if not verification["all_successful"]:
        raise RuntimeError(f"{method} produced incomplete responses: {unit}")
    delta = {metric: n - before_counts[metric] for metric, n in runtime.native_request_counts(after).items()}
    if any(n != verification["requests"] for n in delta.values()):
        raise RuntimeError(f"Native metric counts disagree with the completed trace: {delta}")
    save(unit / "native_metrics_audit.json", dict(expected_requests=verification["requests"], count_deltas=delta, status="passed"))
    save(unit / "terminal_verification.json", verification)


def run_arm(method, arm, args, geometry, out, execution):
    checked = runtime.check_idle()
    check_free_port("127.0.0.1", args.port)
    server = out / "services" / method / "server"
    save(server / "gpu_before.json", dict(utc=checked["utc"],
         devices=[{k: d[k] for k in ("index", "name", "memory_used_mib", "utilization_percent")}
                  for d in checked["devices"]], processes=[]))
    env = {key: value for key, value in os.environ.items() if not key.startswith(("FLEXKV_", "SimpleHYBRID_", "VLLM_API_KEY"))}
    env.update(arm["environment"])
    # Preserve dependency locations in isolated Python installations.
    if os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] += os.pathsep + os.environ["PYTHONPATH"]
    env.update(CUDA_VISIBLE_DEVICES=geometry["devices"], VLLM_WORKER_MULTIPROC_METHOD="spawn",
               VLLM_SERVER_DEV_MODE="1", VLLM_NO_USAGE_STATS="1", TOKENIZERS_PARALLELISM="false")
    url = f"http://127.0.0.1:{args.port}"
    with (server / "server.log").open("x") as log:
        process = subprocess.Popen(arm["command"], stdout=log, stderr=subprocess.STDOUT, env=env,
                                   start_new_session=True)
        tree = runtime.OwnedTree(process)
        try:
            deadline = time.monotonic() + args.startup_timeout_s
            while process.poll() is None:
                tree.observe()
                try:
                    runtime.http(url, "/health", timeout=2)
                    break
                except (OSError, urllib.error.HTTPError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{method} startup timed out; see {log.name}")
                    time.sleep(2)
            if process.poll() is not None:
                raise RuntimeError(f"{method} server exited; see {log.name}")
            replay_unit(method, args, out, execution, url, warmup=True, server_tree=tree)
            policy = runtime.verify_installed_policy(server, method)
            save(server / "policy_audit.json", policy)
            replay_unit(method, args, out, execution, url, warmup=False, server_tree=tree)
        finally:
            shutdown = tree.stop(timeout=120 if process.poll() is None else 0)
            save(server / "shutdown.json", shutdown)
            if shutdown["remaining_owned_pids"]:
                raise RuntimeError(f"Server processes survived teardown: {shutdown['remaining_owned_pids']}")
    deadline = time.monotonic() + 90
    while True:
        try:
            runtime.check_idle()
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Request trace JSONL; default is the four-request synthetic fixture")
    source.add_argument("--input-root", type=Path, help="Frozen data/requests.jsonl, manifest.json, protocol.json and plans/seed_0.json")
    parser.add_argument("--plan", type=Path, help="Optional hash-bound release plan")
    parser.add_argument("--methods", nargs="+", choices=replay.POLICIES, default=list(replay.POLICIES))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/flexcache.json")
    parser.add_argument("--execution-config", "--server-settings", type=Path, default=ROOT / "configs/benchmark_settings.json")
    parser.add_argument("--model", default=os.getenv("FLEXCACHE_MODEL_PATH", "deepseek-ai/DeepSeek-V4-Flash"))
    parser.add_argument("--native-compatibility", type=Path, help="Verify an existing vLLM installation record for a GPU run")
    parser.add_argument("--port", type=int, default=8371)
    parser.add_argument("--max-inflight", type=int, default=16)
    parser.add_argument("--warmup-max-inflight", type=int, default=128)
    parser.add_argument("--startup-timeout-s", type=float, default=2400)
    parser.add_argument("--prepare-only", "--dry-run", action="store_true", help="Validate and freeze inputs and write each launch command on CPU")
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods) or min(args.max_inflight, args.warmup_max_inflight, args.startup_timeout_s) <= 0:
        parser.error("Methods must be distinct and concurrency/timeout must be positive")
    if not 0 < args.port <= 65535:
        parser.error("Port must be in 1..65535")
    geometry = server_settings(args.execution_config, methods=args.methods)
    out = args.output.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    status = dict(state="preparing", completed_methods=[], methods=args.methods)
    try:
        execution = prepare_input(args, out, geometry)
        save(out / "protocol.json", dict(methods=args.methods, max_inflight=args.max_inflight, model=MODEL_NAME,
             geometry=recorded_geometry(geometry), requests=len(execution["records"]), input_sha256=execution["input_sha256"],
             plan_sha256=execution["release"].sha256, class_counts=dict(Counter(r.source_region for r in execution["records"]))))
        arms = {m: prepare_arm(m, args, geometry, out) for m in args.methods}
        if args.prepare_only:
            status.update(state="prepared", gpu_started=False)
            return
        if importlib.metadata.version("vllm") != "0.34.0":
            raise RuntimeError("The benchmark adapters require vLLM 0.34.0")
        from flexkv_vllm.launch import verify_native_record
        from flexkv_vllm.native_compatibility import record_native_compatibility
        native = verify_native_record(args.native_compatibility) if args.native_compatibility else record_native_compatibility()
        save(out / "native_compatibility.json", native)
        cache = Path(os.getenv("FLEXCACHE_CACHE_ROOT", str(Path.home() / ".cache/flexcache")))
        cache.mkdir(parents=True, exist_ok=True)
        with (cache / "interference.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for method, arm in arms.items():
                status.update(state="running", method=method)
                save(out / "status.json", status)
                run_arm(method, arm, args, geometry, out, execution)
                subprocess.run([sys.executable, str(HERE / "analyze_five.py"), "--root", str(out), "--run", str(out),
                                "--input-manifest", str(execution["manifest"]), "--no-plots"], check=True)
                status["completed_methods"].append(method)
        status.update(state="completed")
    except BaseException as exc:
        status.update(state="failed", error_type=type(exc).__name__)
        raise
    finally:
        save(out / "status.json", status)
        print(json.dumps(status))


if __name__ == "__main__":
    def terminate(signum, frame):
        raise KeyboardInterrupt("terminated")
    signal.signal(signal.SIGTERM, terminate)
    main()
