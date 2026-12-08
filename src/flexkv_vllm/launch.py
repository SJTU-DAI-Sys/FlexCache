"""Launch a frozen, isolated native vLLM experiment without patching vLLM."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

from .config import FlexKVConfig, runtime_asset
from .native_compatibility import record_native_compatibility, sha256, verify_native_record, write_native_record


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = os.environ.get("FLEXCACHE_MODEL_PATH", "deepseek-ai/DeepSeek-V4-Flash")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def runtime_search_path(cuda_home: Path) -> str:
    # Keep the venv spelling: resolving its python symlink loses venv/bin.
    directories = [str(Path(sys.executable).parent)]
    if (cuda_home / "bin/nvcc").is_file():
        directories.append(str(cuda_home / "bin"))
    directories.append(os.environ.get("PATH", ""))
    return os.pathsep.join(directories)


def check_free_port(host: str, port: int) -> None:
    with socket.socket() as port_check:
        # Match the native HTTP server: a stopped listener's TIME_WAIT must
        # not be mistaken for a live service when comparing successive arms.
        port_check.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        port_check.bind((host,port))


def check_idle_devices(devices: str, tp_size: int) -> list[dict]:
    selected = devices.split(",")
    if len(selected) != tp_size or len(set(selected)) != len(selected):
        raise ValueError("devices must name exactly tp_size distinct GPU indices")
    if any(not value.isdecimal() for value in selected):
        raise ValueError("devices must be comma-separated physical GPU indices")
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits",
    ], text=True)
    inventory = {}
    for line in rows.splitlines():
        index, uuid, used = (value.strip() for value in line.split(","))
        inventory[index] = {"index": int(index), "uuid": uuid, "memory_used_mib": int(used)}
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits",
    ], text=True)
    busy_uuids = {line.split(",")[0].strip() for line in processes.splitlines() if line.strip()}
    result = []
    for index in selected:
        if index not in inventory:
            raise ValueError(f"GPU index {index} does not exist")
        row = inventory[index]
        if row["uuid"] in busy_uuids or row["memory_used_mib"] > 64:
            raise RuntimeError(f"GPU {index} is occupied; refusing to start this experiment")
        result.append(row)
    return result


def build_command(args, config: FlexKVConfig, *, for_display: bool = False) -> list[str]:
    extras = list(args.native_args)
    if extras[:1] == ["--"]:
        extras.pop(0)
    reserved = {
        "--scheduler-cls", "--middleware", "--async-scheduling", "--no-async-scheduling",
        "--enable-prefix-caching", "--no-enable-prefix-caching", "--tensor-parallel-size",
        "--pipeline-parallel-size", "--data-parallel-size", "--speculative-config",
        "--kv-transfer-config", "--ec-transfer-config", "--decode-context-parallel-size",
        "--prefill-context-parallel-size", "--host", "--port", "--served-model-name",
        "--shutdown-timeout",
    }
    if any(value.split("=", 1)[0] in reserved for value in extras):
        raise ValueError("native arguments cannot override execution, cache or adapter controls")
    python, model, host, name = sys.executable, args.model, args.host, args.served_model_name
    if for_display:
        python = "python"
        model = "<model>"
        if host not in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
            host = "<host>"
        if name not in ("flexkv-deepseek-v4-flash", "flexcache-smoke", "flexkv-benchmark"):
            name = "<served-model-name>"
        # Native flags also accept lists, JSON, and arbitrary credentials. Only
        # report a validated numeric option from the benchmark command prefix.
        safe = []
        if (len(extras) >= 2 and extras[0] == "--kv-cache-memory-bytes"
                and extras[1].isascii() and extras[1].isdecimal()):
            safe = extras[:2]
        if len(safe) != len(extras):
            safe.append("<native-arguments>")
        extras = safe
    command = [python, "-m", "vllm.entrypoints.cli.main", "serve", model,
        "--host", host, "--port", str(args.port),
        "--served-model-name", name,
        "--tensor-parallel-size", str(args.tp_size),
        "--distributed-executor-backend", "mp", "--no-async-scheduling",
        "--enable-prefix-caching", "--enable-chunked-prefill", "--enable-prompt-tokens-details",
        "--max-model-len", str(args.max_model_len),
        "--max-num-batched-tokens", str(args.max_num_batched_tokens),
        "--max-num-seqs", str(args.max_num_seqs),
        "--shutdown-timeout", str(args.shutdown_timeout),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--prefix-cache-retention-interval", str(args.prefix_cache_retention_interval)]
    if args.profile == "deepseek_v4":
        command += ["--trust-remote-code", "--tokenizer-mode", "deepseek_v4",
            "--tool-call-parser", "deepseek_v4", "--reasoning-parser", "deepseek_v4",
            "--enable-auto-tool-choice", "--enable-expert-parallel",
            "--kv-cache-dtype", "fp8", "--block-size", "256"]
    if args.enforce_eager:
        command.append("--enforce-eager")
    if config.mode != "lru" or config.observe_lru:
        command += ["--scheduler-cls", "flexkv_vllm.scheduler.FlexKVScheduler",
            "--middleware", "flexkv_vllm.middleware.FlexKVMetadataMiddleware"]
    return command + extras


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="action", required=True)
    record = sub.add_parser("record-compatibility", help="record the installed vLLM wheel without loading a model")
    record.add_argument("--output", type=Path, required=True)
    serve = sub.add_parser("serve", help="serve with native LRU or category capacity control")
    serve.add_argument("--config", type=Path, default=runtime_asset("configs/flexcache.json"))
    serve.add_argument("--native-compatibility", type=Path, default=os.environ.get("FLEXKV_NATIVE_COMPATIBILITY"),
                       help="verify an existing record instead of capturing the local vLLM installation")
    serve.add_argument("--model", default=DEFAULT_MODEL)
    serve.add_argument("--profile", choices=("deepseek_v4", "generic"), default="deepseek_v4")
    serve.add_argument("--run-dir", type=Path, required=True)
    serve.add_argument("--served-model-name", default="flexkv-deepseek-v4-flash")
    serve.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    serve.add_argument("--tp-size", type=int, default=8)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8310)
    serve.add_argument("--max-model-len", type=int, default=4096)
    serve.add_argument("--max-num-batched-tokens", type=int, default=512)
    serve.add_argument("--prefix-cache-retention-interval", type=int, default=None,
                       help="token interval for sparse cache checkpoints (default: dense retention)")
    serve.add_argument("--max-num-seqs", type=int, default=8)
    serve.add_argument("--shutdown-timeout", type=int, default=60, help="allow native engine teardown before forced termination")
    serve.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    serve.add_argument("--enforce-eager", action="store_true", help="skip graph capture for startup validation")
    serve.add_argument("--no-audit", action="store_true", help="disable per-request capacity audit I/O")
    serve.add_argument("--enable-reset-api", action="store_true", help="enable local native reset endpoint for cold experimental units")
    serve.add_argument("--cuda-home", type=Path, default=Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")))
    serve.add_argument("--cache-root", type=Path, default=Path(os.environ.get("FLEXCACHE_CACHE_ROOT", str(Path.home() / ".cache" / "flexcache"))))
    serve.add_argument("--dry-run", action="store_true")
    serve.add_argument("native_args", nargs=argparse.REMAINDER)
    return result


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.action == "record-compatibility":
        write_native_record(args.output, record_native_compatibility())
        print("Native compatibility record written.")
        return 0
    if args.tp_size < 1 or not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("invalid tensor parallel size or GPU memory utilization")
    if min(args.max_model_len, args.max_num_batched_tokens, args.max_num_seqs) < 1:
        raise ValueError("context, batch token and sequence limits must be positive")
    if args.shutdown_timeout < 1:
        raise ValueError("shutdown timeout must allow a native graceful teardown")
    config = FlexKVConfig.from_file(args.config)
    display_command = build_command(args, config, for_display=True)
    run_dir = args.run_dir.resolve()
    # from_file resolves these two fields against config.json in the run directory.
    frozen_policy = replace(config, classifier_checkpoint="weights/request_classifier.pt",
                            audit_path=None if args.no_audit else "cache_{pid}.jsonl")
    if args.dry_run:
        indices = args.devices.split(",")
        if not all(i.isascii() and i.isdecimal() for i in indices):
            raise ValueError("devices must be comma-separated physical GPU indices")
        print(json.dumps({"command": display_command, "run_dir": "<run-dir>",
            "config": frozen_policy.to_dict(), "devices": args.devices}, indent=2))
        return 0
    if importlib.metadata.version("vllm") != "0.34.0":
        raise RuntimeError("the launcher requires official vllm==0.34.0 in its isolated environment")
    native_record = args.native_compatibility
    legacy_default = Path("configs/native_compatibility.json")
    if native_record is None and legacy_default.is_file():
        native_record = legacy_default
    check_free_port(args.host,args.port)
    devices = check_idle_devices(args.devices, args.tp_size)
    verified_record = (verify_native_record(native_record) if native_record is not None
                       else record_native_compatibility())
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    frozen_record = run_dir / "native_compatibility.json"
    write_native_record(frozen_record, verified_record)
    source = run_dir / "source" / "flexkv_vllm"
    source.mkdir(parents=True)
    source_hashes = {}
    package = ROOT / "flexkv_vllm"
    for path in sorted(package.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        destination = source / path.relative_to(package)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        source_hashes[str(destination.relative_to(run_dir))] = sha256(destination)
    checkpoint_sha = None
    if (config.mode != "lru" or config.observe_lru) and config.classifier_mode == "mlp":
        checkpoint = Path(config.classifier_checkpoint)
        frozen_checkpoint = run_dir / frozen_policy.classifier_checkpoint
        frozen_checkpoint.parent.mkdir()
        frozen_checkpoint.write_bytes(checkpoint.read_bytes())
        checkpoint_sha = sha256(frozen_checkpoint)
    frozen_config = run_dir / "config.json"
    frozen_config.write_text(json.dumps(frozen_policy.to_dict(), indent=2) + "\n")
    cache_root = args.cache_root.resolve()
    cache_env = {
        "VLLM_CACHE_ROOT": str(cache_root / "vllm"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "torchinductor"),
        "TRITON_CACHE_DIR": str(cache_root / "triton"),
        "CUDA_CACHE_PATH": str(cache_root / "cuda"),
        "DG_JIT_CACHE_DIR": str(cache_root / "deep_gemm"),
        "FLASHINFER_WORKSPACE_BASE": str(cache_root / "flashinfer"),
        "TORCH_EXTENSIONS_DIR": str(cache_root / "torch_extensions"),
        "TVM_FFI_CACHE_DIR": str(cache_root / "tvm_ffi"),
    }
    for value in cache_env.values():
        Path(value).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(cache_env)
    env.update(CUDA_VISIBLE_DEVICES=args.devices, PYTHONPATH=str(run_dir / "source"),
        FLEXKV_CONFIG=str(frozen_config), VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONNOUSERSITE="1",
        TOKENIZERS_PARALLELISM="false", VLLM_NO_USAGE_STATS="1", PATH=runtime_search_path(args.cuda_home))
    if (args.cuda_home / "bin/nvcc").is_file():
        env["CUDA_HOME"] = str(args.cuda_home.resolve())
    if args.enable_reset_api:
        if args.host not in ("127.0.0.1","localhost"):
            raise ValueError("the experimental reset API must bind to loopback")
        env["VLLM_SERVER_DEV_MODE"] = "1"
    model_config = Path(args.model) / "config.json"
    manifest = {"schema": "flexkv.vllm.run.v2", "created_at": utc_now(), "status": "starting",
        "launcher_pid": os.getpid(), "command": display_command,
        "model_config_sha256": sha256(model_config) if model_config.is_file() else None,
        "config_sha256": sha256(frozen_config), "checkpoint_sha256": checkpoint_sha,
        "source_sha256": source_hashes, "devices_at_start": [
            {"index": row["index"], "memory_used_mib": row["memory_used_mib"]} for row in devices],
        "native_version": importlib.metadata.version("vllm"), "isolated_cache": sorted(cache_env),
        "audit_enabled": not args.no_audit,
        "reset_api_enabled": args.enable_reset_api,
        "interpretation": "startup/correctness check unless a separate experiment protocol is recorded"}
    manifest["native_compatibility_sha256"] = sha256(frozen_record)
    manifest_path = run_dir / "launch.json"

    def save():
        temp = manifest_path.with_suffix(".tmp")
        temp.write_text(json.dumps(manifest, indent=2) + "\n")
        temp.replace(manifest_path)

    save()
    command = build_command(args, config)
    with (run_dir / "server.log").open("xb", buffering=0) as log:
        os.fchmod(log.fileno(), 0o600)
        child = subprocess.Popen(command, cwd=run_dir, env=env, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True)
        manifest.update(server_pid=child.pid, process_group=child.pid, status="running")
        save()
        print(f"server_pid={child.pid} log=server.log", flush=True)

        def forward(signum, _frame):
            if child.poll() is None:
                # The HTTP process drains/closes its own EngineCore and GPU
                # workers; signalling all descendants interrupts that order.
                child.send_signal(signum)

        previous = {signum: signal.signal(signum, forward) for signum in (signal.SIGTERM, signal.SIGINT)}
        try:
            code = child.wait()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
        manifest.update(status="exited", returncode=code, ended_at=utc_now())
        save()
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    raise SystemExit(main())
