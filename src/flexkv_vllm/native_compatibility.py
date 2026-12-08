"""Record the vLLM sources, native extensions and API signatures used by a run."""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import tempfile


NATIVE_SOURCES = (
    "vllm/v1/core/block_pool.py",
    "vllm/v1/core/kv_cache_manager.py",
    "vllm/v1/core/kv_cache_planning.py",
    "vllm/entrypoints/openai/chat_completion/serving.py",
    "vllm/entrypoints/serve/engine/protocol.py",
    "vllm/v1/core/kv_cache_utils.py",
    "vllm/v1/core/kv_cache_coordinator.py",
    "vllm/v1/core/single_type_kv_cache_manager.py",
    "vllm/v1/core/sched/scheduler.py",
    "vllm/v1/core/sched/async_scheduler.py",
    "vllm/v1/request.py",
    "vllm/v1/kv_cache_interface.py",
    "vllm/config/scheduler.py",
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record_native_compatibility() -> dict:
    """Inspect the installed vLLM wheel without importing vLLM or loading a model."""
    distribution = metadata.distribution("vllm")
    if distribution.version != "0.34.0":
        raise RuntimeError("the adapter requires vllm==0.34.0")
    package = Path(distribution.locate_file("vllm")).resolve(strict=True)
    sources = {}
    signatures = {}
    for relative in NATIVE_SOURCES:
        path = Path(distribution.locate_file(relative)).resolve(strict=True)
        sources[relative] = sha256(path)
        signatures[relative] = {
            node.name: {
                method.name: ast.unparse(method.args)
                for method in node.body
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.ClassDef)
        }
    try:
        drivers = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,driver_version", "--format=csv,noheader"],
            text=True, timeout=10, stderr=subprocess.DEVNULL,
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        drivers = None
    return {
        "schema": "flexkv.vllm_native_compatibility.v2",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "vllm_version": distribution.version,
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "platform": platform.system(),
        "packages": {dist.metadata["Name"]: dist.version for dist in metadata.distributions()
                     if dist.metadata.get("Name", "").lower() in {"vllm", "torch", "numpy", "tokenizers", "triton"}},
        "native_sources_sha256": sources,
        "extension_sources_sha256": {"vllm/" + path.name: sha256(path) for path in sorted(package.glob("*.so"))},
        "native_signatures": signatures,
        "first_version_scope": {
            "async_scheduling": False, "speculative_decoding": False, "remote_kv_transfer": False,
            "continuous_batching": True, "chunked_prefill": True,
            "geometry": "Native ordinary and packed attention layouts validated by equal-byte physical slots; reject unsupported state-space/encoder/draft layouts.",
            "evidence_window_basis": "history_base_hash_budget",
        },
        "gpu_actions": "No model loaded, no service started, no CUDA computation performed.",
        "driver_versions": drivers,
    }


def write_native_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "native_compatibility.json"
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def verify_native_record(record_path: Path) -> dict:
    record = json.loads(record_path.read_text())
    distribution = metadata.distribution("vllm")
    if record["vllm_version"] != "0.34.0" or distribution.version != record["vllm_version"]:
        raise RuntimeError("native compatibility record has a different version")
    legacy = record.get("schema") == "flexkv.vllm_native_compatibility.v1"
    if not legacy and record.get("schema") != "flexkv.vllm_native_compatibility.v2":
        raise RuntimeError("unsupported native compatibility record schema")
    package = Path(distribution.locate_file("vllm")).resolve()
    if legacy and package != Path(record["vllm_package"]).resolve():
        raise RuntimeError("native compatibility record belongs to another installation")

    # Compare the complete inventories against the installed wheel. Legacy
    # keys included the installation prefix; never copy them to a new run.
    current = record_native_compatibility()
    for key in ("native_sources_sha256", "extension_sources_sha256"):
        expected = current[key]
        if legacy:
            expected = {str((package.parent / relative).resolve()): digest
                        for relative, digest in expected.items()}
        if record[key] != expected:
            raise RuntimeError("native file inventory or contents changed since compatibility recording")
    # Keep a freshly generated v2 record stable when verification finds the
    # same environment. Only accept the original timestamp as a parsed date.
    if not legacy:
        stamp = datetime.fromisoformat(record["recorded_utc"]).isoformat()
        if record == {**current, "recorded_utc": stamp}:
            current["recorded_utc"] = stamp
    return current
