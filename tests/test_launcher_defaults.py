"""Launcher outputs remain portable without changing the actual serve command."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from flexkv_vllm import launch
from flexkv_vllm.classifier import verify_checkpoint
from flexkv_vllm.config import FlexKVConfig, runtime_asset
from flexkv_vllm.native_compatibility import verify_native_record


def test_dry_run_finds_default_policy_and_checkpoint(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert launch.main(["serve", "--run-dir", "run", "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["config"]["mode"] == "efficiency_partition"
    checkpoint = runtime_asset(result["config"]["classifier_checkpoint"])
    assert verify_checkpoint(checkpoint) == checkpoint
    assert not (tmp_path / "run").exists()


def test_record_local_wheel_can_be_verified(tmp_path):
    output = tmp_path / "records" / "native.json"
    assert launch.main(["record-compatibility", "--output", str(output)]) == 0
    recorded = verify_native_record(output)
    assert recorded == json.loads(output.read_text())
    assert recorded["vllm_version"] == "0.34.0"
    assert "vllm/v1/core/sched/scheduler.py" in recorded["native_signatures"]
    for field in ("native_sources_sha256", "extension_sources_sha256"):
        assert all(name.startswith("vllm/") for name in recorded[field])
    assert "vllm_package" not in recorded and "python_executable" not in recorded


def test_private_arguments_reach_child_only(tmp_path, monkeypatch, capsys):
    run = tmp_path / "private-run"
    args = ["serve", "--run-dir", str(run), "--model", str(tmp_path / "private-model"),
            "--host", "private-host", "--served-model-name", "private-alias", "--devices", "0",
            "--tp-size", "1", "--cache-root", str(tmp_path / "private-cache")]
    extra = ["--", "--kv-cache-memory-bytes", "100", "--api-key", "private-key", "private-second",
             "--hf-token=private-token", "--compilation-config", '{"path": "private-directory"}']
    assert launch.main([*args, "--dry-run", *extra]) == 0
    dry = capsys.readouterr().out

    monkeypatch.setattr(launch, "check_free_port", lambda *args: None)
    monkeypatch.setattr(launch, "check_idle_devices",
                        lambda *args: [{"index": 0, "uuid": "private-device", "memory_used_mib": 0}])
    monkeypatch.setattr(launch, "record_native_compatibility", lambda: {})
    child = Mock(pid=123, **{"wait.return_value": 0})
    spawn = Mock(return_value=child)
    monkeypatch.setattr(launch.subprocess, "Popen", spawn)
    assert launch.main([*args, *extra]) == 0
    executed = spawn.call_args.args[0]
    assert executed[-len(extra[1:]):] == extra[1:]
    assert str(tmp_path / "private-model") in executed
    assert spawn.call_args.kwargs["cwd"] == run
    assert run.stat().st_mode & 0o077 == 0
    assert (run / "server.log").stat().st_mode & 0o077 == 0

    config = FlexKVConfig.from_file(run / "config.json")
    assert verify_checkpoint(config.classifier_checkpoint).parent == run / "weights"
    assert Path(config.audit_path).parent == run
    manifest = (run / "launch.json").read_text()
    for output in (dry, capsys.readouterr().out, manifest, (run / "config.json").read_text()):
        assert "private-" not in output
        assert str(tmp_path) not in output
    assert json.loads(manifest)["command"] == json.loads(dry)["command"]
    assert "--kv-cache-memory-bytes" in json.loads(manifest)["command"]


def test_legacy_compatibility_record_migrates_after_hash_check(tmp_path, monkeypatch):
    from flexkv_vllm import native_compatibility as compatibility

    dist = Mock(version="0.34.0", locate_file=lambda name: tmp_path / name)
    monkeypatch.setattr(compatibility.metadata, "distribution", lambda _: dist)
    current = {"schema": "flexkv.vllm_native_compatibility.v2", "vllm_version": "0.34.0",
               "native_sources_sha256": {"vllm/model.py": "source"},
               "extension_sources_sha256": {"vllm/core.so": "extension"}}
    monkeypatch.setattr(compatibility, "record_native_compatibility", lambda: current)
    old = {**current, "schema": "flexkv.vllm_native_compatibility.v1",
           "vllm_package": str(tmp_path / "vllm"), "python_executable": str(tmp_path / "python"),
           "native_sources_sha256": {str(tmp_path / "vllm/model.py"): "source"},
           "extension_sources_sha256": {str(tmp_path / "vllm/core.so"): "extension"}}
    record = tmp_path / "compat.json"
    record.write_text(json.dumps(old))
    assert verify_native_record(record) == current
    old["native_sources_sha256"] = {}
    record.write_text(json.dumps(old))
    with pytest.raises(RuntimeError, match="inventory or contents changed"):
        verify_native_record(record)
