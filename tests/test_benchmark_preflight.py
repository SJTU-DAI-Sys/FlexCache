"""Offline regression for the public benchmark entry point and the five launch profiles."""
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys

import pytest


def test_five_method_preflight(tmp_path, monkeypatch):
    here = Path(__file__).resolve().parents[1] / "benchmarks"
    out = tmp_path / "five"
    settings = json.loads((here.parent / "configs/benchmark_settings.json").read_text())
    settings["compilation_config"] = {"cache_dir": str(tmp_path / "private-cache")}
    settings_path = tmp_path / "geometry.json"
    settings_path.write_text(json.dumps(settings))
    model_path = str(tmp_path / "private-model")
    subprocess.run([sys.executable, str(here / "run_five.py"), "--output", str(out), "--prepare-only",
                    "--model", model_path, "--execution-config", str(settings_path)],
                   cwd=tmp_path, check=True)
    assert out.stat().st_mode & 0o077 == 0
    for file in out.rglob("*"):
        if file.is_file():
            content = file.read_bytes()
            for private in (tmp_path, here.parent, sys.executable):
                assert str(private).encode() not in content, file.name
            assert not re.search(rb"GPU-[0-9a-fA-F]{8}-", content), file.name
    status = json.loads((out / "status.json").read_text())
    assert status["state"] == "prepared" and not status["gpu_started"]
    protocol = json.loads((out / "protocol.json").read_text())
    assert protocol["requests"] == 4
    assert protocol["class_counts"] == {"agent": 2, "request": 2}
    commands = {p.parent.name: json.loads(p.read_text())["command"] for p in out.glob("services/*/launch.json")}
    assert set(commands) == {"lru", "tlru", "lpc", "unicache", "flexcache"}
    assert "--scheduler-cls" not in commands["lru"]
    assert "tlru_vllm.scheduler.TLRUScheduler" in commands["tlru"]
    assert "lpc_vllm.launch" in commands["lpc"] and "lpc_vllm.middleware.LPCMetadataMiddleware" in commands["lpc"]
    for method, mode in (("unicache", "unicache"), ("flexcache", "efficiency_partition")):
        cfg = json.loads((out / "services" / method / "config.json").read_text())
        assert cfg["mode"] == mode
        assert cfg["audit_path"] == "server/cache_{pid}.jsonl"
        checkpoint = out / "services" / method / cfg["classifier_checkpoint"]
        assert checkpoint.read_bytes() == (here.parent / "weights/request_classifier.pt").read_bytes()
        assert "flexkv_vllm.scheduler.FlexKVScheduler" in commands[method]
    for command in commands.values():
        assert command[command.index("--kv-cache-memory-bytes") + 1] == str(10 * 1024**3)

    # Both new portable manifests and earlier absolute-path manifests must
    # preserve hash enforcement when the analyzer runs from an unrelated cwd.
    monkeypatch.syspath_prepend(str(here))
    import analyze_five
    manifest_path = out / "execution/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for item in manifest["artifacts"].values():
        assert not Path(item["path"]).is_absolute()
        assert hashlib.sha256((manifest_path.parent / item["path"]).read_bytes()).hexdigest() == item["sha256"]
    moved = out.rename(tmp_path / "relocated")
    manifest_path = moved / "execution/manifest.json"
    assert analyze_five.frozen_contract(moved, manifest_path)["request_count"] == 4
    for item in manifest["artifacts"].values():
        item["path"] = str(manifest_path.parent / item["path"])
    manifest_path.write_text(json.dumps(manifest))
    assert analyze_five.frozen_contract(moved, manifest_path)["request_count"] == 4
    (manifest_path.parent / "requests.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="Frozen artifact hash mismatch"):
        analyze_five.frozen_contract(moved, manifest_path)
