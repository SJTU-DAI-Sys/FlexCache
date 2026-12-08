"""GPU telemetry, cache boundaries and terminal checks shared by benchmark arms."""
from collections import Counter
from datetime import datetime, timezone
import json
import os
import signal
import time
from pathlib import Path
import subprocess
import threading
import urllib.request


def utc():
    return datetime.now(timezone.utc).isoformat()


def rows(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def http(base, path, *, post=False, timeout=15):
    request = urllib.request.Request(base + path, data=b"" if post else None,
        method="POST" if post else "GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read()


def reset_cache(base):
    status, body = http(base, "/reset_prefix_cache", post=True, timeout=60)
    value = json.loads(body)
    if status != 200 or value.get("success") is not True:
        raise RuntimeError("Native prefix-cache reset did not succeed")
    return value


def gpu_inventory():
    text = subprocess.check_output(["nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True, timeout=15)
    devices = []
    for line in text.splitlines():
        index, uuid, name, memory, utilization = (v.strip() for v in line.split(","))
        devices.append(dict(index=int(index), uuid=uuid, name=name,
            memory_used_mib=int(memory), utilization_percent=int(utilization)))
    text = subprocess.check_output(["nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits"], text=True, timeout=15)
    processes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        uuid, pid, name, memory = (v.strip() for v in line.split(",", 3))
        processes.append(dict(gpu_uuid=uuid, pid=int(pid), process_name=name,
            memory_used_mib=memory))
    return dict(utc=utc(), devices=devices, processes=processes)


def check_idle():
    inventory = gpu_inventory()
    if [d["index"] for d in inventory["devices"]] != list(range(8)):
        raise RuntimeError("This frozen run requires exactly the eight physical GPUs 0 through 7")
    if inventory["processes"] or any(d["memory_used_mib"] > 64 for d in inventory["devices"]):
        raise RuntimeError("A selected GPU is occupied; refusing to contend with another task")
    return inventory


class Telemetry:
    def __init__(self, path, base, interval=5):
        self.path, self.base, self.interval = Path(path), base, interval
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()

    def run(self):
        with self.path.open("x", buffering=1) as handle:
            while not self.stop_event.is_set():
                event = dict(event="runtime_sample", utc=utc())
                try:
                    event["gpu"] = gpu_inventory()
                except Exception as error:
                    event["gpu_error"] = type(error).__name__
                try:
                    status, metrics = http(self.base, "/metrics", timeout=3)
                    event["metrics_status"] = status
                    event["metrics"] = metrics.decode(errors="replace")
                except Exception as error:
                    event["metrics_error"] = type(error).__name__
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
                self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise RuntimeError("Runtime telemetry failed to stop")


def make_warmup(frozen_rows):
    """Choose by prompt geometry before observing any policy results."""
    ordered = sorted(frozen_rows, key=lambda row: (row["expected_prompt_tokens"], row["request_id"]))
    selected = {row["request_id"]: row for row in ordered[:128]}
    # Include each occupied power-of-two prompt-length bin, both label types,
    # the largest actual context, and tool-schema rendering.
    bins = {}
    for row in ordered:
        key = (row["region"], row["expected_prompt_tokens"].bit_length(), bool(row["body"].get("tools")))
        bins.setdefault(key, row)
    selected.update({row["request_id"]: row for row in bins.values()})
    selected[ordered[-1]["request_id"]] = ordered[-1]
    result = []
    for index, source_row in enumerate(selected.values()):
        row = dict(source_row)
        row.update(request_id=f"warmup_{index:04d}", session_id=f"warmup_session_{index:04d}",
            turn=1, ready_s=0.0, predecessor_gap_s=0.0, predecessor_request_id=None,
            schedule_phase="kernel_warmup")
        result.append(row)
    return result


def validate_unit(unit, trace):
    expected = {row["request_id"]: row for row in rows(trace)}
    actual = rows(unit / "requests.jsonl")
    if len(actual) != len(expected) or {row["request_id"] for row in actual} != set(expected):
        raise RuntimeError("Replay terminal records do not cover each frozen request exactly once")
    statuses = Counter(row["status"] for row in actual)
    errors = []
    for row in actual:
        source = expected[row["request_id"]]
        if row["status"] != "success":
            errors.append(dict(request_id=row["request_id"], status=row["status"]))
            continue
        if row.get("prompt_tokens") != source["expected_prompt_tokens"] or row.get("completion_tokens") != 16:
            raise RuntimeError("Native prompt count or controlled 16-token output differs from frozen input")
        if row.get("stream_done") is not True:
            raise RuntimeError("Successful terminal record lacks the end-of-stream marker")
    return dict(requests=len(actual), status_counts=dict(statuses), all_successful=not errors,
        errors=errors, input_tokens=sum(row["expected_prompt_tokens"] for row in expected.values()),
        verified_input_and_output_tokens=True)


def native_request_counts(payload):
    metrics = ("request_success_total", "time_to_first_token_seconds_count",
               "request_queue_time_seconds_count", "request_prefill_time_seconds_count",
               "request_decode_time_seconds_count")
    counts = Counter()
    for line in payload.decode().splitlines():
        if line and not line.startswith("#"):
            name = line.split("{", 1)[0].split()[0]
            if name.removeprefix("vllm:") in metrics and name.startswith("vllm:"):
                counts[name] += float(line.split()[-1])
    return {name: counts["vllm:" + name] for name in metrics}


def verify_installed_policy(server, method):
    if method == "lru":
        return {"method": method, "native_default_scheduler": True}
    expected = {"tlru": {"method": "tlru", "upstream_commit": "5e50139cf46560f8dcbf6d11701a1a05905c765a"},
                "lpc": {"policy": "official_LPC_LRUMLEvictor", "fallback_to_lru": False},
                "unicache": {"mode": "unicache", "eviction_policy": "unicache"},
                "flexcache": {"mode": "efficiency_partition", "eviction_policy": "lru"}}[method]
    prefix = method if method in ("tlru", "lpc") else "cache"
    for path in server.glob(prefix + "_*.jsonl"):
        with path.open() as stream:
            for line in stream:
                event = json.loads(line)
                snapshot = event.get("snapshot", {})
                if event.get("event") in ("startup", "installed") and all(snapshot.get(k) == v for k, v in expected.items()):
                    return {"method": method, "startup_audit": path.name, "verified_fields": expected}
    raise RuntimeError(f"No matching {method} adapter startup audit in {server}")


def proc_table():
    table = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            rest = (path / "stat").read_text().rsplit(")", 1)[1].split()
            table[int(path.name)] = dict(ppid=int(rest[1]), start=int(rest[19]), state=rest[0])
        except (OSError, ValueError, IndexError):
            continue
    return table


class OwnedTree:
    """Track only this launcher's PID tree by PID plus kernel start time."""
    def __init__(self, process):
        self.process = process
        self.identities = {}
        self.observe()

    def observe(self):
        table = proc_table()
        selected = {pid for pid, start in self.identities.items()
                    if pid in table and table[pid]["start"] == start}
        if self.process.poll() is None and self.process.pid in table:
            selected.add(self.process.pid)
        while True:
            children = {pid for pid, row in table.items() if row["ppid"] in selected}
            if children <= selected:
                break
            selected |= children
        for pid in selected:
            self.identities[pid] = table[pid]["start"]
        return {pid: table[pid] for pid in selected if table[pid]["state"] != "Z"}

    def signal(self, signum):
        table = self.observe()
        for pid in sorted(table, reverse=True):
            if pid == os.getpid():
                continue
            identity = self.identities.get(pid)
            current = proc_table().get(pid)
            if identity is None or current is None or current["start"] != identity:
                continue
            try:
                os.kill(pid, signum)
            except ProcessLookupError:
                pass

    def stop(self, timeout):
        actions = []
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGINT)
                actions.append("SIGINT launcher process group")
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + timeout
        while self.observe() and time.monotonic() < deadline:
            time.sleep(.25)
        if self.observe():
            self.signal(signal.SIGTERM)
            actions.append("SIGTERM verified owned PID tree")
            deadline = time.monotonic() + 15
            while self.observe() and time.monotonic() < deadline:
                time.sleep(.25)
        if self.observe():
            self.signal(signal.SIGKILL)
            actions.append("SIGKILL verified owned PID tree")
            deadline = time.monotonic() + 10
            while self.observe() and time.monotonic() < deadline:
                time.sleep(.25)
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        return dict(actions=actions, launcher_returncode=self.process.poll(),
                    remaining_owned_pids=sorted(self.observe()))
