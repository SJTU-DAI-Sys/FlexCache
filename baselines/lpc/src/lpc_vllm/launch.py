"""Own the one official LPC GPU predictor and an unchanged vLLM command.

The caller performs its idle-device check before launching this wrapper. Both
owned children receive the same CUDA_VISIBLE_DEVICES. The predictor occupies
visible GPU0, starts outside measurement, and is terminated with this wrapper.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .transport import PredictionClient

PREDICTOR_PYTHON = os.environ.get("LPC_PREDICTOR_PYTHON", sys.executable)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status-dir", type=Path, required=True)
    parser.add_argument("--ready-timeout", type=float, default=600)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A real vLLM command must follow --")
    args.status_dir.mkdir(parents=True, exist_ok=True)
    socket = Path(f"/tmp/flexkv_lpc_{os.getpid()}.sock")
    env = dict(os.environ, LPC_PREDICTOR_SOCKET=str(socket))
    status = args.status_dir/"predictor_status.json"
    processes = []
    log = (args.status_dir/"predictor.log").open("w")
    cleaned = False
    def cleanup(*_):
        nonlocal cleaned
        if cleaned:
            return
        cleaned = True
        # Keep the predictor alive while vLLM drains and writes its final audit.
        if len(processes) > 1:
            server = processes[1]
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGINT)
                try:
                    server.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGTERM)
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(server.pid, signal.SIGKILL)
                        server.wait(timeout=5)
        if processes:
            broker = processes[0]
            if broker.poll() is None:
                try:
                    final = PredictionClient(str(socket)).rpc({"op": "stats"})
                    (args.status_dir/"predictor_final.json").write_text(json.dumps(final, indent=2)+"\n")
                except Exception as error:
                    (args.status_dir/"predictor_final_error.txt").write_text(str(error)+"\n")
                os.killpg(broker.pid, signal.SIGTERM)
                try:
                    broker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(broker.pid, signal.SIGKILL)
                    broker.wait(timeout=5)
        socket.unlink(missing_ok=True)
    def interrupted(signum, _frame):
        cleanup()
        raise SystemExit(128+signum)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    try:
        broker = subprocess.Popen([PREDICTOR_PYTHON, "-m", "lpc_vllm.prediction_broker",
            "--socket", str(socket), "--status", str(status), "--device", "cuda:0",
            "--ready-timeout", str(args.ready_timeout)], env=env,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        processes.append(broker)
        deadline = time.monotonic()+args.ready_timeout
        while not socket.exists():
            if broker.poll() is not None:
                raise RuntimeError(f"LPC predictor exited during startup ({broker.returncode}); see {log.name}")
            if time.monotonic() >= deadline:
                raise TimeoutError("LPC predictor did not become ready")
            time.sleep(.2)
        client = PredictionClient(str(socket))
        stats = client.rpc({"op": "stats"})
        (args.status_dir/"predictor_initial.json").write_text(json.dumps(stats, indent=2)+"\n")
        server = subprocess.Popen(command, env=env, start_new_session=True)
        processes.append(server)
        while server.poll() is None:
            if broker.poll() is not None:
                raise RuntimeError("LPC predictor exited while vLLM was serving")
            try:
                server.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                pass
        try:
            final = client.rpc({"op": "stats"})
            (args.status_dir/"predictor_final.json").write_text(json.dumps(final, indent=2)+"\n")
        except Exception as error:
            (args.status_dir/"predictor_final_error.txt").write_text(str(error)+"\n")
        return server.returncode
    finally:
        cleanup()
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
