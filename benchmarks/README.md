# Benchmarking FlexCache on vLLM 0.34.0

Run the commands below from the repository root. The five arms use the same DeepSeek-V4-Flash serving geometry, request bodies, generation length, and session-dependent ordering. Native LRU uses the stock vLLM scheduler. T-LRU installs its own scheduler, LPC starts its prediction service and scheduler, and UniCache and FlexCache use the native bridge with separate policy configurations.

## CPU preflight

```bash
python3 benchmarks/run_five.py --prepare-only --output runs/five-preflight
```

This requires only Python 3.11 or newer. It validates all request bodies, session dependencies, phase boundaries, input/plan hashes, policy configurations and classifier weight paths. Inspect `execution/manifest.json`, `protocol.json`, and each `services/<method>/launch.json` in the new run directory. It uses four synthetic requests in two sessions by default. This fixture exercises the interface and is too small for performance conclusions. The GPU, model, vLLM installation and optional LPC predictor assets are checked when serving.

The preflight writes artifact paths relative to `execution/manifest.json`. You can move the directory and verify its hashes again. Launch records use placeholders for private model paths, repository-relative Python package paths and service-relative config and audit paths. The runner passes the original command and environment to each service. The UniCache and FlexCache configurations refer to a verified classifier copied beside each config under `weights/`.

Keep runs with custom traces, plans, protocols, or native captures private. They preserve request bodies, identifiers and other supplied data. GPU runs also retain raw server logs, HTTP output, metrics and telemetry that can identify the host or include workload content. The runner creates its output directory with owner-only access.

## Replay a workload

```bash
python3 benchmarks/run_five.py \
  --input path/to/requests.jsonl \
  --model /path/to/DeepSeek-V4-Flash \
  --output runs/five-gpu
```

Install the repository's serving dependencies first. For the LPC arm, also follow the [LPC setup](../baselines/README.md#lpc) for the author sources, checkpoint and pinned embedding model. The reference geometry uses devices 0–7, tensor parallelism 8, 10 GiB of KV memory per GPU, 4,096 batched tokens, 16 sequences and prompt token details. The host must have eight idle GPUs suitable for DeepSeek-V4-Flash. Adjust KV allocation or batching through `--execution-config` using the keys in [benchmark_settings.json](../configs/benchmark_settings.json). Select a subset with, for example, `--methods lru flexcache`. Every invocation needs a fresh output directory.

Each arm starts a separate server, runs the same length-stratified warmup, clears the prefix cache, and measures a phase-gated closed-loop replay with at most one outstanding request per session. The runner verifies native policy startup events for custom schedulers, exact prompt and output token counts, end-of-stream markers, latency records, and native per-request metric counts. A failed arm leaves its server/client logs and a failed run status. Results and CPU-generated tables are under `results/` and `analysis/`. To regenerate analysis with plots, install matplotlib and run:

```bash
python3 benchmarks/analyze_five.py --root runs/five-gpu --run runs/five-gpu
```

## Prepare your own trace

Provide JSONL with one row per request, in session order. Each row contains a stable `session_id`, an offline `region` of `agent` or `request`, and the full OpenAI-compatible `body` visible at that turn, including prior messages. Optional fields include `request_id`, `source_family`, and a zero-based `schedule_phase_index`. Regions stay client-side. For example:

```json
{"session_id":"example","region":"request","body":{"messages":[{"role":"user","content":"Explain how tides work."}]}}
```

```bash
python3 benchmarks/workloads/prepare_trace.py --input conversations.jsonl --output runs/requests.jsonl
python3 benchmarks/run_five.py --prepare-only --input runs/requests.jsonl --output runs/my-preflight
```

The converter requires the runtime tokenizer dependencies. It preserves original-body hashes, sets the shared 16-token generation contract, derives prompt lengths using the DeepSeek-V4 encoder, and records each turn's predecessor. Native serving checks the resulting token counts. You can also supply a previously validated benchmark trace directly. Use `--plan PATH` to supply a frozen ordering plan, or let the runner derive it from the trace's `ready_s` values. `--input-root DIR` accepts a complete existing input bundle with `data/requests.jsonl`, `plans/seed_0.json`, `manifest.json`, and `protocol.json`.

## Historical workload experiments

The research experiments used SkillsBench, tool-use trajectories, WildChat and ChatRAG-Bench/INSCIT. Acquire source data under its original terms. The three scripts below reproduce the archived workload transformations and cache-metadata analysis when supplied their matching audited artifacts. Original corpus contents, native captures and model weights are external inputs.

| Script | Inputs and result |
|---|---|
| `workloads/construct_dynamic_motivation.py` | Builds the 1,080-request sequence of changing class proportions from audited agent and ordinary windows. |
| `workloads/construct_dynamic_oscillation.py` | Builds the 2,880-request, four-phase alternating-hotset microbenchmark from audited windows and request-level checks. |
| `workloads/fixed_native_replay.py` | Replays native token IDs and classifications against a recorded vLLM cache geometry on CPU at a specified fixed share. Requires serving dependencies. |

Both constructors accept `--agent-input`, `--ordinary-input`, `--agent-receipt`, `--ordinary-receipt`, and `--output`. Place each receipt's trace, compressed native token IDs and classifications beside the receipt or in its input directory. The oscillation builder also reads the per-request checks recorded in the receipt. Each artifact is matched by filename and SHA256. The resulting `inputs/<candidate>/requests.jsonl` and `rps_3/plan.json` can be passed to the runner with `--input` and `--plan`.

For native CPU screening, use `--geometry-json` with a captured startup geometry JSON or a FlexCache server's `cache_<pid>.jsonl`. Provide `--trace`, `--native-token-ids`, `--classifications`, `--agent-share`, and `--out`. Set `PYTHONHASHSEED=0` for repeatable native block hashes.
