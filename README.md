<p align="center">
  <img src="docs/figures/flexcache-wordmark-retro.png" width="640" alt="FlexCache wordmark with a red and black partitioned F">
</p>

<h1 align="center">FlexCache: Agent-aware Prefix Cache Management for LLM Serving</h1>

<p align="center">
  <a href="requirements.txt"><img src="docs/badges/vllm.svg" alt="vLLM 0.34.0"></a>
  <a href="pyproject.toml"><img src="docs/badges/version.svg" alt="Version v0.1.0"></a>
  <a href="LICENSE"><img src="docs/badges/license.svg" alt="Apache License 2.0"></a>
  <a href="#feedback"><img src="docs/badges/feedback.svg" alt="Feedback: Issues"></a>
  <a href="#contributions"><img src="docs/badges/contributions.svg" alt="Contributions welcome"></a>
</p>

**FlexCache** manages vLLM’s prefix cache for workloads that mix agent traffic with regular chatbot and retrieval-augmented generation (RAG) requests. Successive calls in an agent workflow often reuse a long, growing conversation history, while independent chatbot conversations may share only a system prompt. In a shared cache, either class can evict prefixes the other will soon need.

FlexCache uses a lightweight, 833-parameter classification head to distinguish agent requests from regular traffic as they arrive. The scheduler uses these predictions to partition the cache dynamically, reserving a minimum share for each class and adjusting the remaining capacity according to observed prefix reuse.

This repository includes the plugin for the official **vLLM 0.34.0** wheel, pretrained classifier weights, and a replay benchmark for LRU, T-LRU, LPC, UniCache, and FlexCache.

<a id="experimental-results"></a>

## ⚡ Performance

The paper evaluated **DeepSeek-V4-Flash on 8 × NVIDIA H800 80 GB GPUs**. All five policies used the same model, cache budget, and input traces. SkillsBench supplied agent trajectories, and INSCIT and WildChat supplied the regular requests. The following results are from the paper. The vLLM 0.34.0 port was validated separately with tests and single-GPU inference.

**Time to first token (TTFT) and cache hit rate.** With concurrency fixed at 16, FlexCache recorded the lowest mean TTFT and highest token cache hit rate at all six agent request shares (40%–90%). At **90% agent requests**, mean TTFT fell from **2.60 s with LRU to 1.58 s with FlexCache** (1.65× speedup). The largest hit-rate gain came at **80% agent requests**, from **52.86% to 70.50%** (+17.64 percentage points).

<details>
<summary>Table II from the paper · Mean, P90 and P99 TTFT and token cache hit rate</summary>

<img src="docs/figures/paper-table-ii.png" width="600" alt="Table II. At concurrency 16, FlexCache has the lowest mean, P90 and P99 TTFT and the highest token cache hit rate at each of the six agent request shares.">

</details>

**Meeting a one-second TTFT deadline.** A separate experiment swept the arrival rate from 0.5 to 3 requests/s. At **40% agent requests and 2.5 requests/s**, **40.00%** of FlexCache requests met the deadline, compared with **12.87%** for LRU, the best baseline at that point (+27.13 percentage points).

![Figure 6 from the paper. Six panels show how often each policy meets the one-second TTFT deadline as arrival rate increases, for agent request shares from 40% to 90%.](docs/figures/paper-slo-attainment.png)

## 🧩 Serving configuration

The default `deepseek_v4` profile serves DeepSeek-V4-Flash. The bundled classifier was trained on this model's request features. The plugin requires synchronous scheduling and a single GPU block pool per worker. The launcher's `--prefix-cache-retention-interval None` setting preserves dense checkpoints for sparse attention.

<a id="installation"></a>

## 📦 Installation

Use a source checkout on Linux with Python 3.12. GPU serving requires a CUDA 13-compatible driver, the CUDA toolkit, and local model weights.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"
```

<details>
<summary>CPU environment for classifier training or inference</summary>

```bash
python3.12 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-training.txt
pip install -e ".[classifier,dev]"
```

</details>

<a id="quick-start"></a>

## 🚀 Quick Start

### Preview the serving command

The launcher includes the default policy and classifier weights in both editable and wheel installations. The preview uses placeholders for private paths and command-line arguments.

```bash
flexcache-serve serve --run-dir ./runs/dry_run_example --dry-run
```

### Serve DeepSeek-V4-Flash on eight GPUs

Use eight idle GPUs and a new run directory. Generate a record of the installed vLLM files and pass it to the launcher to verify the installation before serving.

```bash
export FLEXCACHE_MODEL_PATH=/path/to/DeepSeek-V4-Flash
flexcache-serve record-compatibility --output ./runs/native_compatibility.json

python -m flexkv_vllm.launch serve \
  --config configs/flexcache.json \
  --native-compatibility ./runs/native_compatibility.json \
  --model "$FLEXCACHE_MODEL_PATH" \
  --tp-size 8 \
  --max-model-len 131072 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 16 \
  --port 8310 \
  --run-dir ./runs/flexcache_serve
```

Policy settings include `minimum_ratios`, `idle_lending`, `max_transfer`, and `classifier_checkpoint`. See the [default configuration](configs/flexcache.json).

Keep run directories private. The launcher redacts the command in `launch.json`, but raw vLLM output in `server.log` can contain local paths or request data. Older runs retain the metadata written by their original launcher.

<a id="five-method-benchmark"></a>

## 📊 Benchmarking

Prepare the five policies on CPU with four synthetic requests. Use a new output directory.

```bash
python benchmarks/run_five.py --prepare-only --output runs/benchmark-prepare
```

The preflight checks request ordering, hashes, policy configurations, and launch commands. To measure serving performance on GPUs, follow the [benchmark guide](benchmarks/README.md). The LPC policy requires an additional predictor model, described in the [baseline setup](baselines/README.md).

<a id="running-tests"></a>

### Tests

Run these suites in the vLLM environment. Set `FLEXKV_TEST_MODEL` to a local DeepSeek model configuration and tokenizer for native renderer comparisons. Set `FLEXCACHE_ORACLE_ROOT` to the historical source snapshots for allocation-policy comparisons. Pytest skips those comparisons when their inputs are absent.

```bash
# Core FlexCache, allocator parity, frontend reuse, and UniCache author parity tests
CUDA_VISIBLE_DEVICES="" pytest tests/

# T-LRU baseline adapter & author parity tests
CUDA_VISIBLE_DEVICES="" PYTHONPATH=baselines/tlru/src:src pytest baselines/tlru/tests/

# LPC baseline adapter tests (requires sortedcontainers)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=baselines/lpc/src:src pytest baselines/lpc/tests/

# UniCache online mapping tests
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:tests pytest baselines/unicache/tests/
```

<a id="repository-structure"></a>

## 🗂️ Repository Layout

```text
.
├── src/flexkv_vllm/       # Core FlexCache vLLM plugin (classifier, middleware, scheduler, allocator, launcher)
├── weights/                # Pretrained 8-dim MLP request classifier (.pt & portable .json)
├── configs/                # Default FlexCache policy & serving geometry JSON configs
├── classifier/             # Structural feature extraction, MLP/LightGBM training, and evaluation scripts
├── baselines/              # vLLM 0.34.0 adapters & pinned upstream references for T-LRU, LPC, and UniCache
├── benchmarks/             # Five-method replay harness, workload constructors, and result analyzers
├── tests/                  # Unit, native bridge, allocator parity, and author parity tests
├── docs/                   # Architecture & design documentation
├── pyproject.toml          # Python package metadata & optional dependency groups
├── requirements.txt        # Pinned vLLM 0.34.0 runtime dependencies
├── LICENSE                 # Apache License 2.0
└── NOTICE                  # Third-party attribution
```

For implementation details, see the [architecture guide](docs/architecture.md), [pretrained classifier](weights/README.md), and [classifier training guide](classifier/README.md).

## Feedback

Open the repository’s **Issues** tab to report a bug or suggest a feature. For serving issues, include the vLLM version, model, and a minimal command that reproduces the problem.

## Contributions

Fixes, benchmark improvements, and documentation updates are welcome. Submit a change through the repository’s **Pull requests** tab and describe how you tested it.

## License

FlexCache is released under the [Apache License 2.0](LICENSE). Third-party components and attributions are listed in [NOTICE](NOTICE).
