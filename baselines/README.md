# Comparison Baselines on vLLM 0.34.0

To ensure a fair, apples-to-apples comparison on identical hardware, serving geometry (TP8, DeepSeek-V4-Flash hybrid Full + SWA KV cache), and frozen request traces, FlexCache provides non-invasive vLLM 0.34.0 adapters for all comparison methods:

| Method | Location | Upstream Reference | Notes |
|---|---|---|---|
| **LRU** | `src/flexkv_vllm/` (`mode="lru"`) | Native vLLM 0.34.0 | Unmodified native vLLM prefix cache eviction |
| **T-LRU** | `baselines/tlru/` | vLLM commit `5e50139cf46560f8dcbf6d11701a1a05905c765a` | Compiles pinned author `FreeKVCacheBlockQueue` & `BlockPool` AST unchanged from `vendor/vllm/` |
| **LPC** | `baselines/lpc/` | LPC commit `3e750fa07e76344f9d6614a1cd01e2107f746e93` | Compiles pinned author `LRUMLEvictor`, `BlockTracker`, and `MLModel` AST from `vendor/LPC/` |
| **UniCache** | `src/flexkv_vllm/unicache.py` & `baselines/unicache/` | UniCache (Ouyang et al., 2026) | Native bridge with author-parity tests against `vendor/UniCache/` |
| **FlexCache** | `src/flexkv_vllm/` (`mode="efficiency_partition"`) | This repository | 8-dim online classifier + dynamic confirmed-efficiency partitioning + idle lending |

## Baseline-Specific Setup

### T-LRU

All 6 SHA256-pinned upstream vLLM reference files are included in `baselines/tlru/vendor/vllm/` under Apache-2.0. You can override the source path via `TLRU_AUTHOR_SOURCE`.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=baselines/tlru/src:src pytest baselines/tlru/tests/
```

### LPC

The pinned LPC source files and released MLP checkpoint (`lmsys-chat-1m_epoch11_metric_0_5797.pt`) are included in `baselines/lpc/vendor/LPC/`.

For live GPU predictor serving, download the pinned `intfloat/multilingual-e5-small` embedding model (revision `c007d7ef6fd86656326059b28395a7a03a7c5846`) into `baselines/lpc/models/multilingual-e5-small` (or point `LPC_EMBEDDING_PATH` to your local copy), and optionally set `LPC_PREDICTOR_PYTHON` if using an isolated predictor venv.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=baselines/lpc/src:src pytest baselines/lpc/tests/
```

### UniCache

Reference upstream files are placed in `baselines/unicache/vendor/UniCache/` under Apache-2.0 (overridable via `UNICACHE_AUTHOR_SOURCE`).

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:tests pytest tests/test_unicache_author_parity.py tests/test_unicache_native_bridge.py baselines/unicache/tests/
```
