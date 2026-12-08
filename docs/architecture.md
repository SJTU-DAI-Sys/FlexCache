# FlexCache Architecture

FlexCache manages hybrid KV caches (Full Attention + Sliding Window Attention) in vLLM v0.34.0 under mixed **Agent** and **Ordinary** request streams without modifying upstream vLLM source files.

## End-to-End Request Flow

```text
Incoming OpenAI-compatible HTTP Request
   │
   ▼
[1] ASGI Classification Middleware (middleware.py + frontend_reuse.py)
   │  - Extracts 8 arrival-time structural & tokenized-length features
   │  - Runs 8 -> 32 -> 16 -> 1 MLP classifier (weights/request_classifier.pt)
   │  - Attaches region metadata ("agent" vs. "request") to vLLM request extra_args
   ▼
[2] FlexKVScheduler & NativeCacheBridge (scheduler.py + core.py)
   │  - Wraps vLLM v1 KVCacheManager across all hybrid attention cache groups
   │  - Tracks per-region physical block ownership & fast eviction via free_index.py
   │  - Enforces minimum_ratios floor + idle_lending across regions
   ▼
[3] Confirmed-Efficiency Feedback Controller (core.py + benefit.py)
   │  - Measures actual confirmed prefix-reuse benefit per region at batch boundaries
   │  - Adjusts target partition ratios smoothly (bounded by max_transfer & minimum_ratios)
   │  - Emits JSONL audit events for ratio trajectories, evictions, and cache hits
   ▼
vLLM Native Prefill & Decode Execution
```

## Core Modules (`src/flexkv_vllm/`)

| Module | Responsibility |
|---|---|
| `config.py` | Immutable `FlexKVConfig` schema and validation (`lru`, `fixed`, `dynamic`, `unicache`, `efficiency_partition`, `minimum_ratios`, `idle_lending`). |
| `classifier.py` & `classifier_assets/` | Feature extraction (`structural.py`, `derived_input.py`) and fast 8-dim MLP inference. |
| `middleware.py` | Non-invasive ASGI middleware intercepting `/v1/chat/completions` and `/v1/completions` to tag requests with region metadata. |
| `frontend_reuse.py` | Frontend prefix-reuse tracking and metadata caching to keep classification overhead negligible under high concurrency. |
| `request_metadata.py` | Serialization and validation of per-request classification metadata across HTTP/EngineCore boundaries. |
| `core.py` | Hybrid multi-group KV pool partitioner, idle-lending logic, and confirmed-efficiency ratio controller. |
| `free_index.py` | Indexed free-block tracking per region and cache group to avoid linear scans during eviction. |
| `benefit.py` & `history.py` | Confirmed reuse-efficiency accounting and historical tracking. |
| `scheduler.py` | `FlexKVScheduler` and `NativeCacheBridge` hooking allocation, freeing, and end-of-batch hit publication into vLLM v0.34.0. |
| `unicache.py` | Native vLLM v0.34.0 port of UniCache for fair head-to-head benchmarking. |
| `launch.py` | Reproducible CLI server launcher (`python -m flexkv_vllm.launch`). |
