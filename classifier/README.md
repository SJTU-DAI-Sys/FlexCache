# Request classifier

The serving plugin uses a frozen 8-input MLP. From an installed checkout, run this CPU inference check:

```python
from flexkv_vllm.classifier import get_classifier

classifier = get_classifier()
print(classifier.classify({"messages": [{"role": "user", "content": "Hello!"}]}))
```

## Retrain using your own requests

Install the classifier training dependencies from the root README. Run the following commands from the repository root. Supply two UTF-8 JSONL files: a base corpus with both agent and ordinary requests, and a supplement of ordinary document-grounded requests. Each row must include an OpenAI chat `body`, integer `label` (0 for ordinary, 1 for agent), `source`, `group` and `split` (`train`, `validation` or `test`). Example row:

```json
{"source":"my-chat","group":"session-17","split":"train","label":0,"body":{"messages":[{"role":"user","content":"What is a prefix?"}]}}
```

Keep all turns of a task or session in one split, and keep related RAG documents in the same split. Include both service classes in each merged split. The converter uses the bundled DeepSeek tokenizer and render code to compute structural and prompt-length features, then assigns each group equal total row weight within its input corpus.

```bash
python classifier/retrain/prepare_requests.py base.jsonl --kind base --output runs/base
python classifier/retrain/prepare_requests.py rag.jsonl --kind rag --output runs/rag
runner=classifier/retrain/run_service_retrain.py
python "$runner" freeze-plan
python "$runner" prepare-data --base-data runs/base --supplement runs/rag
python "$runner" rank
python "$runner" prepare-training
for k in 4 8 12 16; do python "$runner" train --budget "$k" --device cpu; done
python "$runner" evaluate
```

Results go into `runs/classifier/`. Use `--run-dir DIR` on each runner command for another experiment. The plan and per-budget outputs are single-use. Training selects the rank order and seeds on validation data, then writes the selected seeds to `analysis_selection.json`, metrics to `metrics.csv` and both `request_classifier.pt` and `model.json` to `runs/budget_<k>/seed_<seed>/` under the run directory. CUDA training accepts `--device cuda:0`; use `CUBLAS_WORKSPACE_CONFIG=:4096:8` with deterministic PyTorch operations. The serving plugin verifies the shipped checkpoint and feature order by hash. Training on a different corpus produces a new research checkpoint.

## Reproduce with the historical inputs

The released model used a base corpus of mixed agent/chat requests and an INSCIT supplement with held-out conversations and document components. If you have the original prepared feature matrices and split indices, pass their directories directly to `prepare-data` and run the same subsequent stages. In the archived release study, the rebuilt feature matrix has SHA256 `9c02a99d46a38c9cbb99111fe8a2978bc5adbb70fb8fdd7cba73fff33717f68e` and the merged split indices have SHA256 `75e56d065737a545b1981bdf61a9403afea76069241a426edf3bf18a7aab3d91`. The base directory contains `data.npz` and `split_indices.npz`. The supplement contains `supplement.npz` and `split_indices.npz`. Exact reconstruction requires the same inputs, grouped splits, software and device. The repository distributes the model, tokenizer, training code and protocol. Obtain source datasets separately under their original terms.

`prepare_rag_supplement.py` and `audit_rag_supplement.py` reconstruct and audit the historical INSCIT supplement when the original INSCIT dev JSON, prepared RAG session inventory and 1068-request exclusion trace are available. Use their `--help` for the input paths. The runner's optional `regression --trace TRACE` evaluates a completed run on that workload. The historical comparison report also requires the original reference study outputs.

The top-level scripts in this directory implement the earlier structural-feature training, feature-budget search and holdout analyses. The deployed eight-feature model uses the service-label pipeline in `retrain/`.
