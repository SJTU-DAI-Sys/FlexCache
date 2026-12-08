#!/usr/bin/env python3
"""Read-only model review; create one new report directory without overwrites.

No training, tokenizer, request extraction, deployment, or runner imports occur.
The JSON first layer already folds StandardScaler into its affine parameters.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import sys
import time

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parent
STRUCT = ROOT.parent
OLD = STRUCT / "ranked_budget_mlp_v1"
BUDGETS = (4, 8, 12, 16)
SAMPLE_SEED = 20261101
SAMPLES = 512
ROUNDS = 10


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def save_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def save_csv(path, rows):
    assert rows, path
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def weights(data, splits):
    """Reproduce the frozen runner's source balancing, then class balancing."""
    result = {}
    for split, ids in splits.items():
        source, y = data["sources"][ids], data["labels"][ids]
        value = data["row_weights"][ids].astype(np.float64).copy()
        for name in np.unique(source):
            mask = source == name
            value[mask] *= len(ids) / len(set(source)) / value[mask].sum()
        for label, mass in ((0, 3 / 7), (1, 4 / 7)):
            mask = y == label
            assert mask.any(), (split, label)
            value[mask] *= len(ids) * mass / value[mask].sum()
        assert np.isfinite(value).all() and (value > 0).all()
        assert np.isclose(value[y == 1].sum() / value.sum(), 4 / 7)
        result[split] = value
    return result


def score(y, logits, sources, row_weights):
    y = np.asarray(y, dtype=bool)
    prediction = logits >= 0
    assert len(y) and np.isfinite(logits).all()
    false_negative = int((y & ~prediction).sum())
    false_positive = int((~y & prediction).sum())
    positive, negative = int(y.sum()), int((~y).sum())
    recalls = ([1 - false_negative / positive] if positive else []) + ([1 - false_positive / negative] if negative else [])
    errors = prediction != y
    return dict(records=len(y), accuracy=float((~errors).mean()), errors=int(errors.sum()),
                agent_as_ordinary=false_negative, ordinary_as_agent=false_positive,
                agent_records=positive, ordinary_records=negative,
                agent_recall=1 - false_negative / positive if positive else None,
                ordinary_recall=1 - false_positive / negative if negative else None,
                ordinary_false_positive_rate=false_positive / negative if negative else None,
                agent_false_negative_rate=false_negative / positive if positive else None,
                balanced_accuracy=float(np.mean(recalls)),
                source_macro_accuracy=float(np.mean([(prediction[sources == s] == y[sources == s]).mean() for s in np.unique(sources)])),
                weighted_error=float(np.average(errors, weights=row_weights)),
                weighted_logloss=float(np.average(np.logaddexp(0, logits) - y * logits, weights=row_weights)))


class FoldedMLP:
    def __init__(self, path, expected=None):
        self.path = Path(path)
        artifact = read(path)
        assert artifact["type"] == "mlp"
        assert artifact["scaler_folded_into_weights"] is True
        self.names = artifact["feature_names"]
        if expected is not None:
            assert self.names == expected, path
        self.median = np.asarray(artifact["impute_median"], dtype=np.float64)
        self.layers = [(np.asarray(layer["weight"], dtype=np.float64), np.asarray(layer["bias"], dtype=np.float64)) for layer in artifact["layers"]]
        width = len(self.names)
        assert [w.shape for w, _ in self.layers] == [(32, width), (16, 32), (1, 16)]
        assert [b.shape for _, b in self.layers] == [(32,), (16,), (1,)]
        assert self.median.shape == (width,) and np.isfinite(self.median).all()
        assert all(np.isfinite(w).all() and np.isfinite(b).all() for w, b in self.layers)
        self.parameters = sum(w.size + b.size for w, b in self.layers)
        assert self.parameters == artifact["trainable_parameters"] == 32 * width + 577

    def forward(self, raw):
        # Deliberately no StandardScaler: it is already folded into layer zero.
        value = np.asarray(raw, dtype=np.float64)
        value = np.where(np.isnan(value), self.median, value)
        for index, (weight, bias) in enumerate(self.layers):
            value = value @ weight.T + bias
            if index < len(self.layers) - 1:
                value = np.maximum(value, 0)
        assert np.isfinite(value).all()
        return value[:, 0]

    def scalar(self, raw):
        # Same exported model and median, one numeric request per call.
        value = np.where(np.isnan(raw), self.median, raw)
        for index, (weight, bias) in enumerate(self.layers):
            value = weight @ value + bias
            if index < len(self.layers) - 1:
                np.maximum(value, 0, out=value)
        return float(value[0])


class CheckpointMLP(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(width, 32), torch.nn.ReLU(), torch.nn.Dropout(.05),
            torch.nn.Linear(32, 16), torch.nn.ReLU(), torch.nn.Dropout(.05), torch.nn.Linear(16, 1))

    def forward(self, value):
        return self.net(value).squeeze(-1)


def checkpoint_logits(path, exported, raw, preprocessing):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    width = len(exported.names)
    assert checkpoint["feature_names"] == exported.names
    assert checkpoint["n_in"] == width and checkpoint["hidden"] == [32, 16]
    assert checkpoint["threshold"] == .5
    median, mean, scale = [np.asarray(checkpoint[name], dtype=np.float64) for name in ("impute_median", "x_mean", "x_std")]
    for key, actual in (("median", median), ("mean", mean), ("scale", scale)):
        assert np.array_equal(actual, preprocessing[key][:width]), (path, key)
    assert np.array_equal(median, exported.median)
    assert np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()
    filled = np.where(np.isnan(raw.astype(np.float64)), median, raw.astype(np.float64))
    normalized = ((filled - mean) / scale).astype(np.float32)
    assert np.isfinite(normalized).all()
    model = CheckpointMLP(width)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    assert sum(p.numel() for p in model.parameters()) == exported.parameters
    with torch.inference_mode():
        logits = model(torch.from_numpy(normalized)).numpy()
    return logits, checkpoint


def check_counts(actual, expected, location):
    for name in ("records", "errors", "agent_as_ordinary", "ordinary_as_agent", "agent_records", "ordinary_records"):
        assert actual[name] == expected[name], (location, name, actual[name], expected[name])
    assert abs(actual["accuracy"] - expected["accuracy"]) < 1e-12, location


def dataset_tables(data, splits):
    counts, missing = [], []
    names = data["feature_names"].tolist()
    partitions = {"all": np.arange(len(data["labels"])), **splits}
    for split, ids in partitions.items():
        for origin in ("all", *sorted(set(data["row_origin"][ids]))):
            origin_ids = ids if origin == "all" else ids[data["row_origin"][ids] == origin]
            for source in ("all", *sorted(set(data["sources"][origin_ids]))):
                subset = origin_ids if source == "all" else origin_ids[data["sources"][origin_ids] == source]
                raw = data["features"][subset]
                counts.append(dict(split=split, origin=origin, source=source, records=len(subset),
                    groups=len(set(data["groups"][subset])), agent=int(data["labels"][subset].sum()),
                    ordinary=int((data["labels"][subset] == 0).sum()), original_agent=int(data["original_labels"][subset].sum()),
                    relabeled=int(data["relabeled"][subset].sum()), augmented=int(data["is_augmented"][subset].sum()),
                    missing_rows=int(np.isnan(raw).any(axis=1).sum()), missing_cells=int(np.isnan(raw).sum())))
        for column, feature in enumerate(names):
            value = data["features"][ids, column]
            missing.append(dict(split=split, feature=feature, records=len(ids), nan_cells=int(np.isnan(value).sum()), inf_cells=int(np.isinf(value).sum())))
    return counts, missing


def numerical_audit(models, data, splits, preprocessing, chosen):
    test = splits["test"]
    assert len(test) >= SAMPLES
    random_ids = np.random.default_rng(SAMPLE_SEED).choice(test, SAMPLES, replace=False)
    nan_ids = test[np.isnan(data["features"][test]).any(axis=1)]
    audit_ids = np.unique(np.concatenate((random_ids, nan_ids)))
    random_set, nan_set = set(random_ids.tolist()), set(nan_ids.tolist())
    rows = [dict(global_row_id=int(index), random_sample=index in random_set, actual_nan=index in nan_set,
                 origin=str(data["row_origin"][index]), source=str(data["sources"][index])) for index in audit_ids]
    results, arrays, parameters = [], {"random_test_indices": random_ids, "all_nan_test_indices": nan_ids, "audited_indices": audit_ids}, []
    names = data["feature_names"].tolist()
    for budget in BUDGETS:
        model = models[budget]
        raw = data["features"][audit_ids][:, [names.index(n) for n in model.names]].astype(np.float64)
        path = model.path.parent / "request_classifier.pt"
        expected, checkpoint = checkpoint_logits(path, model, raw, preprocessing)
        exported = model.forward(raw)
        scalar = np.asarray([model.scalar(row) for row in raw])
        disagreements = int(((exported >= 0) != (expected >= 0)).sum())
        scalar_disagreements = int(((scalar >= 0) != (expected >= 0)).sum())
        assert disagreements == scalar_disagreements == 0, (budget, disagreements, scalar_disagreements)
        result = dict(budget=budget, seed=chosen[str(budget)], parameters=model.parameters,
            audited_rows=len(audit_ids), common_random_rows=SAMPLES, all_test_nan_rows=len(nan_ids),
            selected_feature_nan_rows=int(np.isnan(raw).any(axis=1).sum()), selected_feature_nan_cells=int(np.isnan(raw).sum()),
            json_vs_checkpoint_class_disagreements=disagreements, scalar_json_vs_checkpoint_class_disagreements=scalar_disagreements,
            json_vs_checkpoint_max_abs_logit=float(np.max(np.abs(exported - expected))),
            json_vs_checkpoint_p95_abs_logit=float(np.quantile(np.abs(exported - expected), .95)),
            scalar_json_vs_checkpoint_max_abs_logit=float(np.max(np.abs(scalar - expected))),
            min_abs_checkpoint_logit=float(np.abs(expected).min()), min_abs_json_logit=float(np.abs(exported).min()))
        results.append(result)
        arrays[f"budget_{budget}_checkpoint_logits"] = expected
        arrays[f"budget_{budget}_folded_json_logits"] = exported
        arrays[f"budget_{budget}_scalar_json_logits"] = scalar
        parameters.append(dict(model="retrained", budget=budget, seed=chosen[str(budget)],
            parameters=model.parameters, architecture=f"{budget}->32->16->1", best_epoch=checkpoint["best_epoch"],
            feature_names=" | ".join(model.names), model_json=str(model.path), checkpoint=str(path),
            model_json_sha256=sha(model.path), checkpoint_sha256=sha(path)))
        print(json.dumps(dict(stage="numerical_audit", **result)), flush=True)
    detail = dict(status="passed", classification_disagreements=0, random_seed=SAMPLE_SEED,
        random_rows=SAMPLES, all_actual_nan_test_rows=len(nan_ids), unique_audited_rows=len(audit_ids),
        missing_row_policy="Union of a shared 512-row test sample and EVERY test row containing an actual NaN in any candidate; no synthetic NaNs",
        json_path="raw -> training median -> folded JSON affine/ReLU; NO additional standardization",
        checkpoint_path="raw -> training median -> training mean/scale in float64 -> float32 -> eval-mode PyTorch checkpoint",
        sources={str(source): int((data["sources"][audit_ids] == source).sum()) for source in np.unique(data["sources"][audit_ids])},
        by_budget=results)
    return detail, rows, arrays, parameters, random_ids


def benchmark(models, data, random_ids, cpu):
    initial_affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    chosen_cpu = cpu if cpu is not None else (initial_affinity[0] if initial_affinity else None)
    if chosen_cpu is not None and hasattr(os, "sched_setaffinity"):
        assert chosen_cpu in initial_affinity, chosen_cpu
        os.sched_setaffinity(0, {chosen_cpu})
    names = data["feature_names"].tolist()
    vectors = {k: np.ascontiguousarray(data["features"][random_ids][:, [names.index(n) for n in models[k].names]], dtype=np.float64) for k in BUDGETS}
    for _ in range(2):
        for index in range(SAMPLES):
            for budget in BUDGETS:
                models[budget].scalar(vectors[budget][index])
    raw_times = np.empty((len(BUDGETS), ROUNDS, SAMPLES), dtype=np.int64)
    orders = np.empty((ROUNDS, SAMPLES), dtype=np.int64)
    rng = np.random.default_rng(SAMPLE_SEED + 1)
    checksum = 0.
    try:
        for round_index in range(ROUNDS):
            order = rng.permutation(SAMPLES)
            orders[round_index] = order
            for position, sample_index in enumerate(order):
                # Rotate model order per request and round to reduce order bias.
                offset = (round_index + position) % len(BUDGETS)
                for model_index in (*range(offset, len(BUDGETS)), *range(offset)):
                    budget = BUDGETS[model_index]
                    row, forward = vectors[budget][sample_index], models[budget].scalar
                    start = time.perf_counter_ns()
                    logit = forward(row)
                    elapsed = time.perf_counter_ns() - start
                    raw_times[model_index, round_index, position] = elapsed
                    checksum += logit
    finally:
        if initial_affinity and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, set(initial_affinity))
    records = []
    for index, budget in enumerate(BUDGETS):
        value = raw_times[index].reshape(-1) / 1000
        records.append(dict(budget=budget, requests_per_round=SAMPLES, interleaved_rounds=ROUNDS, measurements=len(value),
            unit="microseconds_per_request", p50=float(np.quantile(value, .5)), p95=float(np.quantile(value, .95)),
            p99=float(np.quantile(value, .99)), mean=float(value.mean()), minimum=float(value.min()), maximum=float(value.max())))
    cpu_model = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu_model = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith("model name")), "unknown")
    detail = dict(kernel="NumPy float64, training median imputation + folded JSON affine/ReLU + scalar logit; one request per call",
        excludes=["body extraction", "prompt rendering", "tokenization", "JSON loading", "feature selection", "disk IO", "request scheduling"],
        samples=SAMPLES, rounds=ROUNDS, warmup_rounds=2, shared_test_rows=True,
        order="shared per-round request permutation; model order rotates per request and round", random_seed=SAMPLE_SEED + 1,
        cpu=chosen_cpu, cpu_model=cpu_model, initial_affinity=initial_affinity, single_thread=True,
        environment=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                         platform=platform.platform(), threadpools=threadpool_info()),
        interpretation="Local numeric-forward latency only; concurrent host load can affect tails; not end-to-end request latency", checksum=checksum, records=records)
    return detail, {"times_ns": raw_times, "sample_order": orders, "test_indices": random_ids, "budgets": np.asarray(BUDGETS)}


def percentage(value):
    return "无此类样本" if value is None else f"{value * 100:.4f}%"


def result_line(row):
    return (f"{row['model']} / {row['budget']}维 / seed={row['seed']}：n={row['records']}，"
            f"准确率={percentage(row['accuracy'])}，错误={row['errors']}（Agent→普通={row['agent_as_ordinary']}，"
            f"普通→Agent={row['ordinary_as_agent']}），普通误判率={percentage(row['ordinary_false_positive_rate'])}")


def make_text(protocol, summary, selection, data, splits, final, aggregate, regression, audit, speed, rag_manifest, parameters):
    selected_budget = selection["budget_selected_by_validation"]
    lines = ["服务类别标签重训：实验结果", "", f"报告生成时间（UTC）：{datetime.now(timezone.utc).isoformat()}",
        f"验证集选定预算：{selected_budget}维；对应 seed：{selection['chosen_seeds'][str(selected_budget)]}。",
        "特征排序、checkpoint、seed 和预算均按冻结的验证集规则选择；测试结果和1068条回归结果不参与选择。",
        "没有训练生产模型、修改部署配置或发布模型。", "", "数据与标签口径：",
        "Agent=已有核验的Agent轨迹，或请求实际声明tools、存在历史tool_calls/tool/function交互；普通=没有工具/Agent证据的对话或文档问答。",
        "只把原标签0且存在真实工具证据的旧样本改为1，不按来源名称整体改标签；旧正类保持。",
        f"总记录={len(data['labels'])}；旧数据={int((data['row_origin'] == 'legacy').sum())}；新增RAG={int((data['row_origin'] == 'supplement_rag').sum())}；纠正标签={int(data['relabeled'].sum())}。",
        "各集合记录数：" + "，".join(f"{s}={len(ids)}" for s, ids in splits.items()) + "。",
        "旧test已经被检查过，只是开发复核集；报告另列原旧标签以解释标签口径变化，原标签成绩不作为新服务语义的选型依据。",
        "新增RAG按文档与会话component整体隔离train/validation/test，并排除已知1068回归集会话及文档component。",
        "新增RAG来自同一个本地INSCIT查询来源，是有真实来源的受控文档问答构造；不同长度/布局不等于新增独立会话，也不是线上独立采集的请求或在线检索日志。",
        "现有1068条仅为已观察的regression，不加入训练、验证或预算选择；回归成绩不能称为新的盲测。",
        "行权重先平衡来源，再令普通/Agent质量为3/7与4/7；原始准确率与加权损失分开报告。", "", "候选特征与参数："]
    for row in parameters:
        lines.append(f"{row['budget']}维，{row['parameters']}参数，seed={row['seed']}，best_epoch={row['best_epoch']}：{row['feature_names']}")
    for view, label in (("validation_corrected", "纠正标签后的合并验证集"),
                        ("test_corrected_combined", "纠正标签后的合并test（旧开发复核+新RAG）"),
                        ("test_legacy_corrected", "旧development test，纠正后的服务标签"),
                        ("test_rag_component", "新增RAG component隔离test（全部为普通类）"),
                        ("development_test_original_labels", "旧development test，原标签诊断口径")):
        lines.extend(("", label + "："))
        lines.extend(result_line(row) for row in final if row["dataset"] == view)
    lines.extend(("", "三seed稳定性（均值±样本标准差）："))
    for row in aggregate:
        if row["dataset"] in ("test_corrected_combined", "test_rag_component"):
            lines.append(f"{row['budget']}维 / {row['dataset']}：准确率={row['accuracy_mean'] * 100:.4f}%±{row['accuracy_std'] * 100:.4f}个百分点；普通误判率={row['ordinary_false_positive_rate_mean'] * 100:.4f}%±{row['ordinary_false_positive_rate_std'] * 100:.4f}个百分点。")
    lines.extend(("", "现有1068条回归："))
    for row in regression:
        if row["source"] == "overall":
            lines.append(f"{row['budget']}维 / seed={row['seed']}：n={row['records']}，准确率={float(row['accuracy']) * 100:.4f}%，错误={row['errors']}（Agent→普通={row['agent_as_ordinary']}，普通→Agent={row['ordinary_as_agent']}）。")
    lines.extend(("回归各来源明细见 regression_results.csv；来源可能与早期语料存在身份重叠，因此不声称未见过。", "", "独立数值一致性审核：",
        f"四预算使用完全相同的512个随机test行，加上test里全部{audit['all_actual_nan_test_rows']}个真实NaN行，共{audit['unique_audited_rows']}个去重样本。",
        "JSON路径：原始特征→训练中位数填补→含已折叠标准化的层；不得重复标准化。",
        "checkpoint路径：原始特征→训练中位数填补→训练均值/标准差→float32 PyTorch eval前向。",
        "四预算的JSON批量、JSON单请求与checkpoint分类差异均断言为0；没有构造人工缺失值，也没有删除缺失行。"))
    for row in audit["by_budget"]:
        lines.append(f"{row['budget']}维：分类差异={row['json_vs_checkpoint_class_disagreements']}；最大logit绝对差={row['json_vs_checkpoint_max_abs_logit']:.9g}；所选特征缺失行={row['selected_feature_nan_rows']}，缺失单元={row['selected_feature_nan_cells']}。")
    lines.extend(("各特征真实缺失计数、数据来源分布、审核行号及两条路径的logit已单独保存。", "", "CPU单线程数字前向测速："))
    if speed is None:
        lines.append("本次未启用测速。")
    else:
        lines.append(f"CPU={speed['cpu_model']}，固定逻辑核={speed['cpu']}；共享512请求，预热2轮、交错测量10轮，每预算5120次。")
        lines.append("计时范围只有原始数字向量的中位数填补、folded JSON affine/ReLU前向和标量logit；不含正文提取、render、分词、模型加载和特征提取。")
        for row in speed["records"]:
            lines.append(f"{row['budget']}维：p50={row['p50']:.3f}微秒，p95={row['p95']:.3f}微秒。")
        lines.append("这是当前主机上的数字前向延迟，不能外推为端到端服务延迟；并发负载会影响尾延迟。")
    lines.extend(("", "新增RAG来源与隔离审核：", json.dumps(rag_manifest.get("audit", {}), ensure_ascii=False),
        "各split的独立group/会话数量和上下文长度分布见 rag_supplement_summary.json。",
        "", "文件说明：final_results.csv=各预算验证集选中seed及原ranked4对照；all_seed_results.csv=三seed各口径；three_seed_aggregate.csv=三seed均值和标准差；",
        "selected_source_results.csv=所选模型各来源；dataset_counts.csv/feature_missing_counts.csv=数据、来源、改标及真实缺失；",
        "numerical_audit.json/.csv和audit_logits.npz=独立一致性审核；speed_benchmark.json/.csv及speed_raw.npz=数字前向测速；",
        "manifest.json=输入和报告文件SHA256。所有报告文件独占创建，既有实验、模型、标签及输出均未覆盖。"))
    return "\n".join(lines) + "\n"


def run(args):
    output = args.output.resolve()
    assert output != ROOT and ROOT in output.parents, "Report output must be a new child directory of this experiment"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite report directory: {output}")
    required = [ROOT / name for name in ("protocol.json", "data/data.npz", "data/split_indices.npz", "summary.json", "evaluation.json", "analysis_selection.json", "regression/metrics.csv", "shared_preprocessing.npz", "supplement_rag/manifest.json")]
    required += [STRUCT / "data_v1/data.npz", STRUCT / "data_v1/split_indices.npz", OLD / "summary.json", OLD / "runs/budget_4/seed_20261014/model.json", Path(__file__)]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Training/evaluation has not completed; missing {path}")
    protocol, summary, evaluation, selection = [read(ROOT / name) for name in ("protocol.json", "summary.json", "evaluation.json", "analysis_selection.json")]
    assert summary["status"] == "complete" and selection["frozen_before_test"] is True
    assert summary["chosen_seeds"] == selection["chosen_seeds"]
    assert summary["budget_selected_by_validation"] == selection["budget_selected_by_validation"]
    assert summary["no_deployment"] is True and protocol["no_deployment"] is True
    chosen = selection["chosen_seeds"]
    bound = {str(path.resolve()): sha(path) for path in required}
    for path, digest in selection["artifacts"].items():
        assert sha(path) == digest, path
        bound[str(Path(path).resolve())] = digest
    for key, item in protocol["inputs"].items():
        path, digest = (item["path"], item["sha256"]) if isinstance(item, dict) else (key, item)
        assert sha(path) == digest, path
        bound[str(Path(path).resolve())] = digest
    data, splits = load_npz(ROOT / "data/data.npz"), load_npz(ROOT / "data/split_indices.npz")
    legacy, legacy_splits = load_npz(STRUCT / "data_v1/data.npz"), load_npz(STRUCT / "data_v1/split_indices.npz")
    preprocessing = load_npz(ROOT / "shared_preprocessing.npz")
    assert data["features"].shape[1] == 16 and len(set(data["feature_names"])) == 16
    assert not np.isinf(data["features"]).any()
    assert np.array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(len(data["labels"])))
    for a, b in itertools.combinations(splits, 2):
        assert not set(data["groups"][splits[a]]) & set(data["groups"][splits[b]]), (a, b)
    assert preprocessing["feature_names"].tolist() == protocol["ordered_features"]
    assert len(legacy["labels"]) == int((data["row_origin"] == "legacy").sum())
    for split, ids in splits.items():
        assert np.array_equal(ids[data["row_origin"][ids] == "legacy"], legacy_splits[split]), split
    assert np.array_equal(data["original_labels"][:len(legacy["labels"])], legacy["labels"])
    assert np.array_equal(data["sources"][:len(legacy["labels"])], legacy["sources"])
    old_columns = [legacy["feature_names"].tolist().index(name) for name in data["feature_names"]]
    assert np.array_equal(data["features"][:len(legacy["labels"])], legacy["features"][:, old_columns], equal_nan=True)
    corrected_weights, old_weights = weights(data, splits), weights(legacy, legacy_splits)
    rag_manifest = read(ROOT / "supplement_rag/manifest.json")
    for key in ("cross_group_document_components", "cross_group_article_titles", "cross_group_exact_paragraphs", "regression_document_component_overlap", "regression_conversation_overlap"):
        assert rag_manifest["audit"][key] == 0, key
    with (ROOT / "regression/metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        regression = list(csv.DictReader(stream))
    assert {int(r["budget"]) for r in regression} == set(BUDGETS)
    for row in regression:
        assert int(row["seed"]) == int(chosen[str(row["budget"])]), row
        if row["source"] == "overall":
            assert int(row["records"]) == 1068, row
    counts, missing = dataset_tables(data, splits)
    test = splits["test"]
    legacy_mask = data["row_origin"][test] == "legacy"
    rag_mask = data["row_origin"][test] == "supplement_rag"
    assert rag_mask.any() and not data["labels"][test[rag_mask]].any()
    names = data["feature_names"].tolist()
    final, all_seed, source_rows, models = [], [], [], {}

    def evaluate_model(exported, identity, selected):
        columns = [names.index(name) for name in exported.names]
        logits = {split: exported.forward(data["features"][ids][:, columns]) for split, ids in splits.items() if split in ("validation", "test")}
        views = [
            ("validation_corrected", splits["validation"], data["labels"][splits["validation"]], logits["validation"], corrected_weights["validation"]),
            ("test_corrected_combined", test, data["labels"][test], logits["test"], corrected_weights["test"]),
            ("test_legacy_corrected", test[legacy_mask], data["labels"][test[legacy_mask]], logits["test"][legacy_mask], corrected_weights["test"][legacy_mask]),
            ("test_rag_component", test[rag_mask], data["labels"][test[rag_mask]], logits["test"][rag_mask], corrected_weights["test"][rag_mask]),
            ("development_test_original_labels", legacy_splits["test"], legacy["labels"][legacy_splits["test"]], logits["test"][legacy_mask], old_weights["test"])]
        rows = []
        for view, ids, y, z, value_weights in views:
            metrics = score(y, z, data["sources"][ids], value_weights)
            row = dict(**identity, dataset=view, chosen_seed=selected, **metrics)
            rows.append(row)
            if selected:
                final.append(row)
                for source in np.unique(data["sources"][ids]):
                    mask = data["sources"][ids] == source
                    source_rows.append(dict(**identity, dataset=view, source=str(source), **score(y[mask], z[mask], data["sources"][ids][mask], value_weights[mask])))
        return rows

    for budget in BUDGETS:
        for seed in protocol["seeds"]:
            model = FoldedMLP(ROOT / f"runs/budget_{budget}/seed_{seed}/model.json", protocol["feature_sets"][str(budget)])
            is_selected = int(seed) == int(chosen[str(budget)])
            info = evaluation[str(budget)][str(seed)]
            identity = dict(model="retrained", budget=budget, seed=seed, best_epoch=info["best_epoch"], parameters=model.parameters,
                            budget_selected_by_validation=budget == selection["budget_selected_by_validation"], feature_names=" | ".join(model.names))
            rows = evaluate_model(model, identity, is_selected)
            for view, split in (("validation_corrected", "validation"), ("test_corrected_combined", "test")):
                row = next(row for row in rows if row["dataset"] == view)
                check_counts(row, info[split]["combined"], f"budget={budget}/seed={seed}/{split}")
                if is_selected:
                    check_counts(row, summary["selected"][str(budget)][split]["combined"], f"summary/{budget}/{split}")
            all_seed.extend(rows)
            if is_selected:
                models[budget] = model
    baseline = FoldedMLP(OLD / "runs/budget_4/seed_20261014/model.json")
    old_summary = read(OLD / "summary.json")
    assert old_summary["chosen_seeds"]["4"] == 20261014
    baseline_rows = evaluate_model(baseline, dict(model="original_ranked4", budget=4, seed=20261014,
        best_epoch=old_summary["selected"]["4"]["best_epoch"], parameters=baseline.parameters,
        budget_selected_by_validation=False, feature_names=" | ".join(baseline.names)), True)
    check_counts(next(row for row in baseline_rows if row["dataset"] == "development_test_original_labels"), old_summary["selected"]["4"]["test"]["combined"], "original_ranked4/old_development_test")
    aggregate = []
    for budget in BUDGETS:
        for view in dict.fromkeys(row["dataset"] for row in all_seed):
            subset = [row for row in all_seed if row["budget"] == budget and row["dataset"] == view]
            assert len(subset) == len(protocol["seeds"]) == 3
            record = dict(budget=budget, dataset=view, seeds=" | ".join(map(str, protocol["seeds"])))
            for metric in ("accuracy", "errors", "ordinary_false_positive_rate", "agent_recall", "balanced_accuracy", "source_macro_accuracy", "weighted_error", "weighted_logloss"):
                values = [row[metric] for row in subset if row[metric] is not None]
                record[f"{metric}_mean"] = float(np.mean(values)) if values else None
                record[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            aggregate.append(record)
    audit, audit_rows, audit_arrays, parameters, random_ids = numerical_audit(models, data, splits, preprocessing, chosen)
    speed, speed_arrays = benchmark(models, data, random_ids, args.cpu) if not args.no_benchmark else (None, None)
    text = make_text(protocol, summary, selection, data, splits, final, aggregate, regression, audit, speed, rag_manifest, parameters)
    # Recheck every bound input before creating the report. A failed audit writes no final report.
    for path, digest in bound.items():
        assert sha(path) == digest, f"Input changed during reporting: {path}"
    output.mkdir(parents=False, exist_ok=False)
    for filename, rows in (("final_results.csv", final), ("all_seed_results.csv", all_seed), ("three_seed_aggregate.csv", aggregate),
                           ("selected_source_results.csv", source_rows), ("dataset_counts.csv", counts), ("feature_missing_counts.csv", missing),
                           ("model_parameters.csv", parameters), ("regression_results.csv", regression), ("numerical_audit.csv", audit["by_budget"]), ("audit_rows.csv", audit_rows)):
        save_csv(output / filename, rows)
    save_json(output / "numerical_audit.json", audit)
    save_json(output / "rag_supplement_summary.json", {key: rag_manifest[key] for key in ("schema", "rows", "splits", "audit", "limitations")})
    with (output / "audit_logits.npz").open("xb") as stream:
        np.savez_compressed(stream, **audit_arrays)
    if speed is not None:
        save_json(output / "speed_benchmark.json", speed)
        save_csv(output / "speed_benchmark.csv", speed["records"])
        with (output / "speed_raw.npz").open("xb") as stream:
            np.savez_compressed(stream, **speed_arrays)
    with (output / "实验结果.txt").open("x", encoding="utf-8") as stream:
        stream.write(text)
    save_json(output / "manifest.json", dict(status="complete", created_utc=datetime.now(timezone.utc).isoformat(),
        source_experiment=str(ROOT), no_training=True, no_deployment=True, no_input_mutation=True,
        output_policy="New directory and exclusive-create files; existing reports are never overwritten",
        selected_budget=selection["budget_selected_by_validation"], chosen_seeds=chosen,
        inputs=bound, outputs={path.name: dict(sha256=sha(path), bytes=path.stat().st_size) for path in sorted(output.iterdir())}))
    print(json.dumps(dict(status="complete", output=str(output), selected_budget=selection["budget_selected_by_validation"],
        numerical_class_disagreements=audit["classification_disagreements"],
        rag_test=[row for row in final if row["dataset"] == "test_rag_component"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed service-label study and regression results")
    parser.add_argument("--study-dir", type=Path, required=True, help="Historical study directory containing data_v1 and ranked_budget_mlp_v1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu", type=int, help="Optional permitted logical CPU for the numeric forward benchmark")
    parser.add_argument("--no-benchmark", action="store_true")
    arguments = parser.parse_args()
    ROOT = arguments.run_dir.resolve()
    STRUCT = arguments.study_dir.resolve()
    OLD = STRUCT / "ranked_budget_mlp_v1"
    if arguments.output is None:
        arguments.output = ROOT / "final_report_v1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        run(arguments)
