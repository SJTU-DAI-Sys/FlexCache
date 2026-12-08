#!/usr/bin/env python3
"""Compare five models on shared, broad, grouped training and test data.

MLPs train on CUDA. Classifiers are timed synchronously on one CPU thread.
This experiment exports models but never changes the production checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn
import torch
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, export_text
from torch import nn


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(y, p):
    y, p = np.asarray(y, dtype=bool), np.asarray(p, dtype=bool)
    fn, fp = int((y & ~p).sum()), int((~y & p).sum())
    pos, neg = int(y.sum()), int((~y).sum())
    recalls = ([1 - fn / pos] if pos else []) + ([1 - fp / neg] if neg else [])
    return {"records": len(y), "accuracy": float((y == p).mean()), "errors": fn + fp,
            "agent_as_ordinary": fn, "ordinary_as_agent": fp,
            "agent_records": pos, "ordinary_records": neg,
            "agent_recall": 1 - fn / pos if pos else None,
            "ordinary_recall": 1 - fp / neg if neg else None,
            "balanced_accuracy": float(np.mean(recalls))}


def score(y, p, sources):
    by_source = {str(s): metrics(y[sources == s], p[sources == s]) for s in sorted(set(sources))}
    combined = metrics(y, p)
    combined["source_macro_accuracy"] = float(np.mean([v["accuracy"] for v in by_source.values()]))
    return {"combined": combined, "by_source": by_source}


def selection_key(result):
    value = result["combined"]
    return (1 - value["source_macro_accuracy"], 1 - value["balanced_accuracy"], value["errors"])


def split(y, groups, sources, eligible, seed):
    components = defaultdict(list)
    for i in eligible:
        components[str(groups[i])].append(int(i))
    strata = defaultdict(list)
    for group, indices in components.items():
        signature = tuple(sorted({(str(sources[i]), int(y[i])) for i in indices}))
        strata[signature].append(group)
    rng = random.Random(seed)
    parts = [[], [], []]
    for signature in sorted(strata):
        candidates = sorted(strata[signature])
        rng.shuffle(candidates)
        n = len(candidates)
        nt = min(max(1, round(n * .2)), max(0, n - 2))
        nv = min(max(1, round(n * .2)), max(0, n - nt - 1))
        for part, chosen in zip(parts, (candidates[nt + nv:], candidates[nt:nt + nv], candidates[:nt])):
            for group in chosen:
                part.extend(components[group])
    arrays = tuple(np.asarray(sorted(p), dtype=np.int64) for p in parts)
    gs = [set(groups[p]) for p in arrays]
    assert not (gs[0] & gs[1] or gs[0] & gs[2] or gs[1] & gs[2])
    assert len(set(np.concatenate(arrays))) == len(eligible)
    return arrays


def source_weights(sources):
    counts = Counter(sources)
    return np.asarray([len(sources) / len(counts) / counts[s] for s in sources], dtype=np.float32)


def shared_weights(data, indices):
    sources = data["sources"][indices]
    raw = data.get("row_weights", np.ones(len(data["labels"]), dtype=np.float32))[indices].astype(np.float64)
    # An original request and its constructed variants share one unit before
    # source balancing. The exact same weights enter every model's fit/loss.
    for source in set(sources):
        mask = sources == source
        raw[mask] *= len(indices) / len(set(sources)) / raw[mask].sum()
    return raw.astype(np.float32)


def export_tree(model, names):
    tree = model.tree_
    return {"type": "tree", "feature_names": list(names), "nodes": [
        {"feature": int(tree.feature[i]), "threshold": float(tree.threshold[i]),
         "left": int(tree.children_left[i]), "right": int(tree.children_right[i]),
         "label": int(model.classes_[np.argmax(tree.value[i, 0])])}
        for i in range(tree.node_count)], "depth": int(model.get_depth()),
        "decision_nodes": int((tree.children_left >= 0).sum()), "leaves": int(model.get_n_leaves())}


def export_linear(model, mean, scale, names, kind):
    coef = model.coef_[0].astype(np.float64) / scale
    intercept = float(model.intercept_[0] - np.dot(coef, mean))
    return {"type": "linear", "family": kind, "feature_names": list(names),
            "coefficients": coef.tolist(), "intercept": intercept, "trainable_parameters": 17,
            "scaler_folded_into_weights": True}


class MLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        layers = []
        sizes = [16, *hidden, 1]
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(sizes) - 2:
                layers.extend([nn.ReLU(), nn.Dropout(.05)])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def export_mlp(model, mean, scale, names):
    layers = []
    for layer in model.net:
        if isinstance(layer, nn.Linear):
            w, b = layer.weight.detach().cpu().double().numpy(), layer.bias.detach().cpu().double().numpy()
            if not layers:
                w = w / scale
                b = b - w @ mean
            layers.append({"weight": w.tolist(), "bias": b.tolist()})
    return {"type": "mlp", "feature_names": list(names), "layers": layers,
            "trainable_parameters": sum(p.numel() for p in model.parameters()),
            "scaler_folded_into_weights": True}


def exported_function(artifact):
    if artifact["type"] == "linear":
        coefficients, intercept = artifact["coefficients"], artifact["intercept"]
        def predict(row):
            return int(intercept + sum(a * b for a, b in zip(coefficients, row)) >= 0)
        return predict
    if artifact["type"] == "tree":
        nodes = artifact["nodes"]
        def predict(row):
            i = 0
            while nodes[i]["left"] >= 0:
                node = nodes[i]
                i = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            return nodes[i]["label"]
        return predict
    layers = [(np.asarray(layer["weight"]), np.asarray(layer["bias"])) for layer in artifact["layers"]]
    def predict(row):
        value = np.asarray(row, dtype=np.float64)
        for w, b in layers[:-1]:
            value = np.maximum(w @ value + b, 0)
        w, b = layers[-1]
        return int((w @ value + b).item() >= 0)
    return predict


def fit_mlp(x, y, sources, train, validation, mean, scale, hidden, device, seed, epochs, train_weights, validation_weights):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLP(hidden).to(device)
    tx = torch.tensor(((x[train] - mean) / scale).astype(np.float32), device=device)
    ty = torch.tensor(y[train].astype(np.float32), device=device)
    tw = torch.tensor(train_weights, device=device)
    vx = torch.tensor(((x[validation] - mean) / scale).astype(np.float32), device=device)
    vy, vs = y[validation], sources[validation]
    vw = validation_weights
    optimizer = torch.optim.Adam(model.parameters(), lr=.002, weight_decay=.0001)
    best, history, stale = None, [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(train), device=device)
        for indices in permutation.split(4096):
            loss = (nn.functional.binary_cross_entropy_with_logits(model(tx[indices]), ty[indices], reduction="none") * tw[indices]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            logits = model(vx).cpu().numpy()
        result = score(vy, logits >= 0, vs)
        logloss = float(np.average(np.logaddexp(0, logits) - vy * logits, weights=vw))
        key = (*selection_key(result), logloss)
        history.append({"epoch": epoch, "selection_key": list(key)})
        if best is None or key < best[0]:
            best = (key, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch, result)
            stale = 0
        else:
            stale += 1
        if stale >= 25:
            break
    model.load_state_dict(best[1])
    model.eval()
    return model, {"seed": seed, "hidden": hidden, "best_epoch": best[2], "validation": best[3], "history": history}


def fit_suite(data, train, validation, out, device, seed, epochs):
    x, y, sources, names = (data[k] for k in ["features", "labels", "sources", "feature_names"])
    out.mkdir(parents=True, exist_ok=False)
    scaler = StandardScaler().fit(x[train].astype(np.float64))
    mean, scale = scaler.mean_, scaler.scale_
    normalized = scaler.transform(x.astype(np.float64))
    weights = shared_weights(data, train)
    validation_weights = shared_weights(data, validation)
    np.savez_compressed(out / "shared_preprocessing.npz", mean=mean, scale=scale,
                        train_indices=train, validation_indices=validation,
                        train_weights=weights, validation_weights=validation_weights)
    exports, descriptions, search = {}, {}, []
    for family in ("logistic", "linear_svm", "shallow_tree"):
        best = None
        grid = ([{"C": c} for c in (.01, .1, 1, 10, 100)] if family != "shallow_tree" else
                [{"max_depth": d, "min_samples_leaf": leaf} for d in (2, 3, 4) for leaf in (1, 10, 50)])
        for parameters in grid:
            if family == "logistic":
                model = LogisticRegression(**parameters, max_iter=3000, random_state=seed)
            elif family == "linear_svm":
                model = LinearSVC(**parameters, max_iter=20000, random_state=seed, dual=False)
            else:
                model = DecisionTreeClassifier(**parameters, random_state=seed)
            matrix = x if family == "shallow_tree" else normalized
            model.fit(matrix[train], y[train], sample_weight=weights)
            result = score(y[validation], model.predict(matrix[validation]), sources[validation])
            search.append({"family": family, "hyperparameters": parameters, "validation": result})
            complexity = model.tree_.node_count if family == "shallow_tree" else parameters["C"]
            key = (*selection_key(result), complexity)
            if best is None or key < best[0]:
                best = (key, model, parameters, result)
        _, model, parameters, result = best
        exports[family] = export_tree(model, names) if family == "shallow_tree" else export_linear(model, mean, scale, names, family)
        descriptions[family] = {"hyperparameters": parameters, "validation": result}
        native = model if family == "shallow_tree" else make_pipeline(scaler, model)
        joblib.dump(native, out / (family + ".joblib"))
        expected = model.predict((x if family == "shallow_tree" else normalized))
        actual = np.asarray([exported_function(exports[family])(row) for row in x.tolist()])
        assert np.array_equal(expected, actual), (family, int((expected != actual).sum()))
        if family == "shallow_tree":
            (out / "tree_rules.txt").write_text(export_text(model, feature_names=names.tolist(), decimals=7))
        print(json.dumps({"stage": str(out.name), "family": family, "selected": descriptions[family]}, ensure_ascii=False), flush=True)
    for family, hidden in (("mlp_small", [8]), ("mlp_original", [32, 16])):
        best = None
        for model_seed in (seed, seed + 1, seed + 2):
            model, info = fit_mlp(x, y, sources, train, validation, mean, scale, hidden, device, model_seed, epochs, weights, validation_weights)
            search.append(dict(family=family, **info))
            key = (*selection_key(info["validation"]), model_seed)
            if best is None or key < best[0]:
                best = (key, model, info)
        _, model, info = best
        exports[family] = export_mlp(model, mean, scale, names)
        descriptions[family] = {k: v for k, v in info.items() if k != "history"}
        with torch.inference_mode():
            expected = np.concatenate([(model(torch.tensor(((batch - mean) / scale).astype(np.float32), device=device)).cpu().numpy() >= 0)
                                       for batch in np.array_split(x, max(1, len(x) // 4096))])
        function = exported_function(exports[family])
        actual = np.asarray([function(row) for row in x.tolist()])
        assert np.array_equal(expected, actual), (family, int((expected != actual).sum()))
        torch.save({"state_dict": model.cpu().state_dict(), "feature_names": names.tolist(),
                    "hidden": hidden, "x_mean": mean.tolist(), "x_std": scale.tolist(), "threshold": .5}, out / (family + ".pt"))
        print(json.dumps({"stage": str(out.name), "family": family, "selected": descriptions[family]}, ensure_ascii=False), flush=True)
    for family, artifact in exports.items():
        write(out / (family + ".json"), artifact)
    write(out / "validation_search.json", search)
    write(out / "validation_selection.json", descriptions)
    complexity = {name: artifact.get("trainable_parameters", len(artifact.get("nodes", []))) for name, artifact in exports.items()}
    chosen = min(descriptions, key=lambda name: (*selection_key(descriptions[name]["validation"]), complexity[name], name))
    write(out / "validation_winner.json", {"family": chosen, "criterion": "validation source macro error, balanced error, total errors, learned scalar/node count", "complexity": complexity})
    return exports


def benchmark(exports, rows):
    functions = {name: exported_function(artifact) for name, artifact in exports.items()}
    for fun in functions.values():
        for row in rows[:200]:
            fun(row)
    observations = {name: [] for name in functions}
    names = list(functions)
    for repeat in range(9):
        for name in names[repeat % len(names):] + names[:repeat % len(names)]:
            fun = functions[name]
            start = time.perf_counter_ns()
            for row in rows:
                fun(row)
            observations[name].append((time.perf_counter_ns() - start) / len(rows) / 1000)
    return {name: {"median_us_per_request": float(np.median(v)), "round_means_us": v} for name, v in observations.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--source-holdout", action="append", default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    data = dict(np.load(args.data, allow_pickle=False))
    assert data["features"].shape[1] == 16
    y, groups, sources = (data[k] for k in ["labels", "groups", "sources"])
    eligible = np.flatnonzero(~data["external"])
    train, validation, test = split(y, groups, sources, eligible, args.seed)
    external = np.flatnonzero(data["external"])
    assert len(external) == 0, "The common main comparison includes every source."
    original_test = test[~data["is_augmented"][test]]
    controlled_test = test[data["is_augmented"][test]]
    np.savez_compressed(args.out / "split_indices.npz", train=train, validation=validation, test=test, external=external,
                        original_test=original_test, controlled_test=controlled_test)
    protocol = {"seed": args.seed, "feature_names": data["feature_names"].tolist(), "model_input_dimensions": 16,
                "split": "60/20/20 connected identity groups, stratified by component source/label signature",
                "records": len(y), "counts": {k: len(v) for k, v in [("train", train), ("validation", validation), ("test", test), ("original_test", original_test), ("controlled_test", controlled_test), ("external", external)]},
                "selection": "minimum validation source macro error, then balanced error, total errors, complexity; threshold 0 logits",
                "training_weight": "parent request and variants first share unit weight, then each source family has equal aggregate weight; same exact per-row weights for every architecture",
                "scaler": "training-only StandardScaler; affine transform folded into exported model weights",
                "mlp": {"hidden": [[8], [32, 16]], "seeds": [args.seed, args.seed + 1, args.seed + 2],
                        "epochs_max": args.epochs, "patience": 25, "dropout": .05, "optimizer": "Adam lr=.002 weight_decay=.0001"},
                "gpu": torch.cuda.get_device_name(args.device) if torch.device(args.device).type == "cuda" else None, "device": args.device,
                "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "torch": torch.__version__, "numpy": np.__version__},
                "cpu_threads": 1, "latency_scope": "exported synchronous classifier calls from precomputed 16-element list; excludes request parsing and feature extraction; not serving TTFT",
                "hashes": {"data": sha(args.data), "script": sha(__file__), "split": sha(args.out / "split_indices.npz")},
                "source_holdouts": args.source_holdout,
                "main_comparison": "same mixed-source grouped train/validation/test for all five models; original-source and controlled-envelope test accuracy reported separately; fair timing is a separate benchmark artifact",
                "limitations": ["Historical data and prior four-feature results have already been inspected; this is a new frozen comparison, not a blinded semantic-label trial.",
                                "Source holdout failure/success does not resolve the distinction between autonomous agent actions and client auxiliary requests."]}
    write(args.out / "protocol.json", protocol)
    print(json.dumps(protocol, ensure_ascii=False), flush=True)
    exports = fit_suite(data, train, validation, args.out / "models", args.device, args.seed, args.epochs)
    # Only after all models are selected and written do we score final tests.
    results, predictions = {}, {}
    for name, artifact in exports.items():
        fun = exported_function(artifact)
        p = np.asarray([fun(row) for row in data["features"].tolist()], dtype=np.int8)
        predictions[name] = p
        parts = [("original_test", original_test), ("controlled_test", controlled_test), ("all_test", test)]
        results[name] = {part: score(y[idx], p[idx], sources[idx]) for part, idx in parts if len(idx)}
        for case in sorted(set(data["augmentation"][test])):
            idx = test[data["augmentation"][test] == case]
            results[name]["case:" + str(case)] = score(y[idx], p[idx], sources[idx])
        for label_kind in sorted(set(data["provenance_kind"][original_test])):
            idx = original_test[data["provenance_kind"][original_test] == label_kind]
            results[name]["provenance:" + str(label_kind)] = score(y[idx], p[idx], sources[idx])
        results[name]["complexity"] = {k: artifact[k] for k in ["trainable_parameters", "depth", "decision_nodes", "leaves"] if k in artifact}
    np.savez_compressed(args.out / "predictions.npz", **predictions)
    latency = benchmark(exports, data["features"][test[:3000]].tolist())
    write(args.out / "latency.json", latency)
    write(args.out / "comparison.json", results)
    print(json.dumps({"results": results, "latency": latency}, ensure_ascii=False), flush=True)
    holdout_results = {}
    for holdout in args.source_holdout:
        assert holdout in set(sources), holdout
        held_groups = set(groups[sources == holdout])
        held = np.flatnonzero(np.asarray([g in held_groups for g in groups]))
        assert len(held)
        remaining = np.flatnonzero(np.asarray([g not in held_groups for g in groups]) & ~data["external"])
        htrain, hval, unused = split(y, groups, sources, remaining, args.seed)
        htrain = np.sort(np.concatenate([htrain, unused]))
        holdout_dir = args.out / ("holdout_" + holdout)
        np.savez_compressed(args.out / ("holdout_" + holdout + "_split_indices.npz"), train=htrain, validation=hval, test=held)
        held_exports = fit_suite(data, htrain, hval, holdout_dir, args.device, args.seed, args.epochs)
        np.savez_compressed(holdout_dir / "split_indices.npz", train=htrain, validation=hval, test=held)
        values = {}
        for name, artifact in held_exports.items():
            fun = exported_function(artifact)
            predicted = np.asarray([fun(row) for row in data["features"][held].tolist()], dtype=np.int8)
            values[name] = score(y[held], predicted, sources[held])
        write(holdout_dir / "comparison.json", values)
        holdout_results[holdout] = values
        print(json.dumps({"holdout": holdout, "results": values}, ensure_ascii=False), flush=True)
    write(args.out / "source_holdouts.json", holdout_results)


if __name__ == "__main__":
    main()
