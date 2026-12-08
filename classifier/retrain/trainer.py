#!/usr/bin/env python3
"""Retrain two MLP sizes on the original four inputs and frozen common split."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

import utilities as common

FEATURES = ("has_tools", "log_tool_count", "has_tool_calls", "log_content_chars")


class MLP(nn.Module):
    def __init__(self, hidden, n_in=len(FEATURES)):
        super().__init__()
        sizes, layers = [n_in, *hidden, 1], []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(sizes) - 2:
                layers.extend((nn.ReLU(), nn.Dropout(.05)))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit(x, y, sources, train, validation, mean, scale, hidden, device, seed,
        epochs, train_weights, validation_weights):
    # Keep the optimizer, minibatches, selection and stopping rule of the 16-D run.
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLP(hidden, n_in=x.shape[1]).to(device)
    tx = torch.tensor(((x[train] - mean) / scale).astype(np.float32), device=device)
    ty = torch.tensor(y[train].astype(np.float32), device=device)
    tw = torch.tensor(train_weights, device=device)
    vx = torch.tensor(((x[validation] - mean) / scale).astype(np.float32), device=device)
    vy, vs = y[validation], sources[validation]
    optimizer = torch.optim.Adam(model.parameters(), lr=.002, weight_decay=.0001)
    best, history, stale = None, [], 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(train), device=device)
        for indices in permutation.split(4096):
            loss = (nn.functional.binary_cross_entropy_with_logits(
                model(tx[indices]), ty[indices], reduction="none") * tw[indices]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            logits = model(vx).cpu().numpy()
        result = common.score(vy, logits >= 0, vs)
        logloss = float(np.average(np.logaddexp(0, logits) - vy * logits,
                                   weights=validation_weights))
        key = (*common.selection_key(result), logloss)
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
    return model, {"seed": seed, "hidden": hidden, "best_epoch": best[2],
                   "validation": best[3], "history": history,
                   "training_seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference-training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    prepared, training = args.out / "prepared_v1", args.out / "training_v1"
    prepared.mkdir(exist_ok=False)
    training.mkdir(exist_ok=False)
    model_dir = training / "models"
    model_dir.mkdir()
    original = dict(np.load(args.data, allow_pickle=False))
    columns = [original["feature_names"].tolist().index(name) for name in FEATURES]
    assert columns == [0, 1, 11, 12]
    data = dict(original, features=original["features"][:, columns],
                observed_mask=original["observed_mask"][:, columns],
                feature_names=np.asarray(FEATURES))
    np.savez_compressed(prepared / "data.npz", **data)
    reference_split = args.reference_training / "split_indices.npz"
    shutil.copyfile(reference_split, training / "split_indices.npz")
    parts = dict(np.load(reference_split, allow_pickle=False))
    train, validation, test = (parts[name] for name in ("train", "validation", "test"))
    x, y, sources = (data[name] for name in ("features", "labels", "sources"))
    assert set(np.concatenate((train, validation, test))) == set(range(len(y)))
    assert not len(parts["external"])
    scaler = StandardScaler().fit(x[train].astype(np.float64))
    mean, scale = scaler.mean_, scaler.scale_
    train_weights = common.shared_weights(data, train)
    validation_weights = common.shared_weights(data, validation)
    reference_preprocess = dict(np.load(args.reference_training / "models/shared_preprocessing.npz"))
    assert np.array_equal(train_weights, reference_preprocess["train_weights"])
    assert np.array_equal(validation_weights, reference_preprocess["validation_weights"])
    np.savez_compressed(model_dir / "shared_preprocessing.npz", mean=mean, scale=scale,
                        train_indices=train, validation_indices=validation,
                        train_weights=train_weights, validation_weights=validation_weights)
    protocol = {"feature_names": list(FEATURES), "feature_indices_in_16": columns,
                "model_input_dimensions": 4, "records": len(y),
                "counts": {name: len(indices) for name, indices in parts.items()},
                "same_split_bytes_as_16_feature_run": True,
                "same_per_row_training_and_validation_weights_as_16_feature_run": True,
                "scaler": "StandardScaler fitted only on training rows; affine transform folded in export",
                "selection": "same as frozen 16-D run: validation source macro error, balanced error, total errors; best epoch additionally uses weighted validation logloss; seed ties choose smaller seed",
                "training": {"hidden": [[8], [32, 16]], "seeds": [args.seed, args.seed + 1, args.seed + 2],
                             "epochs_max": args.epochs, "patience": 25, "batch_size": 4096,
                             "dropout": .05, "optimizer": "Adam lr=.002 weight_decay=.0001", "threshold_logit": 0},
                "device": args.device, "gpu": torch.cuda.get_device_name(args.device) if torch.device(args.device).type == "cuda" else None,
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "sklearn": sklearn.__version__, "torch": torch.__version__},
                "input_data": str(args.data.resolve()), "reference_training": str(args.reference_training.resolve()),
                "hashes": {"input_data": common.sha(args.data), "projected_data": common.sha(prepared / "data.npz"),
                           "split": common.sha(reference_split), "script": common.sha(__file__),
                           "shared_utilities": common.sha(common.__file__)},
                "limitations": ["Both architectures are retrained on common data; this is not evaluation of old production weights.",
                                "Budget variants are identical to their parents in four dimensions; system insertion only changes content length.",
                                "Original-source and controlled tests remain separate; labels retain the frozen corpus provenance limits.",
                                "Prior 16-D test results have been inspected; no new data or split selection is performed."]}
    common.write(training / "protocol.json", protocol)
    common.write(prepared / "projection.json", protocol)
    print(json.dumps(protocol, ensure_ascii=False), flush=True)
    artifacts, descriptions, search = {}, {}, []
    for family, hidden in (("mlp_small", [8]), ("mlp_original", [32, 16])):
        best = None
        for model_seed in (args.seed, args.seed + 1, args.seed + 2):
            model, info = fit(x, y, sources, train, validation, mean, scale, hidden,
                              args.device, model_seed, args.epochs, train_weights, validation_weights)
            search.append(dict(family=family, **info))
            print(json.dumps({"family": family, "seed": model_seed, "best_epoch": info["best_epoch"],
                              "training_seconds": info["training_seconds"],
                              "validation": info["validation"]["combined"]}, ensure_ascii=False), flush=True)
            key = (*common.selection_key(info["validation"]), model_seed)
            if best is None or key < best[0]:
                best = (key, model, info)
        _, model, info = best
        artifact = common.export_mlp(model, mean, scale, FEATURES)
        fun = common.exported_function(artifact)
        with torch.inference_mode():
            expected = np.concatenate([(model(torch.tensor(((batch - mean) / scale).astype(np.float32),
                                         device=args.device)).cpu().numpy() >= 0)
                                       for batch in np.array_split(x, max(1, len(x) // 4096))])
        actual = np.asarray([fun(row) for row in x.tolist()])
        assert np.array_equal(expected, actual), (family, int((expected != actual).sum()))
        common.write(model_dir / (family + ".json"), artifact)
        torch.save({"state_dict": model.cpu().state_dict(), "feature_names": list(FEATURES),
                    "n_in": 4, "hidden": hidden, "dropout": .05,
                    "x_mean": mean.tolist(), "x_std": scale.tolist(), "threshold": .5},
                   model_dir / (family + ".pt"))
        artifacts[family] = artifact
        descriptions[family] = {k: v for k, v in info.items() if k != "history"}
    common.write(model_dir / "validation_search.json", search)
    common.write(model_dir / "validation_selection.json", descriptions)
    winner = min(descriptions, key=lambda name: (*common.selection_key(descriptions[name]["validation"]),
                                               artifacts[name]["trainable_parameters"], name))
    common.write(model_dir / "validation_winner.json", {"family": winner})
    # Test scoring starts after all candidate selection and model exports finish.
    predictions, results = {}, {}
    for family, artifact in artifacts.items():
        fun = common.exported_function(artifact)
        predicted = np.asarray([fun(row) for row in x.tolist()], dtype=np.int8)
        predictions[family] = predicted
        results[family] = {name: common.score(y[parts[name]], predicted[parts[name]], sources[parts[name]])
                           for name in ("original_test", "controlled_test", "test")}
        for case in sorted(set(data["augmentation"][test])):
            indices = test[data["augmentation"][test] == case]
            results[family]["case:" + str(case)] = common.score(y[indices], predicted[indices], sources[indices])
        for kind in sorted(set(data["provenance_kind"][parts["original_test"]])):
            indices = parts["original_test"][data["provenance_kind"][parts["original_test"]] == kind]
            results[family]["provenance:" + str(kind)] = common.score(y[indices], predicted[indices], sources[indices])
        results[family]["complexity"] = {"trainable_parameters": artifact["trainable_parameters"],
                                         "architecture": [4, *descriptions[family]["hidden"], 1]}
    np.savez_compressed(training / "predictions.npz", **predictions)
    common.write(training / "comparison.json", results)
    print(json.dumps({"winner_by_validation": winner, "test": {name: {part: values[part]["combined"]
                      for part in ("original_test", "controlled_test", "test")}
                      for name, values in results.items()}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
