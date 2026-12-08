"""Train and evaluate the nested MLP budgets from the archived feature-ranking study."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

import trainer as training
import utilities as common
from utilities import sha, write


def read(path):
    return json.loads(Path(path).read_text())


def weighted_score(y, logits, sources, weights):
    report = common.score(y, logits >= 0, sources)
    errors = (logits >= 0) != y
    report["combined"].update(
        weighted_error=float(np.average(errors, weights=weights)),
        weighted_logloss=float(
            np.average(
                np.logaddexp(0, logits.astype(np.float64)) - y * logits, weights=weights
            )
        ),
    )
    return report


def train(root, data, k, device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p, d, splits, weights, prep, x = data
    names = p["feature_sets"][str(k)]
    x = x[:, :k]
    mean = prep["mean"][:k]
    scale = prep["scale"][:k]
    out = root / "runs" / f"budget_{k}"
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out / "preprocessing.npz",
        median=prep["median"][:k],
        mean=mean,
        scale=scale,
        feature_names=np.asarray(names),
    )
    write(
        out / "environment.json",
        dict(
            device=device,
            gpu=torch.cuda.get_device_name(device)
            if device.startswith("cuda")
            else None,
            torch=torch.__version__,
            numpy=np.__version__,
            architecture=[k, 32, 16, 1],
            parameters=32 * k + 577,
            feature_names=names,
            initialization="same seeds, shape-specific initialization; not identical weights across input widths",
        ),
    )
    for seed in p["seeds"]:
        target = out / f"seed_{seed}"
        target.mkdir(exist_ok=False)
        write(out / "status.json", dict(status="training", budget=k, seed=seed))
        model, info = training.fit(
            x,
            d["labels"],
            d["sources"],
            splits["train"],
            splits["validation"],
            mean,
            scale,
            [32, 16],
            device,
            seed,
            p["training"]["epochs_max"],
            weights["train"].astype(np.float32),
            weights["validation"],
        )
        assert model.net[0].in_features == k
        assert sum(q.numel() for q in model.parameters()) == 32 * k + 577
        ck = dict(
            state_dict=model.cpu().state_dict(),
            feature_names=names,
            n_in=k,
            hidden=[32, 16],
            dropout=0.05,
            threshold=0.5,
            impute_median=prep["median"][:k].tolist(),
            x_mean=mean.tolist(),
            x_std=scale.tolist(),
            seed=seed,
            best_epoch=info["best_epoch"],
        )
        torch.save(ck, target / "request_classifier.pt")
        artifact = common.export_mlp(model, mean, scale, names)
        artifact["impute_median"] = ck["impute_median"]
        write(target / "model.json", artifact)
        info.update(
            feature_names=names,
            parameters=32 * k + 577,
            checkpoint_sha256=sha(target / "request_classifier.pt"),
        )
        write(target / "training.json", info)
        print(
            json.dumps(
                dict(
                    budget=k,
                    seed=seed,
                    best_epoch=info["best_epoch"],
                    seconds=info["training_seconds"],
                    validation=info["validation"]["combined"],
                )
            ),
            flush=True,
        )
    write(out / "status.json", dict(status="complete", budget=k, seeds=p["seeds"]))


def evaluate(root, data):
    assert not (root / "analysis_selection.json").exists(), (
        "Do not overwrite a completed/frozen evaluation"
    )
    torch.set_num_threads(1)
    p, d, splits, weights, prep, x = data
    budgets = [int(k) for k in p["feature_sets"]]
    seeds = p["seeds"]
    chosen, artifacts, infos = {}, {}, {}
    for k in budgets:
        out = root / "runs" / f"budget_{k}"
        assert read(out / "status.json")["status"] == "complete"
        infos[k] = {seed: read(out / f"seed_{seed}/training.json") for seed in seeds}
        chosen[str(k)] = min(
            seeds, key=lambda s: (*common.selection_key(infos[k][s]["validation"]), s)
        )
        for seed in seeds:
            for name in ("request_classifier.pt", "model.json", "training.json"):
                f = out / f"seed_{seed}" / name
                artifacts[str(f)] = sha(f)
    winner = min(
        budgets,
        key=lambda k: (
            *common.selection_key(infos[k][chosen[str(k)]]["validation"]),
            32 * k + 577,
            k,
        ),
    )
    write(
        root / "analysis_selection.json",
        dict(
            chosen_seeds=chosen,
            budget_selected_by_validation=winner,
            selection="validation source macro error, balanced error, errors; seed ties by seed, width ties by parameter count",
            frozen_before_test=True,
            artifacts=artifacts,
        ),
    )
    results, predictions, rows = {}, {}, []
    for k in budgets:
        names = p["feature_sets"][str(k)]
        results[str(k)] = {}
        for seed in seeds:
            ck = torch.load(
                root / "runs" / f"budget_{k}" / f"seed_{seed}/request_classifier.pt",
                map_location="cpu",
                weights_only=True,
            )
            model = training.MLP([32, 16], n_in=k)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            entry = dict(seed=seed, best_epoch=ck["best_epoch"], feature_names=names)
            for split, ids in ((s, splits[s]) for s in ("validation", "test")):
                xx = ((x[ids, :k] - prep["mean"][:k]) / prep["scale"][:k]).astype(
                    np.float32
                )
                with torch.inference_mode():
                    logits = model(torch.from_numpy(xx)).numpy()
                predictions[f"budget_{k}_{seed}_{split}"] = logits
                score = weighted_score(
                    d["labels"][ids], logits, d["sources"][ids], weights[split]
                )
                score["original_controlled"] = {}
                for label, mask in (
                    ("original", ~d["is_augmented"][ids]),
                    ("controlled", d["is_augmented"][ids]),
                ):
                    if not mask.any():
                        continue
                    score["original_controlled"][label] = weighted_score(
                        d["labels"][ids][mask],
                        logits[mask],
                        d["sources"][ids][mask],
                        weights[split][mask],
                    )
                entry[split] = score
                rows.append(
                    dict(
                        budget=k,
                        seed=seed,
                        split=split,
                        chosen=seed == chosen[str(k)],
                        **score["combined"],
                    )
                )
            results[str(k)][str(seed)] = entry
    for path, digest in artifacts.items():
        assert sha(path) == digest, path
    write(root / "evaluation.json", results)
    np.savez_compressed(root / "predictions.npz", **predictions)
    with (root / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate = {
        str(k): {
            split: {
                metric: dict(
                    mean=float(
                        np.mean(
                            [
                                r[split]["combined"][metric]
                                for r in results[str(k)].values()
                            ]
                        )
                    ),
                    std=float(
                        np.std(
                            [
                                r[split]["combined"][metric]
                                for r in results[str(k)].values()
                            ],
                            ddof=1,
                        )
                    ),
                )
                for metric in ("accuracy", "weighted_error", "weighted_logloss")
            }
            for split in ("validation", "test")
        }
        for k in budgets
    }
    summary = dict(
        status="complete",
        chosen_seeds=chosen,
        budget_selected_by_validation=winner,
        selected={str(k): results[str(k)][str(chosen[str(k)])] for k in budgets},
        aggregate=aggregate,
        no_deployment=True,
        comparison="Nested prefixes of a single frozen validation LightGBM importance ranking",
    )
    write(root / "summary.json", summary)
    print(
        json.dumps(
            dict(
                winner_by_validation=winner,
                chosen=chosen,
                test={
                    str(k): summary["selected"][str(k)]["test"]["combined"]
                    for k in budgets
                },
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )
