"""Convert labeled OpenAI chat requests to inputs for the service-label training protocol."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from flexkv_vllm.classifier_assets import structural
from flexkv_vllm.classifier_assets.derived_input import DerivedInputExtractor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path, help="One JSON object per line")
    parser.add_argument("--kind", choices=("base", "rag"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    renderer = DerivedInputExtractor()
    names = list(structural.FEATURE_NAMES[:-1]) + [
        "tokenized.input_text",
        "tokenized.input_ids",
    ]
    features, labels, sources, groups = [], [], [], []
    splits = {"train": [], "validation": [], "test": []}
    group_split = {}
    with args.requests.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            group, split, source, label = (
                row[key] for key in ("group", "split", "source", "label")
            )
            if not all(isinstance(value, str) and value for value in (group, source)):
                parser.error(
                    f"line {line_no}: group and source must be nonempty strings"
                )
            if split not in splits or group_split.setdefault(group, split) != split:
                parser.error(
                    f"line {line_no}: invalid split or group assigned to multiple splits"
                )
            if type(label) is not int or label not in (0, 1):
                parser.error(f"line {line_no}: label must be 0 or 1")
            body = row["body"]
            vector = structural.extract_features(body, 0)
            if args.kind == "rag" and (
                label
                or any(
                    vector[structural.FEATURE_NAMES.index(n)]
                    for n in (
                        "has_tools",
                        "has_tool_calls",
                        "has_tool_role",
                        "n_function_messages",
                    )
                )
            ):
                parser.error(
                    f"line {line_no}: the RAG supplement requires ordinary requests without tools"
                )
            prompt, _ = renderer.render(body, "chat")
            features.append(
                [
                    *vector[:-1],
                    len(prompt),
                    len(
                        renderer.tokenizer.encode(prompt, add_special_tokens=False).ids
                    ),
                ]
            )
            splits[split].append(len(labels))
            labels.append(label)
            groups.append(group)
            sources.append(source)
    if not all(splits.values()):
        parser.error("assign at least one group to each of train, validation and test")
    counts = Counter(groups)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / ("data.npz" if args.kind == "base" else "supplement.npz"),
        features=np.asarray(features, dtype=np.float32),
        feature_names=names,
        labels=np.asarray(labels, dtype=np.int64),
        groups=groups,
        sources=sources,
        row_weights=np.asarray([1 / counts[g] for g in groups]),
        is_augmented=np.zeros(len(groups), dtype=bool),
        augmentation=np.full(len(groups), "original"),
    )
    np.savez_compressed(args.output / "split_indices.npz", **splits)


if __name__ == "__main__":
    main()
