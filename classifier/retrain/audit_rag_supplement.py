#!/usr/bin/env python3
"""Read back supplemental artifacts and verify source/document/split invariants."""
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import argparse
import prepare_rag_supplement as prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory produced by prepare_rag_supplement.py")
    out = parser.parse_args().output.resolve()
    manifest = json.loads((out / "manifest.json").read_text())
    for entry in manifest["artifacts"].values():
        assert prepare.file_sha(entry["path"]) == entry["sha256"], entry["path"]
    data = np.load(out / "supplement.npz")
    splits = np.load(out / "split_indices.npz")
    provenance = [json.loads(line) for line in (out / "provenance.jsonl").open()]
    source = json.loads(Path(manifest["input_sources"]["inscit"]["path"]).read_text())
    frozen = json.loads(Path(manifest["input_sources"]["previous_rag_document_inventory"]["path"]).read_text())
    regression = [json.loads(line) for line in Path(manifest["input_sources"]["regression_1068_exclusion_only"]["path"]).open()]
    regression_rag = [r for r in regression if r["source_family"] == "ChatRAG-Bench/INSCIT/dev"]
    regression_sessions = {r["session_id"] for r in regression_rag}
    frozen_by_session = {s["session_id"]: s for s in frozen}
    # Verify that the frozen document inventory really describes the regression
    # request system context, rather than assuming this from matching IDs.
    for row in regression_rag:
        expected = frozen_by_session[row["session_id"]]["turns"][row["source_turn_idx"]]["body"]["messages"][0]
        assert row["body"]["messages"][0] == expected
    blocked_hashes = {d["text_sha256"] for sid in regression_sessions for d in frozen_by_session[sid]["documents"]}
    blocked_titles = {prepare.normalize_title(d["display_title"].split(" > ")[0]) for sid in regression_sessions for d in frozen_by_session[sid]["documents"]}
    group_sets, conversation_sets, title_sets, paragraph_sets = {}, {}, {}, {}
    n = len(provenance)
    assert n == len(data["features"]) == manifest["rows"]
    assert set(np.concatenate([splits[s] for s in splits.files]).tolist()) == set(range(n))
    assert sum(len(splits[s]) for s in splits.files) == n
    assert np.isfinite(data["features"]).all() and np.all(data["labels"] == 0)
    for split in splits.files:
        ps = [provenance[i] for i in splits[split]]
        assert all(p["split"] == split for p in ps)
        group_sets[split] = {p["group"] for p in ps}
        conversation_sets[split] = {p["source_session_id"] for p in ps}
        title_sets[split] = {t for p in ps for t in p["selected_normalized_article_titles"]}
        paragraph_sets[split] = {h for p in ps for h in p["selected_paragraph_hashes"]}
        assert not conversation_sets[split] & regression_sessions
        assert not title_sets[split] & blocked_titles
        assert not paragraph_sets[split] & blocked_hashes
    for sets in (group_sets, conversation_sets, title_sets, paragraph_sets):
        for a in splits.files:
            for b in splits.files:
                if a != b:
                    assert not sets[a] & sets[b], (a, b)
    for group in np.unique(data["groups"]):
        assert np.isclose(data["row_weights"][data["groups"] == group].sum(), 1, atol=1e-6)
    names = data["feature_names"].tolist()
    structural = prepare.structural
    derived = prepare.derived_input
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    extractor = derived.DerivedInputExtractor()
    body_hashes, strata, sample = set(), Counter(), []
    with gzip.open(out / "bodies.jsonl.gz", "rt") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            p = provenance[i]
            body = row["body"]
            assert row["id"] == p["id"] and p["row_index"] == i
            assert prepare.digest(body) == p["body_sha256"]
            assert p["body_sha256"] not in body_hashes
            body_hashes.add(p["body_sha256"])
            original = source[p["source_row_index"]]["messages"]
            if p["layout"] == "system_context":
                assert body["messages"][1:] == original
            else:
                assert body["messages"][1:-1] == original[:-1]
                assert body["messages"][-1]["content"].endswith("\n\nQuestion:\n" + original[-1]["content"])
            assert np.array_equal(structural.extract_features(body, 0)[:-1], data["features"][i, :15])
            prompt, warnings = extractor.render(body)
            assert not warnings and len(prompt) == data["features"][i, names.index("tokenized.input_text")]
            assert hashlib.sha256(prompt.encode()).hexdigest() == p["arrival"]["arrival_prompt_sha256"]
            key = (p["split"], p["layout"], p["length_band"], p["template_index"])
            if strata[key] < 1:
                sample.append((i, body))
            strata[key] += 1
    assert i + 1 == n
    for start in range(0, len(sample), 16):
        batch = sample[start:start + 16]
        result = extractor.extract_many([body for _, body in batch])
        for (i, _), value in zip(batch, result):
            assert value["arrival_status"] == "ok"
            assert value["arrival_prompt_token_count"] == data["features"][i, names.index("tokenized.input_ids")]
    document_rows = 0
    with gzip.open(out / "document_registry.jsonl.gz", "rt") as f:
        for line in f:
            doc = json.loads(line)
            document_rows += 1
            assert hashlib.sha256(doc["text"].encode()).hexdigest() == doc["text_sha256"]
            for ref in doc["source_references"]:
                row = source[ref["source_row_index"]]
                expected = row["ground_truth_ctx"][ref["source_item_index"]]["ctx"] if ref["source_field"] == "ground_truth_ctx" else row["ctxs"][ref["retrieval_rank_zero_based"]]["text"]
                assert doc["text"] == expected
    report = dict(state="passed", rows=n, source_exact_document_entries_checked=document_rows, raw_body_hashes_checked=n,
                  structural_15_features_checked_rows=n, rendered_chars_and_prompt_sha_checked_rows=n, exact_tokenization_stratified_rows=len(sample),
                  regression_context_inventory_matches_all_120_requests=True, cross_split_conversation_overlap=0,
                  cross_split_article_overlap=0, cross_split_paragraph_overlap=0, regression_article_overlap=0, regression_paragraph_overlap=0,
                  group_weight_total_one=True, no_current_or_future_answer_inserted=True,
                  artifact_sha256=prepare.file_sha(out / "supplement.npz"), audit_source=prepare.artifact(__file__))
    prepare.save_json(out / "readback_audit.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
