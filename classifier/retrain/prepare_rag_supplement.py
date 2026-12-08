#!/usr/bin/env python3
"""Prepare source-grounded ordinary RAG requests, with document-disjoint splits.

Only local public source data is read. No model prediction, response generation,
network access, GPU use, or modification of previous artifacts is involved.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np

import inscit
from flexkv_vllm.classifier_assets import structural, derived_input

SEED = 20261101
TARGETS = {"short": 4096, "medium": 32768, "long": 163840}
INSTRUCTIONS = (
    "Answer the user's question using the reference material and conversation history. If the references do not support an answer, say so.",
    "Use the provided documents to answer the question. Keep the answer grounded in the passages and account for the previous conversation.",
    "You are a reading assistant. Refer to the supplied passages when answering and state when the available information is insufficient.",
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def artifact(path):
    return dict(path=str(Path(path).resolve()), sha256=file_sha(path), bytes=Path(path).stat().st_size)


def save_json(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def normalize_title(title):
    return " ".join(title.split()).casefold()


def document_titles(doc, rows):
    titles = set()
    for ref in doc["source_references"]:
        if ref["source_field"] == "ground_truth_ctx":
            raw = ref.get("passage_titles") or []
            if raw:
                titles.add(normalize_title(raw[0]))
            elif ref.get("passage_id"):
                titles.add(normalize_title(ref["passage_id"].rsplit(":", 1)[0]))
        else:
            source = rows[ref["source_row_index"]]["ctxs"][ref["retrieval_rank_zero_based"]]
            titles.add(normalize_title(source["title"]))
    return sorted(t for t in titles if t)


def source_row_lines(path, expected):
    # The frozen, pretty-printed JSON source has top-level objects at two spaces.
    lines = []
    with path.open() as f:
        for lineno, line in enumerate(f, 1):
            if re.fullmatch(r"  \{\s*", line):
                lines.append(lineno)
    assert len(lines) == expected, (len(lines), expected)
    return lines


def prepare_inventory(source, prepared, regression):
    rows = json.loads(source.read_text())
    chains, history_audit = inscit.complete_chains(rows)
    source_sha = file_sha(source)
    regression_rows = [json.loads(line) for line in regression.open()]
    regression_sessions = {r["session_id"] for r in regression_rows if r["source_family"] == "ChatRAG-Bench/INSCIT/dev"}
    assert len(regression_rows) == 1068 and len(regression_sessions) == 20
    frozen = json.loads(prepared.read_text())
    frozen_regression = [s for s in frozen if s["session_id"] in regression_sessions]
    assert len(frozen_regression) == 20
    blocked_hashes = {d["text_sha256"] for s in frozen_regression for d in s["documents"]}
    doc_union = UnionFind()
    inventory = []
    for chain in chains:
        session_key = dict(source_sha256=source_sha, topic=chain["topic"], first_question=chain["first_question"], row_indices=chain["row_indices"])
        sid = "rag_inscit_" + inscit.digest(session_key)[:24]
        docs, gold_refs, _ = inscit.candidate_documents(chain, rows)
        for doc in docs:
            doc["article_titles_normalized"] = document_titles(doc, rows)
            paragraph = "paragraph:" + doc["text_sha256"]
            doc_union.find(paragraph)
            for title in doc["article_titles_normalized"]:
                doc_union.union(paragraph, "article:" + title)
        inventory.append(dict(session_id=sid, source_conversation_hash=digest(session_key), chain=chain, documents=docs, gold_refs=gold_refs))
    blocked_components = {doc_union.find("paragraph:" + h) for h in blocked_hashes}
    excluded, eligible = [], []
    for item in inventory:
        for doc in item["documents"]:
            doc["document_component"] = doc_union.find("paragraph:" + doc["text_sha256"])
        reasons = []
        if item["session_id"] in regression_sessions:
            reasons.append("regression_conversation")
        if any(d["mandatory_ground_truth"] and d["document_component"] in blocked_components for d in item["documents"]):
            reasons.append("gold_document_in_regression_document_component")
        if reasons:
            excluded.append(dict(session_id=item["session_id"], topic=item["chain"]["topic"], source_row_indices=item["chain"]["row_indices"], reasons=reasons))
            continue
        item["documents"] = [d for d in item["documents"] if d["document_component"] not in blocked_components]
        eligible.append(item)

    # First merge conversations sharing required reference articles/paragraphs.
    # Optional retrieval articles then belong to exactly one resulting component.
    # This creates an identity partition before any feature extraction or split.
    conversation_union = UnionFind()
    mandatory_owner = {}
    for item in eligible:
        sid = item["session_id"]
        conversation_union.find(sid)
        for doc in item["documents"]:
            if doc["mandatory_ground_truth"]:
                key = doc["document_component"]
                if key in mandatory_owner:
                    conversation_union.union(sid, mandatory_owner[key])
                else:
                    mandatory_owner[key] = sid
    component_members = defaultdict(list)
    for item in eligible:
        component_members[conversation_union.find(item["session_id"])].append(item["session_id"])
    group_ids = {root: "inscit_rag_component:" + digest(sorted(sids))[:24] for root, sids in component_members.items()}
    candidates = defaultdict(set)
    required_owners = defaultdict(set)
    for item in eligible:
        group = group_ids[conversation_union.find(item["session_id"])]
        item["group"] = group
        for doc in item["documents"]:
            candidates[doc["document_component"]].add(group)
            if doc["mandatory_ground_truth"]:
                required_owners[doc["document_component"]].add(group)
    owners = {}
    for component, groups in candidates.items():
        if component in required_owners:
            assert len(required_owners[component]) == 1
            owners[component] = next(iter(required_owners[component]))
        else:
            owners[component] = min(groups, key=lambda g: digest([SEED, "document_owner", component, g]))
    for item in eligible:
        item["documents"] = [d for d in item["documents"] if owners[d["document_component"]] == item["group"]]
        gold_hashes = {r["text_sha256"] for refs in item["gold_refs"].values() for r in refs}
        assert gold_hashes <= {d["text_sha256"] for d in item["documents"]}

    ordered_groups = sorted(set(i["group"] for i in eligible), key=lambda g: digest([SEED, "split", g]))
    n = len(ordered_groups)
    train_end, validation_end = round(n * .70), round(n * .85)
    split_by_group = {g: "train" if rank < train_end else "validation" if rank < validation_end else "test" for rank, g in enumerate(ordered_groups)}
    for item in eligible:
        item["split"] = split_by_group[item["group"]]
    audit = dict(source_history_audit=history_audit, original_conversations=len(chains), regression_requests=len(regression_rows), regression_sessions=sorted(regression_sessions),
                 regression_exact_paragraphs=len(blocked_hashes), regression_document_identity_components=len(blocked_components),
                 excluded_conversations=excluded, eligible_conversations=len(eligible), eligible_original_rows=sum(len(i["chain"]["row_indices"]) for i in eligible),
                 identity_groups=n, group_split_counts=dict(Counter(split_by_group.values())),
                 conversation_split_counts=dict(Counter(i["split"] for i in eligible)),
                 source_selection="All eligible source conversations; no predictions or accuracy used. Entire conversation excluded when any required gold document belongs to a regression article/paragraph identity component.",
                 document_identity="Connected components over exact paragraph SHA256 and normalized article title. Section titles are not treated as articles. Duplicate paragraphs can connect article aliases.",
                 optional_document_ownership="Required gold articles determine conversation components. Every optional article/paragraph component is assigned to exactly one eligible conversation component by seeded hash, with required owner precedence. Ownership is assigned before 70/15/15 group split.",
                 split_seed=SEED)
    return rows, eligible, audit, blocked_components, source_row_lines(source, len(rows))


def paragraph_text(doc, template):
    if template == 0:
        return "Title: " + doc["display_title"] + "\n" + doc["text"]
    if template == 1:
        return "## " + doc["display_title"] + "\n" + doc["text"]
    return doc["display_title"] + "\n" + doc["text"]


def build_records(rows, inventory, line_numbers, source):
    for item in sorted(inventory, key=lambda x: x["session_id"]):
        documents = item["documents"]
        template = int(digest([SEED, item["session_id"], "template"])[:8], 16) % 3
        for turn, index in enumerate(item["chain"]["row_indices"]):
            original = rows[index]
            required = {r["text_sha256"] for r in item["gold_refs"][index]}
            ordered = [d for d in documents if d["text_sha256"] in required] + [d for d in documents if d["text_sha256"] not in required]
            for length_band, target in TARGETS.items():
                selected, chars = [], 0
                for doc in ordered:
                    if chars >= target and required <= {d["text_sha256"] for d in selected}:
                        break
                    selected.append(doc)
                    chars += len(paragraph_text(doc, template)) + (2 if len(selected) > 1 else 0)
                assert required <= {d["text_sha256"] for d in selected}
                context = "\n\n".join(paragraph_text(doc, template) for doc in selected)
                if template == 0:
                    context = "<reference_documents>\n" + context + "\n</reference_documents>"
                elif template == 1:
                    context = "# Reference material\n\n" + context
                else:
                    context = "Reference passages:\n\n" + context
                for layout in ("system_context", "user_context"):
                    messages = copy.deepcopy(original["messages"])
                    if layout == "system_context":
                        body = dict(messages=[dict(role="system", content=INSTRUCTIONS[template] + "\n\n" + context), *messages], tools=[])
                    else:
                        question = messages[-1]["content"]
                        messages[-1]["content"] = context + "\n\nQuestion:\n" + question
                        body = dict(messages=[dict(role="system", content=INSTRUCTIONS[template]), *messages], tools=[])
                    rid = "rag_supplement:" + digest([item["session_id"], index, length_band, layout])[:24]
                    provenance = dict(id=rid, split=item["split"], group=item["group"], source="inscit_rag", source_conversation_hash=item["source_conversation_hash"],
                        source_session_id=item["session_id"], source_path=str(source), source_row_index=index, source_json_pointer="/" + str(index), source_line_1based=line_numbers[index],
                        source_topic=item["chain"]["topic"], source_original_messages_sha256=digest(original["messages"]), source_turn_index=turn,
                        label=0, label_semantics="ordinary_grounded_question_answering_without_advertised_tools_or_tool_history", layout=layout, template_index=template,
                        length_band=length_band, target_document_chars=target, document_chars=len(context), reached_document_target=chars >= target,
                        selected_paragraph_hashes=[d["text_sha256"] for d in selected], selected_document_components=sorted({d["document_component"] for d in selected}),
                        selected_normalized_article_titles=sorted({t for d in selected for t in d["article_titles_normalized"]}),
                        required_gold_hashes=sorted(required), body_sha256=digest(body), original_question=original["messages"][-1]["content"],
                        message_roles=[m["role"] for m in body["messages"]], history_policy="Original current question and prior turns only; user-context layout prepends retrieved documents to current user content. No current/future answer is used.",
                        construction="Source-derived controlled document bundle: whole unique passages from the same conversation candidate corpus after document ownership and regression filtering. The candidate corpus may include passages retrieved by other turns; this is not a captured online retrieval trace.")
                    yield body, provenance


def quantiles(values):
    return dict(zip(("min", "p25", "p50", "p75", "p95", "max"), np.quantile(values, [0, .25, .5, .75, .95, 1]).tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="INSCIT dev JSON")
    parser.add_argument("--prepared", type=Path, required=True, help="Original held-out RAG session inventory")
    parser.add_argument("--regression", type=Path, required=True, help="Original held-out 1068-request trace")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    rows, inventory, audit, blocked_components, line_numbers = prepare_inventory(args.source, args.prepared, args.regression)
    print(json.dumps({k: v for k, v in audit.items() if k not in ("excluded_conversations", "regression_sessions")}, ensure_ascii=False), flush=True)
    if args.inventory_only:
        print(json.dumps(dict(context_available_chars=quantiles([sum(len(d["text"]) for d in i["documents"]) for i in inventory])), ensure_ascii=False))
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ("supplement.npz", "split_indices.npz", "provenance.jsonl", "bodies.jsonl.gz", "manifest.json", "inventory_audit.json", "document_registry.jsonl.gz"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    extractor = derived_input.DerivedInputExtractor()
    names = list(structural.FEATURE_NAMES[:-1]) + ["tokenized.input_text", "tokenized.input_ids"]
    assert names == list(structural.FEATURE_NAMES[:-1]) + ["tokenized.input_text", "tokenized.input_ids"]
    features, provenance_rows, split_indices = [], [], defaultdict(list)
    document_groups, title_groups, paragraph_groups = {}, {}, {}
    seen_bodies = set()
    save_json(output / "inventory_audit.json", audit)
    with gzip.open(output / "document_registry.jsonl.gz", "xt", encoding="utf-8") as registry:
        for item in inventory:
            for doc in item["documents"]:
                registry.write(canonical(dict(group=item["group"], split=item["split"], source_session_id=item["session_id"], **doc)) + "\n")
    with gzip.open(output / "bodies.jsonl.gz", "xt", encoding="utf-8", compresslevel=6) as bodies_file, (output / "provenance.jsonl").open("x") as provenance_file:
        pending = []

        def process_batch():
            if not pending:
                return
            results = extractor.extract_many([body for body, _ in pending])
            for (body, p), result in zip(pending, results):
                assert result["arrival_status"] == "ok", result
                x = np.concatenate([structural.extract_features(body, 0)[:-1], np.array([result["arrival_rendered_prompt_chars"], result["arrival_prompt_token_count"]], dtype=np.float32)])
                assert np.isfinite(x).all() and x.shape == (17,)
                assert not body["tools"] and x[names.index("log_tool_call_count")] == 0
                for identity, mapping in (("selected_document_components", document_groups), ("selected_normalized_article_titles", title_groups), ("selected_paragraph_hashes", paragraph_groups)):
                    for key in p[identity]:
                        assert mapping.setdefault(key, p["group"]) == p["group"], (identity, key)
                assert not set(p["selected_document_components"]) & blocked_components
                assert p["body_sha256"] not in seen_bodies, "Duplicate body would inflate sample counts"
                seen_bodies.add(p["body_sha256"])
                index = len(features)
                p.update(row_index=index, raw_body_jsonl_line_1based=index + 1, arrival=result, features=dict(zip(names, map(float, x))))
                features.append(x)
                provenance_rows.append(p)
                split_indices[p["split"]].append(index)
                bodies_file.write(canonical(dict(id=p["id"], body=body, protocol="chat", group=p["group"], split=p["split"], source_row_index=p["source_row_index"])) + "\n")
                provenance_file.write(canonical(p) + "\n")
            print(json.dumps(dict(status="extracting", rows=len(features), elapsed_seconds=round(time.monotonic() - start, 2))), flush=True)
            pending.clear()

        for body, p in build_records(rows, inventory, line_numbers, args.source):
            # If a short corpus cannot reach a higher band, retain one exact body.
            if p["body_sha256"] in seen_bodies or any(q["body_sha256"] == p["body_sha256"] for _, q in pending):
                continue
            pending.append((body, p))
            if len(pending) == 32:
                process_batch()
        process_batch()

    features = np.asarray(features, dtype=np.float32)
    n = len(features)
    groups = np.asarray([p["group"] for p in provenance_rows])
    group_counts = Counter(groups.tolist())
    weights = np.asarray([1.0 / group_counts[g] for g in groups], dtype=np.float32)
    np.savez_compressed(output / "supplement.npz", features=features, feature_names=np.asarray(names), labels=np.zeros(n, dtype=np.int8),
        groups=groups, sources=np.full(n, "inscit_rag"), datasets=np.full(n, "chatrag_inscit_dev_document_disjoint_supplement"), row_weights=weights,
        is_augmented=np.ones(n, dtype=bool), augmentation=np.asarray(["rag_" + p["layout"] + "_" + p["length_band"] for p in provenance_rows]),
        provenance_kind=np.full(n, "source_grounded_rag_construction"), source_local_row_indices=np.asarray([p["source_row_index"] for p in provenance_rows]),
        feature_observed_mask=np.ones(features.shape, dtype=bool), row_indices=np.arange(n))
    np.savez_compressed(output / "split_indices.npz", **{s: np.asarray(split_indices[s], dtype=np.int64) for s in ("train", "validation", "test")})
    for group in group_counts:
        assert np.isclose(weights[groups == group].sum(), 1, atol=1e-6)
    by_split = {}
    for split, indices in split_indices.items():
        subset = [provenance_rows[i] for i in indices]
        by_split[split] = dict(rows=len(indices), groups=len({p["group"] for p in subset}), conversations=len({p["source_session_id"] for p in subset}),
            layouts=dict(Counter(p["layout"] for p in subset)), length_bands=dict(Counter(p["length_band"] for p in subset)), templates=dict(Counter(p["template_index"] for p in subset)),
            rendered_chars=quantiles(features[indices, names.index("tokenized.input_text")]), tokens=quantiles(features[indices, names.index("tokenized.input_ids")]),
            system_chars=quantiles(np.expm1(features[indices, names.index("log_system_chars")].astype(np.float64))),
            over_100k_chars=int(np.sum(features[indices, names.index("tokenized.input_text")] >= 100000)),
            over_140k_system_chars=int(np.sum(features[indices, names.index("log_system_chars")] >= np.log1p(140000))))
    files = {name: artifact(output / name) for name in ("supplement.npz", "split_indices.npz", "provenance.jsonl", "bodies.jsonl.gz", "inventory_audit.json", "document_registry.jsonl.gz")}
    manifest = dict(state="completed", schema="classifier.service_label_rag_supplement.v1", created_utc=datetime.now(timezone.utc).isoformat(), rows=n, columns=17,
        feature_names=names, downstream_candidate_policy="Freeze 16 candidates by dropping constant n_function_messages, retaining both tokenized input lengths. Sampling/budget features are excluded.",
        splits=by_split, input_sources=dict(inscit=artifact(args.source),
            previous_rag_document_inventory=artifact(args.prepared), regression_1068_exclusion_only=artifact(args.regression),
            source_helpers=artifact(inscit.__file__), structural_extractor=artifact(structural.__file__), derived_extractor=artifact(derived_input.__file__)),
        preparation=artifact(__file__), derived_input=extractor.manifest(), inventory=audit, artifacts=files,
        audit=dict(cross_group_document_components=0, cross_group_article_titles=0, cross_group_exact_paragraphs=0, regression_document_component_overlap=0,
            regression_conversation_overlap=0, exact_body_duplicates=0, group_weight_total_one=True, unique_selected_document_components=len(document_groups),
            unique_selected_article_titles=len(title_groups), unique_selected_paragraphs=len(paragraph_groups),
            no_sampling_or_generation_configuration=True, no_future_answers=True, no_new_downloads=True, no_gpu=True),
        limitations=["Only one local RAG query source is available: 502 original requests across 86 conversations. Multiple layouts do not increase independent conversation count.",
            "Contexts are controlled source-derived bundles, not independently captured production requests or online retrieval output. Passage text is never fabricated, repeated as filler, or truncated.",
            "INSCIT official dev data is internally repartitioned by conversation/document identity; this is a new classifier development split, not the official INSCIT evaluation protocol.",
            "The existing 1068 requests are an observed regression set only. Their conversation and document identities are used solely for exclusion, never classifier selection, feature extraction for training, or label generation."],
        elapsed_seconds=round(time.monotonic() - start, 3))
    save_json(output / "manifest.json", manifest)
    print(json.dumps(dict(state="completed", rows=n, splits=by_split, manifest=str(output / "manifest.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
