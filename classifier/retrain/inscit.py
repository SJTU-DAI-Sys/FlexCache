"""Recover INSCIT conversation chains and source documents for the RAG supplement."""

from collections import Counter, defaultdict
import copy
import hashlib
import json


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def complete_chains(rows):
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        messages = row["messages"]
        if not isinstance(messages, list) or not messages or len(messages) % 2 != 1:
            raise ValueError(f"Row {index}: expected nonempty odd-length messages")
        expected_roles = [
            "user" if i % 2 == 0 else "assistant" for i in range(len(messages))
        ]
        if [m.get("role") for m in messages] != expected_roles:
            raise ValueError(f"Row {index}: original role sequence is not alternating")
        if any(not isinstance(m.get("content"), str) for m in messages):
            raise ValueError(f"Row {index}: original message is not text")
        if not isinstance(row["answers"], list) or not row["answers"]:
            raise ValueError(f"Row {index}: missing original reference answer")
        grouped[(row["topic"], messages[0]["content"])].append(index)

    chains = []
    covered = []
    parent_links = 0
    for (topic, first_question), indices in grouped.items():
        ordered = sorted(indices, key=lambda i: (len(rows[i]["messages"]), i))
        lengths = [len(rows[i]["messages"]) for i in ordered]
        if lengths != list(range(1, 2 * len(ordered), 2)):
            raise ValueError(
                f"Topic {topic!r}: missing or branching source turn lengths"
            )
        for earlier, later in zip(ordered, ordered[1:]):
            previous, current = rows[earlier], rows[later]
            if current["messages"][:-2] != previous["messages"]:
                raise ValueError(
                    f"Rows {earlier}/{later}: original history prefix differs"
                )
            if current["messages"][-2]["content"] not in previous["answers"]:
                raise ValueError(
                    f"Rows {earlier}/{later}: historical answer not in original references"
                )
            parent_links += 1
        chains.append(
            dict(topic=topic, first_question=first_question, row_indices=ordered)
        )
        covered.extend(ordered)
    if sorted(covered) != list(range(len(rows))):
        raise ValueError("Source rows are duplicated or missing from complete chains")
    return chains, dict(
        source_rows=len(rows),
        complete_chains=len(chains),
        original_history_parent_links=parent_links,
        missing_turns=0,
        divergent_histories=0,
        historical_answer_mismatches=0,
        duplicate_or_missing_source_rows=0,
        turn_count_distribution=dict(
            sorted(Counter(len(c["row_indices"]) for c in chains).items())
        ),
    )


def candidate_documents(chain, rows):
    """All original gold paragraphs first, then per-turn retrieval rank round-robin."""
    documents = []
    by_text = {}
    gold_refs_by_row = defaultdict(list)
    duplicate_references = 0

    def add(text, title, reference, *, gold):
        nonlocal duplicate_references
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty/nontext source passage")
        if not isinstance(title, str):
            raise ValueError("Nontext source title")
        text_sha = hashlib.sha256(text.encode()).hexdigest()
        if text in by_text:
            doc = by_text[text]
            duplicate_references += 1
        else:
            doc = dict(
                paragraph_id="p_" + text_sha,
                text_sha256=text_sha,
                display_title=title,
                text=text,
                mandatory_ground_truth=False,
                source_references=[],
            )
            by_text[text] = doc
            documents.append(doc)
        doc["mandatory_ground_truth"] |= gold
        doc["source_references"].append(reference)
        return doc

    for index in chain["row_indices"]:
        for gold_index, source in enumerate(rows[index]["ground_truth_ctx"]):
            titles = source.get("passage_titles", [])
            if not isinstance(titles, list) or any(
                not isinstance(t, str) for t in titles
            ):
                raise ValueError("Invalid original gold title list")
            reference = dict(
                source_row_index=index,
                source_field="ground_truth_ctx",
                source_item_index=gold_index,
                passage_id=source.get("passage_id"),
                passage_titles=copy.deepcopy(titles),
            )
            doc = add(source["ctx"], " > ".join(titles), reference, gold=True)
            gold_refs_by_row[index].append(
                dict(
                    **reference,
                    paragraph_id=doc["paragraph_id"],
                    text_sha256=doc["text_sha256"],
                )
            )
    # Every topic has only one complete chain in this source snapshot. There
    # is no cross-topic supplement and no invented/repeated filler paragraph.
    max_rank = max(len(rows[index]["ctxs"]) for index in chain["row_indices"])
    for rank in range(max_rank):
        for index in chain["row_indices"]:
            contexts = rows[index]["ctxs"]
            if rank >= len(contexts):
                continue
            source = contexts[rank]
            add(
                source["text"],
                source["title"],
                dict(
                    source_row_index=index,
                    source_field="ctxs",
                    retrieval_rank_zero_based=rank,
                ),
                gold=False,
            )
    return documents, gold_refs_by_row, duplicate_references
