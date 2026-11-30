"""Local evaluation of the five homework functions (no LLM calls).

Measures Tasks 1.1, 1.2, 2.1, 2.2, 2.3 and 3 on a data folder and prints diagnostics.
Task 4 needs the fixed generator (DeepSeek API) and is not measured here.

    python3 evaluate.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import hw4


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-folder", default="public_test")
    args = parser.parse_args()
    folder = Path(args.data_folder)

    corpus = hw4.load_corpus(folder / "corpus")
    questions = hw4.load_json(folder / "questions.json")
    gt = hw4.load_json(folder / "ground_truth.json") or {}
    docs = hw4.load_json(folder / "docs.json") or {}
    tables = hw4.load_json(folder / "tables.json") or []

    t0 = time.perf_counter()
    if tables:
        scores = [hw4.table_score(hw4.table_to_text(t["html"]), t) for t in tables]
        print(f"Task 1.1 tables: {sum(scores)/len(scores):.1%}")

    chunks_by_file = {}
    for f, html in corpus.items():
        chunks_by_file[f] = hw4.chunk_document(f, html)
    problems = {f: hw4.document_problems(chunks_by_file.get(f), None, m, f) for f, m in docs.items()}
    passed = sum(not p for p in problems.values())
    print(f"Task 1.2 chunks: {passed/len(problems):.1%} ({passed}/{len(problems)} docs), "
          f"{sum(len(v) for v in chunks_by_file.values())} chunks")
    for f, p in problems.items():
        if p:
            print("   FAIL", f, "; ".join(p))

    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if len(c.page_content) <= hw4.MAX_CHUNK_CHARS]
    index = hw4.build_index(all_chunks)
    print(f"Index: {len(all_chunks)} chunks, {len(index['units'])} units, "
          f"{time.perf_counter()-t0:.1f}s")

    parsed = {qid: hw4.parse_query(q) for qid, q in questions.items()}
    retrieved = {qid: hw4.retrieve(index, q) for qid, q in questions.items()}

    parse_scores, recall_hits = {}, {}
    for qid, q in questions.items():
        gold = gt.get(qid)
        if not gold:
            continue
        parse_scores[qid] = hw4.parse_score(parsed[qid], gold)
        retrieved[qid] = [c for c in retrieved[qid] if c.page_content in {x.page_content for x in all_chunks}]
        recall_hits[qid] = hw4.retrieval_hit(retrieved[qid], gold) if gold["evidence"] else None

    graded = [q for q in questions if q in gt]
    answerable = [q for q in graded if gt[q]["evidence"]]
    unanswerable = [q for q in graded if not gt[q]["evidence"]]
    parse_mean = sum(parse_scores.values()) / len(graded)
    nonempty = sum(bool(retrieved[q]) for q in answerable) / len(answerable)
    recall = sum(bool(recall_hits[q]) for q in answerable) / len(answerable)
    kept = nonempty
    rejected = sum(not retrieved[q] for q in unanswerable) / len(unanswerable)
    print(f"Task 2.1 non-empty: {nonempty:.1%}")
    print(f"Task 2.2 parse: {parse_mean:.1%}")
    print(f"Task 2.3 recall@5: {recall:.1%}")
    print(f"Task 3 kept {kept:.1%} rejected {rejected:.1%} -> {10*max(0, kept+rejected-1):.2f}/10")

    print("\n-- parse misses --")
    for qid in graded:
        if parse_scores[qid] < 1:
            print(f"{qid} {parse_scores[qid]:.2f} got={parsed[qid]} want={gt[qid]['query']}")
    print("\n-- retrieval misses --")
    for qid in answerable:
        if not recall_hits[qid]:
            print(f"{qid} {questions[qid]}")
            print("   got:", [(c.metadata.get('source'), len(c.page_content)) for c in retrieved[qid]])
            print("   ev :", gt[qid]["evidence"])
    print("\n-- false rejections --")
    for qid in answerable:
        if not retrieved[qid]:
            print(f"{qid} {questions[qid]}")
            print("   terms", hw4._content_terms(questions[qid], parsed[qid].get("companies", [])))
    print("\n-- unanswerable kept --")
    for qid in unanswerable:
        if retrieved[qid]:
            print(f"{qid} {questions[qid]} ->", [(c.metadata.get('source')) for c in retrieved[qid]])

    pts = 8 * (sum(scores) / len(scores)) + 7 * passed / len(problems) + 5 * nonempty
    pts += 10 * parse_mean + 15 * max(0, min(1, (recall - 0.5) / 0.4)) + 10 * max(0, kept + rejected - 1)
    print(f"\nLocal points (Tasks 1.1-3, out of 55): {pts:.2f}")


if __name__ == "__main__":
    main()
