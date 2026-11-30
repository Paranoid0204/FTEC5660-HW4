"""Task 5: ablation study on public_test.

Runs the naive baseline B0 and the variants V1..V5, each changing one component, and writes
ablation_results.csv. Task 4 uses the deterministic reader in proxy_reader.py because the fixed
DeepSeek generator needs an API key (the retrieval-side metrics are the real ones).

    python3 ablation.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

import hw4
import proxy_reader


def naive_chunks(corpus: dict[str, str], tables: bool) -> list[Document]:
    """B0/V1: get_text() of the page, fixed-size split, required metadata only."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=100)
    chunks: list[Document] = []
    for file_name, html in corpus.items():
        soup = BeautifulSoup(html, "lxml")
        if tables:
            for table in soup.find_all("table"):
                table.replace_with(hw4.table_to_text(str(table)))
        text = soup.get_text("\n")
        meta = hw4._document_metadata(soup, file_name)
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append(Document(page_content=piece.strip(), metadata=dict(meta)))
    return chunks


def whitespace_tokens(text: str) -> list[str]:
    return text.casefold().split()


def chunk_bm25(chunks: list[Document], tokenizer) -> BM25Okapi:
    return BM25Okapi([tokenizer(c.page_content) for c in chunks])


def pool_for(chunks: list[Document], parsed: dict) -> list[int]:
    companies = parsed.get("companies") or []
    wanted = {hw4._key(c) for c in companies if hw4._key(c) in {hw4._key(d.metadata["company"]) for d in chunks}}
    if not wanted:
        wanted = {hw4._key(d.metadata["company"]) for d in chunks}
    pool = []
    for i, c in enumerate(chunks):
        md = c.metadata
        if hw4._key(md["company"]) not in wanted or md["doc_type"] != parsed.get("doc_type"):
            continue
        year = parsed.get("fiscal_year")
        if year is not None and not hw4._year_supported(md["doc_type"], md["fiscal_year"], year):
            continue
        pool.append(i)
    return pool


def retrieve_top(chunks, bm25, tokenizer, question, parsed=None, per_company=False, k=5):
    """BM25 over whole chunks, with optional metadata filtering and per-company slots."""
    tokens = tokenizer(question)
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    pool = pool_for(chunks, parsed) if parsed else list(range(len(chunks)))
    if not pool:
        pool = list(range(len(chunks)))
    selected: list[int] = []
    if per_company and parsed and len(parsed.get("companies") or []) >= 2:
        for company in parsed["companies"]:
            key = hw4._key(company)
            sub = sorted([i for i in pool if hw4._key(chunks[i].metadata["company"]) == key],
                         key=lambda i: scores[i], reverse=True)
            selected.extend(sub[:2])
        selected = list(dict.fromkeys(selected))
    if len(selected) < k:
        rest = sorted([i for i in pool if i not in selected], key=lambda i: scores[i], reverse=True)
        selected.extend(rest[: k - len(selected)])
    return [chunks[i] for i in selected[:k]]


def retrieve_no_abstain(index, question):
    """V4: the final index/scoring, with the abstention rules switched off."""
    result = hw4.retrieve(index, question)
    if result:
        return result
    chunks = index["chunks"]
    parsed = hw4.parse_query(question)
    tokens = hw4._tokenize(question)
    scores = index["bm25"].get_scores(tokens) if tokens else [0.0] * len(index["units"])
    best: dict[int, float] = {}
    for uid, unit in enumerate(index["units"]):
        cidx = unit["chunk"]
        best[cidx] = max(best.get(cidx, 0.0), float(scores[uid]))
    pool = pool_for(chunks, parsed)
    ranked = sorted(pool or best, key=lambda i: best.get(i, 0.0), reverse=True)
    return [chunks[i] for i in ranked[:5]]


def answer_all(questions, retrieved, generator: str) -> dict:
    qids = list(questions)
    if generator == "proxy":
        return {qid: proxy_reader.answer(questions[qid], retrieved[qid]) for qid in qids}
    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = list(pool.map(lambda qid: hw4.generate(questions[qid], retrieved[qid]), qids))
    return dict(zip(qids, answers))


def evaluate(name: str, corpus, questions, gt, docs, tables, variant: dict, generator: str = "proxy") -> dict:
    t0 = time.perf_counter()
    if variant["chunks"] == "naive":
        chunks_by_file = {}
        all_chunks = naive_chunks(corpus, tables=variant["tables"])
        for c in all_chunks:
            chunks_by_file.setdefault(c.metadata["source"], []).append(c)
    else:
        chunks_by_file = {f: hw4.chunk_document(f, html) for f, html in corpus.items()}
        all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                      if len(c.page_content) <= hw4.MAX_CHUNK_CHARS]

    # Task 1.1: B0 does not parse tables at all.
    table_share = 0.0
    if variant["tables"]:
        scores_t = [hw4.table_score(hw4.table_to_text(t["html"]), t) for t in tables]
        table_share = sum(scores_t) / len(scores_t) if scores_t else 0.0

    # Task 1.2
    problems = {f: hw4.document_problems(chunks_by_file.get(f), None, m, f) for f, m in docs.items()}
    passed = sum(not p for p in problems.values()) / len(problems) if problems else 0.0

    # retrieval
    if variant["index"] == "chunk":
        bm25 = chunk_bm25(all_chunks, variant["tokenizer"])
        parsed = {qid: hw4.parse_query(q) for qid, q in questions.items()} if variant["parse"] else {}
        retrieved = {}
        for qid, q in questions.items():
            retrieved[qid] = retrieve_top(all_chunks, bm25, variant["tokenizer"], q,
                                          parsed.get(qid) if variant["parse"] else None,
                                          per_company=variant["per_company"])
    else:
        index = hw4.build_index(all_chunks)
        parsed = {qid: hw4.parse_query(q) for qid, q in questions.items()}
        retrieved = {qid: (hw4.retrieve(index, q) if variant["abstain"] else retrieve_no_abstain(index, q))
                     for qid, q in questions.items()}

    # parse score
    parse_mean = 0.0
    if variant["parse"]:
        parse_mean = sum(hw4.parse_score(parsed[qid], gt[qid]) for qid in questions if qid in gt) / len(gt)

    graded = [q for q in questions if q in gt]
    answerable = [q for q in graded if gt[q]["evidence"]]
    unanswerable = [q for q in graded if not gt[q]["evidence"]]
    nonempty = sum(bool(retrieved[q]) for q in answerable) / len(answerable)
    hits = sum(hw4.retrieval_hit(retrieved[q], gt[q]) for q in answerable) / len(answerable)
    kept = nonempty
    rejected = sum(not retrieved[q] for q in unanswerable) / len(unanswerable)
    answers = answer_all(questions, retrieved, generator)
    correct = sum(hw4.answer_correct(answers[q], gt[q]) for q in graded) / len(graded)

    def clip(x):
        return max(0.0, min(1.0, x))

    points = {
        "1.1": 8 * table_share,
        "1.2": 7 * passed,
        "2.1": 5 * nonempty,
        "2.2": 10 * parse_mean,
        "2.3": 15 * clip((hits - 0.5) / 0.4),
        "3": 10 * clip(kept + rejected - 1),
        "4": 20 * correct,
    }
    row = {"variant": name, "description": variant["description"],
           "table_score": round(table_share, 3), "doc_pass": round(passed, 3),
           "nonempty": round(nonempty, 3), "parse": round(parse_mean, 3),
           "recall": round(hits, 3), "kept": round(kept, 3), "rejected": round(rejected, 3),
           "answer_acc": round(correct, 3), "chunks": len(all_chunks),
           "seconds": round(time.perf_counter() - t0, 2),
           **{f"p{k}": round(v, 2) for k, v in points.items()},
           "total": round(sum(points.values()), 2)}
    print(f"{name:<5} {row['table_score']:.0%} {row['doc_pass']:.0%} {row['nonempty']:.0%} "
          f"{row['parse']:.0%} {row['recall']:.0%} {row['rejected']:.0%} {row['answer_acc']:.0%} "
          f"-> {row['total']:.1f}/75")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-folder", default="public_test")
    parser.add_argument("--output", default="ablation_results.csv")
    parser.add_argument("--generator", choices=("proxy", "llm"), default="proxy",
                        help="proxy = deterministic reader (no key); llm = the fixed deepseek-v4-flash generator")
    args = parser.parse_args()
    folder = Path(args.data_folder)
    corpus = hw4.load_corpus(folder / "corpus")
    questions = hw4.load_json(folder / "questions.json")
    gt = hw4.load_json(folder / "ground_truth.json")
    docs = hw4.load_json(folder / "docs.json")
    tables = hw4.load_json(folder / "tables.json")

    variants = [
        ("B0", dict(chunks="naive", tables=False, index="chunk", tokenizer=whitespace_tokens,
                    parse=False, per_company=False, abstain=False,
                    description="get_text(), RecursiveCharacterTextSplitter, BM25 top-5, no parsing, never []")),
        ("V1", dict(chunks="naive", tables=True, index="chunk", tokenizer=whitespace_tokens,
                    parse=False, per_company=False, abstain=False,
                    description="+ table_to_text for every table")),
        ("V2", dict(chunks="structured", tables=True, index="chunk", tokenizer=whitespace_tokens,
                    parse=False, per_company=False, abstain=False,
                    description="+ section/table-aware chunks with a metadata header")),
        ("V3", dict(chunks="structured", tables=True, index="chunk", tokenizer=whitespace_tokens,
                    parse=True, per_company=True, abstain=False,
                    description="+ parse_query metadata filtering and per-company retrieval")),
        ("V4", dict(chunks="structured", tables=True, index="units", tokenizer=hw4._tokenize,
                    parse=True, per_company=True, abstain=False,
                    description="+ financial tokenizer, row-level BM25 units, year/label boosts")),
        ("V5", dict(chunks="structured", tables=True, index="units", tokenizer=hw4._tokenize,
                    parse=True, per_company=True, abstain=True,
                    description="+ abstention (unknown company, uncovered year, missing content term)")),
    ]
    print(f"Task 4 answers from: {args.generator}")
    rows = [evaluate(name, corpus, questions, gt, docs, tables, cfg, args.generator) for name, cfg in variants]
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
