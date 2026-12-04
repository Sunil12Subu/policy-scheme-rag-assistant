"""Recall@k: for how many questions is a correct page among the top k results?

Run: uv run python eval/retrieval_recall.py bm25 5
     uv run python eval/retrieval_recall.py dense 5
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from policy_rag.ingest.chunk import load_chunks
from policy_rag.retrieval.bm25 import BM25Search
from policy_rag.retrieval.dense import DenseSearch, load_encoder
from policy_rag.retrieval.fusion import HybridSearch
from policy_rag.retrieval.rerank import RerankedSearch, Reranker, load_cross_encoder

QUESTIONS = Path("eval/questions_dev.jsonl")
CHUNKS = Path("index/chunks.jsonl")


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_search(method: str, chunks):
    if method == "bm25":
        return BM25Search(chunks)
    if method == "dense":
        return DenseSearch(chunks, load_encoder())
    if method == "hybrid":
        return HybridSearch(BM25Search(chunks), DenseSearch(chunks, load_encoder()))
    if method == "rerank":
        hybrid = HybridSearch(BM25Search(chunks), DenseSearch(chunks, load_encoder()))
        return RerankedSearch(hybrid, Reranker(load_cross_encoder()))
    raise SystemExit(f"unknown method: {method}")


def main(method: str = "bm25", k: str = "5") -> None:
    k = int(k)
    start = time.perf_counter()
    search = make_search(method, load_chunks(CHUNKS))
    print(f"{method} index built in {time.perf_counter() - start:.1f}s\n")

    # Unanswerable questions have no gold pages, so they cannot count towards recall.
    questions = [q for q in load_questions(QUESTIONS) if q["pages"]]

    hits_by_type = defaultdict(list)
    timings = []
    for q in questions:
        t0 = time.perf_counter()
        results = search.search(q["question"], k=k)
        timings.append(time.perf_counter() - t0)
        found = [(c.doc_id, c.page) for c, _ in results]
        hit = any((q["doc_id"], p) in found for p in q["pages"])
        hits_by_type[q["type"]].append(hit)
        top = ", ".join(f"{d.split('_')[0]} p{p}" for d, p in found[:5])
        print(f"{q['id']} {'HIT ' if hit else 'MISS'} gold p{q['pages'][0]}  top: {top}")

    print(f"\nrecall@{k} ({method})")
    all_hits = [h for hits in hits_by_type.values() for h in hits]
    for qtype, hits in sorted(hits_by_type.items()):
        print(f"  {qtype:<14} {sum(hits)}/{len(hits)}")
    print(f"  {'total':<14} {sum(all_hits)}/{len(all_hits)} = {sum(all_hits) / len(all_hits):.2f}")
    timings.sort()
    p95 = timings[int(0.95 * (len(timings) - 1))]
    print(f"\nsearch time per question: median {timings[len(timings) // 2]:.2f}s, p95 {p95:.2f}s")


if __name__ == "__main__":
    main(*sys.argv[1:])
