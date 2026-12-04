"""Recall@k: for how many questions is a correct page among the top k results?

Run: uv run python eval/retrieval_recall.py bm25
     uv run python eval/retrieval_recall.py rerank --k 5 --candidates 10
     uv run python eval/retrieval_recall.py rerank --reranker cross-encoder/ms-marco-MiniLM-L-6-v2
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from policy_rag.ingest.chunk import load_chunks
from policy_rag.retrieval import dense, rerank
from policy_rag.retrieval.bm25 import BM25Search
from policy_rag.retrieval.dense import DenseSearch, load_encoder, load_or_embed
from policy_rag.retrieval.fusion import HybridSearch
from policy_rag.retrieval.rerank import RerankedSearch, Reranker, load_cross_encoder

QUESTIONS = Path("eval/questions_dev.jsonl")
INDEX_DIR = Path("index")


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_dense(chunks) -> DenseSearch:
    encoder = load_encoder(dense.DEFAULT_MODEL)
    vectors = load_or_embed(chunks, encoder, INDEX_DIR, dense.DEFAULT_MODEL)
    return DenseSearch(chunks, encoder, vectors)


def make_search(args, chunks):
    if args.method == "bm25":
        return BM25Search(chunks)
    if args.method == "dense":
        return make_dense(chunks)
    hybrid = HybridSearch(BM25Search(chunks), make_dense(chunks))
    if args.method == "hybrid":
        return hybrid
    reranker = Reranker(load_cross_encoder(args.reranker))
    return RerankedSearch(hybrid, reranker, candidates=args.candidates)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["bm25", "dense", "hybrid", "rerank"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=10, help="hybrid results to re-rank")
    parser.add_argument("--reranker", default=rerank.DEFAULT_MODEL)
    args = parser.parse_args()

    start = time.perf_counter()
    search = make_search(args, load_chunks(INDEX_DIR / "chunks.jsonl"))
    print(f"{args.method} index built in {time.perf_counter() - start:.1f}s\n")

    # Unanswerable questions have no gold pages, so they cannot count towards recall.
    questions = [q for q in load_questions(QUESTIONS) if q["pages"]]

    hits_by_type = defaultdict(list)
    timings = []
    for q in questions:
        t0 = time.perf_counter()
        results = search.search(q["question"], k=args.k)
        timings.append(time.perf_counter() - t0)
        found = [(c.doc_id, c.page) for c, _ in results]
        hit = any((q["doc_id"], p) in found for p in q["pages"])
        hits_by_type[q["type"]].append(hit)
        top = ", ".join(f"{d.split('_')[0]} p{p}" for d, p in found[:5])
        print(f"{q['id']} {'HIT ' if hit else 'MISS'} gold p{q['pages'][0]}  top: {top}")

    print(f"\nrecall@{args.k} ({args.method})")
    all_hits = [h for hits in hits_by_type.values() for h in hits]
    for qtype, hits in sorted(hits_by_type.items()):
        print(f"  {qtype:<14} {sum(hits)}/{len(hits)}")
    print(f"  {'total':<14} {sum(all_hits)}/{len(all_hits)} = {sum(all_hits) / len(all_hits):.2f}")

    timings.sort()
    p95 = timings[int(0.95 * (len(timings) - 1))]
    print(f"\nsearch time per question: median {timings[len(timings) // 2]:.2f}s, p95 {p95:.2f}s")


if __name__ == "__main__":
    main()
