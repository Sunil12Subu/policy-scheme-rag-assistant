"""Recall@k: for how many questions is a correct page among the top k results?

Run: uv run python eval/retrieval_recall.py
"""

import json
import sys
from pathlib import Path

from policy_rag.ingest.chunk import load_chunks
from policy_rag.retrieval.bm25 import BM25Search

QUESTIONS = Path("eval/questions_dev.jsonl")
CHUNKS = Path("index/chunks.jsonl")


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(k: int = 5) -> None:
    search = BM25Search(load_chunks(CHUNKS))
    # Unanswerable questions have no gold pages, so they cannot count towards recall.
    questions = [q for q in load_questions(QUESTIONS) if q["pages"]]

    hits = 0
    for q in questions:
        results = search.search(q["question"], k=k)
        found = [(c.doc_id, c.page) for c, _ in results]
        hit = any((q["doc_id"], p) in found for p in q["pages"])
        hits += hit
        top = ", ".join(f"{d.split('_')[0]} p{p}" for d, p in found)
        print(f"{q['id']} {'HIT ' if hit else 'MISS'} gold p{q['pages'][0]}  top{k}: {top}")

    print(f"\nrecall@{k}: {hits}/{len(questions)} = {hits / len(questions):.2f}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
