"""Keyword search over chunks with BM25."""

import re

from rank_bm25 import BM25Okapi

from policy_rag.ingest.chunk import Chunk


def tokenize(text: str) -> list[str]:
    # Lowercase words and numbers. "Rs.5,000" -> ["rs", "5", "000"]; good enough for keyword match.
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Search:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int = 20) -> list[tuple[Chunk, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]
