"""Combine keyword and meaning search with Reciprocal Rank Fusion (RRF)."""

from policy_rag.ingest.chunk import Chunk

RRF_K = 60  # standard constant from the original RRF paper; dampens the gap between ranks


def rrf(result_lists: list[list[tuple[Chunk, float]]]) -> list[tuple[Chunk, float]]:
    # Uses only each chunk's rank, never the raw scores: BM25 scores (0-30+) and
    # cosine similarities (0-1) are on different scales and cannot be added directly.
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for results in result_lists:
        for rank, (chunk, _) in enumerate(results, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1 / (RRF_K + rank)
            chunks[chunk.chunk_id] = chunk
    best = sorted(scores, key=scores.get, reverse=True)
    return [(chunks[cid], scores[cid]) for cid in best]


class HybridSearch:
    def __init__(self, bm25, dense, candidates: int = 20):
        self.bm25 = bm25
        self.dense = dense
        self.candidates = candidates

    def search(self, query: str, k: int = 20) -> list[tuple[Chunk, float]]:
        fused = rrf(
            [self.bm25.search(query, self.candidates), self.dense.search(query, self.candidates)]
        )
        return fused[:k]
