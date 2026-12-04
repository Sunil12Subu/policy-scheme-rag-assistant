from policy_rag.ingest.chunk import Chunk
from policy_rag.retrieval.fusion import rrf

A = Chunk("a", "d", 1, "a")
B = Chunk("b", "d", 2, "b")
C = Chunk("c", "d", 3, "c")


def test_chunk_found_by_both_lists_wins():
    keyword = [(A, 25.0), (B, 12.0)]  # BM25-style scores
    meaning = [(B, 0.81), (C, 0.80)]  # cosine-style scores

    fused = rrf([keyword, meaning])

    assert [c.chunk_id for c, _ in fused] == ["b", "a", "c"]


def test_each_chunk_appears_once():
    fused = rrf([[(A, 1.0)], [(A, 0.5)]])
    assert len(fused) == 1
