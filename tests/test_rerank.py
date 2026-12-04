from policy_rag.ingest.chunk import Chunk
from policy_rag.retrieval.rerank import Reranker

A = Chunk("a", "d", 1, "Thozhi hostels offer short stays of one to seven days.")
B = Chunk("b", "d", 2, "The department runs hostels for students.")


class FakeCrossEncoder:
    """Scores a pair by how many question words appear in the chunk."""

    def predict(self, pairs):
        return [sum(w in text.lower() for w in q.lower().split()) for q, text in pairs]


def test_rerank_puts_best_match_first_regardless_of_search_order():
    candidates = [(B, 0.9), (A, 0.1)]  # search ranked B first
    reranked = Reranker(FakeCrossEncoder()).rerank("short stays in thozhi hostels", candidates, k=2)

    assert [c.chunk_id for c, _ in reranked] == ["a", "b"]


def test_rerank_handles_no_candidates():
    assert Reranker(FakeCrossEncoder()).rerank("anything", [], k=5) == []
