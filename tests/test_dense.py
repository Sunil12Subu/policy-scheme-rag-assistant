import numpy as np

from policy_rag.ingest.chunk import Chunk
from policy_rag.retrieval.dense import DenseSearch

VOCAB = ["hostel", "women", "electricity", "factory", "tariff", "pension", "widow"]


class FakeEncoder:
    """Counts vocabulary words, so tests need no model download."""

    def encode(self, texts, normalize_embeddings=True):
        vectors = (
            np.array([[t.lower().count(w) for w in VOCAB] for t in texts], dtype="float32") + 1e-6
        )
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


CHUNKS = [
    Chunk("a:p1", "a", 1, "Thozhi hostel for working women."),
    Chunk("a:p2", "a", 2, "Power tariff subsidy for every micro factory using electricity."),
    Chunk("b:p1", "b", 1, "Destitute widow pension scheme."),
]


def test_search_returns_closest_chunk_first():
    search = DenseSearch(CHUNKS, FakeEncoder())
    results = search.search("cheaper electricity for my factory", k=2)

    assert results[0][0].chunk_id == "a:p2"
    assert len(results) == 2


def test_k_larger_than_corpus_returns_all_chunks():
    search = DenseSearch(CHUNKS, FakeEncoder())
    assert len(search.search("pension", k=10)) == 3
