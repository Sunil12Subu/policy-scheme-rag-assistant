"""Re-order search candidates with a cross-encoder that reads question and chunk together."""

from policy_rag.ingest.chunk import Chunk

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_cross_encoder(model_name: str = DEFAULT_MODEL):
    # Imported here so that tests never load PyTorch.
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, max_length=512)


class Reranker:
    def __init__(self, model):
        self.model = model

    def rerank(
        self, query: str, candidates: list[tuple[Chunk, float]], k: int = 5
    ) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        pairs = [(query, chunk.text) for chunk, _ in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(
            zip((c for c, _ in candidates), scores, strict=True), key=lambda x: x[1], reverse=True
        )
        return [(chunk, float(score)) for chunk, score in ranked[:k]]


class RerankedSearch:
    """Hybrid search for candidates, then the cross-encoder picks the final top k."""

    def __init__(self, search, reranker: Reranker, candidates: int = 10):
        self.search_engine = search
        self.reranker = reranker
        self.candidates = candidates

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        candidates = self.search_engine.search(query, self.candidates)
        return self.reranker.rerank(query, candidates, k)
