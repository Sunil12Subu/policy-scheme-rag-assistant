"""Meaning-based search: embed chunks and questions, then find the nearest chunks with FAISS."""

import faiss
import numpy as np

from policy_rag.ingest.chunk import Chunk

# bge-*-v1.5 models work best when queries (not passages) carry this instruction.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_encoder(model_name: str = "BAAI/bge-base-en-v1.5"):
    # Imported here so that tests and BM25-only runs never load PyTorch.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class DenseSearch:
    def __init__(self, chunks: list[Chunk], encoder):
        self.chunks = chunks
        self.encoder = encoder
        vectors = self._embed([c.text for c in chunks])
        # Exact inner-product search. With normalised vectors this is cosine similarity,
        # and ~1,000 chunks is far too small to need an approximate index.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.encoder.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype="float32")

    def search(self, query: str, k: int = 20) -> list[tuple[Chunk, float]]:
        scores, ids = self.index.search(self._embed([QUERY_PREFIX + query]), k)
        return [
            (self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i != -1
        ]
