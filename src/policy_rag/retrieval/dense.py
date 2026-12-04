"""Meaning-based search: embed chunks and questions, then find the nearest chunks with FAISS."""

import hashlib
import logging
from pathlib import Path

import faiss
import numpy as np

from policy_rag.ingest.chunk import Chunk

log = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"

# bge-*-v1.5 models work best when queries (not passages) carry this instruction.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_encoder(model_name: str = DEFAULT_MODEL):
    # Imported here so that tests and BM25-only runs never load PyTorch.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed(encoder, texts: list[str]) -> np.ndarray:
    vectors = encoder.encode(texts, normalize_embeddings=True)
    return np.asarray(vectors, dtype="float32")


def load_or_embed(chunks: list[Chunk], encoder, cache_dir: Path, model_name: str) -> np.ndarray:
    # Embedding ~1,000 chunks takes minutes on a laptop CPU, so vectors are saved once.
    # The file name is a hash of model + chunk texts: any change to either means a new file.
    key = hashlib.sha256(model_name.encode())
    for c in chunks:
        key.update(c.text.encode("utf-8"))
    path = cache_dir / f"embeddings-{key.hexdigest()[:12]}.npy"

    if path.exists():
        return np.load(path)
    log.info("embedding %d chunks (one-off, cached to %s)", len(chunks), path)
    vectors = embed(encoder, [c.text for c in chunks])
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


class DenseSearch:
    def __init__(self, chunks: list[Chunk], encoder, vectors: np.ndarray | None = None):
        self.chunks = chunks
        self.encoder = encoder
        if vectors is None:
            vectors = embed(encoder, [c.text for c in chunks])
        # Exact inner-product search. With normalised vectors this is cosine similarity,
        # and ~1,000 chunks is far too small to need an approximate index.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query: str, k: int = 20) -> list[tuple[Chunk, float]]:
        scores, ids = self.index.search(embed(self.encoder, [QUERY_PREFIX + query]), k)
        return [
            (self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i != -1
        ]
