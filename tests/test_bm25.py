from policy_rag.ingest.chunk import Chunk
from policy_rag.retrieval.bm25 import BM25Search, tokenize

CHUNKS = [
    Chunk("a:p1", "a", 1, "TACTV provides 242 channels at a monthly subscription of Rs.140."),
    Chunk("a:p2", "a", 2, "BharatNet connected 12,152 Gram Panchayats with optical fibre."),
    Chunk("b:p1", "b", 1, "Development Rights Certificates are issued under the TDR mechanism."),
]


def test_tokenize_splits_words_and_numbers():
    assert tokenize("Rs.5,000 per Month") == ["rs", "5", "000", "per", "month"]


def test_search_ranks_matching_chunk_first():
    search = BM25Search(CHUNKS)
    results = search.search("How many Gram Panchayats does BharatNet connect?", k=2)

    assert results[0][0].chunk_id == "a:p2"
    assert len(results) == 2
