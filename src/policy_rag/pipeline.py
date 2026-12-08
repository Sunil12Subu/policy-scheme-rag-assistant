"""Question in, cited answer out: retrieve -> (refusal gate) -> Claude -> check citations.

Run: uv run python -m policy_rag.pipeline "Can I stay in a Thozhi hostel for two days?"
"""

import sys
import time
from dataclasses import dataclass, field

from policy_rag.citations import CheckedCitation, check_citations
from policy_rag.config import Settings
from policy_rag.generation.llm import load_llm
from policy_rag.generation.prompts import PROMPTS, build_user_message
from policy_rag.ingest.chunk import Chunk, load_chunks
from policy_rag.retrieval.bm25 import BM25Search
from policy_rag.retrieval.dense import DenseSearch, load_encoder, load_or_embed
from policy_rag.retrieval.fusion import HybridSearch
from policy_rag.retrieval.rerank import RerankedSearch, Reranker, load_cross_encoder

NOT_FOUND = "I could not find this in the policy notes I have."


@dataclass
class Result:
    question: str
    answer_found: bool
    answer: str
    citations: list[CheckedCitation]
    chunks: list[Chunk]
    top_score: float | None
    gated: bool = False  # True = refused before calling the LLM
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    seconds: dict[str, float] = field(default_factory=dict)


class Pipeline:
    def __init__(
        self, search, llm, k: int = 5, min_score: float | None = None, prompt_version: str = "v2"
    ):
        self.search = search
        self.llm = llm
        self.k = k
        self.system_prompt = PROMPTS[prompt_version]
        # Skip the LLM when even the best chunk scores below this. None = gate off,
        # until the threshold is calibrated on dev questions (see ADR-004).
        self.min_score = min_score

    def ask(self, question: str) -> Result:
        start = time.perf_counter()
        results = self.search.search(question, k=self.k)
        chunks = [c for c, _ in results]
        top_score = results[0][1] if results else None
        retrieval_s = time.perf_counter() - start

        if top_score is None or (self.min_score is not None and top_score < self.min_score):
            seconds = {"retrieval": retrieval_s, "total": retrieval_s}
            return Result(question, False, NOT_FOUND, [], chunks, top_score, True, seconds=seconds)

        llm_start = time.perf_counter()
        out = self.llm.generate(self.system_prompt, build_user_message(question, chunks))
        llm_s = time.perf_counter() - llm_start

        return Result(
            question=question,
            answer_found=out.answer.answer_found,
            answer=out.answer.answer,
            citations=check_citations(out.answer.citations, chunks),
            chunks=chunks,
            top_score=top_score,
            input_tokens=out.input_tokens,
            output_tokens=out.output_tokens,
            cost_usd=out.cost_usd,
            seconds={"retrieval": retrieval_s, "llm": llm_s, "total": time.perf_counter() - start},
        )


def build_search(settings: Settings) -> RerankedSearch:
    chunks = load_chunks(settings.index_dir / "chunks.jsonl")
    encoder = load_encoder(settings.embedding_model)
    vectors = load_or_embed(chunks, encoder, settings.index_dir, settings.embedding_model)
    hybrid = HybridSearch(BM25Search(chunks), DenseSearch(chunks, encoder, vectors))
    return RerankedSearch(hybrid, Reranker(load_cross_encoder(settings.reranker_model)))


def load_pipeline(settings: Settings | None = None) -> Pipeline:
    settings = settings or Settings()
    return Pipeline(
        build_search(settings), load_llm(settings), prompt_version=settings.prompt_version
    )


def print_result(r: Result) -> None:
    print(f"\nQ: {r.question}\n\nA: {r.answer}\n")
    for c in r.citations:
        mark = "OK " if c.verified else "BAD"
        print(f'  [{mark}] {c.doc_id} p.{c.page}: "{c.quote}"')
    top = "none" if r.top_score is None else f"{r.top_score:.2f}"
    print(f"\nanswer_found={r.answer_found}  gated={r.gated}  top_score={top}")
    times = ", ".join(f"{k} {v:.2f}s" for k, v in r.seconds.items())
    tokens = f"{r.input_tokens} in / {r.output_tokens} out"
    print(f"time: {times}  tokens: {tokens}  cost: ${r.cost_usd:.5f}")


if __name__ == "__main__":
    print_result(load_pipeline().ask(" ".join(sys.argv[1:])))
