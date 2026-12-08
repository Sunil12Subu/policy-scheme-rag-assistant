# Tamil Nadu Policy & Scheme Assistant

[![CI](https://github.com/Sunil12Subu/policy-scheme-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Sunil12Subu/policy-scheme-rag-assistant/actions/workflows/ci.yml)

Ask a question about a Tamil Nadu government scheme in plain English and get a short answer
taken only from the official 2026-27 department policy notes, with the document and page for
every fact. When the notes do not contain the answer, the assistant says so.

![Demo: a cited answer with a page link, then a refusal](docs/demo.gif)

- **Hybrid search** over 1,058 page-level chunks: BM25 + dense embeddings, fused with Reciprocal
  Rank Fusion, re-ranked by a cross-encoder.
- **Claude Haiku 5.5** answers through structured output, citing a source and an exact quote.
- **Every quote is checked in code** against the page it cites, including a rule that catches
  changed numbers.
- **Measured, not assumed:** each component and prompt change was kept only if the evaluation
  showed it helped (see [Results](#results) and the [ADRs](docs/adr)).

## Results

Development set of 41 questions written by the author: 30 answerable (10 using the documents'
wording, 10 paraphrased, 10 without scheme names), 10 not answerable from the documents, 1 with a
false premise. Prompt v3, Claude Haiku 5.5, measured on a laptop (Intel i5-1345U, CPU only).

| Metric | Result |
|---|---|
| Retrieval recall@5 (gold page in the 5 chunks sent to the model) | 0.93 (28/30) |
| Answered when the documents contain the answer | 30/30 |
| Refused when they do not | 10/10 |
| Citation quotes found on the cited page | 70/71 |
| Faithfulness (RAGAS, Claude Sonnet 5.5 as judge) | 0.965 |
| Context precision (RAGAS) | 0.84 |
| Search latency p95 (retrieval only) | 0.88 s |
| End-to-end latency, median / p95 | 2.9 s / 6.4 s |
| Cost per question (Haiku 5.5) | about $0.0005 |

Read these numbers with their limits:

- The questions were written by the person who built the system. A held-out set from an
  independent reviewer is in progress and will be reported here separately; expect lower scores.
- The RAGAS judge and the answering model are both Claude models, which can make the judge generous.
- One question is about 3 percentage points; differences of one question are noise.

Full run summaries and hand-written reviews of every failure are in [eval/results](eval/results):
prompt [v1 → v2](eval/results/dev-20261208-v1-vs-v2.md),
[v2 → v3](eval/results/dev-20261208-v2-vs-v3.md),
[RAGAS review](eval/results/ragas-dev-20261208-1509-review.md).

## How it works

```
 OFFLINE  (python -m policy_rag.ingest.build)
 manifest.yaml ──► download + SHA-256 check ──► parse page by page ──► chunk ──► index/chunks.jsonl
 (URLs, hashes)                                 (visible text only)   (1 page    + cached embeddings
                                                                       = 1 chunk)

 ONLINE  (POST /ask)
 question ──► BM25 top 20 ──┐
          └─► bge-base top 20 ─┴─► RRF ──► top 10 ──► MiniLM cross-encoder ──► top 5 chunks
                                                                                     │
          answer + page links ◄── quote checker ◄── Claude Haiku 5.5 (structured output)
                                  (each quote must be on its page)
```

| Step | What it does | Decision |
|---|---|---|
| Parse | Reads each PDF page's visible text only. These PDFs also store the previous page's text off-page, which a naive reader mixes in. | [ADR-002](docs/adr/002-page-level-chunking.md) |
| Chunk | One chunk per PDF page (median 103 words), so every citation is exactly one page. | [ADR-002](docs/adr/002-page-level-chunking.md) |
| Retrieve | BM25 finds scheme names and numbers; dense search finds questions in everyday words. Neither alone was enough. | [ADR-001](docs/adr/001-hybrid-retrieval.md) |
| Re-rank | A small cross-encoder matched a 13× larger one on recall@5 at 15× the speed on CPU. | [ADR-001](docs/adr/001-hybrid-retrieval.md) |
| Answer | Claude returns `answer_found`, the answer, and citations as a source number plus a word-for-word quote. | [ADR-003](docs/adr/003-checked-quote-citations.md) |
| Refuse | The model decides. A score threshold was tested and rejected: scores of answerable and unanswerable questions overlap. | [ADR-004](docs/adr/004-no-score-refusal-gate.md) |

## Quick start (Docker)

You need Docker Desktop and an Anthropic API key.

```bash
git clone https://github.com/Sunil12Subu/policy-scheme-rag-assistant.git
cd policy-scheme-rag-assistant
cp .env.example .env          # then put your key in ANTHROPIC_API_KEY
docker compose up --build
```

Open http://localhost:8501. The first start downloads the six policy notes from tn.gov.in,
checks their hashes, downloads the models and embeds the chunks; on a laptop this takes about
10 minutes. Later starts take seconds. The API with interactive docs is at http://localhost:8000/docs.

## Local development

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m policy_rag.ingest.build                   # PDFs -> index/chunks.jsonl
uv run uvicorn policy_rag.api.main:app --port 8000          # API
uv run --group ui streamlit run ui/app.py                   # chat UI
uv run pytest                                               # 57 tests, no API key or models needed
```

Evaluation (calls the Claude API):

```bash
uv run python eval/retrieval_recall.py rerank                       # retrieval only, free
uv run python eval/run_eval.py                                      # 41 questions, ~$0.02
uv run --group eval python eval/run_ragas.py eval/runs/<run>.jsonl  # Sonnet judge, ~$1-2
```

## Project structure

```
src/policy_rag/
  ingest/       parse.py, chunk.py, build.py      PDF -> page chunks
  retrieval/    bm25.py, dense.py, fusion.py, rerank.py
  generation/   schema.py, prompts.py, llm.py     prompt versions v1-v3, Claude + FakeLLM
  citations.py  quote checker
  pipeline.py   ask(question) -> answer, citations, timings, cost
  api/main.py   FastAPI: /ask, /health
ui/             Streamlit chat with page links
eval/           question set, recall, end-to-end eval, RAGAS, results and reviews
docs/adr/       architecture decision records
data/manifest.yaml   document URLs and SHA-256 hashes (PDFs are not committed)
```

## Known limitations

- **Snapshot in time.** Answers describe the 2026-27 policy notes, not today's position. The UI
  says so, and the prompt forbids claiming a scheme is open now.
- **False "not covered" claims.** The model sometimes says a detail is missing when a retrieved
  page has it (dev030 in the v3 review). Reduced in prompt v3, not removed.
- **Multi-part questions** can lose their second part when retrieval returns pages for only one part.
- **Page breaks** split lists and sentences across two chunks (ADR-002).
- **Not indexed:** 7 pages whose text is printed twice with an offset, and annexure pages that are
  images without text. The build log lists them.
- **Tables** sometimes extract with their columns interleaved; quotes from them can fail the checker.
- **English only.** Tamil versions of the notes are not included.

## Privacy and security

- The API key is read from `.env` at runtime, never stored in an image, and only the API container
  receives it. CI runs with no secrets.
- Questions may contain personal details (income, family situation). The API logs request
  metadata only: timings, tokens, cost, citation counts. Never the question or the answer.
- Containers run as a non-root user, ports are bound to localhost, and Streamlit telemetry is off.

## Data

The six English policy notes (2026-27) are published by the Government of Tamil Nadu at
[tn.gov.in](https://www.tn.gov.in). They are not stored in this repository;
[`data/manifest.yaml`](data/manifest.yaml) lists each URL and SHA-256 hash, and the build
downloads and verifies them. This project is not affiliated with the Government of Tamil Nadu;
check the official source before applying for any scheme.

## Roadmap

- Held-out evaluation on 25 questions from an independent reviewer.
- QLoRA fine-tune of Mistral-7B-Instruct for cited answers and refusals, compared with the base
  model and Claude Haiku on the same retrieved context.

## License

[MIT](LICENSE)
