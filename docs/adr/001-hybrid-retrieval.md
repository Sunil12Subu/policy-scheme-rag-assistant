# ADR-001: Hybrid retrieval with a small cross-encoder re-ranker

- **Status:** Accepted
- **Date:** 2026-12-07

## Context

The assistant answers questions over six Tamil Nadu department policy notes (2026-27, English),
split into 1,058 page-level chunks. Every answer must cite a document and page, so the right page
has to be among the chunks we send to the LLM. We send the top 5.

Two kinds of questions pull in different directions:

- Questions that use the documents' own words: scheme names, G.O. numbers, dates
  ("TN-TReDS", "as on 13.08.2026").
- Questions from citizens who don't know those words ("Can a small factory get cheaper
  electricity?" when the page says "Low Tension Power Tariff Subsidy").

The system must run on a laptop CPU (Intel i5-1345U, 16 GB RAM, no GPU).

## Options considered

1. BM25 keyword search only
2. Dense search only (`BAAI/bge-base-en-v1.5` + FAISS)
3. Hybrid: BM25 + dense, merged with Reciprocal Rank Fusion (RRF)
4. Hybrid + cross-encoder re-ranker (`BAAI/bge-reranker-base` or
   `cross-encoder/ms-marco-MiniLM-L-6-v2`)

## Evidence

31 answerable dev questions with gold pages (10 lookup, 10 paraphrased with scheme names,
10 without scheme names, 1 false premise). Hit = a gold page is in the top k.

| Setup | recall@1 | recall@5 | no-name @5 | search p95 |
|---|---|---|---|---|
| BM25 | 0.74 | 0.84 | 5/10 | <0.01 s |
| Dense | 0.52 | 0.90 | 9/10 | — |
| Hybrid (RRF, top 20 each) | 0.77 | 0.87 | 6/10 | — |
| Hybrid + bge-reranker, 20 candidates | 0.74 | 0.94 | 9/10 | 13.79 s |
| Hybrid + bge-reranker, 10 candidates | — | 0.94 | — | 7.31 s |
| Hybrid + MiniLM-L6, 20 candidates | — | 0.90 | — | 2.21 s |
| **Hybrid + MiniLM-L6, 10 candidates** | — | **0.94** | — | **0.88 s** |

What the numbers showed:

- BM25 was perfect on questions that reuse the documents' wording but found only 5 of 10
  questions without scheme names. Dense search fixed most of those but lost some exact-match
  questions. The two fail on different questions.
- Hybrid placed a correct page in the top 20 for all 31 questions (recall@20 = 1.00), so it is a
  good candidate generator. Ordering within those 20 was the remaining problem.
- The large re-ranker was too slow on a laptop CPU. The small one matched its recall@5 when given
  10 candidates instead of 20.

## Decision

BM25 top 20 + dense top 20 → RRF → top 10 → MiniLM-L6 cross-encoder → top 5 to the LLM.

Chunk embeddings are cached on disk (`index/embeddings-<hash>.npy`, keyed on model name and chunk
texts), which cut startup from ~330 s to ~15 s.

## Consequences

- Three models/indexes to load instead of one. Startup and Docker image size grow (PyTorch, ~600 MB
  of model files).
- Rank 1 is still wrong for about a quarter of questions, often because a department overview
  page mentions every scheme briefly. Acceptable because the LLM reads all 5 chunks.
- MiniLM-L6 returns unbounded scores (logits), not probabilities. The refusal threshold
  (ADR-004) must be calibrated on these scores, not on a fixed 0–1 scale.

## Limits of this evidence

- 31 questions written by the project author. One question = 3 percentage points, so differences
  of one question (0.90 vs 0.94) are within noise. The held-out set from an independent reviewer
  is the real test and is reported separately.
- Timings are from one laptop. On a GPU, bge-reranker-base would likely be the better default.

## Revisit when

- Held-out recall@5 is clearly below the dev-set figure.
- The corpus grows well beyond ~1,000 chunks (exact FAISS search and 20-candidate pools may need
  re-tuning).
- A GPU is available at serving time.
