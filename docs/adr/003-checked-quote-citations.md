# ADR-003: Citations as checked quotes inside our own answer schema

- **Status:** Accepted
- **Date:** 2026-12-08

## Context

Answers must be machine-readable (answered or not, answer text, citations) so the API, the UI
and the evaluation can use them. Claude's structured output guarantees a JSON shape. The Claude
API also has a built-in Citations feature, but the structured-outputs documentation lists
Citations as incompatible (the API returns 400). We had to choose one.

## Decision

Use structured output with citations as fields in our own schema, and verify them in code.

- Claude sees the retrieved chunks as `[Source 1]` … `[Source 5]` and cites a **source number**
  plus a **short quote copied word for word**. Our code maps the source number back to
  `doc_id` and page, so the model cannot invent a page number. An out-of-range source number is
  marked unverified.
- `citations.py` checks each quote against its cited chunk:
  1. normalise case, whitespace, curly quotes and dashes;
  2. exact match, else fuzzy match (`rapidfuzz.partial_ratio` ≥ 95);
  3. every number in the quote must appear on the page.
- Quotes joined with "..." are split, and every part must be found.

## Why the number rule exists

A quote with a changed amount, "a monthly stipend of Rs.8,000" against a page that says
Rs.9,000, scores 96.6 on fuzzy matching, above the threshold. Without rule 3 it would pass.
A wrong rupee figure is the most harmful error this assistant can make.

## Results

| Run | Quotes found on the cited page |
|---|---|
| Dev, prompt v1 (41 questions) | 70/71 |
| Dev, prompt v2 (41 questions) | 69/69 |

## Consequences

- Citation accuracy is a real, repeatable number, computed without an LLM judge.
- The check proves a quote **exists** on the page, not that it **supports** the sentence it is
  attached to. That is measured separately (faithfulness, LLM-judged).
- We depend on the model following the quoting instruction. If it paraphrases, the citation is
  marked unverified rather than silently accepted.

## Revisit when

- The API allows Citations together with structured output, or we drop structured output.
