# ADR-004: Refusal decided by the model, not by a re-ranker score threshold

- **Status:** Accepted
- **Date:** 2026-12-08

## Context

When the policy notes do not contain an answer, the assistant must say so instead of guessing.
The plan (blueprint) was a two-step refusal: skip the LLM if the best re-ranker score is below a
threshold, otherwise let the model decide (`answer_found` in the answer schema).

A score gate is attractive: no API call, no cost, no chance of a made-up answer. But it only works
if answerable and unanswerable questions get clearly different scores. The re-ranker
(MiniLM-L6, ADR-001) returns unbounded scores, so the threshold had to be measured, not assumed.

## Evidence

Top re-ranker score per dev question (run `dev-20261208-1020`, prompt v2):

| Questions | Lowest | Highest |
|---|---|---|
| Answerable (30) | -10.49 | 8.66 |
| Unanswerable (10) | -8.67 | 5.72 |

The ranges overlap almost completely. Unanswerable questions about a scheme that the notes do
mention (deadlines, fees, district counts) retrieve pages on the right scheme and score high.
Some good questions score very low: "Can a small factory get cheaper electricity?" scores -10.49
and is answered correctly. Any threshold that refuses the unanswerable questions also refuses
good ones.

The model's own decision on the same run: refused 10/10 unanswerable, answered 30/30 answerable
(after relabelling dev038, see eval/results/dev-20261208-v1-vs-v2.md).

## Decision

- No score threshold. `Pipeline(min_score=None)` is the default; the code path stays, tested,
  for a future calibrated model.
- An empty retrieval result is still refused without calling the LLM.
- The model decides with `answer_found`, guided by prompt rules 3 and 4 (say what is missing;
  answer the covered part of a partly covered question).

## Consequences

- Every question costs one LLM call (about $0.0005 with Haiku 5.5).
- Refusal quality depends on the prompt and model. It is measured on every run
  (`refused_when_unanswerable`) and must not drop when prompts change.
- 10 unanswerable questions is still a small set. The held-out set adds more, written by someone
  who has not seen the system.

## Revisit when

- Refusal accuracy drops on the held-out set.
- A re-ranker with calibrated (0–1) scores is adopted.
