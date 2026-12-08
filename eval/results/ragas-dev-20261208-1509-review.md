# RAGAS review: dev run 20261208-1509 (Haiku 5.5, prompt v2; judge Sonnet 5.5)

Score files: `ragas-dev-20261208-1509-claude-haiku-5-5-v2.json` and `dev-20261208-1509-claude-haiku-5-5-v2.json`.
30 answered, answerable questions were judged. The four lowest-faithfulness answers were checked
by hand against the retrieved pages.

| Question type | n | Faithfulness | Context precision |
|---|---|---|---|
| lookup | 10 | 1.00 | 0.98 |
| paraphrased | 10 | 0.96 | 0.81 |
| no scheme name | 10 | 0.96 | 0.73 |
| **all** | **30** | **0.97** | **0.84** |

The same run, without an LLM judge: recall@5 0.93, answered 30/30, refused 10/10, quotes verified
69/69, latency median 3.6 s / p95 6.7 s, cost $0.021 for 41 questions.

## The four lowest-faithfulness answers

| Question | Score | What is unsupported | Verdict |
|---|---|---|---|
| dev029 Thozhi hostel short stay | 0.71 | "The sources do not give … booking details." Page 23 says registration and admission are handled online through a dedicated portal. | **Real error**: a false claim that something is missing. |
| dev015 Breakfast scheme, Class VI | 0.80 | "It has since been expanded to Classes VI to VIII … a child entering Class VI is covered." Page 143 lists this among "recently proposed initiatives". | **Real error**: a proposal stated as done. The most harmful kind for a citizen. |
| dev016 Elderly parents' petition | 0.83 | "The sources do not say which officer receives a petition first." Page 51 ends mid-sentence: "District Social Welfare Officers have been notified as Conciliation…" (continues on p.52, not retrieved). | Partly a page-break effect (ADR-002); the model could have mentioned the conciliation officers. |
| dev027 Dropout, stipend | 0.86 | "The sources do not say whether it pays a stipend or is free." True for the retrieved pages; p.15 ("at no cost") was not retrieved. | Judge strictness: a correct statement about missing information counted as an unsupported claim. |

## Context precision

Lowest: dev019 and dev027 (0.00, gold page not retrieved, known retrieval misses), dev025 (0.25),
dev033 (0.37), dev020 (0.42). Questions without scheme names have the weakest ranking (0.73),
matching the rank-1 weakness in ADR-001.

## Limits of these numbers

- The judge (Sonnet) and the answering model (Haiku) are both Claude models. LLM judges can favour
  answers written in their own style, so the score may be generous.
- 30 questions written by the project author. The held-out set is the real test.
- RAGAS counts "the sources do not say X" sentences as claims. Some are wrong (dev029), some are
  right but cannot be "supported" by any passage (dev027).

## Candidate prompt changes (v3)

- Proposed or planned measures ("proposed", "will be", "to be launched") must be described as
  proposed, never as done.
- Before saying the sources do not cover something, check every source.
