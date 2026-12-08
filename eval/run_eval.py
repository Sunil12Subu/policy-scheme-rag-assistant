"""Run the dev questions through the full pipeline and report the numbers we publish.

Run: uv run python eval/run_eval.py                (real Claude calls, prompt from .env / v2)
     uv run python eval/run_eval.py --prompt v1    (repeat a run with an older prompt)
     uv run python eval/run_eval.py --fake         (FakeLLM, free, checks the plumbing)
"""

import argparse
import json
import statistics
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from policy_rag.config import Settings
from policy_rag.generation.llm import LLMError
from policy_rag.pipeline import load_pipeline

QUESTIONS = Path("eval/questions_dev.jsonl")
RUNS_DIR = Path("eval/runs")  # full per-question output, gitignored
RESULTS_DIR = Path("eval/results")  # summaries, committed

ANSWERABLE = {"lookup", "paraphrased", "no_name"}


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def p95(values: list[float]) -> float:
    values = sorted(values)
    return values[int(0.95 * (len(values) - 1))]


def summarize(all_rows: list[dict]) -> dict:
    # Questions that crashed are left out of the metrics but reported under "errors".
    rows = [r for r in all_rows if "error" not in r]
    answerable = [r for r in rows if r["type"] in ANSWERABLE]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    citations = [c for r in rows for c in r["citations"]]
    gold_hits = [
        (c["doc_id"], c["page"]) in {(r["doc_id"], p) for p in r["pages"]}
        for r in answerable
        for c in r["citations"]
    ]
    totals = [r["seconds"]["total"] for r in rows]

    return {
        "questions": len(all_rows),
        "errors": len(all_rows) - len(rows),
        "retrieval_recall_at_5": sum(r["retrieved_gold"] for r in answerable) / len(answerable),
        "answered_when_answerable": sum(r["answer_found"] for r in answerable) / len(answerable),
        "refused_when_unanswerable": (
            sum(not r["answer_found"] for r in unanswerable) / len(unanswerable)
            if unanswerable
            else None
        ),
        "citations": len(citations),
        "citation_quote_verified": (
            sum(c["verified"] for c in citations) / len(citations) if citations else None
        ),
        "citation_on_gold_page": sum(gold_hits) / len(gold_hits) if gold_hits else None,
        "latency_median_s": statistics.median(totals),
        "latency_p95_s": p95(totals),
        "cost_usd_total": sum(r["cost_usd"] for r in rows),
        "cost_usd_per_question": sum(r["cost_usd"] for r in rows) / len(rows),
        # For calibrating the refusal gate: compare these two lists.
        "top_scores_answerable": sorted(round(r["top_score"], 2) for r in answerable),
        "top_scores_unanswerable": sorted(round(r["top_score"], 2) for r in unanswerable),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fake", action="store_true", help="use FakeLLM (no API calls)")
    parser.add_argument("--prompt", help="prompt version, e.g. v1 (default: from settings)")
    args = parser.parse_args()

    settings = Settings()
    if args.fake:
        settings.llm_model = "fake"
    if args.prompt:
        settings.prompt_version = args.prompt
    pipeline = load_pipeline(settings)

    rows = []
    for q in load_questions(QUESTIONS):
        try:
            result = pipeline.ask(q["question"])
        except LLMError as e:
            print(f"{q['id']} ERROR {e}")
            rows.append({**q, "error": str(e)})
            continue
        gold = {(q["doc_id"], p) for p in q["pages"]}
        rows.append(
            {
                **q,
                "answer_found": result.answer_found,
                "model_answer": result.answer,
                "citations": [asdict(c) for c in result.citations],
                "retrieved": [c.chunk_id for c in result.chunks],  # RAGAS reads these
                "retrieved_gold": any((c.doc_id, c.page) in gold for c in result.chunks),
                "top_score": result.top_score,
                "seconds": result.seconds,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "cost_usd": result.cost_usd,
            }
        )
        bad = sum(not c.verified for c in result.citations)
        found = str(result.answer_found)
        print(f"{q['id']} found={found:<5} bad_quotes={bad} {result.seconds['total']:.1f}s")

    summary = summarize(rows)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    label = f"{settings.llm_model}-{settings.prompt_version}"
    summary.update({"run": stamp, "llm": settings.llm_model, "prompt": settings.prompt_version})

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RUNS_DIR / f"dev-{stamp}-{label}.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (RESULTS_DIR / f"dev-{stamp}-{label}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print()
    for key, value in summary.items():
        print(f"{key:<28} {value:.3f}" if isinstance(value, float) else f"{key:<28} {value}")


if __name__ == "__main__":
    main()
