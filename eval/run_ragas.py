"""LLM-judged metrics (RAGAS) for a finished eval run.

Judges the answers already saved by eval/run_eval.py, so these scores describe exactly
the same answers as the citation and refusal numbers. Claude Sonnet is the judge.

Run: uv run --group eval python eval/run_ragas.py eval/runs/<run>.jsonl --limit 3   (try first)
     uv run --group eval python eval/run_ragas.py eval/runs/<run>.jsonl
"""

import argparse
import asyncio
import json
import math
import statistics
from pathlib import Path

from policy_rag.config import Settings
from policy_rag.ingest.chunk import load_chunks

RESULTS_DIR = Path("eval/results")
ANSWERABLE = {"lookup", "paraphrased", "no_name"}
CONCURRENCY = 4  # parallel questions; keeps us under the API rate limit


def mean(values: list[float]) -> float | None:
    # RAGAS returns NaN when it cannot score an answer (e.g. no claims to check).
    scored = [v for v in values if not math.isnan(v)]
    return statistics.fmean(scored) if scored else None


def summarize(scores: list[dict]) -> dict:
    return {
        "questions_judged": len(scores),
        "faithfulness": mean([s["faithfulness"] for s in scores]),
        "context_precision": mean([s["context_precision"] for s in scores]),
        "not_scored": sum(math.isnan(s["faithfulness"]) for s in scores),
    }


def make_metrics(settings: Settings):
    # Imported here: ragas is only in the optional `eval` group, not in CI or Docker.
    from anthropic import AsyncAnthropic
    from ragas.cache import DiskCacheBackend
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextPrecision, Faithfulness

    client = AsyncAnthropic(api_key=settings.anthropic_api_key.get_secret_value())
    judge = llm_factory(
        settings.judge_model,
        provider="anthropic",
        client=client,
        cache=DiskCacheBackend(".cache/ragas"),  # re-running the same answers costs nothing
        max_tokens=4096,  # the judge may think first; thinking counts towards max_tokens
    )
    return Faithfulness(llm=judge), ContextPrecision(llm=judge)


async def judge_all(rows, texts, faithfulness, precision) -> list[dict]:
    limiter = asyncio.Semaphore(CONCURRENCY)

    async def judge(row):
        contexts = [texts[cid] for cid in row["retrieved"]]
        async with limiter:
            f = await faithfulness.ascore(
                user_input=row["question"],
                response=row["model_answer"],
                retrieved_contexts=contexts,
            )
            p = await precision.ascore(
                user_input=row["question"], reference=row["answer"], retrieved_contexts=contexts
            )
        print(f"{row['id']} faithfulness={f.value:.2f} context_precision={p.value:.2f}")
        return {
            "id": row["id"],
            "type": row["type"],
            "faithfulness": f.value,
            "context_precision": p.value,
        }

    return await asyncio.gather(*(judge(r) for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="a file from eval/runs/")
    parser.add_argument("--limit", type=int, help="judge only the first N questions")
    args = parser.parse_args()

    settings = Settings()
    texts = {c.chunk_id: c.text for c in load_chunks(settings.index_dir / "chunks.jsonl")}
    with args.run.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    # Faithfulness needs claims to check, so only answered, answerable questions.
    rows = [r for r in rows if r["type"] in ANSWERABLE and r.get("answer_found")]
    rows = rows[: args.limit] if args.limit else rows

    faithfulness, precision = make_metrics(settings)
    scores = asyncio.run(judge_all(rows, texts, faithfulness, precision))
    summary = {"run": args.run.stem, "judge": settings.judge_model, **summarize(scores)}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"ragas-{args.run.stem}{'-limit' if args.limit else ''}.json"
    out.write_text(json.dumps({"summary": summary, "scores": scores}, indent=2), "utf-8")

    print(json.dumps(summary, indent=2))
    worst = sorted(
        (s for s in scores if not math.isnan(s["faithfulness"])), key=lambda s: s["faithfulness"]
    )
    print("lowest faithfulness, read these answers:")
    for s in worst[:5]:
        print(f"  {s['id']} {s['faithfulness']:.2f}")


if __name__ == "__main__":
    main()
