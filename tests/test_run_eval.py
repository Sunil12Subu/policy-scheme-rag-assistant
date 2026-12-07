import pytest
from run_eval import summarize  # eval/ is on the pytest path (pyproject.toml)


def row(qtype, found, citations, retrieved_gold=True, pages=(9,), score=1.0, cost=0.001):
    return {
        "type": qtype,
        "doc_id": "hud",
        "pages": list(pages),
        "answer_found": found,
        "citations": citations,
        "retrieved_gold": retrieved_gold,
        "top_score": score,
        "seconds": {"total": 2.0},
        "cost_usd": cost,
    }


def cite(page, verified=True):
    return {"doc_id": "hud", "page": page, "verified": verified}


def test_summary_metrics():
    rows = [
        row("lookup", True, [cite(9), cite(10, verified=False)]),
        row("no_name", True, [cite(9)], retrieved_gold=False),
        row("unanswerable", False, [], pages=(), score=-7.0),
        row("unanswerable", True, [cite(3)], pages=(), score=-2.0),
        {"type": "lookup", "error": "answer was not valid JSON"},
    ]
    s = summarize(rows)

    assert (s["questions"], s["errors"]) == (5, 1)
    assert s["retrieval_recall_at_5"] == 0.5
    assert s["answered_when_answerable"] == 1.0
    assert s["refused_when_unanswerable"] == 0.5
    assert s["citation_quote_verified"] == pytest.approx(3 / 4)
    assert s["citation_on_gold_page"] == pytest.approx(2 / 3)  # p9, p10, p9 vs gold p9
    assert s["top_scores_unanswerable"] == [-7.0, -2.0]
    assert s["cost_usd_total"] == pytest.approx(0.004)
