import asyncio
import math
from types import SimpleNamespace

from run_ragas import judge_all, summarize  # eval/ is on the pytest path


class FakeMetric:
    """Stands in for a RAGAS metric: records what it was given, returns a fixed score."""

    def __init__(self, value):
        self.value = value
        self.calls = []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(value=self.value)


def test_judge_all_sends_question_answer_and_retrieved_texts():
    row = {
        "id": "dev012",
        "type": "paraphrased",
        "question": "How much is the internship stipend?",
        "model_answer": "Rs.9,000 per month.",
        "answer": "Rs.9,000 per month: Rs.8,100 from GoI and Rs.900 from industry.",
        "retrieved": ["spi_pn_2026_27:p29"],
    }
    texts = {"spi_pn_2026_27:p29": "A monthly stipend of Rs.9,000 is provided."}
    faithfulness, precision = FakeMetric(1.0), FakeMetric(0.5)

    [score] = asyncio.run(judge_all([row], texts, faithfulness, precision))

    assert score == {
        "id": "dev012",
        "type": "paraphrased",
        "faithfulness": 1.0,
        "context_precision": 0.5,
    }
    assert faithfulness.calls[0]["retrieved_contexts"] == [texts["spi_pn_2026_27:p29"]]
    assert precision.calls[0]["reference"] == row["answer"]


def test_summary_ignores_unscored_answers():
    scores = [
        {"faithfulness": 1.0, "context_precision": 1.0},
        {"faithfulness": 0.5, "context_precision": 0.0},
        {"faithfulness": math.nan, "context_precision": 1.0},
    ]
    s = summarize(scores)

    assert s["faithfulness"] == 0.75
    assert s["not_scored"] == 1
