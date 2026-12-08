import logging

from fastapi.testclient import TestClient

from policy_rag.api.main import SkipHealthChecks, create_app
from policy_rag.config import Settings
from policy_rag.generation.llm import FakeLLM, LLMError
from policy_rag.ingest.chunk import Chunk
from policy_rag.pipeline import Pipeline

STIPEND = Chunk("spi:p29", "spi_pn_2026_27", 29, "A monthly stipend of Rs.9,000 is provided.")
SETTINGS = Settings(_env_file=None, llm_model="fake")


class FakeSearch:
    def search(self, query, k=5):
        return [(STIPEND, 5.0)]


class BrokenLLM:
    def generate(self, system, user):
        raise LLMError("Claude API error: RateLimitError")


def client(llm=None) -> TestClient:
    pipeline = Pipeline(FakeSearch(), llm or FakeLLM())
    return TestClient(create_app(pipeline, SETTINGS))


def test_health():
    with client() as c:
        assert c.get("/health").json()["status"] == "ok"


def test_ask_returns_answer_with_verified_citation_and_sources():
    with client() as c:
        response = c.post("/ask", json={"question": "How much is the internship stipend?"})

    body = response.json()
    assert response.status_code == 200
    assert body["answer_found"]
    assert body["citations"][0] == {
        "doc_id": "spi_pn_2026_27",
        "page": 29,
        "quote": "A monthly stipend of Rs.9,000 is provided.",
        "verified": True,
    }
    assert body["sources"][0]["page"] == 29
    assert len(body["request_id"]) == 12


def test_too_short_question_is_rejected():
    with client() as c:
        assert c.post("/ask", json={"question": "hi"}).status_code == 422


def test_llm_failure_returns_502_without_internal_details():
    with client(BrokenLLM()) as c:
        response = c.post("/ask", json={"question": "How much is the stipend?"})

    assert response.status_code == 502
    assert "RateLimitError" not in response.text


def test_question_text_is_not_logged(caplog):
    question = "My family income is Rs.2 lakh, can I apply?"
    with caplog.at_level(logging.INFO, logger="policy_rag.api"), client() as c:
        c.post("/ask", json={"question": question})

    assert "request_id" in caplog.text
    assert "Rs.2 lakh" not in caplog.text


def test_health_checks_are_left_out_of_access_logs():
    def record(path):
        msg = f'127.0.0.1:5000 - "GET {path} HTTP/1.1" 200'
        return logging.LogRecord("uvicorn.access", logging.INFO, "", 0, msg, None, None)

    assert not SkipHealthChecks().filter(record("/health"))
    assert SkipHealthChecks().filter(record("/ask"))
