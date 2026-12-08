from policy_rag.generation.llm import FakeLLM
from policy_rag.ingest.chunk import Chunk
from policy_rag.pipeline import Pipeline

STIPEND = Chunk("spi:p29", "spi_pn_2026_27", 29, "A monthly stipend of Rs.9,000 is provided.")
HOSTEL = Chunk("swwe:p23", "swwe_pn_2026_27", 23, "Thozhi hostels offer short stays.")


class FakeSearch:
    def __init__(self, results):
        self.results = results

    def search(self, query, k=5):
        return self.results[:k]


class CountingLLM(FakeLLM):
    calls = 0

    def generate(self, system, user):
        self.calls += 1
        return super().generate(system, user)


def test_answer_is_cited_and_verified():
    pipeline = Pipeline(FakeSearch([(STIPEND, 7.5), (HOSTEL, 1.0)]), FakeLLM())
    result = pipeline.ask("How much is the internship stipend?")

    assert result.answer_found
    [citation] = result.citations
    assert citation.verified
    assert (citation.doc_id, citation.page) == ("spi_pn_2026_27", 29)
    assert set(result.seconds) == {"retrieval", "llm", "total"}


def test_low_score_is_refused_without_calling_the_llm():
    llm = CountingLLM()
    pipeline = Pipeline(FakeSearch([(HOSTEL, -4.0)]), llm, min_score=0.0)
    result = pipeline.ask("What is the CMCHIS cover amount?")

    assert result.gated
    assert not result.answer_found
    assert llm.calls == 0


def test_gate_off_by_default():
    llm = CountingLLM()
    Pipeline(FakeSearch([(HOSTEL, -4.0)]), llm).ask("anything")
    assert llm.calls == 1


def test_no_results_is_refused():
    result = Pipeline(FakeSearch([]), FakeLLM()).ask("anything")
    assert result.gated


class RecordingLLM(FakeLLM):
    system = None

    def generate(self, system, user):
        self.system = system
        return super().generate(system, user)


def test_prompt_version_is_used():
    llm = RecordingLLM()
    Pipeline(FakeSearch([(STIPEND, 1.0)]), llm, prompt_version="v1").ask("anything")
    assert "Never mention source numbers" not in llm.system

    Pipeline(FakeSearch([(STIPEND, 1.0)]), llm, prompt_version="v2").ask("anything")
    assert "Never mention source numbers" in llm.system

    Pipeline(FakeSearch([(STIPEND, 1.0)]), llm).ask("anything")  # default
    assert "Never present it as done" in llm.system
