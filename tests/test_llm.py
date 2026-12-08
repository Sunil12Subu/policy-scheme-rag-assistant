from types import SimpleNamespace

import anthropic
import httpx
import pytest

from policy_rag.config import Settings
from policy_rag.generation.llm import ClaudeLLM, FakeLLM, LLMError, cost_usd, load_llm
from policy_rag.generation.schema import Answer

ANSWER = Answer(answer_found=True, answer="Rs.9,000 per month.", citations=[])


class StubClient:
    """Stands in for anthropic.Anthropic: returns a canned response, records the call."""

    def __init__(self, stop_reason="end_turn", broken_json=False):
        self.stop_reason = stop_reason
        self.broken_json = broken_json
        self.messages = self
        self.kwargs = None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        if self.broken_json:  # what the SDK raises when the JSON is cut off
            Answer.model_validate_json('{"answer_found": true, "answer": "Women and other')
        usage = SimpleNamespace(input_tokens=1500, output_tokens=200)
        return SimpleNamespace(stop_reason=self.stop_reason, usage=usage, parsed_output=ANSWER)


def test_cost_for_haiku():
    # 1,500 in x $0.10/M + 200 out x $0.50/M
    assert cost_usd("claude-haiku-5-5", 1500, 200) == pytest.approx(0.00025)


def test_claude_llm_returns_answer_tokens_and_cost():
    client = StubClient()
    result = ClaudeLLM(client, "claude-haiku-5-5").generate("system", "user")

    assert result.answer == ANSWER
    assert result.input_tokens == 1500
    assert result.cost_usd == pytest.approx(0.00025)
    assert client.kwargs["output_format"] is Answer


def test_refusal_becomes_not_found():
    result = ClaudeLLM(StubClient("refusal"), "claude-haiku-5-5").generate("s", "u")
    assert not result.answer.answer_found


def test_truncated_answer_raises():
    with pytest.raises(LLMError):
        ClaudeLLM(StubClient("max_tokens"), "claude-haiku-5-5").generate("s", "u")


def test_fake_llm_quotes_first_source():
    text = "A stipend of Rs.9,000 per month is paid: Rs.8,100 by GoI and Rs.900 by the industry."
    user = f"Sources:\n\n[Source 1] (spi_pn_2026_27, page 29)\n{text}\n\nQuestion: How much?"
    result = FakeLLM().generate("system", user)

    assert result.answer.citations[0].source == 1
    assert (
        result.answer.citations[0].quote
        == "A stipend of Rs.9,000 per month is paid: Rs.8,100 by GoI and"
    )


def test_load_llm_without_key_fails_clearly():
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        load_llm(Settings(_env_file=None, anthropic_api_key=None, llm_model="claude-haiku-5-5"))


def test_fake_model_needs_no_key():
    assert isinstance(load_llm(Settings(_env_file=None, llm_model="fake")), FakeLLM)


def test_cut_off_json_raises_llm_error():
    with pytest.raises(LLMError, match="not valid JSON"):
        ClaudeLLM(StubClient(broken_json=True), "claude-haiku-5-5").generate("s", "u")


class FailingClient(StubClient):
    def parse(self, **kwargs):
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        raise anthropic.APIConnectionError(request=request)


def test_api_errors_become_llm_error():
    with pytest.raises(LLMError, match="APIConnectionError"):
        ClaudeLLM(FailingClient(), "claude-haiku-5-5").generate("s", "u")
