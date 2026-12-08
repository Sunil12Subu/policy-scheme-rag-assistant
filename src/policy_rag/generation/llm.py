"""Call Claude for a structured answer, or a fake LLM for tests and CI."""

import re
from dataclasses import dataclass

import anthropic
from pydantic import ValidationError

from policy_rag.config import Settings
from policy_rag.generation.schema import Answer, Citation

# USD per million tokens (input, output). Haiku price is for prompts up to 100k tokens.
# Source: platform.claude.com/docs/en/about-claude/pricing, checked 2026-12-07.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}


class LLMError(Exception):
    pass


@dataclass
class LLMResult:
    answer: Answer
    input_tokens: int
    output_tokens: int
    cost_usd: float


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


class ClaudeLLM:
    # Claude may think before answering, and thinking tokens count towards max_tokens.
    # 1024 cut off some answers mid-JSON; unused tokens cost nothing.
    def __init__(self, client, model: str, max_tokens: int = 4096):
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    def generate(self, system: str, user: str) -> LLMResult:
        try:
            response = self.client.messages.parse(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=Answer,
            )
        except ValidationError as e:
            # The SDK parses the JSON itself, so a cut-off answer fails here, not below.
            raise LLMError(f"answer was not valid JSON (cut off?): {e.errors()[0]['msg']}") from e
        except anthropic.APIError as e:
            # Raised after the SDK's own retries: rate limits, overload, network, bad key.
            raise LLMError(f"Claude API error: {type(e).__name__}") from e
        usage = response.usage
        cost = cost_usd(self.model, usage.input_tokens, usage.output_tokens)

        # A refusal may not match the schema, so we build the "not answered" result ourselves.
        if response.stop_reason == "refusal":
            answer = Answer(
                answer_found=False,
                answer="The assistant could not answer this question.",
                citations=[],
            )
        elif response.stop_reason == "max_tokens":
            raise LLMError(f"answer cut off at max_tokens={self.max_tokens}")
        else:
            answer = response.parsed_output

        return LLMResult(answer, usage.input_tokens, usage.output_tokens, cost)


class FakeLLM:
    """Quotes the first 12 words of Source 1. No network, no key, same every time."""

    def generate(self, system: str, user: str) -> LLMResult:
        # Not "first sentence": text like "Rs.9,000" would end it at "Rs."
        match = re.search(r"\[Source 1\][^\n]*\n(.+)", user)
        if not match:
            answer = Answer(answer_found=False, answer="No sources given.", citations=[])
        else:
            quote = " ".join(match.group(1).split()[:12])
            answer = Answer(
                answer_found=True, answer=quote, citations=[Citation(source=1, quote=quote)]
            )
        return LLMResult(answer, input_tokens=0, output_tokens=0, cost_usd=0.0)


def load_llm(settings: Settings):
    if settings.llm_model == "fake":
        return FakeLLM()
    if settings.anthropic_api_key is None:
        raise LLMError("ANTHROPIC_API_KEY is not set (see .env.example)")

    client = anthropic.Anthropic(
        api_key=settings.anthropic_api_key.get_secret_value(), max_retries=3, timeout=60
    )
    return ClaudeLLM(client, settings.llm_model)
