"""Cost of a call in USD. Prices per 1M tokens, checked on 2026-11-29 in the official pages:

https://ai.google.dev/gemini-api/docs/pricing, https://developers.openai.com/api/docs/pricing
and https://platform.claude.com/docs/en/about-claude/pricing. Override with MODEL_PRICES_JSON.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from app.domain.models import ChatMessage, Usage


@dataclass(frozen=True, slots=True)
class Price:
    input_usd: float
    output_usd: float
    # Some providers charge the whole request more above a prompt size
    long_from_tokens: int | None = None
    long_input_usd: float = 0.0
    long_output_usd: float = 0.0


DEFAULT_PRICES: dict[str, Price] = {
    "gemini-3-flash-preview": Price(0.50, 3.00),
    "gemini-3.1-flash-lite": Price(0.25, 1.50),
    "gemini-embedding-001": Price(0.15, 0.0),
    "gpt-6-luna": Price(0.10, 0.50, 272_000, 0.20, 0.75),
    "claude-haiku-5-5": Price(0.10, 0.50, 100_000, 0.50, 2.50),
}
# Unknown model: assume an expensive one, so a missing price never hides spending.
UNKNOWN_PRICE = Price(15.0, 75.0)


class PriceTable:
    def __init__(self, overrides: Mapping[str, Price] | None = None) -> None:
        self._prices = {**DEFAULT_PRICES, **(overrides or {})}

    def cost(self, model: str, usage: Usage) -> float:
        price = self._prices.get(model, UNKNOWN_PRICE)
        rate_in, rate_out = price.input_usd, price.output_usd
        if price.long_from_tokens is not None and usage.prompt_tokens > price.long_from_tokens:
            rate_in, rate_out = price.long_input_usd, price.long_output_usd
        return (usage.prompt_tokens * rate_in + usage.completion_tokens * rate_out) / 1_000_000


def estimate_tokens(text: str) -> int:
    """Rough and on the high side for Portuguese (about 3 characters per token)."""
    return len(text) // 3 + 1


def estimate_prompt_tokens(messages: list[ChatMessage]) -> int:
    total = 0
    for m in messages:
        total += estimate_tokens(m.content or "") + 4
        for tc in m.tool_calls:
            total += estimate_tokens(tc.name) + estimate_tokens(tc.arguments) + 4
    return total
