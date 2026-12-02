import re

from app.domain.models import ChatRequest, RouteDecision

_COMPLEX_HINT = re.compile(
    r"\b(analis[ae]|arquitet|refator|explique em detalhes|sql|c[oó]digo|compare|benchmark)\b",
    re.IGNORECASE,
)


class PromptRouter:
    """Routes short/simple prompts to a fast cheap model and complex ones to a strong model."""

    def __init__(
        self,
        fast_model: str = "gemini-3.1-flash-lite",
        strong_model: str = "gemini-3-flash-preview",
        short_char_limit: int = 300,
    ) -> None:
        self._fast_model = fast_model
        self._strong_model = strong_model
        self._short_char_limit = short_char_limit

    def route(self, request: ChatRequest, has_pii: bool = False) -> RouteDecision:
        total_chars = sum(len(m.content or "") for m in request.messages)
        joined = " ".join(m.content or "" for m in request.messages)
        single_turn = len(request.messages) == 1
        cacheable = (
            single_turn
            and not has_pii
            and not request.tools
            and request.response_format is None
        )

        if request.model not in ("auto", ""):
            return RouteDecision(
                tier="custom",
                model=request.model,
                cacheable=cacheable,
            )

        is_simple = (
            single_turn
            and total_chars <= self._short_char_limit
            and not _COMPLEX_HINT.search(joined)
        )
        if is_simple:
            return RouteDecision(
                tier="fast",
                model=self._fast_model,
                cacheable=cacheable,
            )

        return RouteDecision(
            tier="strong",
            model=self._strong_model,
            cacheable=cacheable,
        )
