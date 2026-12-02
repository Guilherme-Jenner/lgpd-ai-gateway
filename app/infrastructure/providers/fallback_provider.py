from collections.abc import AsyncIterator
from dataclasses import replace
import logging

from app.domain.models import ChatRequest, ChatResponse, StreamEnd
from app.domain.ports import LlmProviderPort
from .gemini_provider import ProviderError

_logger = logging.getLogger("lgpd_gateway.fallback")


def _preferred_provider_prefix(model: str) -> str | None:
    m = model.lower()
    if m.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if m.startswith("claude-"):
        return "anthropic"
    if m.startswith("gemini-"):
        return "gemini"
    return None


class FallbackLlmProvider:
    """Tries providers in order, prioritizing the matching vendor when an explicit model is requested."""

    def __init__(self, providers: list[tuple[str, LlmProviderPort]]) -> None:
        if not providers:
            raise ValueError("FallbackLlmProvider requires at least one provider")
        self._providers = providers

    def _ordered_providers(
        self, model: str
    ) -> list[tuple[str, LlmProviderPort]]:
        pref = _preferred_provider_prefix(model)
        if not pref:
            return self._providers
        preferred = [p for p in self._providers if p[0].startswith(pref)]
        others = [p for p in self._providers if not p[0].startswith(pref)]
        return preferred + others

    @staticmethod
    def _is_client_error(request: ChatRequest, exc: ProviderError) -> bool:
        """An invalid request for a model chosen by name must not switch vendors silently."""
        return exc.status_code in (400, 422) and bool(_preferred_provider_prefix(request.model))

    async def complete(self, request: ChatRequest) -> ChatResponse:
        errors: list[str] = []
        ordered = self._ordered_providers(request.model)
        for idx, (name, provider) in enumerate(ordered):
            leg_request = request if idx == 0 else replace(request, model="auto")
            try:
                return await provider.complete(leg_request)
            except ProviderError as exc:
                if idx == 0 and self._is_client_error(request, exc):
                    raise
                _logger.warning(
                    "provider_failed name=%s status=%s detail=%s",
                    name,
                    exc.status_code,
                    exc.detail,
                )
                errors.append(f"{name}: HTTP {exc.status_code}")
        raise ProviderError("fallback", 502, "; ".join(errors))

    async def stream(self, request: ChatRequest) -> AsyncIterator[str | StreamEnd]:
        errors: list[str] = []
        ordered = self._ordered_providers(request.model)
        for idx, (name, provider) in enumerate(ordered):
            leg_request = request if idx == 0 else replace(request, model="auto")
            emitted = False
            try:
                async for chunk in provider.stream(leg_request):
                    emitted = True
                    yield chunk
                return
            except ProviderError as exc:
                if emitted or (idx == 0 and self._is_client_error(request, exc)):
                    raise
                _logger.warning(
                    "stream_provider_failed name=%s status=%s detail=%s",
                    name,
                    exc.status_code,
                    exc.detail,
                )
                errors.append(f"{name}: HTTP {exc.status_code}")
        raise ProviderError("fallback", 502, "; ".join(errors))
