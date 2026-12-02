import asyncio
import json

import httpx
import pytest

from app.domain.models import ChatMessage, ChatRequest
from app.infrastructure.providers.fallback_provider import FallbackLlmProvider
from app.infrastructure.providers.gemini_provider import GeminiLlmProvider, ProviderError


def test_gemini_provider_sends_key_in_header_and_parses_response():
    captured_payload: dict[str, object] = {}
    captured_url = ""
    captured_header_key = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_url, captured_header_key
        captured_url = str(request.url)
        captured_header_key = request.headers.get("x-goog-api-key", "")
        captured_payload.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Ola <CPF_1>, tudo certo!"}]}}
                ]
            },
        )

    provider = GeminiLlmProvider(
        api_key="fake-secret-key",
        model_name="gemini-3-flash-preview",
        transport=httpx.MockTransport(handler),
    )
    req = ChatRequest(
        model="auto",
        messages=[
            ChatMessage(role="system", content="Seja direto."),
            ChatMessage(role="user", content="Oi <CPF_1>"),
            ChatMessage(role="assistant", content="Oi!"),
            ChatMessage(role="user", content="Confirme <CPF_1>"),
        ],
    )

    res = asyncio.run(provider.complete(req))

    assert res.content == "Ola <CPF_1>, tudo certo!"
    assert res.model == "gemini-3-flash-preview"
    assert "fake-secret-key" not in captured_url
    assert captured_header_key == "fake-secret-key"
    assert captured_payload["systemInstruction"] == {"parts": [{"text": "Seja direto."}]}
    assert [c["role"] for c in captured_payload["contents"]] == ["user", "model", "user"]


def test_fallback_provider_switches_to_secondary_model_even_when_routed():
    secondary_urls: list[str] = []

    def rate_limited(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="quota exceeded")

    def healthy(request: httpx.Request) -> httpx.Response:
        secondary_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "ok do plano B"}]}}]},
        )

    primary = GeminiLlmProvider(
        api_key="fake-key",
        model_name="gemini-3-flash-preview",
        transport=httpx.MockTransport(rate_limited),
    )
    secondary = GeminiLlmProvider(
        api_key="fake-key",
        model_name="gemini-3.1-flash-lite",
        transport=httpx.MockTransport(healthy),
    )
    fallback = FallbackLlmProvider([("primary", primary), ("secondary", secondary)])

    # Simulate a request already routed to gemini-3-flash-preview by PromptRouter
    res = asyncio.run(
        fallback.complete(
            ChatRequest(
                model="gemini-3-flash-preview",
                messages=[ChatMessage(role="user", content="Oi")],
            )
        )
    )

    assert res.content == "ok do plano B"
    assert res.provider == "gemini:gemini-3.1-flash-lite"
    assert "gemini-3.1-flash-lite:generateContent" in secondary_urls[0]


def test_fallback_provider_raises_when_all_fail():
    def down(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    p1 = GeminiLlmProvider(
        api_key="fake-key",
        model_name="m1",
        transport=httpx.MockTransport(down),
    )
    fallback = FallbackLlmProvider([("p1", p1)])

    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(
            fallback.complete(
                ChatRequest(model="auto", messages=[ChatMessage(role="user", content="Oi")])
            )
        )
    assert exc_info.value.status_code == 502
