import asyncio
import json

import httpx

from app.domain.models import ChatMessage, ChatRequest
from app.infrastructure.providers.anthropic_provider import AnthropicLlmProvider
from app.infrastructure.providers.fallback_provider import FallbackLlmProvider
from app.infrastructure.providers.gemini_provider import GeminiLlmProvider
from app.infrastructure.providers.openai_provider import OpenAiLlmProvider
from lgpd_guard import BrPiiProtector


def test_light_ner_masks_and_restores_person_and_address_without_false_positives():
    protector = BrPiiProtector(enable_ner=True)
    text = (
        "Cliente: Maria da Silva mora na Rua das Flores, 120 e trabalha na "
        "Avenida Paulista para atender chamados. Hoje o tempo esta bom."
    )
    masked, mapping, detections = protector.mask_texts([text])

    assert "Maria da Silva" not in masked[0]
    assert "Rua das Flores, 120" not in masked[0]
    assert "Avenida Paulista" not in masked[0]
    assert "<PERSON_1>" in masked[0]
    assert "<ADDRESS_1>" in masked[0]
    assert "<ADDRESS_2>" in masked[0]
    assert "e trabalha na" in masked[0]
    assert "para atender chamados. Hoje o tempo esta bom." in masked[0]
    assert set(detections) == {"PERSON", "ADDRESS"}
    assert protector.restore(masked[0], mapping) == text


def test_openai_and_anthropic_providers_and_cross_provider_fallback():
    def gemini_429(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit")

    def openai_503(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="overloaded")

    def anthropic_ok(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content.decode("utf-8"))
        assert req.headers["x-api-key"] == "ant-key"
        assert payload["system"] == "Seja breve."
        return httpx.Response(
            200,
            json={"id": "msg_1", "content": [{"type": "text", "text": "Resposta Claude"}]},
        )

    gemini = GeminiLlmProvider("g-key", "gemini-3-flash-preview", transport=httpx.MockTransport(gemini_429))
    openai = OpenAiLlmProvider("o-key", "gpt-6-luna", transport=httpx.MockTransport(openai_503))
    anthropic = AnthropicLlmProvider("ant-key", "claude-haiku-5-5", transport=httpx.MockTransport(anthropic_ok))

    chain = FallbackLlmProvider([("gemini", gemini), ("openai", openai), ("anthropic", anthropic)])
    res = asyncio.run(
        chain.complete(
            ChatRequest(
                model="auto",
                messages=[
                    ChatMessage(role="system", content="Seja breve."),
                    ChatMessage(role="user", content="Oi"),
                ],
            )
        )
    )
    assert res.content == "Resposta Claude"
    assert res.provider == "anthropic:claude-haiku-5-5"


def test_openai_and_anthropic_streaming():
    def openai_sse(_req: httpx.Request) -> httpx.Response:
        body = (
            'data: {"choices":[{"delta":{"content":"Ola "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"OpenAI"}}]}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, text=body)

    def anthropic_sse(_req: httpx.Request) -> httpx.Response:
        body = (
            'data: {"type":"content_block_delta","delta":{"text":"Ola "}}\n\n'
            'data: {"type":"content_block_delta","delta":{"text":"Claude"}}\n\n'
        )
        return httpx.Response(200, text=body)

    async def collect(provider):
        return [
            chunk
            async for chunk in provider.stream(
                ChatRequest(model="auto", messages=[ChatMessage(role="user", content="Oi")])
            )
        ]

    o_chunks = asyncio.run(
        collect(OpenAiLlmProvider("o-key", transport=httpx.MockTransport(openai_sse)))
    )
    a_chunks = asyncio.run(
        collect(AnthropicLlmProvider("a-key", transport=httpx.MockTransport(anthropic_sse)))
    )

    assert o_chunks[:-1] == ["Ola ", "OpenAI"]
    assert a_chunks[:-1] == ["Ola ", "Claude"]
