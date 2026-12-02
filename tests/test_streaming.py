import asyncio
from collections.abc import AsyncIterator
import json

from fastapi.testclient import TestClient
import httpx

from app.api.dependencies import get_chat_use_case
from app.application.chat_completion import ProcessChatCompletionUseCase
from app.domain.models import ChatMessage, ChatRequest, ChatResponse, StreamEnd
from app.infrastructure.pii.br_protector import BrPiiProtector
from app.infrastructure.pii.stream_restorer import PiiStreamRestorer
from app.infrastructure.providers.fallback_provider import FallbackLlmProvider
from app.infrastructure.providers.gemini_provider import GeminiLlmProvider
from app.main import app


def test_stream_restorer_handles_split_tags_and_math_lt():
    restorer = PiiStreamRestorer({"<CPF_1>": "529.982.247-25"})

    c1 = restorer.feed("5 < 10 e CPF: <CP")
    assert "<CPF_1>" not in c1
    assert c1 == "5 < 10 e CPF: "

    c2 = restorer.feed("F_")
    assert c2 == ""

    c3 = restorer.feed("1> confirmado")
    assert c3 == "529.982.247-25 confirmado"
    assert restorer.flush() == ""

    # Single chunk containing a math '<' followed by a complete '<CPF_1>' tag
    c4 = restorer.feed("Se 5 < 10, titular <CPF_1> ativo.")
    assert c4 == "Se 5 < 10, titular 529.982.247-25 ativo."


def test_stream_restorer_flushes_incomplete_tail_at_eof():
    restorer = PiiStreamRestorer({"<CPF_1>": "529.982.247-25"})
    assert restorer.feed("Fim <C") == "Fim "
    assert restorer.flush() == "<C"


def test_gemini_and_fallback_streaming_with_mock_sse():
    def rate_limited(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit")

    def sse_ok(_req: httpx.Request) -> httpx.Response:
        body = (
            'data: {"candidates":[{"content":{"parts":[{"text":"Ola <CP"}]}}]}\n\n'
            'data: {"candidates":[{"content":{"parts":[{"text":"F_1>!"}]}}]}\n\n'
        )
        return httpx.Response(200, text=body)

    p1 = GeminiLlmProvider("k", "gemini-3-flash-preview", transport=httpx.MockTransport(rate_limited))
    p2 = GeminiLlmProvider("k", "gemini-3.1-flash-lite", transport=httpx.MockTransport(sse_ok))
    fb = FallbackLlmProvider([("p1", p1), ("p2", p2)])

    async def collect():
        chunks = []
        async for ch in fb.stream(
            ChatRequest(model="gemini-3-flash-preview", messages=[ChatMessage(role="user", content="Oi")])
        ):
            chunks.append(ch)
        assert chunks.pop() == StreamEnd('gemini-3.1-flash-lite', 'gemini:gemini-3.1-flash-lite')
        return chunks

    assert asyncio.run(collect()) == ["Ola <CP", "F_1>!"]


class SplitTagStreamingProvider:
    async def complete(self, request: ChatRequest) -> ChatResponse:
        raise NotImplementedError

    async def stream(self, request: ChatRequest) -> AsyncIterator[str]:
        yield "Titular <CP"
        yield "F_1> "
        yield "aprovado."


def test_http_sse_streaming_endpoint_restores_split_pii():
    app.dependency_overrides[get_chat_use_case] = lambda: ProcessChatCompletionUseCase(
        pii=BrPiiProtector(),
        llm=SplitTagStreamingProvider(),
    )
    try:
        client = TestClient(app)
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": True,
                "messages": [{"role": "user", "content": "CPF 529.982.247-25"}],
            },
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]

        assert lines[-1] == "data: [DONE]"
        contents = []
        for ln in lines[:-1]:
            payload = json.loads(ln[6:])
            delta = payload["choices"][0]["delta"]
            if "content" in delta:
                contents.append(delta["content"])
        joined = "".join(contents)
        assert "<CPF_1>" not in joined
        assert joined == "Titular 529.982.247-25 aprovado."
    finally:
        app.dependency_overrides.clear()
