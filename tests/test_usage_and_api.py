import asyncio
from collections import Counter
import json
import re

from fastapi.testclient import TestClient
import httpx
import pytest

from app.api.dependencies import Storage, get_chat_use_case, get_storage
from app.application.chat_completion import ProcessChatCompletionUseCase
from app.application.pricing import UNKNOWN_PRICE, Price, PriceTable
from app.domain.models import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    StreamEnd,
    StreamText,
    Usage,
)
from app.infrastructure.audit.hmac_logger import HmacAuditLogger
from app.infrastructure.audit.metrics import METRICS
from app.infrastructure.audit.trace_store import InMemoryTraceStore
from app.infrastructure.pii.br_protector import BrPiiProtector
from app.infrastructure.postgres.embeddings import GeminiEmbeddingAdapter, HashEmbeddingAdapter
from app.infrastructure.postgres.pgvector_cache import InMemorySemanticCache, same_question
from app.infrastructure.postgres.quota_repo import InMemoryQuotaRepository
from app.infrastructure.providers.anthropic_provider import AnthropicLlmProvider
from app.infrastructure.providers.gemini_provider import GeminiLlmProvider, ProviderError
from app.infrastructure.providers.openai_provider import OpenAiLlmProvider
from app.main import app

ASK = [ChatMessage(role="user", content="Oi, tudo bem?")]


class FakeLlm:
    def __init__(self, usage=Usage(1000, 2000), fail_after=None):
        self.usage, self.fail_after, self.seen = usage, fail_after, None

    async def complete(self, request):
        self.seen = request
        if self.fail_after is not None:
            raise ProviderError("fake", 503, "down")
        return ChatResponse("id", "gemini-3.1-flash-lite", "ok", "gemini:x", usage=self.usage)

    async def stream(self, request):
        self.seen = request
        for i, part in enumerate(("a", "b", "c")):
            if self.fail_after == i:
                raise ProviderError("fake", 503, "down")
            yield part
        yield StreamEnd("claude-haiku-5-5", "anthropic:claude-haiku-5-5", self.usage, "length")


def build(llm, **extra):
    quota = InMemoryQuotaRepository(daily_limit_usd=1.0, global_daily_limit_usd=5.0)
    return ProcessChatCompletionUseCase(pii=BrPiiProtector(), llm=llm, quota=quota, **extra), quota


def spent(quota, tenant="default"):
    return sum(quota.spent(tenant).values())


async def collect(stream):
    return [item async for item in stream]


# --- cost and quota


def test_price_table_tiers_overrides_and_unknown_models():
    table = PriceTable({"mine": Price(1.0, 2.0)})
    assert table.cost("mine", Usage(1_000_000, 500_000)) == pytest.approx(2.0)
    assert table.cost("claude-haiku-5-5", Usage(100_000, 0)) == pytest.approx(0.01)
    assert table.cost("claude-haiku-5-5", Usage(200_000, 0)) == pytest.approx(0.10)
    assert table.cost("???", Usage(1_000_000, 0)) == UNKNOWN_PRICE.input_usd


def test_quota_is_settled_with_the_real_tokens_of_the_model_that_answered():
    use_case, quota = build(FakeLlm())
    result = asyncio.run(use_case.execute(ChatRequest("auto", ASK)))
    assert result.usage == Usage(1000, 2000)
    expected = (1000 * 0.25 + 2000 * 1.50) / 1e6
    assert spent(quota) == pytest.approx(expected)
    assert spent(quota, "__global__") == pytest.approx(expected)


def test_failed_call_gives_the_reservation_back():
    use_case, quota = build(FakeLlm(fail_after=0))
    with pytest.raises(ProviderError):
        asyncio.run(use_case.execute(ChatRequest("auto", ASK)))
    with pytest.raises(ProviderError):
        asyncio.run(collect(use_case.execute_stream(ChatRequest("auto", ASK))))
    assert spent(quota) == 0.0


def test_stream_settles_and_traces_the_provider_that_answered():
    traces = InMemoryTraceStore()
    use_case, quota = build(FakeLlm(), traces=traces)
    items = asyncio.run(collect(use_case.execute_stream(ChatRequest("auto", ASK))))
    assert "".join(i.text for i in items if isinstance(i, StreamText)) == "abc"
    assert items[-1].usage == Usage(1000, 2000) and items[-1].finish_reason == "length"
    assert spent(quota) == pytest.approx((1000 * 0.10 + 2000 * 0.50) / 1e6)
    assert traces.list_recent()[0].provider == "anthropic:claude-haiku-5-5"


@pytest.mark.parametrize("disconnect", [True, False])
def test_interrupted_stream_still_charges_what_was_generated(disconnect):
    use_case, quota = build(FakeLlm(fail_after=None if disconnect else 2))

    async def run():
        stream = use_case.execute_stream(ChatRequest("auto", ASK))
        if disconnect:
            await anext(stream)
            await stream.aclose()
        else:
            with pytest.raises(ProviderError):
                await collect(stream)

    before = _outcomes()
    asyncio.run(run())
    assert 0 < spent(quota) < 0.0001  # estimate for the text received, not the reservation
    # A client that leaves is not a provider failure in /metrics
    expected = "client_disconnect" if disconnect else "provider_error"
    assert _outcomes() - before == Counter({expected: 1})


def _outcomes() -> Counter:
    found = re.findall(r'requests_total\{outcome="(\w+)"\} (\d+)', METRICS.render_prometheus())
    return Counter({name: int(count) for name, count in found})


def test_concurrent_reservations_cannot_exceed_the_cap():
    from app.domain.models import QuotaExceededError

    quota = InMemoryQuotaRepository(daily_limit_usd=0.01)
    first = quota.reserve("t", 0.006)
    with pytest.raises(QuotaExceededError):
        quota.reserve("t", 0.006)
    quota.settle(first, 0.001)
    quota.reserve("t", 0.006)
    with pytest.raises(QuotaExceededError):
        InMemoryQuotaRepository(daily_limit_usd=0.01).reserve("t", 0.02)


def test_output_tokens_are_capped():
    llm = FakeLlm()
    use_case, _ = build(llm, max_output_tokens=100)
    asyncio.run(use_case.execute(ChatRequest("auto", ASK, max_tokens=9999)))
    assert llm.seen.max_tokens == 100
    asyncio.run(use_case.execute(ChatRequest("auto", ASK, max_tokens=7)))
    assert llm.seen.max_tokens == 7


# --- cache


def test_cache_entries_expire_and_can_be_cleared_per_tenant():
    now = [0.0]
    cache = InMemorySemanticCache(HashEmbeddingAdapter(), ttl_seconds=10, clock=lambda: now[0])

    async def run():
        await cache.store("a", "qual o horario", "m", "8h")
        await cache.store("b", "qual o horario", "m", "9h")
        assert await cache.lookup("a", "qual o horario", "m") == "8h"
        assert await cache.clear("a") == 1
        assert await cache.lookup("a", "qual o horario", "m") is None
        now[0] = 11
        assert await cache.lookup("b", "qual o horario", "m") is None

    asyncio.run(run())


def test_similar_questions_with_other_numbers_or_negation_do_not_share_answers():
    assert same_question("Qual o prazo?", "qual o prazo")
    assert not same_question("status do pedido 123", "status do pedido 124")
    assert not same_question("posso cancelar?", "não posso cancelar?")


def test_failed_embedding_skips_the_cache_instead_of_mixing_vector_spaces():
    embedder = GeminiEmbeddingAdapter(
        "k", transport=httpx.MockTransport(lambda _r: httpx.Response(500))
    )
    cache = InMemorySemanticCache(embedder)
    use_case, _ = build(FakeLlm(), cache=cache)
    assert asyncio.run(use_case.execute(ChatRequest("auto", ASK))).content == "ok"
    assert cache._entries == []


def test_truncated_answers_and_other_settings_are_not_reused():
    cache = InMemorySemanticCache(HashEmbeddingAdapter())
    use_case, _ = build(FakeLlm(), cache=cache)
    asyncio.run(collect(use_case.execute_stream(ChatRequest("auto", ASK))))  # finish "length"
    assert cache._entries == []
    asyncio.run(use_case.execute(ChatRequest("auto", ASK)))
    assert asyncio.run(use_case.execute(ChatRequest("auto", ASK))).cached
    assert not asyncio.run(use_case.execute(ChatRequest("auto", ASK, temperature=0.9))).cached


# --- audit


def test_audit_hash_ignores_format_and_is_separate_per_tenant():
    audit = HmacAuditLogger("s")
    audit.record_masked("a", {"<CPF_1>": "529.982.247-25"})
    assert [e.rule for e in audit.search("a", "52998224725", 10)] == ["CPF"]
    assert audit.search("b", "52998224725", 10) == []
    assert audit.hash_value("a", "1") != audit.hash_value("b", "1")


def test_unwritable_audit_blocks_the_call():
    class Broken(HmacAuditLogger):
        def _save(self, batch):
            raise RuntimeError("disk full")

    llm = FakeLlm()
    use_case, _ = build(llm, audit=Broken("s"))
    request = ChatRequest("auto", [ChatMessage("user", "CPF 529.982.247-25")])
    with pytest.raises(RuntimeError):
        asyncio.run(use_case.execute(request))
    assert llm.seen is None


# --- HTTP API


@pytest.fixture
def client():
    use_case, quota = build(FakeLlm(), audit=HmacAuditLogger("s"))
    storage = Storage(cache=InMemorySemanticCache(HashEmbeddingAdapter()), quota=quota, audit=use_case._audit)
    app.dependency_overrides[get_chat_use_case] = lambda: use_case
    app.dependency_overrides[get_storage] = lambda: storage
    yield TestClient(app, headers={"Authorization": "Bearer t1"})
    app.dependency_overrides.clear()


def ask(client, **extra):
    body = {"messages": [{"role": "user", "content": "CPF 529.982.247-25"}], **extra}
    return client.post("/v1/chat/completions", json=body)


def test_response_has_openai_usage_and_own_tenant_endpoints(client):
    data = ask(client, temperature=0.2).json()
    assert data["usage"] == {"prompt_tokens": 1000, "completion_tokens": 2000, "total_tokens": 3000}
    assert data["created"] > 0
    assert [e["rule"] for e in client.get("/v1/audit").json()] == ["CPF"]
    found = client.post("/v1/audit/search", json={"value": "529 982 247 25"}).json()
    assert len(found) == 1 and "529" not in found[0]["pii_hash"][:3] + json.dumps(found[0]["rule"])
    assert sum(client.get("/v1/usage").json().values()) > 0
    other = {"Authorization": "Bearer t2"}
    assert client.get("/v1/audit", headers=other).json() == []
    assert client.get("/v1/usage", headers=other).json() == {}
    assert client.delete("/v1/cache").json() == {"deleted": 0}


def test_stream_usage_chunk_only_when_asked(client):
    def lines(**extra):
        text = ask(client, stream=True, **extra).text
        return [json.loads(x[6:]) for x in text.split("\n\n") if x.startswith("data: {")]

    plain = lines()
    assert all(c["choices"] for c in plain)
    assert plain[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "role" not in plain[1]["choices"][0]["delta"]
    assert plain[-1]["choices"][0]["finish_reason"] == "length"
    assert len({c["id"] for c in plain}) == 1
    assert lines(stream_options={"include_usage": True})[-1]["usage"]["total_tokens"] == 3000


def test_stream_failure_midway_is_reported_not_disguised_as_complete():
    use_case, _ = build(FakeLlm(fail_after=2))
    app.dependency_overrides[get_chat_use_case] = lambda: use_case
    try:
        text = ask(TestClient(app), stream=True).text
    finally:
        app.dependency_overrides.clear()
    assert '"error"' in text and "[DONE]" not in text


@pytest.mark.parametrize(
    "extra",
    [
        {"tools": [{"type": "function"}]},
        {"functions": [{"name": "f"}]},
        {"n": 2},
        {"response_format": {"type": "xml"}},
        {"temperature": 3},
        {"max_tokens": 0},
        {"stop": ["a"] * 5},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
    ],
)
def test_unsupported_options_are_refused_not_ignored(client, extra):
    assert ask(client, **extra).status_code == 422


def test_text_parts_and_developer_role_are_accepted(client):
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    messages = [{"role": "developer", "content": "breve"}, {"role": "user", "content": parts}]
    assert ask(client, messages=messages).status_code == 200


# --- providers


def test_providers_forward_options_and_read_usage():
    request = ChatRequest("auto", ASK, temperature=1.5, top_p=0.9, max_tokens=50, stop=("X",))
    sent: list[dict] = []

    def run(provider_class, body, **kwargs):
        def handler(req):
            sent.append(json.loads(req.content))
            return httpx.Response(200, json=body)

        provider = provider_class("k", transport=httpx.MockTransport(handler), **kwargs)
        return asyncio.run(provider.complete(request))

    gemini = run(GeminiLlmProvider, {
        "candidates": [{"content": {"parts": [{"text": "x"}]}, "finishReason": "MAX_TOKENS"}],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 4, "thoughtsTokenCount": 5},
    })
    assert (gemini.usage, gemini.finish_reason) == (Usage(3, 9), "length")
    assert sent[-1]["generationConfig"] == {
        "temperature": 1.5, "topP": 0.9, "maxOutputTokens": 50, "stopSequences": ["X"],
    }

    reply = {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
    assert run(OpenAiLlmProvider, reply).usage == Usage(1, 2)
    assert sent[-1]["max_completion_tokens"] == 50 and "max_tokens" not in sent[-1]
    run(OpenAiLlmProvider, reply, base_url="https://api.groq.test/v1")
    assert sent[-1]["max_tokens"] == 50 and "max_completion_tokens" not in sent[-1]

    claude = run(AnthropicLlmProvider, {
        "content": [{"type": "text", "text": "x"}], "stop_reason": "max_tokens",
        "usage": {"input_tokens": 7, "output_tokens": 8},
    })
    assert (claude.usage, claude.finish_reason) == (Usage(7, 8), "length")
    assert sent[-1]["temperature"] == 1.0 and sent[-1]["stop_sequences"] == ["X"]


def test_anthropic_stream_reads_usage_and_error_events():
    ok = (
        'data: {"type":"message_start","message":{"usage":{"input_tokens":9}}}\n\n'
        'data: {"type":"content_block_delta","delta":{"text":"oi"}}\n\n'
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}\n\n'
    )

    def provider(body):
        return AnthropicLlmProvider(
            "k", transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=body))
        )

    items = asyncio.run(collect(provider(ok).stream(ChatRequest("auto", ASK))))
    assert items == ["oi", StreamEnd("claude-haiku-5-5", "anthropic:claude-haiku-5-5", Usage(9, 4))]
    with pytest.raises(ProviderError):
        error = 'data: {"type":"error","error":{"type":"overloaded_error"}}\n\n'
        asyncio.run(collect(provider(error).stream(ChatRequest("auto", ASK))))


def test_claude_that_refuses_temperature_is_retried_without_it(monkeypatch):
    monkeypatch.setattr(AnthropicLlmProvider, "_no_sampling_models", set())
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        if "temperature" in bodies[-1]:
            return httpx.Response(400, text="`temperature` is deprecated for this model.")
        if bodies[-1]["stream"]:
            chunk = 'data: {"type":"content_block_delta","delta":{"text":"oi"}}'
            return httpx.Response(200, text=chunk)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "oi"}]})

    provider = AnthropicLlmProvider("k", transport=httpx.MockTransport(handler))
    request = ChatRequest("auto", ASK, temperature=0.2)
    assert asyncio.run(collect(provider.stream(request)))[0] == "oi"
    assert asyncio.run(provider.complete(request)).content == "oi"
    assert ["temperature" in b for b in bodies] == [True, False, False]


def test_invalid_request_for_a_named_model_does_not_switch_vendor():
    from app.infrastructure.providers.fallback_provider import FallbackLlmProvider

    bad = AnthropicLlmProvider(
        "k", transport=httpx.MockTransport(lambda _r: httpx.Response(400, text="bad"))
    )
    chain = FallbackLlmProvider([("gemini", FakeLlm()), ("anthropic", bad)])
    use_case, _ = build(chain)
    app.dependency_overrides[get_chat_use_case] = lambda: use_case
    try:
        client = TestClient(app)
        for stream in (False, True):
            assert ask(client, model="claude-haiku-5-5", stream=stream).status_code == 400
        assert ask(client).status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_response_format_json_restores_pii_safely():
    class JsonEchoLlm:
        async def complete(self, request: ChatRequest) -> ChatResponse:
            return ChatResponse(
                id="gw-json",
                model="m1",
                content='{"nome": "<PERSON_1>"}',
                provider="stub",
                usage=Usage(10, 5),
            )

        async def stream(self, request: ChatRequest):
            yield '{"nome": "<PER'
            yield 'SON_1>"}'
            yield StreamEnd("m1", "stub", Usage(10, 5))

    use_case, _ = build(JsonEchoLlm())
    use_case._pii = BrPiiProtector(enable_ner=True)
    app.dependency_overrides[get_chat_use_case] = lambda: use_case
    try:
        client = TestClient(app)
        payload = {
            "model": "auto",
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "Cliente: Maria\nda Silva"}],
        }
        r = client.post("/v1/chat/completions", json=payload)
        assert r.status_code == 200
        assert json.loads(r.json()["choices"][0]["message"]["content"]) == {
            "nome": "Maria\nda Silva"
        }

        s = client.post("/v1/chat/completions", json={**payload, "stream": True})
        assert s.status_code == 200
        chunks = [
            json.loads(line[6:])
            for line in s.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        streamed_json = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert json.loads(streamed_json) == {"nome": "Maria\nda Silva"}
    finally:
        app.dependency_overrides.clear()


def test_tools_mask_and_restore_arguments_across_providers():
    from app.domain.models import ToolCall

    class ToolLlm:
        def __init__(self) -> None:
            self.seen: list[ChatRequest] = []

        async def complete(self, request: ChatRequest) -> ChatResponse:
            self.seen.append(request)
            return ChatResponse(
                id="gw-tool",
                model="m1",
                content="",
                provider="stub",
                usage=Usage(10, 5),
                finish_reason="tool_calls",
                tool_calls=(ToolCall(id="call_1", name="buscar", arguments='{"nome": "<PERSON_1>"}'),),
            )

        async def stream(self, request: ChatRequest):
            self.seen.append(request)
            if False:
                yield ""
            yield StreamEnd(
                "m1",
                "stub",
                Usage(10, 5),
                "tool_calls",
                (ToolCall(id="call_1", name="buscar", arguments='{"nome": "<PERSON_1>"}'),),
            )

    llm = ToolLlm()
    use_case, _ = build(llm)
    use_case._pii = BrPiiProtector(enable_ner=True)
    app.dependency_overrides[get_chat_use_case] = lambda: use_case
    try:
        client = TestClient(app)
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "tools": [{"type": "function", "function": {"name": "buscar", "parameters": {"type": "object"}}}],
                "messages": [{"role": "user", "content": "Cliente: Maria\nda Silva"}],
            },
        )
        assert r.status_code == 200
        assert llm.seen[0].messages[0].content == "Cliente: <PERSON_1>"
        call = r.json()["choices"][0]["message"]["tool_calls"][0]
        assert json.loads(call["function"]["arguments"]) == {"nome": "Maria\nda Silva"}

        sr = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": True,
                "tools": [{"type": "function", "function": {"name": "buscar", "parameters": {"type": "object"}}}],
                "messages": [{"role": "user", "content": "Cliente: Maria\nda Silva"}],
            },
        )
        assert sr.status_code == 200
        events = [
            json.loads(line[6:])
            for line in sr.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        tc_chunk = next(e for e in events if e["choices"][0]["delta"].get("tool_calls"))
        assert json.loads(
            tc_chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
        ) == {"nome": "Maria\nda Silva"}
        assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"
    finally:
        app.dependency_overrides.clear()

    # Provider payload formatting & tool call extraction
    tool_req = ChatRequest(
        "auto",
        [
            ChatMessage("user", "Oi"),
            ChatMessage("assistant", None, tool_calls=(ToolCall("c1", "f", '{"a":1}'),)),
            ChatMessage("tool", "ok", tool_call_id="c1", name="f"),
        ],
        tools=({"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}},),
        tool_choice="required",
        response_format={"type": "json_object"},
    )
    sent: list[dict] = []

    def make_transport(resp_body: dict):
        def handler(req):
            sent.append(json.loads(req.content))
            return httpx.Response(200, json=resp_body)

        return httpx.MockTransport(handler)

    gem = GeminiLlmProvider(
        "k",
        transport=make_transport(
            {"candidates": [{"content": {"parts": [{"functionCall": {"name": "f", "args": {"x": 1}}}]}}]}
        ),
    )
    gem_res = asyncio.run(gem.complete(tool_req))
    assert gem_res.finish_reason == "tool_calls" and gem_res.tool_calls[0].name == "f"
    assert sent[-1]["generationConfig"]["responseMimeType"] == "application/json"
    assert sent[-1]["toolConfig"] == {"functionCallingConfig": {"mode": "ANY"}}

    ant = AnthropicLlmProvider(
        "k",
        transport=make_transport(
            {"content": [{"type": "tool_use", "id": "tu_1", "name": "f", "input": {"x": 2}}]}
        ),
    )
    ant_res = asyncio.run(ant.complete(tool_req))
    assert ant_res.finish_reason == "tool_calls" and ant_res.tool_calls[0].id == "tu_1"
    assert "valid JSON" in sent[-1]["system"]
    assert sent[-1]["tool_choice"] == {"type": "any"}


def test_billable_embedding_is_charged_to_quota():
    from app.application.chat_completion import ProcessChatCompletionUseCase
    from app.domain.models import ToolCall
    from app.infrastructure.pii.br_protector import BrPiiProtector
    from app.infrastructure.postgres.pgvector_cache import InMemorySemanticCache
    from app.infrastructure.postgres.quota_repo import InMemoryQuotaRepository

    class PaidEmbedder:
        name = "gemini-embedding-001:768"
        billable_model = "gemini-embedding-001"
        calls = 0

        async def embed(self, _text: str) -> list[float]:
            self.calls += 1
            return [1.0, 0.0]

    embedder = PaidEmbedder()
    quota = InMemoryQuotaRepository(daily_limit_usd=10.0)
    cache = InMemorySemanticCache(embedder)
    use_case = ProcessChatCompletionUseCase(
        pii=BrPiiProtector(enable_ner=True),
        llm=FakeLlm(),
        cache=cache,
        quota=quota,
    )
    asyncio.run(use_case.execute(ChatRequest("auto", ASK, tenant_id="t-embed")))
    # Empty cache skips embed on lookup, so only store embeds once
    assert embedder.calls == 1
    assert sum(quota.spent("t-embed").values()) > 0


def test_health_ready_metrics_and_http_pool(monkeypatch):
    from app.api.dependencies import get_storage
    from app.domain.models import ToolCall
    from app.infrastructure.pii.br_protector import BrPiiProtector
    from app.infrastructure.providers.http_pool import borrow_http_client, close_http_pools

    client = TestClient(app)
    ready = client.get("/health/ready")
    assert ready.status_code == 200 and ready.json()["status"] == "ready"

    # /metrics requires auth when keys are configured
    monkeypatch.setenv("GATEWAY_API_KEY", "sk-metrics")
    assert client.get("/metrics").status_code == 401
    m = client.get("/metrics", headers={"Authorization": "Bearer sk-metrics"})
    assert m.status_code == 200
    assert "lgpd_gateway_requests_total" in m.text
    assert 'outcome="quota_exceeded"' in m.text

    # Readiness returns 503 when DB is configured and unreachable
    class BrokenDb:
        def connection(self):
            raise RuntimeError("db down")

    broken_storage = Storage(cache=None, quota=None, audit=None, db=BrokenDb())  # type: ignore[arg-type]
    app.dependency_overrides[get_storage] = lambda: broken_storage
    try:
        assert client.get("/health/ready").status_code == 503
    finally:
        app.dependency_overrides.clear()

    async def check_pool():
        async with borrow_http_client(10.0) as c1:
            async with borrow_http_client(10.0) as c2:
                assert c1 is c2
        await close_http_pools()

    asyncio.run(check_pool())

    # Escaped JSON in input tool_calls is decoded before masking and re-encoded
    protector = BrPiiProtector(enable_ner=True)
    masked_msgs, mapping, _ = protector.mask_messages(
        [
            ChatMessage(
                "assistant",
                None,
                tool_calls=(ToolCall("c1", "f", json.dumps({"cliente": "Cliente: Maria\nda Silva"})),),
            )
        ]
    )
    assert json.loads(masked_msgs[0].tool_calls[0].arguments) == {"cliente": "Cliente: <PERSON_1>"}
    assert mapping == {"<PERSON_1>": "Maria\nda Silva"}
