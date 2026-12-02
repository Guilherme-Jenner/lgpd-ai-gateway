import asyncio

from fastapi.testclient import TestClient

from app.api.dependencies import get_chat_use_case
from app.application.chat_completion import ProcessChatCompletionUseCase
from app.application.router import PromptRouter
from app.domain.models import ChatMessage, ChatRequest, ChatResponse, QuotaExceededError, QuotaLimits
from app.infrastructure.pii.br_protector import BrPiiProtector
from app.infrastructure.postgres.embeddings import HashEmbeddingAdapter
from app.infrastructure.postgres.pgvector_cache import InMemorySemanticCache
from app.infrastructure.postgres.quota_repo import InMemoryQuotaRepository
from app.infrastructure.providers.stub_provider import StubLlmProvider
from app.main import app


class CountingLlmProvider:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.calls += 1
        return ChatResponse(
            id=f"call-{self.calls}",
            model=request.model,
            content=f"Resposta ({request.tenant_id}): {request.messages[-1].content}",
            provider="counting",
        )


def test_router_selects_fast_or_strong_and_disables_cache_on_pii():
    router = PromptRouter()

    simple = ChatRequest(model="auto", messages=[ChatMessage(role="user", content="Qual o horario?")])
    d_simple = router.route(simple, has_pii=False)
    assert d_simple.tier == "fast"
    assert d_simple.cacheable is True

    complex_req = ChatRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Analise a arquitetura do sistema")],
    )
    d_complex = router.route(complex_req, has_pii=False)
    assert d_complex.tier == "strong"

    d_pii = router.route(simple, has_pii=True)
    assert d_pii.cacheable is False


def test_semantic_cache_hits_for_same_tenant_and_isolates_different_tenants():
    llm = CountingLlmProvider()
    cache = InMemorySemanticCache(embedder=HashEmbeddingAdapter(dims=64), threshold=0.88)
    use_case = ProcessChatCompletionUseCase(
        pii=BrPiiProtector(),
        llm=llm,
        cache=cache,
    )

    r1 = asyncio.run(
        use_case.execute(
            ChatRequest(
                model="auto",
                tenant_id="tenant-a",
                messages=[ChatMessage(role="user", content="Qual o horario de funcionamento?")],
            )
        )
    )
    r2_same_tenant = asyncio.run(
        use_case.execute(
            ChatRequest(
                model="auto",
                tenant_id="tenant-a",
                messages=[ChatMessage(role="user", content="Qual o horario de funcionamento")],
            )
        )
    )
    r3_other_tenant = asyncio.run(
        use_case.execute(
            ChatRequest(
                model="auto",
                tenant_id="tenant-b",
                messages=[ChatMessage(role="user", content="Qual o horario de funcionamento?")],
            )
        )
    )

    assert llm.calls == 2
    assert r1.cached is False
    assert r2_same_tenant.cached is True
    assert r2_same_tenant.content == r1.content
    assert r3_other_tenant.cached is False


def test_pii_prompt_bypasses_semantic_cache():
    llm = CountingLlmProvider()
    cache = InMemorySemanticCache(embedder=HashEmbeddingAdapter(dims=64), threshold=0.80)
    use_case = ProcessChatCompletionUseCase(
        pii=BrPiiProtector(),
        llm=llm,
        cache=cache,
    )

    req = ChatRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Consulte CPF 529.982.247-25")],
    )
    asyncio.run(use_case.execute(req))
    asyncio.run(use_case.execute(req))

    assert llm.calls == 2


def test_quota_returns_429_when_daily_limit_exceeded():
    quota = InMemoryQuotaRepository(daily_limit_usd=0.00308)  # one worst-case reservation
    use_case = ProcessChatCompletionUseCase(
        pii=BrPiiProtector(),
        llm=StubLlmProvider(),
        quota=quota,
    )
    app.dependency_overrides[get_chat_use_case] = lambda: use_case
    try:
        client = TestClient(app)
        payload = {"model": "auto", "messages": [{"role": "user", "content": "Oi"}]}
        first = client.post("/v1/chat/completions", headers={"Authorization": "Bearer t1"}, json=payload)
        second = client.post("/v1/chat/completions", headers={"Authorization": "Bearer t1"}, json=payload)
        assert first.status_code == 200
        assert second.status_code == 429
    finally:
        app.dependency_overrides.clear()


def test_weekly_monthly_and_per_tenant_quota_limits_are_atomic():
    import pytest

    quota = InMemoryQuotaRepository(
        default_limits=QuotaLimits(daily_usd=1.0, weekly_usd=0.002, monthly_usd=0.001),
        tenant_limits={"vip": QuotaLimits(daily_usd=5.0, weekly_usd=10.0, monthly_usd=20.0)},
    )

    # Free/default tenant hits monthly cap ($0.001) on 3rd $0.0005 call
    quota.reserve("free-t", 0.0005)
    quota.reserve("free-t", 0.0005)
    with pytest.raises(QuotaExceededError) as exc_info:
        quota.reserve("free-t", 0.0005)
    assert exc_info.value.period == "monthly"

    # VIP tenant uses its own higher limits unaffected by free-t
    for _ in range(5):
        quota.reserve("vip", 0.5)


def test_rotating_random_bearers_stopped_by_global_cap_and_api_key_auth():
    import pytest
    from fastapi import HTTPException
    from app.api.dependencies import resolve_tenant_id
    from app.infrastructure.config import load_settings

    # 1. Even in open dev mode, rotating tenant IDs hits the global daily circuit breaker
    quota = InMemoryQuotaRepository(
        default_limits=QuotaLimits(daily_usd=1.0),
        global_daily_limit_usd=0.001,
    )
    quota.reserve("random-bearer-1", 0.0005)
    quota.reserve("random-bearer-2", 0.0005)
    with pytest.raises(QuotaExceededError) as exc_info:
        quota.reserve("random-bearer-3", 0.0005)
    assert exc_info.value.period == "global_daily"

    # 2. With TENANT_API_KEYS_JSON configured, unknown Bearer tokens get HTTP 401
    from dataclasses import replace

    base = load_settings()
    locked_settings = replace(base, tenant_api_keys={"sk-gw-valid": "app-clo"})
    assert resolve_tenant_id("sk-gw-valid", locked_settings) == "app-clo"
    with pytest.raises(HTTPException) as auth_err:
        resolve_tenant_id("random-spoofed-bearer", locked_settings)
    assert auth_err.value.status_code == 401
