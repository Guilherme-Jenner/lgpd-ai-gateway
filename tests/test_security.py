import asyncio

from fastapi.testclient import TestClient
import pytest

from app.api.dependencies import get_trace_store
from app.domain.models import ChatMessage, ChatRequest, GatewayTrace
from app.infrastructure.audit.trace_store import InMemoryTraceStore
from app.infrastructure.providers.gemini_provider import GeminiLlmProvider, ProviderError
from app.infrastructure.providers.openai_provider import OpenAiLlmProvider
from app.main import app


def test_blocks_model_path_traversal_and_ssrf_payloads():
    client = TestClient(app)

    for malicious_model in ("../../v1beta/models", "gemini?key=leak", "a/b", "m" * 80):
        resp = client.post(
            "/v1/chat/completions",
            json={"model": malicious_model, "messages": [{"role": "user", "content": "oi"}]},
        )
        assert resp.status_code == 422

    provider = GeminiLlmProvider(api_key="k")
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(
            provider.complete(
                ChatRequest(model="../evil", messages=[ChatMessage(role="user", content="oi")])
            )
        )
    assert exc_info.value.status_code == 400


def test_blocks_oversized_payloads_and_invalid_roles():
    client = TestClient(app)

    bad_role = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "hacker", "content": "oi"}]},
    )
    assert bad_role.status_code == 422

    huge = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "a" * 32001}]},
    )
    assert huge.status_code == 422

    huge_preview = client.post("/xray/preview", json={"text": "a" * 10001})
    assert huge_preview.status_code == 422


def test_blocks_non_http_openai_base_url():
    with pytest.raises(ValueError):
        OpenAiLlmProvider(api_key="k", base_url="file:///etc/passwd")


def test_xray_idor_prevention_and_kill_switch(monkeypatch: pytest.MonkeyPatch):
    store = InMemoryTraceStore(max_items=10)
    store.add(
        GatewayTrace(
            timestamp_iso="2026-11-27T00:00:00Z",
            tenant_id="tenant-b",
            route_tier="fast",
            model="gemini-3.1-flash-lite",
            provider="gemini",
            cached=False,
            streamed=False,
            masked_types=(),
            masked_prompt="segredo corporativo do tenant B",
            latency_ms=10.0,
        )
    )
    app.dependency_overrides[get_trace_store] = lambda: store

    try:
        monkeypatch.setenv(
            "TENANT_API_KEYS_JSON",
            '{"sk-key-a":"tenant-a","sk-key-b":"tenant-b"}',
        )
        client = TestClient(app)

        # Unauthenticated /xray/traces blocked with 401
        unauth = client.get("/xray/traces")
        assert unauth.status_code == 401

        # Authenticated tenant-a trying IDOR (?tenant_id=tenant-b) sees 0 items from tenant-b
        idor_attempt = client.get(
            "/xray/traces?tenant_id=tenant-b",
            headers={"Authorization": "Bearer sk-key-a"},
        )
        assert idor_attempt.status_code == 200
        assert idor_attempt.json() == []

        # Kill switch ENABLE_XRAY=false hides /xray with 404
        monkeypatch.setenv("ENABLE_XRAY", "false")
        assert client.get("/xray").status_code == 404
        assert (
            client.get("/xray/traces", headers={"Authorization": "Bearer sk-key-a"}).status_code
            == 404
        )
    finally:
        app.dependency_overrides.clear()


def test_security_headers_present_on_responses():
    client = TestClient(app)
    resp = client.get("/xray")
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "no-referrer"
    assert "default-src 'self'" in resp.headers.get("Content-Security-Policy", "")


def test_gateway_is_closed_by_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ALLOW_ANONYMOUS_TENANTS")
    client = TestClient(app)
    body = {"messages": [{"role": "user", "content": "oi"}]}
    for headers in ({}, {"Authorization": "Bearer qualquer"}):
        assert client.get("/v1/models", headers=headers).status_code == 401
        assert client.get("/xray/traces", headers=headers).status_code == 401
        assert client.post("/xray/preview", headers=headers, json={"text": "x"}).status_code == 401
        assert client.post("/v1/chat/completions", headers=headers, json=body).status_code == 401
    assert client.get("/health").status_code == 200


def test_single_gateway_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GATEWAY_API_KEY", "sk-local")
    client = TestClient(app)
    ok = client.get("/v1/models", headers={"Authorization": "Bearer sk-local"})
    assert ok.status_code == 200
    # A configured key wins over open mode
    assert client.get("/v1/models", headers={"Authorization": "Bearer other"}).status_code == 401


def test_open_mode_cannot_impersonate_global_quota_tenant():
    client = TestClient(app)
    resp = client.get("/v1/models", headers={"Authorization": "Bearer __global__"})
    assert resp.status_code == 401


def test_blocks_oversized_total_payload():
    messages = [{"role": "user", "content": "a" * 32000}] * 5
    resp = TestClient(app).post("/v1/chat/completions", json={"messages": messages})
    assert resp.status_code == 422


def test_audit_secret_is_never_a_public_constant():
    from app.infrastructure.audit.hmac_logger import HmacAuditLogger

    mapping = {"<CPF_1>": "529.982.247-25"}
    first = HmacAuditLogger().record_masked("t", mapping)[0].pii_hash
    second = HmacAuditLogger().record_masked("t", mapping)[0].pii_hash
    assert first != second
