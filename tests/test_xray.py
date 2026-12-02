from fastapi.testclient import TestClient

from app.api.dependencies import get_chat_use_case, get_trace_store
from app.application.chat_completion import ProcessChatCompletionUseCase
from app.infrastructure.audit.trace_store import InMemoryTraceStore
from app.infrastructure.pii.br_protector import BrPiiProtector
from app.infrastructure.postgres.embeddings import HashEmbeddingAdapter
from app.infrastructure.postgres.pgvector_cache import InMemorySemanticCache
from app.infrastructure.providers.stub_provider import StubLlmProvider
from app.main import app


def test_xray_panel_and_sanitized_traces():
    store = InMemoryTraceStore(max_items=10)
    cache = InMemorySemanticCache(embedder=HashEmbeddingAdapter(dims=64), threshold=0.90)
    use_case = ProcessChatCompletionUseCase(
        pii=BrPiiProtector(),
        llm=StubLlmProvider(),
        cache=cache,
        traces=store,
    )
    app.dependency_overrides[get_chat_use_case] = lambda: use_case
    app.dependency_overrides[get_trace_store] = lambda: store

    try:
        client = TestClient(app)

        html_resp = client.get("/xray")
        assert html_resp.status_code == 200
        assert "LGPD AI Gateway" in html_resp.text

        prev = client.post("/xray/preview", json={"text": "Meu CPF 529.982.247-25"})
        assert prev.status_code == 200
        assert prev.json() == {
            "masked_text": "Meu CPF <CPF_1>",
            "masked_types": ["CPF"],
        }

        # 1. Request with PII -> trace must show <CPF_1>, never raw CPF
        r1 = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer tenant-xray"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Cliente CPF 529.982.247-25"}],
            },
        )
        assert r1.status_code == 200

        # 2. Streaming request with PII -> trace recorded via finally block
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": "Bearer tenant-other"},
            json={
                "model": "auto",
                "stream": True,
                "messages": [{"role": "user", "content": "Email: a@b.com"}],
            },
        ) as sresp:
            assert sresp.status_code == 200
            list(sresp.iter_lines())

        # 3. Repeatable non-PII question -> 2nd call hits cache
        faq = {"model": "auto", "messages": [{"role": "user", "content": "Qual o horario?"}]}
        client.post("/v1/chat/completions", headers={"Authorization": "Bearer tenant-xray"}, json=faq)
        client.post("/v1/chat/completions", headers={"Authorization": "Bearer tenant-xray"}, json=faq)

        traces_resp = client.get(
            "/xray/traces?limit=10", headers={"Authorization": "Bearer tenant-xray"}
        )
        assert traces_resp.status_code == 200
        traces = traces_resp.json()
        assert len(traces) == 3

        other_resp = client.get(
            "/xray/traces?limit=10", headers={"Authorization": "Bearer tenant-other"}
        )
        assert len(other_resp.json()) == 1
        assert other_resp.json()[0]["streamed"] is True
        assert other_resp.json()[0]["masked_types"] == ["EMAIL"]

        latest = traces[0]
        assert latest["cached"] is True
        assert latest["provider"] == "cache:pgvector"

        pii_trace = traces[2]
        assert pii_trace["masked_types"] == ["CPF"]
        assert "<CPF_1>" in pii_trace["masked_prompt"]
        assert "529.982.247-25" not in pii_trace["masked_prompt"]
    finally:
        app.dependency_overrides.clear()
