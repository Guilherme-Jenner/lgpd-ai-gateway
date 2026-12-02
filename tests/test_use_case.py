import asyncio

from fastapi.testclient import TestClient

from app.api.dependencies import get_chat_use_case
from app.application.chat_completion import ProcessChatCompletionUseCase
from app.domain.models import ChatMessage, ChatRequest, ChatResponse
from app.infrastructure.audit.hmac_logger import HmacAuditLogger
from app.infrastructure.pii.br_protector import BrPiiProtector
from app.infrastructure.providers.stub_provider import StubLlmProvider
from app.main import app


class SpyLlmProvider:
    """Test double that records what the external LLM actually receives."""

    def __init__(self) -> None:
        self.received_requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.received_requests.append(request)
        return ChatResponse(
            id="spy-1",
            model=request.model,
            content=f"Recebido: {request.messages[-1].content}",
            provider="spy",
        )


def test_use_case_masks_pii_and_records_hmac_audit():
    spy = SpyLlmProvider()
    audit = HmacAuditLogger(secret="test-secret")
    use_case = ProcessChatCompletionUseCase(
        pii=BrPiiProtector(),
        llm=spy,
        audit=audit,
    )
    req = ChatRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Cliente CPF 529.982.247-25")],
        tenant_id="tenant-a",
    )

    res = asyncio.run(use_case.execute(req))

    sent_text = spy.received_requests[0].messages[0].content
    assert "529.982.247-25" not in sent_text
    assert "<CPF_1>" in sent_text
    assert res.content == "Recebido: Cliente CPF 529.982.247-25"
    assert res.masked_types == ("CPF",)

    assert len(audit.events) == 1
    assert audit.events[0].tenant_id == "tenant-a"
    assert audit.events[0].rule == "CPF"
    assert "529.982.247-25" not in audit.events[0].pii_hash
    assert len(audit.events[0].pii_hash) == 32


def test_http_chat_completions_endpoint():
    app.dependency_overrides[get_chat_use_case] = lambda: ProcessChatCompletionUseCase(
        pii=BrPiiProtector(),
        llm=StubLlmProvider(),
    )
    try:
        client = TestClient(app)

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer tenant-demo"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Email: teste@empresa.com"}],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "chat.completion"
        assert "teste@empresa.com" in data["choices"][0]["message"]["content"]
    finally:
        app.dependency_overrides.clear()
