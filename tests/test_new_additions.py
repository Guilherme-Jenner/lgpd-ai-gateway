import json
from collections.abc import AsyncIterator

from fastapi.testclient import TestClient
import pytest

from app.api.dependencies import get_chat_use_case, get_confirmation_store
from app.application.chat_completion import ProcessChatCompletionUseCase
from app.application.tool_policy import ConfirmationStore, ToolPolicy
from app.domain.models import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    PiiBlockedError,
    StreamEnd,
    ToolCall,
    Usage,
)
from app.infrastructure.audit.metrics import METRICS
from app.infrastructure.audit.trace_store import InMemoryTraceStore
from app.infrastructure.pii.br_protector import BrPiiProtector
from app.main import app


class _SpyLlm:
    def __init__(self, reply: str = "ok", tool_calls: tuple[ToolCall, ...] = ()) -> None:
        self.requests: list[ChatRequest] = []
        self._reply = reply
        self._tool_calls = tool_calls

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        return ChatResponse(
            id="resp-1",
            model=request.model,
            content=self._reply,
            provider="spy",
            usage=Usage(10, 5),
            finish_reason="tool_calls" if self._tool_calls else "stop",
            tool_calls=self._tool_calls,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[str | StreamEnd]:
        self.requests.append(request)
        for ch in self._reply:
            yield ch
        yield StreamEnd(
            model=request.model,
            provider="spy",
            usage=Usage(10, 5),
            finish_reason="tool_calls" if self._tool_calls else "stop",
            tool_calls=self._tool_calls,
        )


def test_numeric_json_masking_in_content_and_tool_calls() -> None:
    protector = BrPiiProtector(enable_ner=True)
    msgs = [
        ChatMessage(
            role="user",
            content=(
                "Analise este payload:\n"
                '{"cliente": "Carlos Eduardo Mendes", "cpf": 52998224725, '
                '"cep": "01310-100", "pix": "550e8400-e29b-41d4-a716-446655440000", '
                '"valor_total": 349.90}'
            ),
        ),
        ChatMessage(
            role="assistant",
            content="1. **Endereço completo do cliente:** logradouro, número, bairro, município e UF.",
            tool_calls=(
                ToolCall(
                    id="tc-1",
                    name="lookup",
                    arguments='{"rg": 123456789, "ativo": true, "tentativas": 2}',
                ),
            ),
        ),
    ]
    masked, mapping, detections = protector.mask_messages(msgs)

    masked_content = masked[0].content or ""
    json_part = masked_content[masked_content.index("{") :]
    parsed = json.loads(json_part)
    assert parsed["cliente"] == "<PERSON_1>"
    assert parsed["cpf"] == "<CPF_1>"
    assert parsed["cep"] == "<CEP_1>"
    assert parsed["pix"] == "<PIX_EVP_1>"
    assert parsed["valor_total"] == 349.9

    # False positive regression: common field words after "cliente:** " must not become <PERSON>.
    assert "logradouro" in (masked[1].content or "")
    assert "<PERSON_" not in (masked[1].content or "")

    tc_obj = json.loads(masked[1].tool_calls[0].arguments)
    assert tc_obj["rg"] == "<RG_1>"
    assert tc_obj["ativo"] is True
    assert tc_obj["tentativas"] == 2
    assert mapping["<CPF_1>"] == "52998224725"
    assert mapping["<RG_1>"] == "123456789"
    assert "CPF" in detections and "RG" in detections


@pytest.mark.anyio
async def test_shadow_mode_observes_without_modifying_upstream() -> None:
    spy = _SpyLlm(reply="Recebi seu CPF.")
    traces = InMemoryTraceStore()
    uc = ProcessChatCompletionUseCase(
        pii=BrPiiProtector(),
        llm=spy,
        traces=traces,
        shadow_mode=True,
    )
    resp = await uc.execute(
        ChatRequest(
            model="auto",
            messages=[ChatMessage(role="user", content="Meu CPF é 52998224725")],
            tenant_id="shadow-t",
        )
    )
    assert spy.requests[0].messages[0].content == "Meu CPF é 52998224725"
    assert resp.masked_types == ("CPF",)
    recent = traces.list_recent(limit=5, tenant_id="shadow-t")
    assert recent and recent[0].shadow is True
    assert 'lgpd_gateway_pii_shadow_total{kind="CPF"}' in METRICS.render_prometheus()


@pytest.mark.anyio
async def test_placeholder_hint_and_entity_policies() -> None:
    spy = _SpyLlm(reply="Processando <CPF_1>.")
    uc_hint = ProcessChatCompletionUseCase(
        pii=BrPiiProtector(),
        llm=spy,
        placeholder_hint_enabled=True,
        pii_policies={"CPF": "route_local"},
        local_safe_model="ollama/llama3",
    )
    resp = await uc_hint.execute(
        ChatRequest(
            model="auto",
            messages=[ChatMessage(role="user", content="CPF 52998224725")],
        )
    )
    sent_msgs = spy.requests[0].messages
    assert sent_msgs[0].role == "system"
    assert "<CPF_1>" in (sent_msgs[0].content or "")
    assert spy.requests[0].model == "ollama/llama3"
    assert "52998224725" in resp.content

    uc_block = ProcessChatCompletionUseCase(
        pii=BrPiiProtector(),
        llm=spy,
        pii_policies={"HEALTH": "block"},
    )
    with pytest.raises(PiiBlockedError):
        await uc_block.execute(
            ChatRequest(
                model="auto",
                messages=[ChatMessage(role="user", content="Paciente com câncer.")],
            )
        )


def test_anthropic_messages_non_stream_and_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENANT_API_KEYS_JSON", '{"ant-secret": "tenant-ant"}')
    spy = _SpyLlm(
        reply="Olá <CPF_1>",
        tool_calls=(ToolCall(id="toolu_1", name="get_user", arguments='{"cpf": "<CPF_1>"}'),),
    )
    app.dependency_overrides[get_chat_use_case] = lambda: ProcessChatCompletionUseCase(
        pii=BrPiiProtector(), llm=spy
    )
    try:
        with TestClient(app) as client:
            res = client.post(
                "/v1/messages",
                headers={"x-api-key": "ant-secret"},
                json={
                    "model": "claude-haiku-5-5",
                    "max_tokens": 256,
                    "system": "Seja breve.",
                    "messages": [{"role": "user", "content": "Meu CPF é 52998224725"}],
                    "tools": [
                        {
                            "name": "get_user",
                            "description": "Busca usuário",
                            "input_schema": {"type": "object", "properties": {"cpf": {"type": "string"}}},
                        }
                    ],
                },
            )
            assert res.status_code == 200
            data = res.json()
            assert data["type"] == "message"
            assert data["stop_reason"] == "tool_use"
            assert data["content"][0]["text"] == "Olá 52998224725"
            assert data["content"][1]["type"] == "tool_use"
            assert data["content"][1]["input"] == {"cpf": "52998224725"}

            stream_res = client.post(
                "/v1/messages",
                headers={"Authorization": "Bearer ant-secret"},
                json={
                    "model": "claude-haiku-5-5",
                    "max_tokens": 128,
                    "stream": True,
                    "messages": [{"role": "user", "content": "Meu CPF é 52998224725"}],
                },
            )
            assert stream_res.status_code == 200
            body = stream_res.text
            assert "event: message_start" in body
            assert "event: content_block_delta" in body
            assert "52998224725" in body
            assert "event: message_stop" in body
    finally:
        app.dependency_overrides.clear()


def test_tool_policy_selective_restore_confirmation_and_idempotency() -> None:
    store = ConfirmationStore()
    policy = ToolPolicy(
        restore_allowlist=frozenset({"safe_lookup", "delete_user"}),
        confirm_tools=frozenset({"delete_user"}),
        confirmations=store,
    )
    spy = _SpyLlm(
        reply="",
        tool_calls=(
            ToolCall(id="tc_1", name="safe_lookup", arguments='{"cpf": "<CPF_1>"}'),
            ToolCall(id="tc_2", name="untrusted_log", arguments='{"cpf": "<CPF_1>"}'),
            ToolCall(id="tc_3", name="delete_user", arguments='{"cpf": "<CPF_1>"}'),
        ),
    )
    app.dependency_overrides[get_chat_use_case] = lambda: ProcessChatCompletionUseCase(
        pii=BrPiiProtector(), llm=spy, tool_policy=policy
    )
    app.dependency_overrides[get_confirmation_store] = lambda: store
    try:
        with TestClient(app) as client:
            headers = {"Idempotency-Key": "req-idem-1"}
            payload = {
                "model": "auto",
                "messages": [{"role": "user", "content": "CPF 52998224725"}],
            }
            r1 = client.post("/v1/chat/completions", headers=headers, json=payload)
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["choices"][0]["finish_reason"] == "requires_confirmation"
            calls = {c["function"]["name"]: c["function"]["arguments"] for c in d1["choices"][0]["message"]["tool_calls"]}
            assert json.loads(calls["safe_lookup"])["cpf"] == "52998224725"
            assert json.loads(calls["untrusted_log"])["cpf"] == "<CPF_1>"
            assert json.loads(calls["delete_user"])["cpf"] == "<CPF_1>"

            conf_id = r1.headers["X-Gateway-Confirmation-Ids"]
            assert len(spy.requests) == 1

            # Idempotency replay does not call LLM again and preserves confirmation header.
            r2 = client.post("/v1/chat/completions", headers=headers, json=payload)
            assert r2.status_code == 200
            assert r2.headers.get("X-Idempotency-Replayed") == "true"
            assert r2.headers.get("X-Gateway-Confirmation-Ids") == conf_id
            assert len(spy.requests) == 1

            # Reusing same Idempotency-Key with different payload returns 409.
            r_mismatch = client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "auto", "messages": [{"role": "user", "content": "Outro texto"}]},
            )
            assert r_mismatch.status_code == 409

            # Inspect & approve confirmation.
            g = client.get(f"/v1/tools/confirmations/{conf_id}")
            assert g.status_code == 200
            assert g.json()["status"] == "pending"
            assert "<CPF_1>" in g.json()["arguments_masked"]

            ap = client.post(f"/v1/tools/confirmations/{conf_id}/approve")
            assert ap.status_code == 200
            ap_data = ap.json()
            assert ap_data["status"] == "approved"
            assert json.loads(ap_data["arguments_restored"])["cpf"] == "52998224725"
            assert len(ap_data["idempotency_key"]) == 64

            # Re-running with X-Confirmation-Id restores delete_user once, then consumes it.
            r3 = client.post(
                "/v1/chat/completions",
                headers={"X-Confirmation-Id": conf_id},
                json=payload,
            )
            assert r3.status_code == 200
            calls3 = {
                c["function"]["name"]: c["function"]["arguments"]
                for c in r3.json()["choices"][0]["message"]["tool_calls"]
            }
            assert json.loads(calls3["delete_user"])["cpf"] == "52998224725"

            # Second attempt with the same consumed confirmation_id stays masked.
            r4 = client.post(
                "/v1/chat/completions",
                headers={"X-Confirmation-Id": conf_id},
                json=payload,
            )
            assert r4.status_code == 200
            assert r4.json()["choices"][0]["finish_reason"] == "requires_confirmation"
            calls4 = {
                c["function"]["name"]: c["function"]["arguments"]
                for c in r4.json()["choices"][0]["message"]["tool_calls"]
            }
            assert json.loads(calls4["delete_user"])["cpf"] == "<CPF_1>"
    finally:
        app.dependency_overrides.clear()
