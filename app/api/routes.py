from collections.abc import AsyncIterator
from dataclasses import asdict
import hashlib
import json
import time
import uuid

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

from app.application.chat_completion import ProcessChatCompletionUseCase
from app.application.tool_policy import (
    ConfirmationStore,
    IdempotencyMismatchError,
    IdempotencyStore,
    tool_idempotency_key,
)
from app.domain.models import (
    ChatMessage,
    ChatRequest,
    PiiBlockedError,
    QuotaExceededError,
    StreamText,
    ToolCall,
    Usage,
)
from app.infrastructure.audit.metrics import METRICS
from app.infrastructure.audit.trace_store import InMemoryTraceStore
from app.infrastructure.config import load_settings
from app.infrastructure.postgres.trace_repo import PostgresTraceStore
from app.infrastructure.providers.gemini_provider import ProviderError

from .dependencies import (
    Storage,
    build_pii_protector,
    extract_tenant_id,
    get_chat_use_case,
    get_confirmation_store,
    get_idempotency_store,
    get_storage,
    get_trace_store,
)
from .schemas import (
    AnthropicMessageRequestSchema,
    AuditSearchSchema,
    ChatCompletionRequestSchema,
    ChatCompletionResponseSchema,
    ChoiceMessageSchema,
    ChoiceSchema,
    UsageSchema,
    XrayPreviewRequestSchema,
)
from .xray_ui import XRAY_HTML

router = APIRouter()


def _require_xray_enabled() -> None:
    if not load_settings().enable_xray:
        raise HTTPException(status_code=404, detail="Not found")


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready", response_model=None)
def health_ready(storage: Storage = Depends(get_storage)) -> dict[str, str] | JSONResponse:
    if storage.db is None:
        return {"status": "ready", "database": "in_memory"}
    try:
        with storage.db.connection() as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception:
        return JSONResponse({"status": "unavailable", "database": "error"}, status_code=503)
    return {"status": "ready", "database": "ok"}


@router.get("/metrics")
def metrics(_auth_tenant: str = Depends(extract_tenant_id)) -> PlainTextResponse:
    return PlainTextResponse(
        METRICS.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get("/xray", response_class=HTMLResponse)
def xray_panel() -> HTMLResponse:
    _require_xray_enabled()
    return HTMLResponse(content=XRAY_HTML)


@router.get("/xray/traces")
def xray_traces(
    limit: int = Query(default=20, ge=1, le=50),
    auth_tenant: str = Depends(extract_tenant_id),
    store: InMemoryTraceStore | PostgresTraceStore = Depends(get_trace_store),
) -> list[dict[str, object]]:
    _require_xray_enabled()
    # Scope always comes from the authenticated key, never from a client parameter.
    return [asdict(item) for item in store.list_recent(limit=limit, tenant_id=auth_tenant)]


@router.post("/xray/preview")
def xray_preview(
    body: XrayPreviewRequestSchema,
    _auth_tenant: str = Depends(extract_tenant_id),
) -> dict[str, object]:
    settings = load_settings()
    if not settings.enable_xray:
        raise HTTPException(status_code=404, detail="Not found")

    masked_msgs, _, detections = build_pii_protector(settings).mask_messages(
        [ChatMessage(role="user", content=body.text)]
    )
    return {
        "masked_text": masked_msgs[0].content if masked_msgs else "",
        "masked_types": detections,
    }


@router.get("/v1/models")
def list_models(_auth_tenant: str = Depends(extract_tenant_id)) -> dict[str, object]:
    settings = load_settings()
    candidates = [
        "auto",
        settings.gemini_primary_model,
        settings.gemini_fallback_model,
    ]
    if settings.openai_api_key:
        candidates.append(settings.openai_model)
    if settings.anthropic_api_key:
        candidates.append(settings.anthropic_model)
    model_ids = dict.fromkeys(candidates)
    return {
        "object": "list",
        "data": [{"id": mid, "object": "model"} for mid in model_ids if mid],
    }


@router.get("/v1/audit")
def audit_events(
    limit: int = Query(default=50, ge=1, le=500),
    tenant_id: str = Depends(extract_tenant_id),
    storage: Storage = Depends(get_storage),
) -> list[dict[str, object]]:
    """Latest masking events of the caller's own tenant."""
    return [asdict(e) for e in storage.audit.list_events(tenant_id, limit)]


@router.post("/v1/audit/search")
def audit_search(
    body: AuditSearchSchema,
    tenant_id: str = Depends(extract_tenant_id),
    storage: Storage = Depends(get_storage),
) -> list[dict[str, object]]:
    """When was this exact value masked? Answers data-subject requests."""
    return [asdict(e) for e in storage.audit.search(tenant_id, body.value, limit=500)]


@router.get("/v1/usage")
def usage(
    tenant_id: str = Depends(extract_tenant_id), storage: Storage = Depends(get_storage)
) -> dict[str, float]:
    """USD spent by the caller's tenant in each window."""
    return storage.quota.spent(tenant_id)


@router.delete("/v1/cache")
async def clear_cache(
    tenant_id: str = Depends(extract_tenant_id), storage: Storage = Depends(get_storage)
) -> dict[str, int]:
    """Delete every cached answer of the caller's own tenant."""
    return {"deleted": await storage.cache.clear(tenant_id) if storage.cache else 0}


def _usage_schema(usage: Usage | None) -> UsageSchema:
    used = usage or Usage(0, 0)
    return UsageSchema(
        prompt_tokens=used.prompt_tokens,
        completion_tokens=used.completion_tokens,
        total_tokens=used.prompt_tokens + used.completion_tokens,
    )


def _sse(payload: dict[str, object]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _anthropic_sse(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _to_http_error(exc: PiiBlockedError | QuotaExceededError | ProviderError) -> HTTPException:
    if isinstance(exc, PiiBlockedError):
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, QuotaExceededError):
        return HTTPException(status_code=429, detail=str(exc))
    if exc.status_code in (400, 422):
        return HTTPException(status_code=400, detail="The provider rejected the request")
    return HTTPException(
        status_code=502, detail=f"Upstream LLM provider unavailable (HTTP {exc.status_code})"
    )


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    body: ChatCompletionRequestSchema,
    response: Response,
    tenant_id: str = Depends(extract_tenant_id),
    use_case: ProcessChatCompletionUseCase = Depends(get_chat_use_case),
    idempotency_store: IdempotencyStore = Depends(get_idempotency_store),
    idempotency_key: str = Header(default="", alias="Idempotency-Key"),
    x_confirmation_id: str = Header(default="", alias="X-Confirmation-Id"),
) -> ChatCompletionResponseSchema | StreamingResponse:
    idem_key = idempotency_key.strip()
    if len(idem_key) > 128:
        raise HTTPException(status_code=400, detail="Idempotency-Key must be at most 128 characters")
    req_digest = hashlib.sha256(body.model_dump_json().encode("utf-8")).hexdigest() if idem_key else ""
    if idem_key and not body.stream:
        try:
            cached = idempotency_store.get(tenant_id, f"openai:{idem_key}", req_digest)
        except IdempotencyMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if cached is not None:
            cached_resp, conf_ids = cached
            response.headers["X-Idempotency-Replayed"] = "true"
            if conf_ids:
                response.headers["X-Gateway-Confirmation-Ids"] = ",".join(conf_ids)
            return cached_resp

    request = ChatRequest(
        model=body.model,
        tenant_id=tenant_id,
        messages=[
            ChatMessage(
                role=m.role,
                content=m.content,
                tool_calls=tuple(
                    ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments)
                    for tc in (m.tool_calls or ())
                ),
                tool_call_id=m.tool_call_id,
                name=m.name,
            )
            for m in body.messages
        ],
        temperature=body.temperature,
        top_p=body.top_p,
        max_tokens=body.max_completion_tokens or body.max_tokens,
        stop=body.stop_sequences,
        tools=tuple(body.tools or ()),
        tool_choice=body.tool_choice,
        response_format=body.response_format,
        confirmation_id=x_confirmation_id.strip() or None,
    )
    if body.stream:
        return await _stream_response(body, request, use_case)

    try:
        result = await use_case.execute(request)
    except (PiiBlockedError, QuotaExceededError, ProviderError) as exc:
        raise _to_http_error(exc) from exc
    tool_calls_out = (
        [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in result.tool_calls
        ]
        if result.tool_calls
        else None
    )
    if result.confirmation_ids:
        response.headers["X-Gateway-Confirmation-Ids"] = ",".join(result.confirmation_ids)
    out = ChatCompletionResponseSchema(
        id=result.id,
        created=int(time.time()),
        model=result.model,
        choices=[
            ChoiceSchema(
                index=0,
                finish_reason=result.finish_reason,
                message=ChoiceMessageSchema(
                    role="assistant",
                    content=None if (tool_calls_out and not result.content) else result.content,
                    tool_calls=tool_calls_out,
                ),
            )
        ],
        usage=_usage_schema(result.usage),
    )
    if idem_key:
        idempotency_store.set(
            tenant_id, f"openai:{idem_key}", req_digest, out, result.confirmation_ids
        )
    return out


async def _stream_response(
    body: ChatCompletionRequestSchema,
    request: ChatRequest,
    use_case: ProcessChatCompletionUseCase,
) -> StreamingResponse:
    items = use_case.execute_stream(request)
    try:
        first = await anext(items, None)  # errors before the first byte keep their HTTP status
    except (PiiBlockedError, QuotaExceededError, ProviderError) as exc:
        raise _to_http_error(exc) from exc

    base = {"id": f"gw-{uuid.uuid4().hex}", "object": "chat.completion.chunk", "created": int(time.time())}

    def chunk(model: str, delta: dict[str, str], finish_reason: str | None) -> str:
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        return _sse({**base, "model": model, "choices": [choice]})

    async def events() -> AsyncIterator[str]:
        item, role = first, {"role": "assistant"}
        try:
            while item is not None:
                if isinstance(item, StreamText):
                    yield chunk(item.model, {**role, "content": item.text}, None)
                    role = {}
                else:
                    if item.tool_calls:
                        tc_delta = [
                            {
                                "index": idx,
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments},
                            }
                            for idx, tc in enumerate(item.tool_calls)
                        ]
                        yield chunk(item.model, {**role, "tool_calls": tc_delta}, None)  # type: ignore[arg-type]
                        role = {}
                    yield chunk(item.model, {}, item.finish_reason)
                    if item.confirmation_ids:
                        yield _sse(
                            {
                                **base,
                                "model": item.model,
                                "choices": [],
                                "confirmation_ids": list(item.confirmation_ids),
                            }
                        )
                    if body.stream_options and body.stream_options.include_usage:
                        used = _usage_schema(item.usage).model_dump()
                        yield _sse({**base, "model": item.model, "choices": [], "usage": used})
                item = await anext(items, None)
            yield "data: [DONE]\n\n"
        except ProviderError:
            # Headers are gone: report it in the stream instead of ending as if complete.
            yield _sse({"error": {"message": "Upstream LLM provider failed", "code": 502}})
        finally:
            await items.aclose()

    return StreamingResponse(events(), media_type="text/event-stream")


def _anthropic_to_chat_request(
    body: AnthropicMessageRequestSchema,
    tenant_id: str,
    confirmation_id: str | None,
) -> ChatRequest:
    messages: list[ChatMessage] = []
    if isinstance(body.system, str) and body.system.strip():
        messages.append(ChatMessage(role="system", content=body.system))
    elif isinstance(body.system, list):
        sys_text = "\n".join(
            str(b.get("text", ""))
            for b in body.system
            if isinstance(b, dict) and b.get("type") == "text"
        )
        if sys_text.strip():
            messages.append(ChatMessage(role="system", content=sys_text))

    for msg in body.messages:
        if isinstance(msg.content, str):
            messages.append(ChatMessage(role=msg.role, content=msg.content))
            continue

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in msg.content:
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                raw_input = block.get("input", {})
                args_str = (
                    raw_input
                    if isinstance(raw_input, str)
                    else json.dumps(raw_input, ensure_ascii=False)
                )
                tool_calls.append(
                    ToolCall(
                        id=str(block.get("id", f"toolu_{uuid.uuid4().hex[:12]}")),
                        name=str(block.get("name", "")),
                        arguments=args_str,
                    )
                )
            elif btype == "tool_result":
                raw_content = block.get("content", "")
                if isinstance(raw_content, list):
                    raw_content = "\n".join(
                        str(p.get("text", ""))
                        for p in raw_content
                        if isinstance(p, dict) and p.get("type") == "text"
                    )
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=str(raw_content),
                        tool_call_id=str(block.get("tool_use_id", "")),
                    )
                )
        if text_parts or tool_calls:
            messages.append(
                ChatMessage(
                    role=msg.role,
                    content="\n".join(text_parts) if text_parts else None,
                    tool_calls=tuple(tool_calls),
                )
            )

    tools = tuple(
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in (body.tools or ())
    )
    tool_choice: str | dict[str, object] | None = None
    if isinstance(body.tool_choice, dict):
        tc_type = body.tool_choice.get("type")
        if tc_type == "any":
            tool_choice = "required"
        elif tc_type == "auto":
            tool_choice = "auto"
        elif tc_type == "tool" and body.tool_choice.get("name"):
            tool_choice = {
                "type": "function",
                "function": {"name": str(body.tool_choice["name"])},
            }
    elif isinstance(body.tool_choice, str):
        tool_choice = body.tool_choice

    return ChatRequest(
        model=body.model,
        tenant_id=tenant_id,
        messages=messages,
        temperature=body.temperature,
        top_p=body.top_p,
        max_tokens=body.max_tokens,
        stop=tuple(body.stop_sequences or ()),
        tools=tools,
        tool_choice=tool_choice,
        confirmation_id=confirmation_id,
    )


def _anthropic_stop_reason(finish_reason: str, has_tools: bool) -> str:
    if finish_reason == "requires_confirmation":
        return "requires_confirmation"
    if has_tools or finish_reason == "tool_calls":
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    return "end_turn"


@router.post("/v1/messages", response_model=None)
async def anthropic_messages(
    body: AnthropicMessageRequestSchema,
    response: Response,
    tenant_id: str = Depends(extract_tenant_id),
    use_case: ProcessChatCompletionUseCase = Depends(get_chat_use_case),
    idempotency_store: IdempotencyStore = Depends(get_idempotency_store),
    idempotency_key: str = Header(default="", alias="Idempotency-Key"),
    x_confirmation_id: str = Header(default="", alias="X-Confirmation-Id"),
) -> dict[str, object] | StreamingResponse:
    idem_key = idempotency_key.strip()
    if len(idem_key) > 128:
        raise HTTPException(status_code=400, detail="Idempotency-Key must be at most 128 characters")
    req_digest = hashlib.sha256(body.model_dump_json().encode("utf-8")).hexdigest() if idem_key else ""
    if idem_key and not body.stream:
        try:
            cached = idempotency_store.get(tenant_id, f"anthropic:{idem_key}", req_digest)
        except IdempotencyMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if cached is not None:
            cached_resp, conf_ids = cached
            response.headers["X-Idempotency-Replayed"] = "true"
            if conf_ids:
                response.headers["X-Gateway-Confirmation-Ids"] = ",".join(conf_ids)
            return cached_resp

    request = _anthropic_to_chat_request(
        body, tenant_id, x_confirmation_id.strip() or None
    )
    if body.stream:
        return await _stream_anthropic_response(request, use_case)

    try:
        result = await use_case.execute(request)
    except (PiiBlockedError, QuotaExceededError, ProviderError) as exc:
        raise _to_http_error(exc) from exc

    content_blocks: list[dict[str, object]] = []
    if result.content:
        content_blocks.append({"type": "text", "text": result.content})
    for tc in result.tool_calls:
        try:
            parsed_input = json.loads(tc.arguments) if tc.arguments else {}
        except ValueError:
            parsed_input = {"raw": tc.arguments}
        if not isinstance(parsed_input, dict):
            parsed_input = {"value": parsed_input}
        content_blocks.append(
            {"type": "tool_use", "id": tc.id, "name": tc.name, "input": parsed_input}
        )
    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    if result.confirmation_ids:
        response.headers["X-Gateway-Confirmation-Ids"] = ",".join(result.confirmation_ids)

    used = result.usage or Usage(0, 0)
    out: dict[str, object] = {
        "id": result.id,
        "type": "message",
        "role": "assistant",
        "model": result.model,
        "content": content_blocks,
        "stop_reason": _anthropic_stop_reason(result.finish_reason, bool(result.tool_calls)),
        "stop_sequence": None,
        "usage": {
            "input_tokens": used.prompt_tokens,
            "output_tokens": used.completion_tokens,
        },
    }
    if idem_key:
        idempotency_store.set(
            tenant_id, f"anthropic:{idem_key}", req_digest, out, result.confirmation_ids
        )
    return out


async def _stream_anthropic_response(
    request: ChatRequest,
    use_case: ProcessChatCompletionUseCase,
) -> StreamingResponse:
    items = use_case.execute_stream(request)
    try:
        first = await anext(items, None)
    except (PiiBlockedError, QuotaExceededError, ProviderError) as exc:
        raise _to_http_error(exc) from exc

    msg_id = f"msg_{uuid.uuid4().hex[:20]}"

    async def events() -> AsyncIterator[str]:
        item = first
        started = False
        text_block_open = False
        next_index = 0
        final_model = request.model
        try:
            while item is not None:
                if isinstance(item, StreamText):
                    final_model = item.model
                    if not started:
                        started = True
                        yield _anthropic_sse(
                            "message_start",
                            {
                                "type": "message_start",
                                "message": {
                                    "id": msg_id,
                                    "type": "message",
                                    "role": "assistant",
                                    "model": final_model,
                                    "content": [],
                                    "stop_reason": None,
                                    "stop_sequence": None,
                                    "usage": {"input_tokens": 0, "output_tokens": 0},
                                },
                            },
                        )
                    if not text_block_open:
                        text_block_open = True
                        yield _anthropic_sse(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": next_index,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )
                    yield _anthropic_sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": next_index,
                            "delta": {"type": "text_delta", "text": item.text},
                        },
                    )
                else:
                    final_model = item.model
                    if not started:
                        started = True
                        yield _anthropic_sse(
                            "message_start",
                            {
                                "type": "message_start",
                                "message": {
                                    "id": msg_id,
                                    "type": "message",
                                    "role": "assistant",
                                    "model": final_model,
                                    "content": [],
                                    "stop_reason": None,
                                    "stop_sequence": None,
                                    "usage": {"input_tokens": 0, "output_tokens": 0},
                                },
                            },
                        )
                    if text_block_open:
                        yield _anthropic_sse(
                            "content_block_stop",
                            {"type": "content_block_stop", "index": next_index},
                        )
                        next_index += 1
                        text_block_open = False
                    for tc in item.tool_calls:
                        yield _anthropic_sse(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": next_index,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": tc.id,
                                    "name": tc.name,
                                    "input": {},
                                },
                            },
                        )
                        yield _anthropic_sse(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": next_index,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": tc.arguments,
                                },
                            },
                        )
                        yield _anthropic_sse(
                            "content_block_stop",
                            {"type": "content_block_stop", "index": next_index},
                        )
                        next_index += 1

                    used = item.usage or Usage(0, 0)
                    delta_payload: dict[str, object] = {
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": _anthropic_stop_reason(
                                item.finish_reason, bool(item.tool_calls)
                            ),
                            "stop_sequence": None,
                        },
                        "usage": {
                            "input_tokens": used.prompt_tokens,
                            "output_tokens": used.completion_tokens,
                        },
                    }
                    if item.confirmation_ids:
                        delta_payload["confirmation_ids"] = list(item.confirmation_ids)
                    yield _anthropic_sse("message_delta", delta_payload)
                    yield _anthropic_sse("message_stop", {"type": "message_stop"})
                item = await anext(items, None)
            if not started:
                yield _anthropic_sse(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": final_model,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": 0, "output_tokens": 0},
                        },
                    },
                )
                yield _anthropic_sse(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    },
                )
                yield _anthropic_sse("message_stop", {"type": "message_stop"})
        except ProviderError:
            yield _anthropic_sse(
                "error",
                {"type": "error", "error": {"type": "api_error", "message": "Upstream LLM provider failed"}},
            )
        finally:
            await items.aclose()

    return StreamingResponse(events(), media_type="text/event-stream")


@router.get("/v1/tools/confirmations/{confirmation_id}")
def get_tool_confirmation(
    confirmation_id: str,
    tenant_id: str = Depends(extract_tenant_id),
    store: ConfirmationStore = Depends(get_confirmation_store),
) -> dict[str, object]:
    item = store.get(confirmation_id, tenant_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Confirmation not found")
    return {
        "confirmation_id": item.confirmation_id,
        "tool_name": item.tool_name,
        "arguments_masked": item.arguments_masked,
        "status": item.status,
    }


@router.post("/v1/tools/confirmations/{confirmation_id}/approve")
def approve_tool_confirmation(
    confirmation_id: str,
    tenant_id: str = Depends(extract_tenant_id),
    store: ConfirmationStore = Depends(get_confirmation_store),
) -> dict[str, object]:
    item = store.approve(confirmation_id, tenant_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Confirmation not found")
    return {
        "confirmation_id": item.confirmation_id,
        "status": item.status,
        "tool_name": item.tool_name,
        "arguments_restored": item.arguments_restored,
        "idempotency_key": tool_idempotency_key(
            tenant_id, item.tool_name, item.arguments_restored
        ),
    }


@router.post("/v1/tools/confirmations/{confirmation_id}/reject")
def reject_tool_confirmation(
    confirmation_id: str,
    tenant_id: str = Depends(extract_tenant_id),
    store: ConfirmationStore = Depends(get_confirmation_store),
) -> dict[str, object]:
    item = store.reject(confirmation_id, tenant_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Confirmation not found")
    return {
        "confirmation_id": item.confirmation_id,
        "status": item.status,
        "tool_name": item.tool_name,
    }
