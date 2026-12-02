from collections.abc import AsyncIterator
import json

from app.domain.models import ChatRequest, ChatResponse, StreamEnd


class StubLlmProvider:
    """Offline stub provider used to verify the gateway pipeline before connecting Gemini."""

    async def complete(self, request: ChatRequest) -> ChatResponse:
        last_content = (request.messages[-1].content or "") if request.messages else ""
        if request.response_format and request.response_format.get("type") in (
            "json_object",
            "json_schema",
        ):
            content = json.dumps({"reply": last_content}, ensure_ascii=False)
        else:
            content = f"[stub] enviado ao provedor: {last_content}"
        return ChatResponse(
            id="gw-stub-1",
            model=request.model,
            content=content,
            provider="stub",
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[str | StreamEnd]:
        last_content = (request.messages[-1].content or "") if request.messages else ""
        if request.response_format and request.response_format.get("type") in (
            "json_object",
            "json_schema",
        ):
            full = json.dumps({"reply": last_content}, ensure_ascii=False)
        else:
            full = f"[stub] enviado ao provedor: {last_content}"
        for part in full.split(" "):
            yield part + " "
        yield StreamEnd(request.model, "stub")
