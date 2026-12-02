from collections.abc import AsyncIterator
import json
import re

import httpx

from app.domain.models import ChatRequest, ChatResponse, StreamEnd, ToolCall, Usage
from .http_pool import borrow_http_client

_SAFE_MODEL_RE = re.compile(r"^[a-zA-Z0-9._:-]{1,64}$")


def _safe_json_obj(raw: str) -> dict[str, object]:
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"raw": raw}


class ProviderError(Exception):
    """Raised when an upstream LLM provider fails or rate-limits."""

    def __init__(self, provider: str, status_code: int, detail: str) -> None:
        self.provider = provider
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"{provider} failed with HTTP {status_code}: {detail}")


class GeminiLlmProvider:
    """Calls Google Gemini generateContent & streamGenerateContent APIs via x-goog-api-key."""

    _BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3-flash-preview",
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._model_name = model_name
        self._timeout = timeout_seconds
        self._transport = transport

    @staticmethod
    def _build_payload(request: ChatRequest) -> dict[str, object]:
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, object]] = []

        for msg in request.messages:
            if msg.role == "system":
                system_parts.append({"text": msg.content or ""})
                continue
            if msg.role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": msg.name or "tool",
                                    "response": {"result": msg.content or ""},
                                }
                            }
                        ],
                    }
                )
                continue
            gemini_role = "model" if msg.role == "assistant" else "user"
            parts: list[dict[str, object]] = []
            if msg.content:
                parts.append({"text": msg.content})
            for tc in msg.tool_calls:
                parts.append(
                    {"functionCall": {"name": tc.name, "args": _safe_json_obj(tc.arguments)}}
                )
            if not parts:
                parts.append({"text": ""})
            contents.append({"role": gemini_role, "parts": parts})

        if not contents:
            contents.append({"role": "user", "parts": [{"text": ""}]})

        payload: dict[str, object] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        if request.tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t["function"]["name"],
                            "description": t["function"].get("description", ""),
                            "parameters": t["function"].get(
                                "parameters", {"type": "object", "properties": {}}
                            ),
                        }
                        for t in request.tools
                    ]
                }
            ]
            if request.tool_choice is not None:
                if request.tool_choice == "none":
                    payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
                elif request.tool_choice == "required":
                    payload["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
                elif request.tool_choice == "auto":
                    payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
                elif isinstance(request.tool_choice, dict):
                    fn_name = (request.tool_choice.get("function") or {}).get("name")
                    if fn_name:
                        payload["toolConfig"] = {
                            "functionCallingConfig": {
                                "mode": "ANY",
                                "allowedFunctionNames": [str(fn_name)],
                            }
                        }
        config: dict[str, object] = {
            "temperature": request.temperature,
            "topP": request.top_p,
            "maxOutputTokens": request.max_tokens,
            "stopSequences": list(request.stop) or None,
        }
        if request.response_format:
            fmt_type = request.response_format.get("type")
            if fmt_type in ("json_object", "json_schema"):
                config["responseMimeType"] = "application/json"
            if fmt_type == "json_schema" and isinstance(
                request.response_format.get("json_schema"), dict
            ):
                schema = request.response_format["json_schema"].get("schema")
                if schema:
                    config["responseJsonSchema"] = schema
        config = {k: v for k, v in config.items() if v is not None}
        if config:
            payload["generationConfig"] = config
        return payload

    def _target_model(self, request: ChatRequest) -> str:
        chosen = self._model_name if request.model in ("auto", "") else request.model
        if not _SAFE_MODEL_RE.match(chosen) or ".." in chosen:
            raise ProviderError("gemini", 400, "invalid model identifier")
        return chosen

    @staticmethod
    def _extract_text(data: dict[str, object]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        content = candidates[0].get("content") or {}  # type: ignore[index]
        parts = content.get("parts") or []
        return "".join(part.get("text", "") for part in parts if isinstance(part, dict))

    @staticmethod
    def _extract_tool_calls(data: dict[str, object]) -> tuple[ToolCall, ...]:
        candidates = data.get("candidates") or []
        if not candidates:
            return ()
        parts = ((candidates[0].get("content") or {}).get("parts")) or []  # type: ignore[index]
        calls: list[ToolCall] = []
        for idx, part in enumerate(parts):
            if isinstance(part, dict) and isinstance(part.get("functionCall"), dict):
                fc = part["functionCall"]
                calls.append(
                    ToolCall(
                        id=f"call_{idx}",
                        name=str(fc.get("name") or ""),
                        arguments=json.dumps(fc.get("args") or {}, ensure_ascii=False),
                    )
                )
        return tuple(calls)

    @staticmethod
    def _extract_usage(data: dict[str, object]) -> Usage | None:
        meta = data.get("usageMetadata")
        if not isinstance(meta, dict):
            return None
        prompt = int(meta.get("promptTokenCount") or 0)
        output = int(meta.get("candidatesTokenCount") or 0)
        return Usage(prompt, output + int(meta.get("thoughtsTokenCount") or 0))

    @staticmethod
    def _finish_reason(data: dict[str, object]) -> str | None:
        candidates = data.get("candidates") or [{}]
        reason = candidates[0].get("finishReason")  # type: ignore[index]
        if not reason:
            return None
        return {"STOP": "stop", "MAX_TOKENS": "length"}.get(reason, "content_filter")

    async def complete(self, request: ChatRequest) -> ChatResponse:
        if not self._api_key:
            raise ProviderError("gemini", 401, "GEMINI_API_KEY is not configured")

        target_model = self._target_model(request)
        url = f"{self._BASE_URL}/{target_model}:generateContent"
        payload = self._build_payload(request)

        try:
            async with borrow_http_client(self._timeout, self._transport) as client:
                resp = await client.post(
                    url,
                    headers={"x-goog-api-key": self._api_key},
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise ProviderError("gemini", 503, f"network error ({type(exc).__name__})") from exc

        if resp.status_code >= 400:
            raise ProviderError("gemini", resp.status_code, resp.text[:200])

        data = resp.json()
        if not (data.get("candidates") or []):
            raise ProviderError("gemini", 502, "empty candidates in Gemini response")

        tool_calls = self._extract_tool_calls(data)
        return ChatResponse(
            id=f"gw-{target_model}",
            model=target_model,
            content=self._extract_text(data),
            provider=f"gemini:{target_model}",
            usage=self._extract_usage(data),
            finish_reason="tool_calls" if tool_calls else (self._finish_reason(data) or "stop"),
            tool_calls=tool_calls,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[str | StreamEnd]:
        if not self._api_key:
            raise ProviderError("gemini", 401, "GEMINI_API_KEY is not configured")

        target_model = self._target_model(request)
        url = f"{self._BASE_URL}/{target_model}:streamGenerateContent"
        usage: Usage | None = None
        finish = "stop"
        streamed_calls: list[ToolCall] = []
        payload = self._build_payload(request)

        try:
            async with borrow_http_client(self._timeout, self._transport) as client:
                async with client.stream(
                    "POST",
                    url,
                    params={"alt": "sse"},
                    headers={"x-goog-api-key": self._api_key},
                    json=payload,
                ) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                        raise ProviderError("gemini", resp.status_code, body)

                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw_json = line[5:].strip()
                        if not raw_json or raw_json == "[DONE]":
                            continue
                        data = json.loads(raw_json)
                        usage = self._extract_usage(data) or usage
                        finish = self._finish_reason(data) or finish
                        streamed_calls.extend(self._extract_tool_calls(data))
                        chunk_text = self._extract_text(data)
                        if chunk_text:
                            yield chunk_text
        except httpx.HTTPError as exc:
            raise ProviderError("gemini", 503, f"network error ({type(exc).__name__})") from exc
        yield StreamEnd(
            target_model,
            f"gemini:{target_model}",
            usage,
            "tool_calls" if streamed_calls else finish,
            tuple(streamed_calls),
        )
