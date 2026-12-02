from collections.abc import AsyncIterator
import json
from urllib.parse import urlparse

import httpx

from app.domain.models import ChatRequest, ChatResponse, StreamEnd, ToolCall, Usage
from .gemini_provider import ProviderError
from .http_pool import borrow_http_client


def _validate_http_base_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(f"Invalid OPENAI_BASE_URL scheme or host: {url!r}")
    return url.rstrip("/")


class OpenAiLlmProvider:
    """Calls OpenAI (or any OpenAI-compatible) /chat/completions API."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gpt-6-luna",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._model_name = model_name
        self._base_url = _validate_http_base_url(base_url)
        self._timeout = timeout_seconds
        self._transport = transport

    def _target_model(self, request: ChatRequest) -> str:
        return self._model_name if request.model in ("auto", "") else request.model

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(self, model: str, request: ChatRequest) -> dict[str, object]:
        # OpenAI renamed max_tokens; most compatible servers only know the old name.
        official = urlparse(self._base_url).hostname == "api.openai.com"
        options = {
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_completion_tokens" if official else "max_tokens": request.max_tokens,
            "stop": list(request.stop) or None,
            "tools": list(request.tools) or None,
            "tool_choice": request.tool_choice,
            "response_format": request.response_format,
        }
        messages = []
        for m in request.messages:
            item: dict[str, object] = {"role": m.role, "content": m.content}
            if m.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }
                    for tc in m.tool_calls
                ]
            if m.tool_call_id:
                item["tool_call_id"] = m.tool_call_id
            if m.name:
                item["name"] = m.name
            messages.append(item)
        return {
            "model": model,
            "messages": messages,
            **{k: v for k, v in options.items() if v is not None},
        }

    @staticmethod
    def _extract_usage(data: dict[str, object]) -> Usage | None:
        raw = data.get("usage")
        if not isinstance(raw, dict):
            return None
        return Usage(int(raw.get("prompt_tokens") or 0), int(raw.get("completion_tokens") or 0))

    async def complete(self, request: ChatRequest) -> ChatResponse:
        if not self._api_key:
            raise ProviderError("openai", 401, "OPENAI_API_KEY is not configured")

        target_model = self._target_model(request)
        payload = self._build_payload(target_model, request)
        try:
            async with borrow_http_client(self._timeout, self._transport) as client:
                resp = await client.post(
                    f"{self._base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise ProviderError("openai", 503, f"network error ({type(exc).__name__})") from exc

        if resp.status_code >= 400:
            raise ProviderError("openai", resp.status_code, resp.text[:200])

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("openai", 502, "empty choices in OpenAI response")

        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        raw_calls = msg.get("tool_calls") or []
        tool_calls = tuple(
            ToolCall(
                id=str(c.get("id") or f"call_{idx}"),
                name=str((c.get("function") or {}).get("name") or ""),
                arguments=str((c.get("function") or {}).get("arguments") or "{}"),
            )
            for idx, c in enumerate(raw_calls)
            if isinstance(c, dict)
        )
        return ChatResponse(
            id=str(data.get("id") or f"gw-{target_model}"),
            model=target_model,
            content=content,
            provider=f"openai:{target_model}",
            usage=self._extract_usage(data),
            finish_reason=str(choices[0].get("finish_reason") or "stop"),
            tool_calls=tool_calls,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[str | StreamEnd]:
        if not self._api_key:
            raise ProviderError("openai", 401, "OPENAI_API_KEY is not configured")

        target_model = self._target_model(request)
        payload = self._build_payload(target_model, request)
        payload |= {"stream": True, "stream_options": {"include_usage": True}}
        usage: Usage | None = None
        finish = "stop"
        tc_acc: dict[int, dict[str, str]] = {}
        try:
            async with borrow_http_client(self._timeout, self._transport) as client:
                async with client.stream(
                    "POST",
                    f"{self._base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                ) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                        raise ProviderError("openai", resp.status_code, body)

                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw_json = line[5:].strip()
                        if not raw_json or raw_json == "[DONE]":
                            continue
                        data = json.loads(raw_json)
                        usage = self._extract_usage(data) or usage
                        choices = data.get("choices") or []
                        if not choices:
                            continue
                        finish = choices[0].get("finish_reason") or finish
                        delta_obj = choices[0].get("delta") or {}
                        for tc_part in delta_obj.get("tool_calls") or []:
                            if not isinstance(tc_part, dict):
                                continue
                            idx = int(tc_part.get("index") or 0)
                            slot = tc_acc.setdefault(idx, {"id": "", "name": "", "args": ""})
                            if tc_part.get("id"):
                                slot["id"] = str(tc_part["id"])
                            fn = tc_part.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot["args"] += str(fn["arguments"])
                        delta = delta_obj.get("content")
                        if delta:
                            yield str(delta)
        except httpx.HTTPError as exc:
            raise ProviderError("openai", 503, f"network error ({type(exc).__name__})") from exc
        calls = tuple(
            ToolCall(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments=slot["args"] or "{}",
            )
            for idx, slot in sorted(tc_acc.items())
        )
        yield StreamEnd(
            target_model,
            f"openai:{target_model}",
            usage,
            "tool_calls" if calls else finish,
            calls,
        )
