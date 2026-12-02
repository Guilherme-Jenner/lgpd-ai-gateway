from collections.abc import AsyncIterator
import json
import logging
import re

import httpx

from app.domain.models import ChatRequest, ChatResponse, StreamEnd, ToolCall, Usage
from .gemini_provider import ProviderError, _safe_json_obj
from .http_pool import borrow_http_client

_logger = logging.getLogger("lgpd_gateway.anthropic")
_SAMPLING_REJECTED = re.compile(r"\b(temperature|top_p)\b", re.IGNORECASE)


class AnthropicLlmProvider:
    """Calls Anthropic /v1/messages API using x-api-key header."""

    # Newer Claude models refuse temperature/top_p; learned from the first refusal.
    _no_sampling_models: set[str] = set()
    _BASE_URL = "https://api.anthropic.com/v1/messages"

    def __init__(
        self,
        api_key: str,
        model_name: str = "claude-haiku-5-5",
        max_tokens: int = 1024,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._model_name = model_name
        self._max_tokens = max_tokens
        self._timeout = timeout_seconds
        self._transport = transport

    def _target_model(self, request: ChatRequest) -> str:
        return self._model_name if request.model in ("auto", "") else request.model

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

    def _build_payload(
        self, request: ChatRequest, *, stream: bool
    ) -> tuple[str, dict[str, object]]:
        target_model = self._target_model(request)
        system_chunks: list[str] = []
        messages: list[dict[str, object]] = []

        for msg in request.messages:
            if msg.role == "system":
                if msg.content:
                    system_chunks.append(msg.content)
            elif msg.role == "tool":
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id or "",
                                "content": msg.content or "",
                            }
                        ],
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                blocks: list[dict[str, object]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": _safe_json_obj(tc.arguments),
                        }
                    )
                messages.append({"role": "assistant", "content": blocks})
            else:
                role = "assistant" if msg.role == "assistant" else "user"
                messages.append({"role": role, "content": msg.content or ""})

        if not messages:
            messages.append({"role": "user", "content": ""})

        if request.response_format and request.response_format.get("type") in (
            "json_object",
            "json_schema",
        ):
            system_chunks.append("Respond strictly with valid JSON only, with no markdown fences.")

        payload: dict[str, object] = {
            "model": target_model,
            "max_tokens": request.max_tokens or self._max_tokens,
            "messages": messages,
            "stream": stream,
        }
        if system_chunks:
            payload["system"] = "\n".join(system_chunks)
        if request.tools and request.tool_choice != "none":
            payload["tools"] = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "input_schema": t["function"].get(
                        "parameters", {"type": "object", "properties": {}}
                    ),
                }
                for t in request.tools
            ]
            if request.tool_choice == "required":
                payload["tool_choice"] = {"type": "any"}
            elif request.tool_choice == "auto":
                payload["tool_choice"] = {"type": "auto"}
            elif isinstance(request.tool_choice, dict):
                fn_name = (request.tool_choice.get("function") or {}).get("name")
                if fn_name:
                    payload["tool_choice"] = {"type": "tool", "name": str(fn_name)}
        sampling = target_model not in self._no_sampling_models
        if sampling and request.temperature is not None:
            payload["temperature"] = min(request.temperature, 1.0)  # Anthropic's scale is 0-1
        if sampling and request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop:
            payload["stop_sequences"] = list(request.stop)
        return target_model, payload

    def _refused_sampling(self, status: int, body: str, payload: dict[str, object]) -> bool:
        if status != 400 or not ({"temperature", "top_p"} & payload.keys()):
            return False
        if not _SAMPLING_REJECTED.search(body):
            return False
        model = str(payload["model"])
        self._no_sampling_models.add(model)
        _logger.warning("sampling_options_ignored model=%s", model)
        return True

    @staticmethod
    def _prompt_tokens(usage: dict[str, object]) -> int:
        keys = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        return sum(int(usage.get(k) or 0) for k in keys)  # type: ignore[call-overload]

    @staticmethod
    def _finish_reason(reason: object) -> str:
        return {"max_tokens": "length", "refusal": "content_filter"}.get(str(reason), "stop")

    async def complete(self, request: ChatRequest) -> ChatResponse:
        if not self._api_key:
            raise ProviderError("anthropic", 401, "ANTHROPIC_API_KEY is not configured")

        target_model, payload = self._build_payload(request, stream=False)
        try:
            async with borrow_http_client(self._timeout, self._transport) as client:
                resp = await client.post(
                    self._BASE_URL,
                    headers=self._headers(),
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise ProviderError("anthropic", 503, f"network error ({type(exc).__name__})") from exc

        if self._refused_sampling(resp.status_code, resp.text, payload):
            return await self.complete(request)
        if resp.status_code >= 400:
            raise ProviderError("anthropic", resp.status_code, resp.text[:200])

        data = resp.json()
        blocks = data.get("content") or []
        raw_usage = data.get("usage") or {}
        text = "".join(
            block.get("text", "")
            for block in blocks
            if isinstance(block, dict) and block.get("type", "text") == "text"
        )
        tool_calls = tuple(
            ToolCall(
                id=str(block.get("id") or f"call_{idx}"),
                name=str(block.get("name") or ""),
                arguments=json.dumps(block.get("input") or {}, ensure_ascii=False),
            )
            for idx, block in enumerate(blocks)
            if isinstance(block, dict) and block.get("type") == "tool_use"
        )
        return ChatResponse(
            id=str(data.get("id") or f"gw-{target_model}"),
            model=target_model,
            content=text,
            provider=f"anthropic:{target_model}",
            usage=Usage(self._prompt_tokens(raw_usage), int(raw_usage.get("output_tokens") or 0))
            if raw_usage
            else None,
            finish_reason="tool_calls" if tool_calls else self._finish_reason(data.get("stop_reason")),
            tool_calls=tool_calls,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[str | StreamEnd]:
        if not self._api_key:
            raise ProviderError("anthropic", 401, "ANTHROPIC_API_KEY is not configured")

        target_model, payload = self._build_payload(request, stream=True)
        prompt_tokens = output_tokens = 0
        finish = "stop"
        retry = False
        tc_list: list[dict[str, str]] = []
        try:
            async with borrow_http_client(self._timeout, self._transport) as client:
                async with client.stream(
                    "POST",
                    self._BASE_URL,
                    headers=self._headers(),
                    json=payload,
                ) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                        if not self._refused_sampling(resp.status_code, body, payload):
                            raise ProviderError("anthropic", resp.status_code, body)
                        retry = True

                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw_json = line[5:].strip()
                        if not raw_json:
                            continue
                        event = json.loads(raw_json)
                        if event.get("type") == "error":
                            raise ProviderError("anthropic", 502, "error event in stream")
                        if event.get("type") == "message_start":
                            started = (event.get("message") or {}).get("usage") or {}
                            prompt_tokens = self._prompt_tokens(started)
                        if event.get("type") == "content_block_start":
                            block = event.get("content_block") or {}
                            if block.get("type") == "tool_use":
                                tc_list.append(
                                    {
                                        "id": str(block.get("id") or f"call_{len(tc_list)}"),
                                        "name": str(block.get("name") or ""),
                                        "args": "",
                                    }
                                )
                        if event.get("type") == "message_delta":
                            output_tokens = int(
                                (event.get("usage") or {}).get("output_tokens") or output_tokens
                            )
                            finish = self._finish_reason((event.get("delta") or {}).get("stop_reason"))
                        if event.get("type") == "content_block_delta":
                            delta = event.get("delta") or {}
                            if delta.get("type") == "input_json_delta" and tc_list:
                                tc_list[-1]["args"] += str(delta.get("partial_json") or "")
                            text = delta.get("text")
                            if text:
                                yield str(text)
        except httpx.HTTPError as exc:
            raise ProviderError("anthropic", 503, f"network error ({type(exc).__name__})") from exc
        if retry:
            async for item in self.stream(request):
                yield item
            return
        usage = Usage(prompt_tokens, output_tokens) if output_tokens else None
        calls = tuple(
            ToolCall(id=c["id"], name=c["name"], arguments=c["args"] or "{}")
            for c in tc_list
        )
        yield StreamEnd(
            target_model,
            f"anthropic:{target_model}",
            usage,
            "tool_calls" if calls else finish,
            calls,
        )
