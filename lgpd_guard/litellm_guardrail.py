import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator
import json
from typing import Any, Literal
import uuid

from .protector import BrPiiProtector, NameDetector
from .stream_restorer import PiiStreamRestorer

try:
    from litellm.integrations.custom_guardrail import CustomGuardrail as _Base
except ImportError:  # LiteLLM is optional; the hooks can still be called directly

    class _Base:  # type: ignore[no-redef]
        def __init__(self, **_kwargs: Any) -> None:
            pass


_REF_KEY = "lgpd_guard_ref"
_CHAT_CALL_TYPES = frozenset({"completion", "acompletion"})


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _set(obj: Any, key: str, value: Any) -> None:
    if isinstance(obj, dict):
        obj[key] = value
    else:
        setattr(obj, key, value)


def _text_slots(messages: list[Any]) -> list[tuple[Any, str]]:
    """Locate every maskable (container, key) string, leaving other content untouched."""
    slots: list[tuple[Any, str]] = []

    def add(container: Any, key: str) -> None:
        if isinstance(_get(container, key), str):
            slots.append((container, key))

    for msg in messages:
        content = _get(msg, "content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    add(part, "text")
        else:
            add(msg, "content")
        for call in _get(msg, "tool_calls") or []:
            function = _get(call, "function")
            if function is not None:
                add(function, "arguments")
        function_call = _get(msg, "function_call")
        if function_call is not None:
            add(function_call, "arguments")
    return slots


def _json_safe(mapping: dict[str, str]) -> dict[str, str]:
    """Escape values so restoring inside tool-call arguments keeps the JSON valid."""
    return {tag: json.dumps(raw, ensure_ascii=False)[1:-1] for tag, raw in mapping.items()}


class UnsupportedCallTypeError(ValueError):
    status_code = 400  # read by the LiteLLM proxy when building the HTTP error


class LgpdLiteLlmGuardrail(_Base):
    """LiteLLM proxy guardrail: masks Brazilian PII before the call, restores it afterwards.

    Only chat completions are supported. Other endpoints are rejected by default rather
    than forwarded unmasked; pass ``unsupported="pass"`` to let them through.
    """

    def __init__(
        self,
        ner_mode: Literal["off", "light", "spacy", "strict"] = "light",
        spacy_model: str = "pt_core_news_lg",
        max_inflight: int = 1000,
        unsupported: Literal["block", "pass"] = "block",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        detector: NameDetector | None = None
        if ner_mode in ("spacy", "strict"):
            from .spacy_names import SpacyNameDetector

            detector = SpacyNameDetector(spacy_model, strict=ner_mode == "strict")
        self._protector = BrPiiProtector(enable_ner=ner_mode != "off", name_detector=detector)
        self._max_inflight = max_inflight
        self._unsupported = unsupported
        self._request_maps: OrderedDict[str, dict[str, str]] = OrderedDict()

    def _pop_map(self, data: dict[str, Any]) -> dict[str, str] | None:
        metadata = data.get("metadata")
        ref = metadata.get(_REF_KEY) if isinstance(metadata, dict) else None
        return self._request_maps.pop(ref, None) if isinstance(ref, str) else None

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict[str, Any],
        call_type: str,
    ) -> dict[str, Any]:
        # The reference is always server-generated: a client-supplied id (including
        # litellm_call_id) must never select another request's PII map.
        metadata = data.get("metadata")
        if isinstance(metadata, dict):
            metadata.pop(_REF_KEY, None)

        if str(getattr(call_type, "value", call_type)) not in _CHAT_CALL_TYPES:
            if self._unsupported == "block":
                raise UnsupportedCallTypeError(f"lgpd_guard does not support {call_type!r}")
            return data

        slots = _text_slots(data.get("messages") or [])
        if not slots:
            return data
        masked, mapping, _ = await asyncio.to_thread(
            self._protector.mask_texts, [_get(c, k) for c, k in slots]
        )
        if not mapping:
            return data
        for (container, key), text in zip(slots, masked):
            _set(container, key, text)

        if not isinstance(metadata, dict):
            metadata = data["metadata"] = {}
        ref = uuid.uuid4().hex
        metadata[_REF_KEY] = ref
        self._request_maps[ref] = mapping
        while len(self._request_maps) > self._max_inflight:
            self._request_maps.popitem(last=False)
        return data

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, Any],
        original_exception: Exception,
        user_api_key_dict: Any,
        traceback_str: str | None = None,
    ) -> None:
        self._pop_map(request_data)

    async def async_post_call_success_hook(
        self,
        data: dict[str, Any],
        user_api_key_dict: Any,
        response: Any,
    ) -> Any:
        mapping = self._pop_map(data)
        if mapping:
            json_mapping = _json_safe(mapping)
            messages = [
                m for c in _get(response, "choices") or [] if (m := _get(c, "message")) is not None
            ]
            for container, key in _text_slots(messages):
                values = json_mapping if key == "arguments" else mapping
                _set(container, key, self._protector.restore(_get(container, key), values))
        return response

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: Any,
        response: Any,
        request_data: dict[str, Any],
    ) -> AsyncIterator[Any]:
        mapping = self._pop_map(request_data)
        if not mapping:
            async for chunk in response:
                yield chunk
            return

        json_mapping = _json_safe(mapping)
        # One restorer per (choice, field, tool call): they interleave in the stream.
        restorers: dict[tuple[int, str, int], PiiStreamRestorer] = {}

        def restore(slot: tuple[int, str, int], container: Any, key: str, final: bool) -> None:
            text = _get(container, key)
            restorer = restorers.get(slot)
            if isinstance(text, str) and text:
                if restorer is None:
                    values = json_mapping if key == "arguments" else mapping
                    restorer = restorers[slot] = PiiStreamRestorer(values)
                out = restorer.feed(text)
            elif final and restorer is not None:
                out = ""
            else:
                return
            if final:
                out += restorer.flush()
            _set(container, key, out)

        async for chunk in response:
            for choice in _get(chunk, "choices") or []:
                delta = _get(choice, "delta")
                if delta is None:
                    continue
                index = _get(choice, "index") or 0
                final = _get(choice, "finish_reason") is not None
                restore((index, "content", 0), delta, "content", final)
                for call in _get(delta, "tool_calls") or []:
                    function = _get(call, "function")
                    if function is not None:
                        slot = (index, "tool", _get(call, "index") or 0)
                        restore(slot, function, "arguments", final)
            yield chunk
