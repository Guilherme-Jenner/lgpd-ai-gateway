from collections.abc import Callable, Iterator
from dataclasses import replace
import json
import re
from typing import Any

from app.domain.models import ChatMessage
from lgpd_guard.protector import BrPiiProtector as _CoreBrPiiProtector

_JSON_STR_RE = re.compile(r'"(?:\\.|[^"\\])*"')


def _try_parse_json_container(raw: str) -> dict[str, Any] | list[Any] | None:
    stripped = raw.lstrip()
    if not stripped.startswith(("{", "[")):
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, (dict, list)) else None


def _split_embedded_json(raw: str) -> list[tuple[bool, Any]]:
    """Split text into plain-text segments and embedded JSON object/array segments."""
    decoder = json.JSONDecoder()
    segments: list[tuple[bool, Any]] = []
    pos = 0
    length = len(raw)
    while pos < length:
        next_obj = raw.find("{", pos)
        next_arr = raw.find("[", pos)
        candidates = [i for i in (next_obj, next_arr) if i != -1]
        if not candidates:
            break
        idx = min(candidates)
        try:
            parsed, end_idx = decoder.raw_decode(raw, idx)
        except ValueError:
            segments.append((False, raw[pos : idx + 1]))
            pos = idx + 1
            continue
        if isinstance(parsed, (dict, list)) and parsed:
            if idx > pos:
                segments.append((False, raw[pos:idx]))
            segments.append((True, parsed))
            pos = end_idx
        else:
            segments.append((False, raw[pos:end_idx]))
            pos = end_idx
    if pos < length:
        segments.append((False, raw[pos:]))
    return segments


def _collect_json_texts(
    node: Any, key: str | None, out: list[str]
) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            _collect_json_texts(v, str(k), out)
    elif isinstance(node, list):
        for item in node:
            _collect_json_texts(item, key, out)
    elif isinstance(node, str):
        out.append(f"{key}: {node}" if key else node)
    elif isinstance(node, int) and not isinstance(node, bool):
        prefix = f"{key}: " if key else ""
        out.append(f"{prefix}{node}")


def _rebuild_json(
    node: Any, key: str | None, it: Iterator[str]
) -> Any:
    if isinstance(node, dict):
        return {k: _rebuild_json(v, str(k), it) for k, v in node.items()}
    if isinstance(node, list):
        return [_rebuild_json(item, key, it) for item in node]
    if isinstance(node, str):
        prefix = f"{key}: " if key else ""
        masked = next(it)
        if not prefix:
            return masked
        return masked[len(prefix) :] if masked.startswith(prefix) else node
    if isinstance(node, int) and not isinstance(node, bool):
        prefix = f"{key}: " if key else ""
        original = f"{prefix}{node}"
        masked = next(it)
        if masked != original and (not prefix or masked.startswith(prefix)):
            return masked[len(prefix) :]
        return node
    return node


class BrPiiProtector(_CoreBrPiiProtector):
    """Gateway adapter around lgpd_guard.BrPiiProtector."""

    def mask_messages(
        self, messages: list[ChatMessage]
    ) -> tuple[list[ChatMessage], dict[str, str], list[str]]:
        texts: list[str] = []
        content_rebuilders: list[Callable[[Iterator[str]], str | None]] = []
        tool_rebuilders: list[Callable[[Iterator[str]], str]] = []

        for msg in messages:
            if isinstance(msg.content, str):
                segments = _split_embedded_json(msg.content)
                if any(is_json for is_json, _ in segments):
                    for is_json, seg in segments:
                        if is_json:
                            _collect_json_texts(seg, None, texts)
                        else:
                            texts.append(seg)

                    def _rebuild_mixed(
                        it: Iterator[str], segs: list[tuple[bool, Any]] = segments
                    ) -> str:
                        parts: list[str] = []
                        for is_json, seg in segs:
                            if is_json:
                                parts.append(
                                    json.dumps(_rebuild_json(seg, None, it), ensure_ascii=False)
                                )
                            else:
                                parts.append(next(it))
                        return "".join(parts)

                    content_rebuilders.append(_rebuild_mixed)
                else:
                    texts.append(msg.content)
                    content_rebuilders.append(lambda it: next(it))
            else:
                content_rebuilders.append(lambda _it, c=msg.content: c)

            for tc in msg.tool_calls:
                parsed_args = _try_parse_json_container(tc.arguments)
                if parsed_args is not None:
                    _collect_json_texts(parsed_args, None, texts)
                    tool_rebuilders.append(
                        lambda it, p=parsed_args: json.dumps(
                            _rebuild_json(p, None, it), ensure_ascii=False
                        )
                    )
                else:
                    literals = _JSON_STR_RE.findall(tc.arguments)
                    valid_lits: list[str] = []
                    decoded: list[str] = []
                    for lit in literals:
                        try:
                            val = json.loads(lit)
                        except ValueError:
                            continue
                        if isinstance(val, str):
                            valid_lits.append(lit)
                            decoded.append(val)
                    texts.extend(decoded)

                    def _rebuild_raw(
                        it: Iterator[str], lits: list[str] = valid_lits, raw: str = tc.arguments
                    ) -> str:
                        if not lits:
                            return raw
                        masked_lits = iter(json.dumps(next(it), ensure_ascii=False) for _ in lits)
                        valid_set = iter(lits)
                        current_target = next(valid_set, None)

                        def _sub(match: re.Match[str]) -> str:
                            nonlocal current_target
                            tok = match.group(0)
                            if tok == current_target:
                                current_target = next(valid_set, None)
                                return next(masked_lits)
                            return tok

                        return _JSON_STR_RE.sub(_sub, raw)

                    tool_rebuilders.append(_rebuild_raw)

        if not texts:
            return list(messages), {}, []

        masked_texts, mapping, detections = self.mask_texts(texts)
        it = iter(masked_texts)
        c_it = iter(content_rebuilders)
        t_it = iter(tool_rebuilders)
        masked_messages: list[ChatMessage] = []
        for msg in messages:
            new_content = next(c_it)(it)
            new_calls = tuple(
                replace(tc, arguments=next(t_it)(it)) for tc in msg.tool_calls
            )
            masked_messages.append(
                replace(msg, content=new_content, tool_calls=new_calls)
            )
        return masked_messages, mapping, detections
