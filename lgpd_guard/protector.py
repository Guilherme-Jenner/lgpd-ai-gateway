from collections.abc import Callable, Iterable, Sequence
import json
import re

from .ner import ADDRESS_PATTERNS, PERSON_PATTERNS
from .patterns import RULES, Rule

# Receives a text (known PII already replaced by tags), returns (start, end, kind) spans.
NameDetector = Callable[[str], Iterable[tuple[int, int, str]]]

_TAG_PATTERN = re.compile(r"<[A-Z_]+_\d+>")
_MAX_PROPAGATED_NAMES = 100


def json_safe_mapping(mapping: dict[str, str]) -> dict[str, str]:
    """Escape values so restoring inside JSON strings keeps the JSON valid."""
    return {tag: json.dumps(raw, ensure_ascii=False)[1:-1] for tag, raw in mapping.items()}


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


class BrPiiProtector:
    """Reversible masking of Brazilian PII.

    ``enable_ner`` turns on contextual patterns for names and addresses. ``name_detector`` adds
    a statistical model for names without context; its errors propagate, so nothing is sent
    unmasked when the model fails.
    """

    def __init__(
        self, enable_ner: bool = False, name_detector: NameDetector | None = None
    ) -> None:
        self._enable_ner = enable_ner
        self._name_detector = name_detector

    def mask_texts(
        self, texts: Sequence[str]
    ) -> tuple[list[str], dict[str, str], list[str]]:
        mapping: dict[str, str] = {}
        seen_canonical: dict[tuple[str, str], str] = {}
        counters: dict[str, int] = {}
        detections: list[str] = []

        def register_tag(kind: str, raw: str, canonical: str) -> str:
            existing = seen_canonical.get((kind, canonical))
            if existing is not None:
                return existing
            counters[kind] = counters.get(kind, 0) + 1
            tag = f"<{kind}_{counters[kind]}>"
            seen_canonical[(kind, canonical)] = tag
            mapping[tag] = raw
            if kind not in detections:
                detections.append(kind)
            return tag

        def apply_rule(rule: Rule, text: str) -> str:
            def replace(match: re.Match[str]) -> str:
                if not rule.accepts(text, match):
                    return match.group(0)
                if match.lastindex:
                    raw = match.group(1)
                    prefix = match.group(0)[: match.start(1) - match.start(0)]
                    return prefix + register_tag(rule.kind, raw, rule.canonical(raw))
                raw = match.group(0)
                return register_tag(rule.kind, raw, rule.canonical(raw))

            return rule.pattern.sub(replace, text)

        def mask_person(match: re.Match[str]) -> str:
            name = match.group(1)
            prefix = match.group(0)[: match.start(1) - match.start(0)]
            return prefix + register_tag("PERSON", name, _squash(name))

        def mask_address(match: re.Match[str]) -> str:
            raw = match.group(0)
            return register_tag("ADDRESS", raw, _squash(raw))

        def mask_detected_names(text: str, detector: NameDetector) -> str:
            tags = [m.span() for m in _TAG_PATTERN.finditer(text)]
            out: list[str] = []
            pos = 0
            for start, end, kind in sorted(detector(text)):
                if start < pos or any(start < t_end and end > t_start for t_start, t_end in tags):
                    continue
                name = text[start:end]
                out += (text[pos:start], register_tag(kind, name, _squash(name)))
                pos = end
            return "".join(out) + text[pos:]

        masked: list[str] = []
        for text in texts:
            for rule in RULES:
                text = apply_rule(rule, text)
            # Whole addresses first: the model would cut them into separate places.
            if self._enable_ner:
                for pattern in ADDRESS_PATTERNS:
                    text = pattern.sub(mask_address, text)
            # Then the model, before the name patterns, so that it sees whole names.
            if self._name_detector is not None:
                text = mask_detected_names(text, self._name_detector)
            if self._enable_ner:
                for pattern in PERSON_PATTERNS:
                    text = pattern.sub(mask_person, text)
            masked.append(text)

        return self._propagate_names(masked, seen_canonical), mapping, detections

    @staticmethod
    def _propagate_names(
        texts: list[str], seen_canonical: dict[tuple[str, str], str]
    ) -> list[str]:
        """A full name found once is masked wherever else it appears in the same request."""
        names = [c for kind, c in seen_canonical if kind == "PERSON" and " " in c]
        names = sorted(names, key=len, reverse=True)[:_MAX_PROPAGATED_NAMES]
        if not names:
            return texts
        pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(r"\s{1,3}".join(map(re.escape, n.split())) for n in names)
            + r")(?!\w)",
            re.IGNORECASE,
        )

        def replace(match: re.Match[str]) -> str:
            return seen_canonical.get(("PERSON", _squash(match.group(0))), match.group(0))

        return [pattern.sub(replace, text) for text in texts]

    def restore(
        self, text: str, mapping: dict[str, str], *, json_safe: bool = False
    ) -> str:
        if not mapping:
            return text
        active = json_safe_mapping(mapping) if json_safe else mapping
        return _TAG_PATTERN.sub(lambda m: active.get(m.group(0), m.group(0)), text)
