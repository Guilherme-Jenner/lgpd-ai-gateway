import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import time

import httpx

from app.domain.models import ChatMessage, ChatRequest
from app.infrastructure.pii.br_protector import BrPiiProtector
from app.infrastructure.pii.validators import digits_only
from app.infrastructure.postgres.embeddings import HashEmbeddingAdapter
from app.infrastructure.postgres.pgvector_cache import InMemorySemanticCache
from app.infrastructure.providers.fallback_provider import FallbackLlmProvider
from app.infrastructure.providers.gemini_provider import GeminiLlmProvider

DATASET_PATH = Path(__file__).with_name("dataset_br.json")


@dataclass(frozen=True, slots=True)
class EvalSummary:
    pii_cases: int
    expected_items: int
    masked_hits: int
    false_positives: int
    roundtrip_failures: int
    avg_latency_ms: float
    p95_latency_ms: float
    cache_pairs: int
    cache_correct: int
    fallback_429_ok: bool
    fallback_503_ok: bool
    known_gaps: int
    open_gaps: int

    @property
    def recall(self) -> float:
        return self.masked_hits / self.expected_items if self.expected_items else 1.0

    @property
    def cache_accuracy(self) -> float:
        return self.cache_correct / self.cache_pairs if self.cache_pairs else 1.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


async def _eval_cache(pairs: list[dict[str, object]]) -> int:
    correct = 0
    embedder = HashEmbeddingAdapter(dims=64)
    for pair in pairs:
        cache = InMemorySemanticCache(embedder=embedder, threshold=0.90)
        q1 = str(pair["q1"])
        q2 = str(pair["q2"])
        should_hit = bool(pair["should_hit"])
        await cache.store("eval-tenant", q1, "gemini-3.1-flash-lite", f"resp:{q1}")
        got = await cache.lookup("eval-tenant", q2, "gemini-3.1-flash-lite")
        if (got is not None) == should_hit:
            correct += 1
    return correct


async def _eval_fallback(status_code: int) -> bool:
    def failing(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="simulated upstream error")

    def healthy(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "fallback ok"}]}}]},
        )

    primary = GeminiLlmProvider(
        api_key="eval-key",
        model_name="gemini-3-flash-preview",
        transport=httpx.MockTransport(failing),
    )
    secondary = GeminiLlmProvider(
        api_key="eval-key",
        model_name="gemini-3.1-flash-lite",
        transport=httpx.MockTransport(healthy),
    )
    chain = FallbackLlmProvider([("primary", primary), ("secondary", secondary)])
    res = await chain.complete(
        ChatRequest(
            model="gemini-3-flash-preview",
            messages=[ChatMessage(role="user", content="Teste de resiliencia")],
        )
    )
    return res.content == "fallback ok" and res.provider == "gemini:gemini-3.1-flash-lite"


def run_all_evals(dataset_path: Path = DATASET_PATH) -> EvalSummary:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    pii_cases = data["pii_cases"]
    cache_pairs = data["cache_pairs"]

    protector = BrPiiProtector(enable_ner=True)
    open_gaps = sum(
        gap["secret"] in protector.mask_texts([gap["text"]])[0][0] for gap in data["known_gaps"]
    )
    expected_items = 0
    masked_hits = 0
    false_positives = 0
    roundtrip_failures = 0
    latencies_ms: list[float] = []

    for case in pii_cases:
        text = case["text"]
        t0 = time.perf_counter()
        masked_msgs, mapping, _ = protector.mask_messages([ChatMessage(role="user", content=text)])
        restored = protector.restore(masked_msgs[0].content, mapping)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        masked_text = masked_msgs[0].content
        for secret in case["expected_masked"]:
            expected_items += 1
            if secret not in masked_text:
                masked_hits += 1
        for safe_token in case["must_preserve"]:
            if safe_token not in masked_text:
                false_positives += 1
        if case.get("allow_canonical_format"):
            if digits_only(restored) != digits_only(text):
                roundtrip_failures += 1
        elif restored != text:
            roundtrip_failures += 1

    cache_correct = asyncio.run(_eval_cache(cache_pairs))
    fb_429 = asyncio.run(_eval_fallback(429))
    fb_503 = asyncio.run(_eval_fallback(503))

    return EvalSummary(
        pii_cases=len(pii_cases),
        expected_items=expected_items,
        masked_hits=masked_hits,
        false_positives=false_positives,
        roundtrip_failures=roundtrip_failures,
        avg_latency_ms=sum(latencies_ms) / len(latencies_ms),
        p95_latency_ms=_percentile(latencies_ms, 95),
        cache_pairs=len(cache_pairs),
        cache_correct=cache_correct,
        fallback_429_ok=fb_429,
        fallback_503_ok=fb_503,
        known_gaps=len(data["known_gaps"]),
        open_gaps=open_gaps,
    )


def main() -> None:
    s = run_all_evals()
    print("Suite de regressao escrita pelos autores: nao estima recall em textos reais.")
    print("| Metrica | Resultado |")
    print("| --- | --- |")
    print(f"| Dados sensiveis mascarados (regressao) | {s.masked_hits}/{s.expected_items} |")
    print(f"| Falsos positivos (regressao) | {s.false_positives} |")
    print(f"| Falhas de restauracao | {s.roundtrip_failures} |")
    print(f"| Lacunas conhecidas ainda abertas | {s.open_gaps}/{s.known_gaps} |")
    print(f"| Latencia media / P95 do filtro | {s.avg_latency_ms:.3f} / {s.p95_latency_ms:.3f} ms |")
    print(f"| Pares de cache corretos (embedder local) | {s.cache_correct}/{s.cache_pairs} |")
    print(f"| Fallback 429 / 503 (simulado) | {s.fallback_429_ok} / {s.fallback_503_ok} |")


if __name__ == "__main__":
    main()
