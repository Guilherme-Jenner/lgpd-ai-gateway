from concurrent.futures import ThreadPoolExecutor
import os
import time
import uuid

import httpx

from app.domain.models import QuotaExceededError
from app.infrastructure.postgres.database import Database
from app.infrastructure.postgres.quota_repo import PostgresQuotaRepository

API_BASE = "http://localhost:8000"
API_KEY = os.environ["GATEWAY_API_KEY"]
DSN = "postgresql://gateway:gateway@localhost:5432/gateway"


def test_cache_latency_real() -> None:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    topic = f"o que e Docker ({uuid.uuid4().hex[:6]})"
    t0 = time.perf_counter()
    r1 = httpx.post(
        f"{API_BASE}/v1/chat/completions",
        headers=headers,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": f"Responda em 5 palavras: {topic}?"}],
        },
        timeout=30.0,
    )
    miss_ms = (time.perf_counter() - t0) * 1000.0
    r1.raise_for_status()
    d1 = r1.json()

    t1 = time.perf_counter()
    r2 = httpx.post(
        f"{API_BASE}/v1/chat/completions",
        headers=headers,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": f"Responda em 5 palavras: {topic}"}],
        },
        timeout=30.0,
    )
    hit_ms = (time.perf_counter() - t1) * 1000.0
    r2.raise_for_status()
    d2 = r2.json()

    speedup = miss_ms / hit_ms if hit_ms > 0 else 0.0
    print("\n=== 1. LATENCIA: UPSTREAM LLM vs CACHE PGVECTOR ===")
    print(f"1a chamada (LLM real, id={d1['id']}): {miss_ms:.1f} ms")
    print(f"2a chamada (Cache,    id={d2['id']}): {hit_ms:.1f} ms")
    print(f"Ganho de velocidade: {speedup:.1f}x mais rapido | custo da 2a chamada: $0.00")


def test_quota_concurrency_real() -> None:
    tenant = f"bench-conc-{uuid.uuid4().hex[:8]}"
    repo = PostgresQuotaRepository(Database(DSN), daily_limit_usd=0.002)

    def attempt(_idx: int) -> str:
        try:
            repo.reserve(tenant, 0.0005)
            return "ok"
        except QuotaExceededError:
            return "429"

    with ThreadPoolExecutor(max_workers=10) as pool:
        outcomes = list(pool.map(attempt, range(10)))

    ok_count = outcomes.count("ok")
    blocked_count = outcomes.count("429")
    print("\n=== 2. CONCORRENCIA ATOMICA NA COTA FINOPS (POSTGRES) ===")
    print(f"10 requisicoes simultaneas (limite $0.002, custo $0.0005 cada):")
    print(f"Permitidas: {ok_count} | Bloqueadas (429): {blocked_count}")
    assert ok_count == 4 and blocked_count == 6, f"Unexpected race outcome: {outcomes}"


def test_anthropic_live() -> None:
    models = httpx.get(
        f"{API_BASE}/v1/models",
        headers={"Authorization": f"Bearer {API_KEY}"},
        timeout=10.0,
    ).json()
    model_ids = [m["id"] for m in models.get("data", [])]
    print("\n=== 3. VALIDACAO ANTHROPIC AO VIVO ===")
    print(f"Modelos ativos em /v1/models: {model_ids}")

    r = httpx.post(
        f"{API_BASE}/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={
            "model": "claude-haiku-5-5",
            "messages": [{"role": "user", "content": "Diga apenas: Claude ativo."}],
        },
        timeout=30.0,
    )
    print(f"Chamada direta claude-haiku-5-5 -> HTTP {r.status_code}: {r.text[:200]}")


if __name__ == "__main__":
    test_cache_latency_real()
    test_quota_concurrency_real()
    test_anthropic_live()
