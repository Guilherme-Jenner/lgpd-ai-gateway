import asyncio
import json
import logging
import os
import statistics
import time
import uuid

import httpx

from app.infrastructure.config import load_dotenv_if_present


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(round((pct / 100.0) * (len(sorted_values) - 1))))
    return sorted_values[idx]


async def run_https_edge_controls(base_url: str, api_key: str) -> dict[str, object]:
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(base_url=base_url, verify=False, timeout=10.0) as client:
        # 1. Burst 40 requests with distinct spoofed X-Forwarded-For headers
        t0 = time.perf_counter()
        responses = await asyncio.gather(
            *[
                client.get(
                    "/v1/models",
                    headers={**headers, "X-Forwarded-For": f"198.51.100.{i + 1}"},
                )
                for i in range(40)
            ]
        )
        burst_ms = (time.perf_counter() - t0) * 1000.0
        codes = [r.status_code for r in responses]
        ok_count = codes.count(200)
        limited_count = codes.count(429)

        sample_429 = next((r for r in responses if r.status_code == 429), None)
        hsts_on_429 = bool(
            sample_429 and sample_429.headers.get("strict-transport-security")
        )
        nosniff_on_429 = (
            sample_429.headers.get("x-content-type-options") if sample_429 else None
        )
        retry_after = sample_429.headers.get("retry-after") if sample_429 else None

        # 2. Verify /health is also rate-limited when bucket is exhausted (burst 10 concurrent)
        health_burst = await asyncio.gather(*[client.get("/health") for _ in range(10)])
        health_429_count = [r.status_code for r in health_burst].count(429)

        # 3. Wait for bucket recovery, then test >1MB payload blocked by Nginx with 413 JSON
        await asyncio.sleep(2.2)
        recovery = await client.get("/v1/models", headers=headers)
        oversized = await client.post(
            "/xray/preview",
            headers=headers,
            content=b'{"text":"' + (b"A" * 1_100_000) + b'"}',
        )

    return {
        "burst_total": 40,
        "spoofed_xff_ignored": limited_count > 0,
        "ok_200": ok_count,
        "rate_limited_429": limited_count,
        "burst_elapsed_ms": round(burst_ms, 1),
        "hsts_on_429": hsts_on_429,
        "nosniff_on_429": nosniff_on_429,
        "retry_after": retry_after,
        "health_rate_limited_429": health_429_count,
        "recovery_status": recovery.status_code,
        "oversized_1_1mb_status": oversized.status_code,
        "oversized_hsts": bool(oversized.headers.get("strict-transport-security")),
    }


async def run_https_concurrent_pii_preview(base_url: str, api_key: str) -> dict[str, object]:
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "text": (
            "Cliente: Maria da Silva, CPF 529.982.247-25, CNPJ 12.ABC.345/01DE-35, "
            "email maria@empresa.com.br, telefone (11) 99887-7665."
        )
    }
    latencies_ms: list[float] = []
    statuses: list[int] = []

    async with httpx.AsyncClient(base_url=base_url, verify=False, timeout=10.0) as client:
        # 20 concurrent requests across 2 waves (40 total) within rate-limit allowance
        for wave in range(2):
            if wave > 0:
                await asyncio.sleep(2.2)

            async def one_preview() -> None:
                t0 = time.perf_counter()
                r = await client.post("/xray/preview", headers=headers, json=payload)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                statuses.append(r.status_code)

            await asyncio.gather(*[one_preview() for _ in range(20)])

    latencies_ms.sort()
    return {
        "requests": len(statuses),
        "concurrency": 20,
        "ok_200": statuses.count(200),
        "errors": len(statuses) - statuses.count(200),
        "p50_ms": round(statistics.median(latencies_ms), 2),
        "p95_ms": round(_percentile(latencies_ms, 95), 2),
        "p99_ms": round(_percentile(latencies_ms, 99), 2),
    }


async def run_postgres_gateway_load(dsn: str, audit_secret: str) -> dict[str, object]:
    """Concurrent load against real PostgreSQL (audit + quota + pgvector cache) + Stub LLM."""
    saved_env = os.environ.copy()
    tenant = f"load-pg-{uuid.uuid4().hex[:8]}"
    storage = None
    try:
        os.environ["ALLOW_STUB_FALLBACK"] = "true"
        os.environ["GATEWAY_API_KEY"] = ""
        os.environ["TENANT_API_KEYS_JSON"] = ""
        os.environ["GEMINI_API_KEY"] = ""
        os.environ["GEMINI_KEY"] = ""
        os.environ["OPENAI_API_KEY"] = ""
        os.environ["ANTHROPIC_API_KEY"] = ""
        os.environ["DATABASE_URL"] = dsn
        os.environ["AUDIT_HMAC_SECRET"] = audit_secret
        os.environ["ALLOW_ANONYMOUS_TENANTS"] = "true"
        os.environ["DAILY_QUOTA_USD"] = "100.0"
        os.environ["WEEKLY_QUOTA_USD"] = "500.0"
        os.environ["MONTHLY_QUOTA_USD"] = "1000.0"
        os.environ["GLOBAL_DAILY_QUOTA_USD"] = "1000.0"

        from app.api.dependencies import get_storage
        from app.main import create_app

        get_storage.cache_clear()
        test_app = create_app()
        storage = get_storage()
        global_before: dict[str, float] = {}
        if storage.db is not None:
            with storage.db.connection() as conn:
                global_before = dict(
                    conn.execute(
                        "SELECT period_key, spent_usd FROM tenant_period_quota WHERE tenant_id = '__global__'"
                    ).fetchall()
                )

        headers = {"Authorization": f"Bearer {tenant}"}
        chat_payload = {
            "model": "auto",
            "messages": [
                {
                    "role": "user",
                    "content": "Cliente: Joao Souza, CPF 529.982.247-25, email joao@exemplo.com.br.",
                }
            ],
        }
        stream_payload = {**chat_payload, "stream": True}

        sem = asyncio.Semaphore(20)
        chat_latencies: list[float] = []
        statuses: list[int] = []
        restored_ok = 0

        transport = httpx.ASGITransport(app=test_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            async def one_chat(idx: int) -> None:
                nonlocal restored_ok
                async with sem:
                    t0 = time.perf_counter()
                    if idx % 4 == 0:
                        r = await client.post(
                            "/v1/chat/completions", headers=headers, json=stream_payload
                        )
                        body_text = r.text
                    else:
                        r = await client.post(
                            "/v1/chat/completions", headers=headers, json=chat_payload
                        )
                        body_text = r.text
                    chat_latencies.append((time.perf_counter() - t0) * 1000.0)
                    statuses.append(r.status_code)
                    if "529.982.247-25" in body_text and "joao@exemplo.com.br" in body_text:
                        restored_ok += 1

            async def one_read(idx: int) -> None:
                async with sem:
                    if idx % 3 == 0:
                        r = await client.get("/v1/usage", headers=headers)
                    elif idx % 3 == 1:
                        r = await client.get("/v1/audit?limit=10", headers=headers)
                    else:
                        r = await client.get("/xray/traces?limit=10", headers=headers)
                    statuses.append(r.status_code)

            t_start = time.perf_counter()
            await asyncio.gather(
                *[one_chat(i) for i in range(80)],
                *[one_read(i) for i in range(40)],
            )
            total_s = time.perf_counter() - t_start

        chat_latencies.sort()
        return {
            "total_requests": len(statuses),
            "chat_requests": 80,
            "read_requests": 40,
            "concurrency": 20,
            "ok_200": statuses.count(200),
            "errors": len(statuses) - statuses.count(200),
            "pii_restored_count": restored_ok,
            "total_s": round(total_s, 3),
            "rps": round(len(statuses) / total_s, 1),
            "chat_p50_ms": round(statistics.median(chat_latencies), 2),
            "chat_p95_ms": round(_percentile(chat_latencies, 95), 2),
            "chat_p99_ms": round(_percentile(chat_latencies, 99), 2),
        }
    finally:
        if storage is not None and storage.db is not None:
            try:
                with storage.db.connection() as conn:
                    conn.execute("DELETE FROM lgpd_audit WHERE tenant_id = %s", (tenant,))
                    conn.execute("DELETE FROM tenant_period_quota WHERE tenant_id = %s", (tenant,))
                    conn.execute("DELETE FROM semantic_cache WHERE tenant_id = %s", (tenant,))
                    conn.execute("DELETE FROM lgpd_xray_traces WHERE tenant_id = %s", (tenant,))
                    conn.execute("DELETE FROM tenant_period_quota WHERE tenant_id = '__global__'")
                    for pkey, pusd in global_before.items():
                        conn.execute(
                            "INSERT INTO tenant_period_quota (tenant_id, period_key, spent_usd)"
                            " VALUES ('__global__', %s, %s)",
                            (pkey, pusd),
                        )
            finally:
                storage.db.close()
        os.environ.clear()
        os.environ.update(saved_env)
        from app.api.dependencies import get_storage

        get_storage.cache_clear()


async def run_in_memory_gateway_throughput() -> dict[str, object]:
    saved_env = os.environ.copy()
    try:
        os.environ["ALLOW_STUB_FALLBACK"] = "true"
        os.environ["GATEWAY_API_KEY"] = ""
        os.environ["TENANT_API_KEYS_JSON"] = ""
        os.environ["GEMINI_API_KEY"] = ""
        os.environ["GEMINI_KEY"] = ""
        os.environ["OPENAI_API_KEY"] = ""
        os.environ["ANTHROPIC_API_KEY"] = ""
        os.environ["DATABASE_URL"] = ""
        os.environ["ALLOW_ANONYMOUS_TENANTS"] = "true"
        os.environ["DAILY_QUOTA_USD"] = "100.0"
        os.environ["WEEKLY_QUOTA_USD"] = "500.0"
        os.environ["MONTHLY_QUOTA_USD"] = "1000.0"
        os.environ["GLOBAL_DAILY_QUOTA_USD"] = "1000.0"

        from app.api.dependencies import get_storage
        from app.main import create_app

        get_storage.cache_clear()
        test_app = create_app()

        payload = {
            "model": "auto",
            "messages": [
                {
                    "role": "user",
                    "content": "Cliente: Joao Souza, CPF 529.982.247-25, email joao@exemplo.com.br.",
                }
            ],
        }
        headers = {"Authorization": "Bearer load-tenant"}
        total_requests = 200
        concurrency = 20
        sem = asyncio.Semaphore(concurrency)
        latencies_ms: list[float] = []
        statuses: list[int] = []

        transport = httpx.ASGITransport(app=test_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            async def one_call(idx: int) -> None:
                async with sem:
                    t0 = time.perf_counter()
                    r = await client.post("/v1/chat/completions", headers=headers, json=payload)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    statuses.append(r.status_code)
                    if idx % 5 == 0:
                        r_tr = await client.get("/xray/traces", headers=headers)
                        r_au = await client.get("/v1/audit", headers=headers)
                        statuses.extend([r_tr.status_code, r_au.status_code])

            t_start = time.perf_counter()
            await asyncio.gather(*[one_call(i) for i in range(total_requests)])
            total_s = time.perf_counter() - t_start

        latencies_ms.sort()
        return {
            "chat_requests": total_requests,
            "total_requests_with_reads": len(statuses),
            "concurrency": concurrency,
            "ok_200": statuses.count(200),
            "errors": len(statuses) - statuses.count(200),
            "total_s": round(total_s, 3),
            "rps": round(len(statuses) / total_s, 1),
            "chat_p50_ms": round(statistics.median(latencies_ms), 2),
            "chat_p95_ms": round(_percentile(latencies_ms, 95), 2),
            "chat_p99_ms": round(_percentile(latencies_ms, 99), 2),
        }
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        from app.api.dependencies import get_storage

        get_storage.cache_clear()


async def main() -> None:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("lgpd_gateway").setLevel(logging.WARNING)
    load_dotenv_if_present()
    base_url = os.getenv("LOAD_TEST_URL", "https://127.0.0.1:8443")
    api_key = os.getenv("GATEWAY_API_KEY", "").strip()
    audit_secret = os.getenv("AUDIT_HMAC_SECRET", "load-test-secret").strip()
    dsn = os.getenv("LOAD_TEST_DSN", "postgresql://gateway:gateway@127.0.0.1:5432/gateway")
    if not api_key:
        raise SystemExit("GATEWAY_API_KEY nao definida no .env")

    await asyncio.sleep(2.2)
    edge_res = await run_https_edge_controls(base_url, api_key)
    await asyncio.sleep(2.2)
    https_res = await run_https_concurrent_pii_preview(base_url, api_key)
    pg_res = await run_postgres_gateway_load(dsn, audit_secret)
    mem_res = await run_in_memory_gateway_throughput()

    print(
        json.dumps(
            {
                "https_edge_controls": edge_res,
                "https_concurrent_pii_preview": https_res,
                "postgres_concurrent_load": pg_res,
                "in_memory_concurrent_load": mem_res,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
