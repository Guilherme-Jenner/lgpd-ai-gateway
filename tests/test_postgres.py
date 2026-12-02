"""Runs only with TEST_DATABASE_URL pointing to a disposable database with pgvector."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os

import pytest

from app.domain.models import GatewayTrace, QuotaExceededError, QuotaLimits
from app.infrastructure.postgres.audit_repo import PostgresAuditRepository
from app.infrastructure.postgres.database import MIGRATIONS, Database
from app.infrastructure.postgres.embeddings import HashEmbeddingAdapter
from app.infrastructure.postgres.pgvector_cache import PgVectorSemanticCache
from app.infrastructure.postgres.quota_repo import PostgresQuotaRepository
from app.infrastructure.postgres.trace_repo import PostgresTraceStore

DSN = os.getenv("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")


@pytest.fixture
def db():
    database = Database(DSN)
    with database.connection() as conn:
        conn.execute("TRUNCATE semantic_cache, tenant_period_quota, lgpd_audit, lgpd_xray_traces")
    yield database
    database.close()


def test_migrations_run_once_even_with_concurrent_workers(db):
    with db.connection() as conn:
        conn.execute(
            "DROP TABLE schema_version, semantic_cache, tenant_period_quota, lgpd_audit, lgpd_xray_traces"
        )

    def start(_):
        worker = Database(DSN)
        with worker.connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0]
        worker.close()
        return count

    with ThreadPoolExecutor(6) as pool:
        assert list(pool.map(start, range(6))) == [len(MIGRATIONS)] * 6


def test_migration_keeps_data_of_the_first_schema(db):
    with db.connection() as conn:
        conn.execute(
            "DROP TABLE schema_version, semantic_cache, tenant_period_quota, lgpd_audit, lgpd_xray_traces"
        )
        conn.execute(MIGRATIONS[0])  # what an unversioned install has
        conn.execute("INSERT INTO tenant_period_quota VALUES ('t', 'daily:x', 0.5)")
    upgraded = Database(DSN)
    assert PostgresQuotaRepository(upgraded).spent("t") == {"daily:x": 0.5}
    upgraded.close()


def test_audit_persists_searches_and_expires(db):
    PostgresAuditRepository(db, "s").record_masked("a", {"<CPF_1>": "529.982.247-25"})
    restarted = PostgresAuditRepository(db, "s", retention_days=1)
    assert [e.rule for e in restarted.search("a", "52998224725", 10)] == ["CPF"]
    assert restarted.search("b", "52998224725", 10) == []
    with db.connection() as conn:
        raw = str(conn.execute("SELECT * FROM lgpd_audit").fetchall())
        assert "529" not in raw.replace(restarted.hash_value("a", "52998224725"), "")
        conn.execute("UPDATE lgpd_audit SET created_at = NOW() - INTERVAL '2 days'")
    assert restarted.purge_expired() == 1
    assert restarted.list_events("a", 10) == []
    with pytest.raises(ValueError):
        PostgresAuditRepository(db, "")


def test_cache_expires_isolates_and_ignores_other_embedders(db):
    cache = PgVectorSemanticCache(db, HashEmbeddingAdapter(dims=768), ttl_seconds=3600)

    async def run():
        await cache.store("a", "qual o horario", "m", "8h")
        assert await cache.lookup("a", "Qual o horario?", "m") == "8h"
        assert await cache.lookup("b", "qual o horario", "m") is None
        assert await cache.lookup("a", "qual o horario 2", "m") is None
        with db.connection() as conn:
            conn.execute("UPDATE semantic_cache SET embedder = 'other'")
        assert await cache.lookup("a", "qual o horario", "m") is None
        with db.connection() as conn:
            conn.execute("UPDATE semantic_cache SET embedder = %s, created_at = NOW() - INTERVAL '2 hours'",
                         (HashEmbeddingAdapter(dims=768).name,))
        assert await cache.lookup("a", "qual o horario", "m") is None
        assert cache.purge_expired() == 1
        await cache.store("a", "x", "m", "y")
        assert await cache.clear("b") == 0
        assert await cache.clear("a") == 1

    asyncio.run(run())


def test_quota_is_atomic_under_concurrency_and_rolls_back(db):
    quota = PostgresQuotaRepository(
        db,
        default_limits=QuotaLimits(daily_usd=1.0, weekly_usd=0.002, monthly_usd=1.0),
        global_daily_limit_usd=1.0,
    )

    def attempt(_):
        try:
            return quota.reserve("t", 0.0005)
        except QuotaExceededError:
            return None

    with ThreadPoolExecutor(10) as pool:
        reservations = [r for r in pool.map(attempt, range(10)) if r]
    assert len(reservations) == 4
    assert all(v == pytest.approx(0.002) for v in quota.spent("t").values())  # no partial window

    quota.settle(reservations[0], 0.0)
    assert attempt(0) is not None
    with pytest.raises(QuotaExceededError):  # larger than the cap, on a fresh window
        quota.reserve("new", 5.0)
    assert quota.spent("new") == {}


def test_trace_store_persists_isolates_and_expires(db):
    store = PostgresTraceStore(db, retention_hours=1.0)
    store.add(
        GatewayTrace(
            timestamp_iso="2026-11-30T00:00:00Z",
            tenant_id="tenant-a",
            route_tier="fast",
            model="m1",
            provider="gemini",
            cached=False,
            streamed=True,
            masked_types=("CPF", "PERSON"),
            masked_prompt="Cliente <PERSON_1>, CPF <CPF_1>",
            latency_ms=12.5,
        )
    )
    assert [t.masked_types for t in store.list_recent(limit=10, tenant_id="tenant-a")] == [
        ("CPF", "PERSON")
    ]
    assert store.list_recent(limit=10, tenant_id="tenant-b") == []
    with db.connection() as conn:
        conn.execute("UPDATE lgpd_xray_traces SET created_at = NOW() - INTERVAL '2 hours'")
    assert store.purge_expired() == 1
    assert store.list_recent(limit=10, tenant_id="tenant-a") == []
