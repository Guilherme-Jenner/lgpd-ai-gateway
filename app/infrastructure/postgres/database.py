from collections.abc import Iterator
from contextlib import contextmanager
import threading

import psycopg
from psycopg_pool import ConnectionPool

# Applied once each, in order, and never edited afterwards: append new entries only.
MIGRATIONS: tuple[str, ...] = (
    """
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS semantic_cache (
        id BIGSERIAL PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        model TEXT NOT NULL,
        query_text TEXT NOT NULL,
        response_text TEXT NOT NULL,
        embedding vector(768) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    CREATE TABLE IF NOT EXISTS tenant_period_quota (
        tenant_id TEXT NOT NULL,
        period_key TEXT NOT NULL,
        spent_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
        PRIMARY KEY (tenant_id, period_key)
    );
    """,
    """
    -- Vectors of different embedders are not comparable. Old rows stay NULL and expire.
    ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS embedder TEXT;
    CREATE INDEX IF NOT EXISTS semantic_cache_scope
        ON semantic_cache (tenant_id, model, embedder, created_at);
    CREATE INDEX IF NOT EXISTS semantic_cache_age ON semantic_cache (created_at);
    CREATE TABLE lgpd_audit (
        id BIGSERIAL PRIMARY KEY,
        created_at TIMESTAMPTZ NOT NULL,
        tenant_id TEXT NOT NULL,
        rule TEXT NOT NULL,
        pii_hash TEXT NOT NULL
    );
    CREATE INDEX lgpd_audit_tenant ON lgpd_audit (tenant_id, id DESC);
    CREATE INDEX lgpd_audit_hash ON lgpd_audit (tenant_id, pii_hash);
    CREATE INDEX lgpd_audit_age ON lgpd_audit (created_at);
    """,
    """
    CREATE TABLE IF NOT EXISTS lgpd_xray_traces (
        id BIGSERIAL PRIMARY KEY,
        timestamp_iso TEXT NOT NULL,
        tenant_id TEXT NOT NULL,
        route_tier TEXT NOT NULL,
        model TEXT NOT NULL,
        provider TEXT NOT NULL,
        cached BOOLEAN NOT NULL,
        streamed BOOLEAN NOT NULL,
        masked_types JSONB NOT NULL,
        masked_prompt TEXT NOT NULL,
        latency_ms DOUBLE PRECISION NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    CREATE INDEX IF NOT EXISTS lgpd_xray_traces_tenant ON lgpd_xray_traces (tenant_id, id DESC);
    CREATE INDEX IF NOT EXISTS lgpd_xray_traces_age ON lgpd_xray_traces (created_at);
    """,
)
_LOCK_ID = 7_412_903_551


class Database:
    """Lazy connection pool; runs pending migrations before the first use."""

    def __init__(self, dsn: str, max_size: int = 10) -> None:
        self._pool = ConnectionPool(
            dsn, min_size=0, max_size=max_size, open=False, timeout=10,
            kwargs={"connect_timeout": 5},
            check=ConnectionPool.check_connection,
        )
        self._lock = threading.Lock()
        self._ready = False

    def _prepare(self) -> None:
        with self._lock:
            if self._ready:
                return
            self._pool.open()
            with self._pool.connection() as conn:
                # Serializes workers that start at the same time
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK_ID,))
                conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INT PRIMARY KEY)")
                row = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_version").fetchone()
                for version, sql in enumerate(MIGRATIONS[row[0] :], start=row[0] + 1):
                    conn.execute(sql)
                    conn.execute("INSERT INTO schema_version VALUES (%s)", (version,))
            self._ready = True

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        """One transaction: commits on success, rolls back on any exception."""
        if not self._ready:
            self._prepare()
        with self._pool.connection() as conn:
            yield conn

    def close(self) -> None:
        self._pool.close()
