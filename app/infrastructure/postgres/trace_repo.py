from datetime import datetime, timedelta, timezone
import json

from app.domain.models import GatewayTrace
from app.infrastructure.postgres.database import Database


class PostgresTraceStore:
    """Shared /xray trace store backed by PostgreSQL so multiple uvicorn workers see all traces."""

    def __init__(self, db: Database, retention_hours: float = 24.0) -> None:
        self._db = db
        self._retention = timedelta(hours=retention_hours)

    def add(self, trace: GatewayTrace) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO lgpd_xray_traces (
                    timestamp_iso, tenant_id, route_tier, model, provider,
                    cached, streamed, masked_types, masked_prompt, latency_ms
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                """,
                (
                    trace.timestamp_iso,
                    trace.tenant_id,
                    trace.route_tier,
                    trace.model,
                    trace.provider,
                    trace.cached,
                    trace.streamed,
                    json.dumps(list(trace.masked_types)),
                    trace.masked_prompt,
                    trace.latency_ms,
                ),
            )

    def list_recent(
        self, limit: int = 20, tenant_id: str | None = None
    ) -> list[GatewayTrace]:
        sql = (
            "SELECT timestamp_iso, tenant_id, route_tier, model, provider, "
            "cached, streamed, masked_types, masked_prompt, latency_ms "
            "FROM lgpd_xray_traces"
        )
        params: list[object] = []
        if tenant_id:
            sql += " WHERE tenant_id = %s"
            params.append(tenant_id)
        sql += " ORDER BY id DESC LIMIT %s"
        params.append(limit)
        with self._db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [
            GatewayTrace(
                timestamp_iso=ts,
                tenant_id=tid,
                route_tier=tier,
                model=model,
                provider=provider,
                cached=bool(cached),
                streamed=bool(streamed),
                masked_types=tuple(types if isinstance(types, list) else json.loads(types)),
                masked_prompt=prompt,
                latency_ms=float(latency),
            )
            for ts, tid, tier, model, provider, cached, streamed, types, prompt, latency in rows
        ]

    def purge_expired(self) -> int:
        with self._db.connection() as conn:
            return conn.execute(
                "DELETE FROM lgpd_xray_traces WHERE created_at < %s",
                (datetime.now(timezone.utc) - self._retention,),
            ).rowcount

    def clear(self) -> None:
        with self._db.connection() as conn:
            conn.execute("DELETE FROM lgpd_xray_traces")
