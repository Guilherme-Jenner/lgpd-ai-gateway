from datetime import datetime, timedelta, timezone

from app.domain.models import AuditEvent
from app.infrastructure.audit.hmac_logger import HmacAuditLogger
from app.infrastructure.postgres.database import Database


class PostgresAuditRepository(HmacAuditLogger):
    """Persists audit events. If the insert fails the request fails: no unaudited masking."""

    def __init__(self, db: Database, secret: str, retention_days: int = 180) -> None:
        if not secret:
            raise ValueError("AUDIT_HMAC_SECRET is required when DATABASE_URL is set")
        super().__init__(secret)
        self._db = db
        self._retention = timedelta(days=retention_days)

    def _save(self, batch: list[AuditEvent]) -> None:
        with self._db.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO lgpd_audit (created_at, tenant_id, rule, pii_hash)"
                " VALUES (%s, %s, %s, %s)",
                [(e.timestamp_iso, e.tenant_id, e.rule, e.pii_hash) for e in batch],
            )

    def list_events(
        self, tenant_id: str, limit: int, hashes: list[str] | None = None
    ) -> list[AuditEvent]:
        sql = "SELECT tenant_id, rule, pii_hash, created_at FROM lgpd_audit WHERE tenant_id = %s"
        params: list[object] = [tenant_id]
        if hashes is not None:
            sql += " AND pii_hash = ANY(%s)"
            params.append(hashes)
        with self._db.connection() as conn:
            rows = conn.execute(sql + " ORDER BY id DESC LIMIT %s", (*params, limit)).fetchall()
        return [
            AuditEvent(tenant, rule, digest, at.astimezone(timezone.utc).isoformat())
            for tenant, rule, digest, at in rows
        ]

    def purge_expired(self) -> int:
        with self._db.connection() as conn:
            return conn.execute(
                "DELETE FROM lgpd_audit WHERE created_at < %s",
                (datetime.now(timezone.utc) - self._retention,),
            ).rowcount
