from collections import deque
from datetime import datetime, timezone
import hashlib
import hmac
import logging
import os
import re
import secrets
import threading

from app.domain.models import AuditEvent

_logger = logging.getLogger("lgpd_gateway.audit")


class HmacAuditLogger:
    """Records masking events as keyed hashes, in memory (see PostgresAuditRepository)."""

    def __init__(self, secret: str | None = None, max_events: int = 1000) -> None:
        raw_secret = secret or os.getenv("AUDIT_HMAC_SECRET", "").strip()
        if not raw_secret:
            # Never fall back to a public constant: CPFs are few enough to brute-force.
            raw_secret = secrets.token_hex(32)
            _logger.warning("AUDIT_HMAC_SECRET unset: hashes will not match across restarts")
        self._secret = raw_secret.encode("utf-8")
        self.events: deque[AuditEvent] = deque(maxlen=max_events)
        self._lock = threading.Lock()

    def hash_value(self, tenant_id: str, value: str) -> str:
        """Same value, any punctuation or case -> same hash, but only inside one tenant."""
        canonical = re.sub(r"[\W_]", "", value).casefold()
        message = f"{tenant_id}\0{canonical}".encode("utf-8")
        return hmac.new(self._secret, message, hashlib.sha256).hexdigest()[:32]

    def record_masked(self, tenant_id: str, mapping: dict[str, str]) -> list[AuditEvent]:
        if not mapping:
            return []
        now_iso = datetime.now(timezone.utc).isoformat()
        batch = [
            AuditEvent(
                tenant_id=tenant_id,
                rule=tag.strip("<>").rsplit("_", 1)[0],
                pii_hash=self.hash_value(tenant_id, original),
                timestamp_iso=now_iso,
            )
            for tag, original in mapping.items()
        ]
        self._save(batch)
        for event in batch:
            _logger.info(
                "lgpd_masked tenant=%s rule=%s hash=%s",
                event.tenant_id, event.rule, event.pii_hash,
            )
        return batch

    def _save(self, batch: list[AuditEvent]) -> None:
        with self._lock:
            self.events.extend(batch)

    def list_events(
        self, tenant_id: str, limit: int, hashes: list[str] | None = None
    ) -> list[AuditEvent]:
        with self._lock:
            snapshot = list(reversed(self.events))
        found = [
            e
            for e in snapshot
            if e.tenant_id == tenant_id and (hashes is None or e.pii_hash in hashes)
        ]
        return found[:limit]

    def search(self, tenant_id: str, value: str, limit: int) -> list[AuditEvent]:
        """Answer "was this person's data sent?" without storing the data."""
        return self.list_events(tenant_id, limit, [self.hash_value(tenant_id, value)])

    def purge_expired(self) -> int:
        return 0  # the ring buffer is already bounded
