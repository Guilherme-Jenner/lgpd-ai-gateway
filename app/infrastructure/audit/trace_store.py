from collections import deque
import threading

from app.domain.models import GatewayTrace


class InMemoryTraceStore:
    """Bounded ring buffer storing recent sanitized gateway traces for /xray."""

    def __init__(self, max_items: int = 50) -> None:
        self._items: deque[GatewayTrace] = deque(maxlen=max_items)
        self._lock = threading.Lock()

    def add(self, trace: GatewayTrace) -> None:
        with self._lock:
            self._items.appendleft(trace)

    def list_recent(
        self, limit: int = 20, tenant_id: str | None = None
    ) -> list[GatewayTrace]:
        with self._lock:
            snapshot = list(self._items)
        items = (
            [t for t in snapshot if t.tenant_id == tenant_id]
            if tenant_id
            else snapshot
        )
        return items[:limit]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
