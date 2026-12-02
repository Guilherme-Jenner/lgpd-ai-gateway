from dataclasses import dataclass, replace
import hashlib
import threading
import time
from typing import Any
import uuid

from app.domain.models import ToolCall


@dataclass(slots=True)
class PendingConfirmation:
    """A high-risk tool call awaiting human or rule approval."""

    confirmation_id: str
    tenant_id: str
    tool_name: str
    arguments_masked: str
    arguments_restored: str
    status: str = "pending"
    created_at: float = 0.0


class ConfirmationStore:
    """Thread-safe in-memory store for propose-confirm tool approvals."""

    def __init__(self, ttl_seconds: float = 3600.0) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, PendingConfirmation] = {}
        self._ttl = ttl_seconds

    def _prune(self, now: float) -> None:
        expired = [k for k, v in self._items.items() if now - v.created_at > self._ttl]
        for k in expired:
            del self._items[k]

    def create(
        self,
        tenant_id: str,
        tool_name: str,
        arguments_masked: str,
        arguments_restored: str,
    ) -> PendingConfirmation:
        now = time.time()
        item = PendingConfirmation(
            confirmation_id=f"conf_{uuid.uuid4().hex[:16]}",
            tenant_id=tenant_id,
            tool_name=tool_name,
            arguments_masked=arguments_masked,
            arguments_restored=arguments_restored,
            status="pending",
            created_at=now,
        )
        with self._lock:
            self._prune(now)
            self._items[item.confirmation_id] = item
        return item

    def get(self, confirmation_id: str, tenant_id: str) -> PendingConfirmation | None:
        now = time.time()
        with self._lock:
            self._prune(now)
            item = self._items.get(confirmation_id)
            if item is None or item.tenant_id != tenant_id:
                return None
            return item

    def approve(self, confirmation_id: str, tenant_id: str) -> PendingConfirmation | None:
        now = time.time()
        with self._lock:
            self._prune(now)
            item = self._items.get(confirmation_id)
            if item is None or item.tenant_id != tenant_id or item.status != "pending":
                return None
            item.status = "approved"
            return item

    def reject(self, confirmation_id: str, tenant_id: str) -> PendingConfirmation | None:
        now = time.time()
        with self._lock:
            self._prune(now)
            item = self._items.get(confirmation_id)
            if item is None or item.tenant_id != tenant_id or item.status != "pending":
                return None
            item.status = "rejected"
            return item

    def consume_if_approved(
        self,
        confirmation_id: str,
        tenant_id: str,
        tool_name: str,
        arguments_masked: str,
    ) -> bool:
        now = time.time()
        with self._lock:
            self._prune(now)
            item = self._items.get(confirmation_id)
            if (
                item is not None
                and item.tenant_id == tenant_id
                and item.tool_name == tool_name
                and item.arguments_masked == arguments_masked
                and item.status == "approved"
            ):
                item.status = "consumed"
                return True
            return False


class IdempotencyMismatchError(Exception):
    """Raised when an Idempotency-Key is reused with a different request payload."""


class IdempotencyStore:
    """Bounded thread-safe TTL cache for Idempotency-Key deduplication."""

    def __init__(self, ttl_seconds: float = 3600.0, max_entries: int = 1000) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], tuple[float, str, Any, tuple[str, ...]]] = {}
        self._ttl = ttl_seconds
        self._max_entries = max_entries

    def get(
        self, tenant_id: str, key: str, request_digest: str
    ) -> tuple[Any, tuple[str, ...]] | None:
        now = time.time()
        with self._lock:
            entry = self._entries.get((tenant_id, key))
            if entry is None:
                return None
            created_at, stored_digest, value, confirmation_ids = entry
            if now - created_at > self._ttl:
                del self._entries[(tenant_id, key)]
                return None
            if stored_digest != request_digest:
                raise IdempotencyMismatchError(
                    "Idempotency-Key cannot be reused with a different request payload"
                )
            return value, confirmation_ids

    def set(
        self,
        tenant_id: str,
        key: str,
        request_digest: str,
        value: Any,
        confirmation_ids: tuple[str, ...] = (),
    ) -> None:
        now = time.time()
        with self._lock:
            expired = [k for k, (ts, *_) in self._entries.items() if now - ts > self._ttl]
            for k in expired:
                del self._entries[k]
            while len(self._entries) >= self._max_entries:
                oldest_key = next(iter(self._entries))
                del self._entries[oldest_key]
            self._entries[(tenant_id, key)] = (now, request_digest, value, confirmation_ids)


def tool_idempotency_key(tenant_id: str, tool_name: str, arguments: str) -> str:
    """Deterministic idempotency digest for a tool invocation."""
    raw = f"{tenant_id}:{tool_name}:{arguments}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ToolPolicy:
    """Governs selective PII restoration and confirmation gates for tool calls."""

    def __init__(
        self,
        restore_allowlist: frozenset[str] | None = None,
        confirm_tools: frozenset[str] = frozenset(),
        confirmations: ConfirmationStore | None = None,
    ) -> None:
        self.restore_allowlist = restore_allowlist
        self.confirm_tools = confirm_tools
        self.confirmations = confirmations or ConfirmationStore()

    def evaluate(
        self,
        tenant_id: str,
        tool_calls: tuple[ToolCall, ...],
        mapping: dict[str, str],
        restore_fn: Any,
        *,
        approved_confirmation_id: str | None = None,
    ) -> tuple[tuple[ToolCall, ...], tuple[str, ...]]:
        if not tool_calls:
            return (), ()

        out_calls: list[ToolCall] = []
        pending_ids: list[str] = []

        for tc in tool_calls:
            can_restore = self.restore_allowlist is None or tc.name in self.restore_allowlist
            restored_args = (
                restore_fn(tc.arguments, mapping, json_safe=True)
                if can_restore
                else tc.arguments
            )
            if tc.name in self.confirm_tools:
                if approved_confirmation_id and self.confirmations.consume_if_approved(
                    approved_confirmation_id, tenant_id, tc.name, tc.arguments
                ):
                    out_calls.append(replace(tc, arguments=restored_args))
                else:
                    pending = self.confirmations.create(
                        tenant_id=tenant_id,
                        tool_name=tc.name,
                        arguments_masked=tc.arguments,
                        arguments_restored=restored_args,
                    )
                    pending_ids.append(pending.confirmation_id)
                    # Keep arguments masked until confirmed.
                    out_calls.append(tc)
            else:
                out_calls.append(replace(tc, arguments=restored_args))

        return tuple(out_calls), tuple(pending_ids)
