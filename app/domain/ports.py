from collections.abc import AsyncIterator
from typing import Protocol

from .models import (
    AuditEvent,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    QuotaReservation,
    StreamEnd,
)


class PiiProtectorPort(Protocol):
    """Contract for masking sensitive data before external calls and restoring it on return."""

    def mask_messages(
        self, messages: list[ChatMessage]
    ) -> tuple[list[ChatMessage], dict[str, str], list[str]]:
        """Return masked messages, a tag->original map, and detected PII category names."""
        ...

    def restore(self, text: str, mapping: dict[str, str]) -> str:
        """Replace temporary PII tags in text with their original values."""
        ...


class AuditLogPort(Protocol):
    """Contract for recording LGPD masking events without storing raw PII."""

    def record_masked(self, tenant_id: str, mapping: dict[str, str]) -> list[AuditEvent]:
        """Hash and record each masked item from tag->original mapping."""
        ...


class QuotaPort(Protocol):
    """Contract for enforcing spending caps: reserve before the call, settle after it."""

    def reserve(self, tenant_id: str, amount_usd: float) -> QuotaReservation:
        """Hold budget in every window atomically or raise QuotaExceededError."""
        ...

    def settle(self, reservation: QuotaReservation, actual_usd: float) -> None:
        """Replace the held amount with the real cost (0 when nothing was billed)."""
        ...


class SemanticCachePort(Protocol):
    """Contract for tenant-isolated semantic prompt caching."""

    async def lookup(self, tenant_id: str, query_text: str, model: str) -> str | None:
        """Return cached response text for this tenant when similarity meets threshold."""
        ...

    async def store(
        self, tenant_id: str, query_text: str, model: str, response_text: str
    ) -> None:
        """Persist a response embedding scoped to the given tenant."""
        ...

    async def clear(self, tenant_id: str) -> int:
        """Delete everything cached for this tenant; return how many entries."""
        ...

    def purge_expired(self) -> int:
        """Delete entries older than the time to live; return how many."""
        ...


class EmbeddingPort(Protocol):
    """Contract for converting text into a dense float vector."""

    @property
    def name(self) -> str:
        """Identify the vector space: vectors of different embedders are not comparable."""
        ...

    async def embed(self, text: str) -> list[float]:
        """Return a normalized embedding vector for the given text."""
        ...


class LlmProviderPort(Protocol):
    """Contract for calling an external or stubbed LLM provider."""

    async def complete(self, request: ChatRequest) -> ChatResponse:
        """Generate a completion for the given sanitized request."""
        ...

    def stream(self, request: ChatRequest) -> AsyncIterator[str | StreamEnd]:
        """Stream text chunks, then one StreamEnd."""
        ...
