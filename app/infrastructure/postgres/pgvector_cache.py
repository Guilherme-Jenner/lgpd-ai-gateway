import asyncio
from collections.abc import Callable
import math
import re
import threading
import time

from pgvector.psycopg import register_vector

from app.domain.ports import EmbeddingPort
from app.infrastructure.postgres.database import Database

_NUMBER = re.compile(r"\d+")
_NEGATION = re.compile(r"\b(?:n[aã]o|nunca|sem|nem|nenhum\w*|jamais|exceto)\b", re.IGNORECASE)


def same_question(a: str, b: str) -> bool:
    """Embeddings barely notice "não" or a different number, so require both to match."""
    return sorted(_NUMBER.findall(a)) == sorted(_NUMBER.findall(b)) and len(
        _NEGATION.findall(a)
    ) == len(_NEGATION.findall(b))


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class InMemorySemanticCache:
    """Tenant-isolated in-memory semantic cache for tests and local runs without Postgres."""

    def __init__(
        self,
        embedder: EmbeddingPort,
        threshold: float = 0.92,
        ttl_seconds: float = 7 * 24 * 3600,
        max_entries: int = 1000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._embedder = embedder
        self._threshold = threshold
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        # (tenant, model, query, vector, response, stored_at)
        self._entries: list[tuple[str, str, str, list[float], str, float]] = []
        self._lock = threading.Lock()

    @property
    def embedder_model(self) -> str | None:
        return getattr(self._embedder, "billable_model", None)

    def will_embed_on_lookup(self) -> bool:
        with self._lock:
            return bool(self._entries)

    def _purge_unlocked(self) -> int:
        before = len(self._entries)
        oldest = self._clock() - self._ttl
        self._entries = [e for e in self._entries if e[5] > oldest][-self._max_entries :]
        return before - len(self._entries)

    def purge_expired(self) -> int:
        with self._lock:
            return self._purge_unlocked()

    async def lookup(self, tenant_id: str, query_text: str, model: str) -> str | None:
        with self._lock:
            self._purge_unlocked()
            snapshot = list(self._entries)
        if not snapshot:
            return None
        query_vec = await self._embedder.embed(query_text)
        best: tuple[float, str] | None = None
        for tenant, entry_model, query, vec, response, _ in snapshot:
            if tenant != tenant_id or entry_model != model or not same_question(query, query_text):
                continue
            score = _cosine_similarity(query_vec, vec)
            if score >= self._threshold and (best is None or score > best[0]):
                best = (score, response)
        return best[1] if best else None

    async def store(
        self, tenant_id: str, query_text: str, model: str, response_text: str
    ) -> None:
        vec = await self._embedder.embed(query_text)
        with self._lock:
            self._entries.append((tenant_id, model, query_text, vec, response_text, self._clock()))
            self._purge_unlocked()

    async def clear(self, tenant_id: str) -> int:
        with self._lock:
            before = len(self._entries)
            self._entries = [e for e in self._entries if e[0] != tenant_id]
            return before - len(self._entries)


class PgVectorSemanticCache:
    """Tenant-isolated PostgreSQL + pgvector semantic cache with expiry."""

    def __init__(
        self,
        db: Database,
        embedder: EmbeddingPort,
        threshold: float = 0.92,
        ttl_seconds: float = 7 * 24 * 3600,
    ) -> None:
        self._db = db
        self._embedder = embedder
        self._threshold = threshold
        self._ttl = ttl_seconds

    @property
    def embedder_model(self) -> str | None:
        return getattr(self._embedder, "billable_model", None)

    async def lookup(self, tenant_id: str, query_text: str, model: str) -> str | None:
        vec = await self._embedder.embed(query_text)

        def query() -> list[tuple[str, str, float]]:
            with self._db.connection() as conn:
                register_vector(conn)
                return conn.execute(
                    """
                    SELECT query_text, response_text, 1 - (embedding <=> %s::vector)
                    FROM semantic_cache
                    WHERE tenant_id = %s AND model = %s AND embedder = %s
                      AND created_at > NOW() - make_interval(secs => %s)
                    ORDER BY embedding <=> %s::vector
                    LIMIT 5
                    """,
                    (vec, tenant_id, model, self._embedder.name, self._ttl, vec),
                ).fetchall()

        for cached_query, response, similarity in await asyncio.to_thread(query):
            if float(similarity) >= self._threshold and same_question(cached_query, query_text):
                return str(response)
        return None

    async def store(
        self, tenant_id: str, query_text: str, model: str, response_text: str
    ) -> None:
        vec = await self._embedder.embed(query_text)

        def insert() -> None:
            with self._db.connection() as conn:
                register_vector(conn)
                conn.execute(
                    """
                    INSERT INTO semantic_cache
                        (tenant_id, model, query_text, response_text, embedding, embedder)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (tenant_id, model, query_text, response_text, vec, self._embedder.name),
                )

        await asyncio.to_thread(insert)

    async def clear(self, tenant_id: str) -> int:
        def delete() -> int:
            with self._db.connection() as conn:
                return conn.execute(
                    "DELETE FROM semantic_cache WHERE tenant_id = %s", (tenant_id,)
                ).rowcount

        return await asyncio.to_thread(delete)

    def purge_expired(self) -> int:
        with self._db.connection() as conn:
            return conn.execute(
                "DELETE FROM semantic_cache WHERE created_at <= NOW() - make_interval(secs => %s)",
                (self._ttl,),
            ).rowcount
