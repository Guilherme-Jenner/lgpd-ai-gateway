from dataclasses import dataclass
from functools import lru_cache
import hmac

from fastapi import Header, HTTPException

from app.application.chat_completion import ProcessChatCompletionUseCase
from app.application.pricing import PriceTable
from app.application.router import PromptRouter
from app.application.tool_policy import ConfirmationStore, IdempotencyStore, ToolPolicy
from app.domain.ports import EmbeddingPort, LlmProviderPort, SemanticCachePort
from app.infrastructure.audit.hmac_logger import HmacAuditLogger
from app.infrastructure.audit.trace_store import InMemoryTraceStore
from app.infrastructure.config import GatewaySettings, load_settings
from app.infrastructure.pii.br_protector import BrPiiProtector
from app.infrastructure.postgres.audit_repo import PostgresAuditRepository
from app.infrastructure.postgres.database import Database
from app.infrastructure.postgres.embeddings import GeminiEmbeddingAdapter, HashEmbeddingAdapter
from app.infrastructure.postgres.pgvector_cache import InMemorySemanticCache, PgVectorSemanticCache
from app.infrastructure.postgres.quota_repo import InMemoryQuotaRepository, PostgresQuotaRepository
from app.infrastructure.postgres.trace_repo import PostgresTraceStore
from app.infrastructure.providers.anthropic_provider import AnthropicLlmProvider
from app.infrastructure.providers.fallback_provider import FallbackLlmProvider
from app.infrastructure.providers.gemini_provider import GeminiLlmProvider
from app.infrastructure.providers.openai_provider import OpenAiLlmProvider
from app.infrastructure.providers.stub_provider import StubLlmProvider
from lgpd_guard.protector import NameDetector

_TRACE_STORE = InMemoryTraceStore(max_items=50)
_CONFIRMATION_STORE = ConfirmationStore()
_IDEMPOTENCY_STORE = IdempotencyStore()


def resolve_tenant_id(token: str, settings: GatewaySettings) -> str:
    """Resolve and validate Bearer token in constant time against virtual API keys."""
    clean = token.strip()
    if settings.tenant_api_keys:
        clean_bytes = clean.encode("utf-8")
        matched_tenant: str | None = None
        for candidate_key, tenant_name in settings.tenant_api_keys.items():
            if hmac.compare_digest(clean_bytes, candidate_key.encode("utf-8")):
                matched_tenant = tenant_name
        if not matched_tenant:
            raise HTTPException(status_code=401, detail="Invalid or unregistered tenant API key")
        return matched_tenant

    # Closed by default: without keys, only an explicit opt-in (local dev) opens the gateway.
    if not settings.allow_anonymous_tenants:
        raise HTTPException(
            status_code=401,
            detail="No API key configured: set GATEWAY_API_KEY or TENANT_API_KEYS_JSON",
        )
    tenant_id = clean or "default"
    if tenant_id.startswith("__"):
        raise HTTPException(status_code=401, detail="Reserved tenant name")
    return tenant_id


def extract_tenant_id(
    authorization: str = Header(default=""),
    x_api_key: str = Header(default="", alias="x-api-key"),
) -> str:
    """FastAPI dependency extracting and validating tenant identifier from Bearer or x-api-key."""
    token = authorization.removeprefix("Bearer ").strip() or x_api_key.strip()
    return resolve_tenant_id(token, load_settings())


def get_trace_store() -> InMemoryTraceStore | PostgresTraceStore:
    """Return shared recent-traces store for /xray (PostgreSQL-backed when DB is active)."""
    return get_storage().traces


def build_llm_provider(settings: GatewaySettings) -> LlmProviderPort:
    """Build multi-provider fallback chain from configured API keys."""
    chain: list[tuple[str, LlmProviderPort]] = []

    if settings.gemini_api_key:
        chain.append(
            (
                "gemini-primary",
                GeminiLlmProvider(
                    api_key=settings.gemini_api_key,
                    model_name=settings.gemini_primary_model,
                ),
            )
        )
        chain.append(
            (
                "gemini-fallback",
                GeminiLlmProvider(
                    api_key=settings.gemini_api_key,
                    model_name=settings.gemini_fallback_model,
                ),
            )
        )

    if settings.openai_api_key:
        chain.append(
            (
                "openai",
                OpenAiLlmProvider(
                    api_key=settings.openai_api_key,
                    model_name=settings.openai_model,
                    base_url=settings.openai_base_url,
                ),
            )
        )

    if settings.anthropic_api_key:
        chain.append(
            (
                "anthropic",
                AnthropicLlmProvider(
                    api_key=settings.anthropic_api_key,
                    model_name=settings.anthropic_model,
                ),
            )
        )

    if not chain:
        return StubLlmProvider()

    if settings.allow_stub_fallback:
        chain.append(("stub", StubLlmProvider()))

    return FallbackLlmProvider(chain)


@dataclass(frozen=True, slots=True)
class Storage:
    """Process-wide adapters that keep state."""

    cache: SemanticCachePort | None
    quota: InMemoryQuotaRepository | PostgresQuotaRepository
    audit: HmacAuditLogger
    traces: InMemoryTraceStore | PostgresTraceStore = _TRACE_STORE
    db: Database | None = None

    def purge_expired(self) -> None:
        if self.db is not None:
            with self.db.connection() as lock_conn:
                acquired = lock_conn.execute("SELECT pg_try_advisory_lock(7412903552)").fetchone()
                if not acquired or not acquired[0]:
                    return
                try:
                    self._run_purge()
                finally:
                    lock_conn.execute("SELECT pg_advisory_unlock(7412903552)")
            return
        self._run_purge()

    def _run_purge(self) -> None:
        if self.cache is not None:
            self.cache.purge_expired()
        self.audit.purge_expired()
        if isinstance(self.traces, PostgresTraceStore):
            self.traces.purge_expired()


@lru_cache(maxsize=1)
def get_storage() -> Storage:
    settings = load_settings()
    ttl_seconds = settings.cache_ttl_hours * 3600
    limits = {
        "default_limits": settings.default_quota_limits,
        "tenant_limits": settings.tenant_quota_limits,
        "global_daily_limit_usd": settings.global_daily_quota_usd,
    }
    if not settings.database_url:
        memory_cache = InMemorySemanticCache(HashEmbeddingAdapter(), ttl_seconds=ttl_seconds)
        return Storage(
            cache=memory_cache if settings.cache_enabled else None,
            quota=InMemoryQuotaRepository(**limits),
            audit=HmacAuditLogger(settings.audit_hmac_secret),
            traces=_TRACE_STORE,
        )

    db = Database(settings.database_url)
    embedder: EmbeddingPort = (
        GeminiEmbeddingAdapter(api_key=settings.gemini_api_key)
        if settings.gemini_api_key
        else HashEmbeddingAdapter(dims=768)
    )
    cache = PgVectorSemanticCache(db, embedder, ttl_seconds=ttl_seconds)
    return Storage(
        cache=cache if settings.cache_enabled else None,
        quota=PostgresQuotaRepository(db, **limits),
        audit=PostgresAuditRepository(
            db, settings.audit_hmac_secret, settings.audit_retention_days
        ),
        traces=PostgresTraceStore(db),
        db=db,
    )


@lru_cache(maxsize=1)
def _load_spacy_detector(model: str, strict: bool) -> NameDetector:
    from lgpd_guard.spacy_names import SpacyNameDetector

    return SpacyNameDetector(model, strict=strict)


def build_pii_protector(settings: GatewaySettings) -> BrPiiProtector:
    """Raises when the configured name model is missing: never silently mask less."""
    detector = None
    if settings.ner_mode in ("spacy", "strict"):
        detector = _load_spacy_detector(settings.spacy_model, settings.ner_mode == "strict")
    return BrPiiProtector(enable_ner=settings.ner_mode != "off", name_detector=detector)


def get_confirmation_store() -> ConfirmationStore:
    return _CONFIRMATION_STORE


def get_idempotency_store() -> IdempotencyStore:
    return _IDEMPOTENCY_STORE


def get_chat_use_case() -> ProcessChatCompletionUseCase:
    """Wire concrete infrastructure adapters into the application use case."""
    settings = load_settings()
    storage = get_storage()
    tool_policy = (
        ToolPolicy(
            restore_allowlist=settings.tool_restore_allowlist,
            confirm_tools=settings.tool_confirm_required,
            confirmations=_CONFIRMATION_STORE,
        )
        if settings.tool_restore_allowlist is not None or settings.tool_confirm_required
        else None
    )
    return ProcessChatCompletionUseCase(
        pii=build_pii_protector(settings),
        llm=build_llm_provider(settings),
        audit=storage.audit,
        router=PromptRouter(
            fast_model=settings.gemini_fallback_model,
            strong_model=settings.gemini_primary_model,
        ),
        cache=storage.cache,
        quota=storage.quota,
        traces=storage.traces if settings.enable_xray else None,
        prices=PriceTable(settings.model_prices),
        max_output_tokens=settings.max_output_tokens,
        shadow_mode=settings.shadow_mode,
        placeholder_hint_enabled=settings.placeholder_hint_enabled,
        pii_policies=settings.pii_policies,
        local_safe_model=settings.local_safe_model,
        tool_policy=tool_policy,
    )
