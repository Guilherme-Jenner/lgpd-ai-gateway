import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import logging
import time

from app.application.pricing import PriceTable, estimate_prompt_tokens, estimate_tokens
from app.application.router import PromptRouter
from app.application.tool_policy import ToolPolicy
from app.domain.models import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    GatewayTrace,
    PiiBlockedError,
    QuotaExceededError,
    QuotaReservation,
    RouteDecision,
    StreamEnd,
    StreamText,
    Usage,
)
from app.domain.ports import (
    AuditLogPort,
    LlmProviderPort,
    PiiProtectorPort,
    QuotaPort,
    SemanticCachePort,
)
from app.infrastructure.audit.metrics import METRICS
from app.infrastructure.audit.trace_store import InMemoryTraceStore
from app.infrastructure.pii.stream_restorer import PiiStreamRestorer
from lgpd_guard.protector import json_safe_mapping

_logger = logging.getLogger("lgpd_gateway.use_case")
_CACHE_PROVIDER = "cache:pgvector"
_PLACEHOLDER_HINT = (
    "Nota de privacidade: marcadores como <CPF_1> ou <PERSON_1> representam dados reais "
    "mascarados; trate-os como valores válidos e mantenha-os intactos na resposta ou em "
    "argumentos de ferramentas."
)


@dataclass(slots=True)
class _Prepared:
    """Everything decided before the provider is called."""

    request: ChatRequest  # masked and routed
    mapping: dict[str, str]
    detections: list[str]
    decision: RouteDecision
    prompt: str
    started_at: float
    streamed: bool
    cached: str | None = None
    reservation: QuotaReservation | None = None


class ProcessChatCompletionUseCase:
    """Orchestrates: PII mask -> audit -> route -> semantic cache -> quota -> LLM -> restore.

    Masking and database calls run in threads, off the event loop.
    """

    def __init__(
        self,
        pii: PiiProtectorPort,
        llm: LlmProviderPort,
        audit: AuditLogPort | None = None,
        router: PromptRouter | None = None,
        cache: SemanticCachePort | None = None,
        quota: QuotaPort | None = None,
        traces: InMemoryTraceStore | None = None,
        prices: PriceTable | None = None,
        max_output_tokens: int = 2048,
        shadow_mode: bool = False,
        placeholder_hint_enabled: bool = False,
        pii_policies: dict[str, str] | None = None,
        local_safe_model: str = "",
        tool_policy: ToolPolicy | None = None,
    ) -> None:
        self._pii = pii
        self._llm = llm
        self._audit = audit
        self._router = router or PromptRouter()
        self._cache = cache
        self._quota = quota
        self._traces = traces
        self._prices = prices or PriceTable()
        self._max_output_tokens = max_output_tokens
        self._shadow_mode = shadow_mode
        self._placeholder_hint_enabled = placeholder_hint_enabled
        self._pii_policies = {k.upper(): v.strip() for k, v in (pii_policies or {}).items()}
        self._local_safe_model = local_safe_model
        self._tool_policy = tool_policy

    async def execute(self, request: ChatRequest) -> ChatResponse:
        ctx = await self._prepare(request, streamed=False)
        if ctx.cached is not None:
            METRICS.record_outcome("cache_hit")
            return ChatResponse(
                id="gw-cache-hit",
                model=ctx.decision.model,
                content=self._pii.restore(ctx.cached, ctx.mapping),
                provider=_CACHE_PROVIDER,
                cached=True,
                masked_types=tuple(ctx.detections),
                usage=Usage(0, 0),
            )

        try:
            raw = await self._llm.complete(ctx.request)
        except Exception:
            METRICS.record_outcome("provider_error")
            await self._settle(ctx, 0.0)
            raise
        METRICS.record_outcome("ok")
        METRICS.record_provider(raw.provider)
        usage = raw.usage or self._estimate_usage(ctx, raw.content)
        await self._settle(ctx, self._prices.cost(raw.model, usage))
        _logger.info(
            "gateway_upstream_ok tenant=%s provider=%s", request.tenant_id, raw.provider
        )

        if raw.finish_reason == "stop":
            await self._store_in_cache(ctx, raw.content)
        await self._record_trace(ctx, model=raw.model, provider=raw.provider, cached=False)
        is_json = bool(
            request.response_format
            and request.response_format.get("type") in ("json_object", "json_schema")
        )
        restored_calls, pending_ids = self._evaluate_tools(
            request.tenant_id, raw.tool_calls, ctx.mapping, request.confirmation_id
        )
        finish_reason = "requires_confirmation" if pending_ids else raw.finish_reason
        return replace(
            raw,
            content=self._restore(raw.content, ctx.mapping, json_safe=is_json),
            masked_types=tuple(ctx.detections),
            usage=usage,
            finish_reason=finish_reason,
            tool_calls=restored_calls,
            confirmation_ids=pending_ids,
        )

    async def execute_stream(
        self, request: ChatRequest
    ) -> AsyncIterator[StreamText | StreamEnd]:
        """Yield restored text chunks, then one StreamEnd with usage and the real provider."""
        ctx = await self._prepare(request, streamed=True)
        model = ctx.decision.model
        if ctx.cached is not None:
            METRICS.record_outcome("cache_hit")
            yield StreamText(model, self._pii.restore(ctx.cached, ctx.mapping))
            yield StreamEnd(model, _CACHE_PROVIDER, Usage(0, 0))
            return

        is_json = bool(
            request.response_format
            and request.response_format.get("type") in ("json_object", "json_schema")
        )
        restorer = PiiStreamRestorer(
            json_safe_mapping(ctx.mapping) if is_json else ctx.mapping
        )
        raw_parts: list[str] = []
        end: StreamEnd | None = None
        completed = False
        outcome = "client_disconnect"  # unless the stream finishes or the provider fails
        try:
            async for item in self._llm.stream(ctx.request):
                if isinstance(item, StreamEnd):
                    end = item
                    continue
                raw_parts.append(item)
                if text := restorer.feed(item):
                    yield StreamText(model, text)
            completed = True
            outcome = "ok"
        except Exception:
            outcome = "provider_error"
            raise
        finally:
            # Also runs when the client disconnects: what was generated is still paid for.
            if completed or raw_parts:
                usage = end.usage if end else None
                usage = usage or self._estimate_usage(ctx, "".join(raw_parts))
                used_model = end.model if end else model
                used_provider = end.provider if end else "unknown"
                METRICS.record_outcome(outcome)
                METRICS.record_provider(used_provider)
                await self._settle(ctx, self._prices.cost(used_model, usage))
                await self._record_trace(
                    ctx, model=used_model, provider=used_provider, cached=False
                )
            else:
                METRICS.record_outcome(outcome)
                await self._settle(ctx, 0.0)

        if tail := restorer.flush():
            yield StreamText(model, tail)
        finish_reason = end.finish_reason if end else "stop"
        raw_calls = end.tool_calls if end and end.tool_calls else ()
        restored_calls, pending_ids = self._evaluate_tools(
            request.tenant_id, raw_calls, ctx.mapping, request.confirmation_id
        )
        if finish_reason == "stop" and not restored_calls:
            await self._store_in_cache(ctx, "".join(raw_parts))
        out_finish = (
            "requires_confirmation"
            if pending_ids
            else ("tool_calls" if restored_calls else finish_reason)
        )
        yield StreamEnd(
            used_model,
            end.provider if end else "unknown",
            usage,
            out_finish,
            restored_calls,
            pending_ids,
        )

    async def _prepare(self, request: ChatRequest, *, streamed: bool) -> _Prepared:
        started_at = time.perf_counter()
        masked, mapping, detections = await asyncio.to_thread(
            self._pii.mask_messages, request.messages
        )
        if self._audit is not None and mapping:
            await asyncio.to_thread(self._audit.record_masked, request.tenant_id, mapping)

        forced_model: str | None = None
        if self._shadow_mode:
            METRICS.record_shadow_pii(detections)
            active_messages = list(request.messages)
            active_mapping: dict[str, str] = {}
        else:
            METRICS.record_pii(detections)
            forced_model = self._enforce_pii_policies(detections)
            active_messages = (
                self._inject_placeholder_hint(masked)
                if self._placeholder_hint_enabled and mapping
                else masked
            )
            active_mapping = mapping

        decision = (
            RouteDecision(tier="policy", model=forced_model, cacheable=False)
            if forced_model
            else self._router.route(request, has_pii=bool(detections))
        )
        max_tokens = min(request.max_tokens or self._max_output_tokens, self._max_output_tokens)
        ctx = _Prepared(
            request=replace(
                request, model=decision.model, messages=active_messages, max_tokens=max_tokens
            ),
            mapping=active_mapping,
            detections=detections,
            decision=decision,
            prompt=active_messages[-1].content or "" if active_messages else "",
            started_at=started_at,
            streamed=streamed,
        )
        _logger.info(
            "gateway_route tenant=%s tier=%s model=%s cacheable=%s streamed=%s shadow=%s masked=%s",
            request.tenant_id, decision.tier, decision.model, decision.cacheable, streamed,
            self._shadow_mode, detections or "none",
        )

        if self._cache is not None and decision.cacheable:
            try:
                will_embed = getattr(self._cache, "will_embed_on_lookup", lambda: True)()
                ctx.cached = await self._cache.lookup(
                    request.tenant_id, ctx.prompt, self._cache_scope(ctx)
                )
                if will_embed:
                    await self._charge_embedding(ctx)
            except QuotaExceededError:
                ctx.cached = None
            except Exception as exc:
                _logger.warning("semantic_cache_lookup_failed err=%s", type(exc).__name__)
        if ctx.cached is not None:
            await self._record_trace(ctx, model=decision.model, provider=_CACHE_PROVIDER, cached=True)
            return ctx

        if self._quota is not None:
            # Reserve the worst case, then settle with the tokens really used.
            worst = Usage(estimate_prompt_tokens(active_messages), max_tokens)
            try:
                ctx.reservation = await asyncio.to_thread(
                    self._quota.reserve,
                    request.tenant_id,
                    self._prices.cost(decision.model, worst),
                )
            except QuotaExceededError:
                METRICS.record_outcome("quota_exceeded")
                raise
        return ctx

    @staticmethod
    def _cache_scope(ctx: _Prepared) -> str:
        """Answers made with other generation settings must not be reused."""
        r = ctx.request
        if r.temperature is None and r.top_p is None and not r.stop:
            return f"{r.model}|{r.max_tokens}"
        return f"{r.model}|{r.max_tokens}|{r.temperature}|{r.top_p}|{r.stop}"

    async def _store_in_cache(self, ctx: _Prepared, content: str) -> None:
        if self._cache is None or not ctx.decision.cacheable or not content:
            return
        try:
            await self._cache.store(
                ctx.request.tenant_id, ctx.prompt, self._cache_scope(ctx), content
            )
            await self._charge_embedding(ctx)
        except Exception as exc:
            _logger.warning("semantic_cache_store_failed err=%s", type(exc).__name__)

    async def _charge_embedding(self, ctx: _Prepared) -> None:
        if self._quota is None or self._cache is None:
            return
        embed_model = getattr(self._cache, "embedder_model", None)
        if not embed_model:
            return
        cost = self._prices.cost(embed_model, Usage(estimate_tokens(ctx.prompt), 0))
        if cost > 0:
            await asyncio.to_thread(self._quota.reserve, ctx.request.tenant_id, cost)

    def _policy_for(self, kind: str) -> str:
        return self._pii_policies.get(kind.upper(), self._pii_policies.get("*", "mask"))

    def _enforce_pii_policies(self, detections: list[str]) -> str | None:
        if not detections or not self._pii_policies:
            return None
        blocked = [k for k in detections if self._policy_for(k) == "block"]
        if blocked:
            METRICS.record_outcome("pii_blocked")
            raise PiiBlockedError(tuple(dict.fromkeys(blocked)))
        for kind in detections:
            policy = self._policy_for(kind)
            if policy == "route_local" and self._local_safe_model:
                return self._local_safe_model
            if policy.startswith("route:") and policy[6:].strip():
                return policy[6:].strip()
        return None

    @staticmethod
    def _inject_placeholder_hint(messages: list[ChatMessage]) -> list[ChatMessage]:
        if messages and messages[0].role == "system":
            existing = messages[0].content or ""
            merged = f"{_PLACEHOLDER_HINT}\n{existing}".strip()
            return [replace(messages[0], content=merged), *messages[1:]]
        return [ChatMessage(role="system", content=_PLACEHOLDER_HINT), *messages]

    def _evaluate_tools(
        self,
        tenant_id: str,
        tool_calls: tuple,
        mapping: dict[str, str],
        confirmation_id: str | None,
    ) -> tuple[tuple, tuple[str, ...]]:
        if not tool_calls:
            return (), ()
        if self._tool_policy is not None:
            return self._tool_policy.evaluate(
                tenant_id,
                tool_calls,
                mapping,
                self._restore,
                approved_confirmation_id=confirmation_id,
            )
        restored = tuple(
            replace(tc, arguments=self._restore(tc.arguments, mapping, json_safe=True))
            for tc in tool_calls
        )
        return restored, ()

    def _restore(self, text: str, mapping: dict[str, str], *, json_safe: bool) -> str:
        if not mapping or not text:
            return text
        if json_safe:
            try:
                return self._pii.restore(text, mapping, json_safe=True)
            except TypeError:
                return self._pii.restore(text, json_safe_mapping(mapping))
        return self._pii.restore(text, mapping)

    async def _settle(self, ctx: _Prepared, actual_usd: float) -> None:
        if self._quota is None or ctx.reservation is None:
            return
        try:
            await asyncio.shield(
                asyncio.to_thread(self._quota.settle, ctx.reservation, actual_usd)
            )
        except Exception as exc:
            # The reservation stays counted: wrong only on the safe side.
            _logger.error("quota_settle_failed err=%s", type(exc).__name__)

    @staticmethod
    def _estimate_usage(ctx: _Prepared, output: str) -> Usage:
        return Usage(estimate_prompt_tokens(ctx.request.messages), estimate_tokens(output))

    async def _record_trace(
        self, ctx: _Prepared, *, model: str, provider: str, cached: bool
    ) -> None:
        if self._traces is None:
            return
        trace = GatewayTrace(
            timestamp_iso=datetime.now(timezone.utc).isoformat(),
            tenant_id=ctx.request.tenant_id,
            route_tier=ctx.decision.tier,
            model=model,
            provider=provider,
            cached=cached,
            streamed=ctx.streamed,
            masked_types=tuple(ctx.detections),
            masked_prompt=ctx.prompt,
            latency_ms=round((time.perf_counter() - ctx.started_at) * 1000.0, 2),
            shadow=self._shadow_mode,
        )
        try:
            await asyncio.to_thread(self._traces.add, trace)
        except Exception as exc:
            _logger.warning("trace_record_failed err=%s", type(exc).__name__)
