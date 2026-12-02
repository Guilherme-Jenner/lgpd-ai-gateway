from dataclasses import dataclass, field


class PiiBlockedError(Exception):
    """Raised when a detected PII entity matches a block policy."""

    def __init__(self, blocked_types: tuple[str, ...]) -> None:
        self.blocked_types = blocked_types
        super().__init__(f"Request blocked by PII policy: {', '.join(blocked_types)}")


class QuotaExceededError(Exception):
    """Raised when a tenant exceeds its daily, weekly, or monthly spending limit."""

    def __init__(self, tenant_id: str, limit_usd: float, period: str = "daily") -> None:
        self.tenant_id = tenant_id
        self.limit_usd = limit_usd
        self.period = period
        super().__init__(
            f"{period.capitalize()} quota exceeded for tenant '{tenant_id}' (limit=${limit_usd:.4f})"
        )


@dataclass(frozen=True, slots=True)
class QuotaLimits:
    """Spending caps per time window for a tenant (None disables that window)."""

    daily_usd: float | None = 1.0
    weekly_usd: float | None = None
    monthly_usd: float | None = None


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Function/tool call requested by the assistant."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Single message in a chat conversation."""

    role: str
    content: str | None = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """Domain input for a chat completion request."""

    model: str
    messages: list[ChatMessage]
    tenant_id: str = "default"
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stop: tuple[str, ...] = ()
    tools: tuple[dict[str, object], ...] = ()
    tool_choice: str | dict[str, object] | None = None
    response_format: dict[str, object] | None = None
    confirmation_id: str | None = None


@dataclass(frozen=True, slots=True)
class Usage:
    """Tokens billed by the provider (reasoning tokens count as completion)."""

    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True, slots=True)
class QuotaReservation:
    """Budget held for one request: amount and the (owner, period) counters that hold it."""

    amount_usd: float
    keys: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class StreamText:
    """Restored text chunk for the client."""

    model: str
    text: str


@dataclass(frozen=True, slots=True)
class StreamEnd:
    """Last item of a stream: who really answered, and what it cost."""

    model: str
    provider: str
    usage: Usage | None = None
    finish_reason: str = "stop"
    tool_calls: tuple[ToolCall, ...] = ()
    confirmation_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Routing decision selecting target model tier and cache eligibility."""

    tier: str
    model: str
    cacheable: bool


@dataclass(frozen=True, slots=True)
class MaskResult:
    """Result of masking PII in a single text."""

    masked_text: str
    mapping: dict[str, str] = field(default_factory=dict)
    detections: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """LGPD audit record containing only rule metadata and an irreversible HMAC hash."""

    tenant_id: str
    rule: str
    pii_hash: str
    timestamp_iso: str


@dataclass(frozen=True, slots=True)
class GatewayTrace:
    """Sanitized execution trace shown in the /xray live inspector (never stores raw PII)."""

    timestamp_iso: str
    tenant_id: str
    route_tier: str
    model: str
    provider: str
    cached: bool
    streamed: bool
    masked_types: tuple[str, ...]
    masked_prompt: str
    latency_ms: float
    shadow: bool = False


@dataclass(frozen=True, slots=True)
class ChatResponse:
    """Domain output returned by an LLM provider or cache."""

    id: str
    model: str
    content: str
    provider: str = "stub"
    cached: bool = False
    masked_types: tuple[str, ...] = ()
    usage: Usage | None = None
    finish_reason: str = "stop"
    tool_calls: tuple[ToolCall, ...] = ()
    confirmation_ids: tuple[str, ...] = ()
