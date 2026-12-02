from dataclasses import dataclass
import json
import os
from pathlib import Path

from app.application.pricing import Price
from app.domain.models import QuotaLimits

_DEFAULT_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
_DOTENV_CACHE: dict[Path, tuple[int, list[tuple[str, str]]]] = {}


def load_dotenv_if_present(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ without overriding existing vars."""
    path = env_path or _DEFAULT_ENV_PATH
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return
    cached = _DOTENV_CACHE.get(path)
    if cached is None or cached[0] != mtime_ns:
        pairs: list[tuple[str, str]] = []
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                pairs.append((key, value))
        _DOTENV_CACHE[path] = (mtime_ns, pairs)
    else:
        pairs = cached[1]
    for key, value in pairs:
        os.environ.setdefault(key, value)


def _optional_float(env_name: str, default: float | None = None) -> float | None:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    return float(raw)


def _ner_mode() -> str:
    mode = os.getenv("NER_MODE", "").strip().lower() or "light"
    if mode not in ("off", "light", "spacy", "strict"):
        raise ValueError("NER_MODE must be off, light, spacy or strict")
    return mode


def _parse_tenant_limits(raw_json: str, default_limits: QuotaLimits) -> dict[str, QuotaLimits]:
    if not raw_json:
        return {}
    parsed = json.loads(raw_json)
    result: dict[str, QuotaLimits] = {}
    for tenant_id, cfg in parsed.items():
        if not isinstance(cfg, dict):
            continue
        result[str(tenant_id)] = QuotaLimits(
            daily_usd=float(cfg["daily"]) if "daily" in cfg else default_limits.daily_usd,
            weekly_usd=float(cfg["weekly"]) if "weekly" in cfg else default_limits.weekly_usd,
            monthly_usd=float(cfg["monthly"]) if "monthly" in cfg else default_limits.monthly_usd,
        )
    return result


def _positive_float(env_name: str, default: float) -> float:
    value = float(os.getenv(env_name, "").strip() or default)
    if value <= 0:
        raise ValueError(f"{env_name} must be positive")
    return value


def _positive_int(env_name: str, default: int) -> int:
    return int(_positive_float(env_name, default))


def _parse_prices(raw_json: str) -> dict[str, Price]:
    """{"model": [input_usd, output_usd]} per 1M tokens."""
    if not raw_json:
        return {}
    return {str(m): Price(float(p[0]), float(p[1])) for m, p in json.loads(raw_json).items()}


def _parse_api_keys(raw_json: str) -> dict[str, str]:
    if not raw_json:
        return {}
    parsed = json.loads(raw_json)
    return {str(k): str(v) for k, v in parsed.items() if k and v}


def _parse_pii_policies(raw_json: str) -> dict[str, str]:
    if not raw_json:
        return {}
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("PII_POLICIES_JSON must be a JSON object")
    return {str(k).upper(): str(v).strip() for k, v in parsed.items() if k and v}


def _parse_csv_set(raw: str | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True, slots=True)
class GatewaySettings:
    gemini_api_key: str
    gemini_primary_model: str
    gemini_fallback_model: str
    openai_api_key: str
    openai_model: str
    openai_base_url: str
    anthropic_api_key: str
    anthropic_model: str
    ner_mode: str
    spacy_model: str
    allow_stub_fallback: bool
    database_url: str
    default_quota_limits: QuotaLimits
    tenant_quota_limits: dict[str, QuotaLimits]
    tenant_api_keys: dict[str, str]
    allow_anonymous_tenants: bool
    global_daily_quota_usd: float | None
    enable_xray: bool
    audit_hmac_secret: str
    audit_retention_days: int
    cache_enabled: bool
    cache_ttl_hours: float
    max_output_tokens: int
    model_prices: dict[str, Price]
    shadow_mode: bool = False
    placeholder_hint_enabled: bool = False
    pii_policies: dict[str, str] | None = None
    local_safe_model: str = ""
    tool_restore_allowlist: frozenset[str] | None = None
    tool_confirm_required: frozenset[str] = frozenset()


def load_settings() -> GatewaySettings:
    load_dotenv_if_present()
    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_KEY") or "").strip()
    default_limits = QuotaLimits(
        daily_usd=_optional_float("DAILY_QUOTA_USD", 1.0),
        weekly_usd=_optional_float("WEEKLY_QUOTA_USD", 5.0),
        monthly_usd=_optional_float("MONTHLY_QUOTA_USD", 20.0),
    )
    tenant_limits = _parse_tenant_limits(
        os.getenv("TENANT_LIMITS_JSON", "").strip(),
        default_limits,
    )
    tenant_api_keys = _parse_api_keys(os.getenv("TENANT_API_KEYS_JSON", "").strip())
    single_key = os.getenv("GATEWAY_API_KEY", "").strip()
    if single_key:
        tenant_api_keys.setdefault(single_key, "default")
    return GatewaySettings(
        gemini_api_key=gemini_key,
        gemini_primary_model=os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3-flash-preview").strip(),
        gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-6-luna").strip(),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5").strip(),
        ner_mode=_ner_mode(),
        spacy_model=os.getenv("SPACY_MODEL", "").strip() or "pt_core_news_lg",
        allow_stub_fallback=os.getenv("ALLOW_STUB_FALLBACK", "false").lower() == "true",
        database_url=os.getenv("DATABASE_URL", "").strip(),
        default_quota_limits=default_limits,
        tenant_quota_limits=tenant_limits,
        tenant_api_keys=tenant_api_keys,
        allow_anonymous_tenants=os.getenv("ALLOW_ANONYMOUS_TENANTS", "false").lower() == "true",
        global_daily_quota_usd=_optional_float("GLOBAL_DAILY_QUOTA_USD", 15.0),
        enable_xray=os.getenv("ENABLE_XRAY", "true").lower() == "true",
        audit_hmac_secret=os.getenv("AUDIT_HMAC_SECRET", "").strip(),
        audit_retention_days=_positive_int("AUDIT_RETENTION_DAYS", 180),
        cache_enabled=os.getenv("CACHE_ENABLED", "true").lower() == "true",
        cache_ttl_hours=_positive_float("CACHE_TTL_HOURS", 168.0),
        max_output_tokens=_positive_int("MAX_OUTPUT_TOKENS", 2048),
        model_prices=_parse_prices(os.getenv("MODEL_PRICES_JSON", "").strip()),
        shadow_mode=os.getenv("SHADOW_MODE", "false").lower() == "true",
        placeholder_hint_enabled=os.getenv("PLACEHOLDER_HINT_ENABLED", "false").lower() == "true",
        pii_policies=_parse_pii_policies(os.getenv("PII_POLICIES_JSON", "").strip()),
        local_safe_model=os.getenv("LOCAL_SAFE_MODEL", "").strip(),
        tool_restore_allowlist=(
            _parse_csv_set(os.getenv("TOOL_RESTORE_ALLOWLIST"))
            if "TOOL_RESTORE_ALLOWLIST" in os.environ
            else None
        ),
        tool_confirm_required=_parse_csv_set(os.getenv("TOOL_CONFIRM_REQUIRED")),
    )
