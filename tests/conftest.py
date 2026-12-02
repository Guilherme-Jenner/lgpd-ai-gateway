import pytest

from app.infrastructure import config

_REAL_ENV = (
    "GEMINI_API_KEY", "GEMINI_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DATABASE_URL",
    "GATEWAY_API_KEY", "TENANT_API_KEYS_JSON", "TENANT_LIMITS_JSON", "AUDIT_HMAC_SECRET",
)


@pytest.fixture(autouse=True)
def hermetic_settings(monkeypatch: pytest.MonkeyPatch):
    """Never read the developer's .env nor call paid APIs; open mode unless a test closes it."""
    monkeypatch.setattr(config, "load_dotenv_if_present", lambda *_a, **_k: None)
    for name in _REAL_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ALLOW_ANONYMOUS_TENANTS", "true")
