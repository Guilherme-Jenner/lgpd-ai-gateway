from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.domain.models import GatewayTrace
from app.infrastructure.audit.hmac_logger import HmacAuditLogger
from app.infrastructure.audit.trace_store import InMemoryTraceStore

ROOT = Path(__file__).resolve().parents[1]


def test_nginx_proxy_has_tls_and_ip_rate_limit():
    conf = (ROOT / "proxy" / "nginx.conf.template").read_text(encoding="utf-8")
    assert "limit_req_zone $binary_remote_addr zone=api_per_ip:10m rate=${RATE_LIMIT_RPS};" in conf
    assert "limit_req zone=api_per_ip burst=${RATE_LIMIT_BURST} nodelay;" in conf
    assert "limit_req_status 429;" in conf
    assert "ssl_protocols       TLSv1.2 TLSv1.3;" in conf
    assert "Strict-Transport-Security" in conf
    assert "proxy_buffering off;" in conf
    assert "set_real_ip_from  ${TRUSTED_PROXY_CIDR};" in conf
    assert "location /health" not in conf


def test_docker_compose_routes_external_traffic_via_proxy():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "proxy:" in compose
    assert 'expose: ["8000"]' in compose
    assert "127.0.0.1:8000:8000" not in compose
    assert "UVICORN_WORKERS:" in compose


def test_requirements_are_pinned_and_backup_script_exists():
    reqs = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert reqs and all("==" in r for r in reqs)
    assert (ROOT / "scripts" / "db_backup.py").is_file()


def test_in_memory_stores_are_thread_safe_under_concurrent_read_write():
    traces = InMemoryTraceStore(max_items=20)
    audit = HmacAuditLogger(secret="test-secret", max_events=50)

    def worker(idx: int) -> int:
        for step in range(50):
            traces.add(
                GatewayTrace(
                    timestamp_iso="2026-11-30T00:00:00Z",
                    tenant_id="t1",
                    route_tier="fast",
                    model="m",
                    provider="stub",
                    cached=False,
                    streamed=False,
                    masked_types=("CPF",),
                    masked_prompt="oi",
                    latency_ms=1.0,
                )
            )
            _ = traces.list_recent(limit=10, tenant_id="t1")
            audit.record_masked("t1", {"<CPF_1>": f"529982247{idx:02d}"})
            _ = audit.list_events("t1", limit=10)
        return step

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(8)))
    assert len(results) == 8
