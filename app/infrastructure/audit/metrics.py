from collections import Counter
import threading


class GatewayMetrics:
    """Thread-safe Prometheus text-format counters for gateway observability."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._outcomes: Counter[str] = Counter()
        self._pii_kinds: Counter[str] = Counter()
        self._shadow_pii_kinds: Counter[str] = Counter()
        self._providers: Counter[str] = Counter()

    def record_outcome(self, outcome: str) -> None:
        with self._lock:
            self._outcomes[outcome] += 1

    def record_pii(self, kinds: list[str] | tuple[str, ...]) -> None:
        if not kinds:
            return
        with self._lock:
            for kind in kinds:
                self._pii_kinds[kind] += 1

    def record_shadow_pii(self, kinds: list[str] | tuple[str, ...]) -> None:
        if not kinds:
            return
        with self._lock:
            for kind in kinds:
                self._shadow_pii_kinds[kind] += 1

    def record_provider(self, provider: str) -> None:
        with self._lock:
            self._providers[provider] += 1

    def render_prometheus(self) -> str:
        with self._lock:
            outcomes = dict(sorted(self._outcomes.items()))
            pii = dict(sorted(self._pii_kinds.items()))
            shadow_pii = dict(sorted(self._shadow_pii_kinds.items()))
            providers = dict(sorted(self._providers.items()))

        lines = [
            "# HELP lgpd_gateway_requests_total Total chat requests by outcome.",
            "# TYPE lgpd_gateway_requests_total counter",
        ]
        for k, v in outcomes.items():
            lines.append(f'lgpd_gateway_requests_total{{outcome="{k}"}} {v}')

        lines.extend(
            [
                "# HELP lgpd_gateway_pii_masked_total Requests where each PII kind was masked.",
                "# TYPE lgpd_gateway_pii_masked_total counter",
            ]
        )
        for k, v in pii.items():
            lines.append(f'lgpd_gateway_pii_masked_total{{kind="{k}"}} {v}')

        lines.extend(
            [
                "# HELP lgpd_gateway_pii_shadow_total Requests where each PII kind was observed in shadow mode.",
                "# TYPE lgpd_gateway_pii_shadow_total counter",
            ]
        )
        for k, v in shadow_pii.items():
            lines.append(f'lgpd_gateway_pii_shadow_total{{kind="{k}"}} {v}')

        lines.extend(
            [
                "# HELP lgpd_gateway_provider_requests_total Upstream calls by provider.",
                "# TYPE lgpd_gateway_provider_requests_total counter",
            ]
        )
        for k, v in providers.items():
            lines.append(f'lgpd_gateway_provider_requests_total{{provider="{k}"}} {v}')

        return "\n".join(lines) + "\n"


METRICS = GatewayMetrics()
