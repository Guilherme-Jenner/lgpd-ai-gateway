from datetime import datetime, timezone
import threading

from app.domain.models import QuotaExceededError, QuotaLimits, QuotaReservation
from app.infrastructure.postgres.database import Database

_GLOBAL_TENANT = "__global__"
_EPSILON = 1e-12

# (owner, period name, period key, cap)
Check = tuple[str, str, str, float]


def _active_windows(
    limits: QuotaLimits, now: datetime | None = None
) -> list[tuple[str, str, float]]:
    dt = now or datetime.now(timezone.utc)
    iso_year, iso_week, _ = dt.isocalendar()
    windows: list[tuple[str, str, float]] = []
    if limits.daily_usd is not None:
        windows.append(("daily", f"daily:{dt.date().isoformat()}", limits.daily_usd))
    if limits.weekly_usd is not None:
        windows.append(("weekly", f"weekly:{iso_year}-W{iso_week:02d}", limits.weekly_usd))
    if limits.monthly_usd is not None:
        windows.append(("monthly", f"monthly:{dt.strftime('%Y-%m')}", limits.monthly_usd))
    return windows


class _QuotaBase:
    def __init__(
        self,
        daily_limit_usd: float | None = 1.0,
        default_limits: QuotaLimits | None = None,
        tenant_limits: dict[str, QuotaLimits] | None = None,
        global_daily_limit_usd: float | None = None,
    ) -> None:
        self._default_limits = default_limits or QuotaLimits(daily_usd=daily_limit_usd)
        self._tenant_limits = tenant_limits or {}
        self._global_daily_limit_usd = global_daily_limit_usd

    def _checks(self, tenant_id: str, amount_usd: float) -> list[Check]:
        if amount_usd < 0:
            raise ValueError("amount_usd must be non-negative")
        now = datetime.now(timezone.utc)
        limits = self._tenant_limits.get(tenant_id, self._default_limits)
        checks = [(tenant_id, name, key, cap) for name, key, cap in _active_windows(limits, now)]
        if self._global_daily_limit_usd is not None:
            key = f"daily:{now.date().isoformat()}"
            checks.append((_GLOBAL_TENANT, "global_daily", key, self._global_daily_limit_usd))
        return checks

    @staticmethod
    def _reservation(checks: list[Check], amount_usd: float) -> QuotaReservation:
        # The keys are kept so that a request crossing midnight settles where it reserved.
        return QuotaReservation(amount_usd, tuple((owner, key) for owner, _, key, _ in checks))


class InMemoryQuotaRepository(_QuotaBase):
    """In-memory quota tracker: tenant daily/weekly/monthly caps plus a global daily cap."""

    def __init__(
        self,
        daily_limit_usd: float | None = 1.0,
        default_limits: QuotaLimits | None = None,
        tenant_limits: dict[str, QuotaLimits] | None = None,
        global_daily_limit_usd: float | None = None,
    ) -> None:
        super().__init__(daily_limit_usd, default_limits, tenant_limits, global_daily_limit_usd)
        self._spent: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def reserve(self, tenant_id: str, amount_usd: float) -> QuotaReservation:
        checks = self._checks(tenant_id, amount_usd)
        with self._lock:
            for owner, name, key, cap in checks:
                if self._spent.get((owner, key), 0.0) + amount_usd > cap + _EPSILON:
                    raise QuotaExceededError(tenant_id, cap, period=name)
            for owner, _, key, _ in checks:
                self._spent[(owner, key)] = self._spent.get((owner, key), 0.0) + amount_usd
        return self._reservation(checks, amount_usd)

    def settle(self, reservation: QuotaReservation, actual_usd: float) -> None:
        delta = actual_usd - reservation.amount_usd
        with self._lock:
            for key in reservation.keys:
                self._spent[key] = max(0.0, self._spent.get(key, 0.0) + delta)

    def spent(self, tenant_id: str) -> dict[str, float]:
        with self._lock:
            return {key: usd for (owner, key), usd in self._spent.items() if owner == tenant_id}


class PostgresQuotaRepository(_QuotaBase):
    """Atomic PostgreSQL quota tracker: all windows are reserved in one transaction or none."""

    def __init__(
        self,
        db: Database,
        daily_limit_usd: float | None = 1.0,
        default_limits: QuotaLimits | None = None,
        tenant_limits: dict[str, QuotaLimits] | None = None,
        global_daily_limit_usd: float | None = None,
    ) -> None:
        super().__init__(daily_limit_usd, default_limits, tenant_limits, global_daily_limit_usd)
        self._db = db

    def reserve(self, tenant_id: str, amount_usd: float) -> QuotaReservation:
        checks = self._checks(tenant_id, amount_usd)
        with self._db.connection() as conn:
            for owner, name, key, cap in checks:
                # The first INSERT of a window has no row to compare with, so check it here.
                row = None
                if amount_usd <= cap + _EPSILON:
                    row = conn.execute(
                        """
                        INSERT INTO tenant_period_quota (tenant_id, period_key, spent_usd)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (tenant_id, period_key) DO UPDATE
                        SET spent_usd = tenant_period_quota.spent_usd + EXCLUDED.spent_usd
                        WHERE tenant_period_quota.spent_usd + EXCLUDED.spent_usd <= %s + 1e-12
                        RETURNING spent_usd
                        """,
                        (owner, key, amount_usd, cap),
                    ).fetchone()
                if row is None:  # raising rolls every window back
                    raise QuotaExceededError(tenant_id, cap, period=name)
        return self._reservation(checks, amount_usd)

    def settle(self, reservation: QuotaReservation, actual_usd: float) -> None:
        delta = actual_usd - reservation.amount_usd
        with self._db.connection() as conn:
            for owner, key in reservation.keys:
                conn.execute(
                    "UPDATE tenant_period_quota SET spent_usd = GREATEST(0, spent_usd + %s)"
                    " WHERE tenant_id = %s AND period_key = %s",
                    (delta, owner, key),
                )

    def spent(self, tenant_id: str) -> dict[str, float]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT period_key, spent_usd FROM tenant_period_quota WHERE tenant_id = %s"
                " ORDER BY period_key DESC LIMIT 100",
                (tenant_id,),
            ).fetchall()
        return {key: usd for key, usd in rows}
