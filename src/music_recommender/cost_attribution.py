"""Multi-tenant cost attribution, serving SLO budgeting, and capacity forecasting."""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ResourceCategory(StrEnum):
    """Billable infrastructure resource categories for recommendation serving."""

    INFERENCE = "inference"
    FEATURE_STORE = "feature_store"
    STORAGE = "storage"
    TRAINING = "training"
    EGRESS = "egress"


@dataclass(frozen=True)
class CostRateCard:
    """Unit-economics USD pricing rates for multi-tenant attribution."""

    usd_per_1k_requests: float = 0.04
    usd_per_cpu_second: float = 0.000018
    usd_per_gb_month: float = 0.023
    usd_per_egress_gb: float = 0.09
    usd_per_training_minute: float = 0.05

    def __post_init__(self) -> None:
        for attr in (
            "usd_per_1k_requests",
            "usd_per_cpu_second",
            "usd_per_gb_month",
            "usd_per_egress_gb",
            "usd_per_training_minute",
        ):
            if getattr(self, attr) < 0.0:
                raise ValueError(f"{attr} must be >= 0")

    def to_dict(self) -> dict[str, float]:
        return {
            "usd_per_1k_requests": self.usd_per_1k_requests,
            "usd_per_cpu_second": self.usd_per_cpu_second,
            "usd_per_gb_month": self.usd_per_gb_month,
            "usd_per_egress_gb": self.usd_per_egress_gb,
            "usd_per_training_minute": self.usd_per_training_minute,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CostRateCard:
        return cls(
            usd_per_1k_requests=float(payload.get("usd_per_1k_requests", 0.04)),
            usd_per_cpu_second=float(payload.get("usd_per_cpu_second", 0.000018)),
            usd_per_gb_month=float(payload.get("usd_per_gb_month", 0.023)),
            usd_per_egress_gb=float(payload.get("usd_per_egress_gb", 0.09)),
            usd_per_training_minute=float(payload.get("usd_per_training_minute", 0.05)),
        )


@dataclass(frozen=True)
class TenantBudgetPolicy:
    """Monthly FinOps budget and serving latency SLO target for a tenant."""

    tenant_id: str
    monthly_budget_usd: float = 500.0
    alert_threshold_pct: float = 80.0
    slo_target_p99_ms: float = 150.0

    def __post_init__(self) -> None:
        if not self.tenant_id.strip():
            raise ValueError("tenant_id must not be empty")
        if self.monthly_budget_usd <= 0.0:
            raise ValueError("monthly_budget_usd must be > 0")
        if not (0.0 < self.alert_threshold_pct <= 100.0):
            raise ValueError("alert_threshold_pct must be in (0, 100]")
        if self.slo_target_p99_ms <= 0.0:
            raise ValueError("slo_target_p99_ms must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "monthly_budget_usd": round(self.monthly_budget_usd, 4),
            "alert_threshold_pct": round(self.alert_threshold_pct, 2),
            "slo_target_p99_ms": round(self.slo_target_p99_ms, 2),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TenantBudgetPolicy:
        return cls(
            tenant_id=str(payload["tenant_id"]),
            monthly_budget_usd=float(payload.get("monthly_budget_usd", 500.0)),
            alert_threshold_pct=float(payload.get("alert_threshold_pct", 80.0)),
            slo_target_p99_ms=float(payload.get("slo_target_p99_ms", 150.0)),
        )


@dataclass(frozen=True)
class TenantCostSummary:
    """Aggregated resource consumption and attributed USD spend for a tenant."""

    tenant_id: str
    requests_count: int
    cpu_seconds: float
    storage_gb: float
    egress_gb: float
    training_minutes: float
    cost_by_category: dict[str, float]
    total_cost_usd: float
    monthly_budget_usd: float
    budget_utilization_pct: float
    alert_triggered: bool
    budget_exceeded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "requests_count": self.requests_count,
            "cpu_seconds": round(self.cpu_seconds, 4),
            "storage_gb": round(self.storage_gb, 4),
            "egress_gb": round(self.egress_gb, 4),
            "training_minutes": round(self.training_minutes, 4),
            "cost_by_category": {
                k: round(v, 6) for k, v in self.cost_by_category.items()
            },
            "total_cost_usd": round(self.total_cost_usd, 6),
            "monthly_budget_usd": round(self.monthly_budget_usd, 4),
            "budget_utilization_pct": round(self.budget_utilization_pct, 4),
            "alert_triggered": self.alert_triggered,
            "budget_exceeded": self.budget_exceeded,
        }


@dataclass(frozen=True)
class CapacityForecast:
    """Linear-trend serving demand and replica capacity forecast."""

    horizon_days: int
    current_daily_requests: float
    projected_daily_requests: float
    growth_rate_daily_pct: float
    current_replicas: int
    recommended_replicas: int
    headroom_pct: float
    projected_monthly_cost_usd: float
    generated_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_days": self.horizon_days,
            "current_daily_requests": round(self.current_daily_requests, 2),
            "projected_daily_requests": round(self.projected_daily_requests, 2),
            "growth_rate_daily_pct": round(self.growth_rate_daily_pct, 4),
            "current_replicas": self.current_replicas,
            "recommended_replicas": self.recommended_replicas,
            "headroom_pct": round(self.headroom_pct, 4),
            "projected_monthly_cost_usd": round(self.projected_monthly_cost_usd, 4),
            "generated_at": self.generated_at,
        }


@dataclass
class _TenantLedger:
    requests_count: int = 0
    cpu_seconds: float = 0.0
    storage_gb: float = 0.0
    egress_gb: float = 0.0
    training_minutes: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests_count": self.requests_count,
            "cpu_seconds": self.cpu_seconds,
            "storage_gb": self.storage_gb,
            "egress_gb": self.egress_gb,
            "training_minutes": self.training_minutes,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> _TenantLedger:
        return cls(
            requests_count=int(payload.get("requests_count", 0)),
            cpu_seconds=float(payload.get("cpu_seconds", 0.0)),
            storage_gb=float(payload.get("storage_gb", 0.0)),
            egress_gb=float(payload.get("egress_gb", 0.0)),
            training_minutes=float(payload.get("training_minutes", 0.0)),
        )


def _linear_ols_slope_intercept(values: list[float]) -> tuple[float, float]:
    """Compute closed-form OLS slope and intercept for series x = 0..n-1."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 0.0, float(values[0])
    mean_x = (n - 1) / 2.0
    mean_y = sum(values) / n
    num = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(values))
    den = sum((i - mean_x) ** 2 for i in range(n))
    slope = num / den if den > 1e-12 else 0.0
    intercept = mean_y - slope * mean_x
    return slope, intercept


class CostAttributionEngine:
    """Thread-safe multi-tenant FinOps cost attribution & capacity forecaster."""

    def __init__(
        self,
        rate_card: CostRateCard | None = None,
        default_monthly_budget_usd: float = 500.0,
    ) -> None:
        if default_monthly_budget_usd <= 0.0:
            raise ValueError("default_monthly_budget_usd must be > 0")
        self._lock = threading.RLock()
        self._rate_card = rate_card or CostRateCard()
        self._default_budget_usd = float(default_monthly_budget_usd)
        self._policies: dict[str, TenantBudgetPolicy] = {}
        self._ledgers: dict[str, _TenantLedger] = {}

    @property
    def rate_card(self) -> CostRateCard:
        with self._lock:
            return self._rate_card

    def set_tenant_budget(self, policy: TenantBudgetPolicy) -> TenantBudgetPolicy:
        with self._lock:
            self._policies[policy.tenant_id] = policy
            return policy

    def get_tenant_budget(self, tenant_id: str) -> TenantBudgetPolicy:
        with self._lock:
            if tenant_id in self._policies:
                return self._policies[tenant_id]
            return TenantBudgetPolicy(
                tenant_id=tenant_id,
                monthly_budget_usd=self._default_budget_usd,
            )

    def _summarize_locked(self, tenant_id: str) -> TenantCostSummary:
        ledger = self._ledgers.get(tenant_id, _TenantLedger())
        policy = self._policies.get(
            tenant_id,
            TenantBudgetPolicy(
                tenant_id=tenant_id,
                monthly_budget_usd=self._default_budget_usd,
            ),
        )
        rc = self._rate_card
        inf_cost = (ledger.requests_count / 1000.0) * rc.usd_per_1k_requests
        fs_cost = ledger.cpu_seconds * rc.usd_per_cpu_second
        st_cost = ledger.storage_gb * rc.usd_per_gb_month
        eg_cost = ledger.egress_gb * rc.usd_per_egress_gb
        tr_cost = ledger.training_minutes * rc.usd_per_training_minute
        by_cat = {
            ResourceCategory.INFERENCE.value: inf_cost,
            ResourceCategory.FEATURE_STORE.value: fs_cost,
            ResourceCategory.STORAGE.value: st_cost,
            ResourceCategory.EGRESS.value: eg_cost,
            ResourceCategory.TRAINING.value: tr_cost,
        }
        total = sum(by_cat.values())
        util_pct = (total / policy.monthly_budget_usd) * 100.0
        return TenantCostSummary(
            tenant_id=tenant_id,
            requests_count=ledger.requests_count,
            cpu_seconds=ledger.cpu_seconds,
            storage_gb=ledger.storage_gb,
            egress_gb=ledger.egress_gb,
            training_minutes=ledger.training_minutes,
            cost_by_category=by_cat,
            total_cost_usd=total,
            monthly_budget_usd=policy.monthly_budget_usd,
            budget_utilization_pct=util_pct,
            alert_triggered=util_pct >= policy.alert_threshold_pct,
            budget_exceeded=total > policy.monthly_budget_usd,
        )

    def record_usage(
        self,
        tenant_id: str,
        *,
        requests: int = 0,
        cpu_seconds: float = 0.0,
        storage_gb: float = 0.0,
        egress_gb: float = 0.0,
        training_minutes: float = 0.0,
    ) -> TenantCostSummary:
        """Record billable resource usage for a tenant and return updated summary."""
        if not tenant_id.strip():
            raise ValueError("tenant_id must not be empty")
        if (
            requests < 0
            or cpu_seconds < 0.0
            or storage_gb < 0.0
            or egress_gb < 0.0
            or training_minutes < 0.0
        ):
            raise ValueError("usage metrics must be non-negative")

        with self._lock:
            ledger = self._ledgers.setdefault(tenant_id, _TenantLedger())
            ledger.requests_count += int(requests)
            ledger.cpu_seconds += float(cpu_seconds)
            ledger.storage_gb += float(storage_gb)
            ledger.egress_gb += float(egress_gb)
            ledger.training_minutes += float(training_minutes)
            return self._summarize_locked(tenant_id)

    def get_tenant_summary(self, tenant_id: str) -> TenantCostSummary:
        with self._lock:
            return self._summarize_locked(tenant_id)

    def list_tenant_summaries(self) -> list[TenantCostSummary]:
        with self._lock:
            tenant_ids = sorted(set(self._ledgers.keys()) | set(self._policies.keys()))
            return [self._summarize_locked(tid) for tid in tenant_ids]

    def forecast_capacity(
        self,
        *,
        daily_request_samples: list[float] | tuple[float, ...] | None = None,
        horizon_days: int = 30,
        replica_capacity_rps: float = 50.0,
        current_replicas: int = 2,
        target_utilization: float = 0.7,
        peak_to_mean_ratio: float = 2.5,
    ) -> CapacityForecast:
        """Project daily request growth, replica sizing, and monthly USD cost."""
        if horizon_days <= 0:
            raise ValueError("horizon_days must be > 0")
        if replica_capacity_rps <= 0.0:
            raise ValueError("replica_capacity_rps must be > 0")
        if current_replicas <= 0:
            raise ValueError("current_replicas must be > 0")
        if not (0.0 < target_utilization <= 1.0):
            raise ValueError("target_utilization must be in (0, 1]")

        with self._lock:
            if daily_request_samples:
                samples = [max(0.0, float(v)) for v in daily_request_samples]
            else:
                total_reqs = sum(lg.requests_count for lg in self._ledgers.values())
                samples = [float(max(1000, total_reqs))]

            slope, intercept = _linear_ols_slope_intercept(samples)
            current_daily = samples[-1]
            future_x = (len(samples) - 1) + horizon_days
            projected_daily = max(0.0, intercept + slope * future_x)
            growth_pct = (
                (slope / current_daily) * 100.0 if current_daily > 1e-9 else 0.0
            )

            # Convert projected daily requests to peak RPS
            mean_rps = projected_daily / 86400.0
            peak_rps = mean_rps * peak_to_mean_ratio
            effective_per_replica = replica_capacity_rps * target_utilization
            recommended = max(1, math.ceil(peak_rps / effective_per_replica))

            total_capacity_rps = current_replicas * replica_capacity_rps
            headroom_pct = max(
                0.0,
                ((total_capacity_rps - peak_rps) / total_capacity_rps) * 100.0,
            )
            projected_monthly_requests = projected_daily * 30.0
            projected_monthly_cost = (
                projected_monthly_requests / 1000.0
            ) * self._rate_card.usd_per_1k_requests

            return CapacityForecast(
                horizon_days=horizon_days,
                current_daily_requests=current_daily,
                projected_daily_requests=projected_daily,
                growth_rate_daily_pct=growth_pct,
                current_replicas=current_replicas,
                recommended_replicas=recommended,
                headroom_pct=headroom_pct,
                projected_monthly_cost_usd=projected_monthly_cost,
            )

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            summaries = self.list_tenant_summaries()
            total_cost = sum(s.total_cost_usd for s in summaries)
            total_requests = sum(s.requests_count for s in summaries)
            over_budget = sum(1 for s in summaries if s.budget_exceeded)
            alerts = sum(1 for s in summaries if s.alert_triggered)
            return {
                "tenants_tracked": len(summaries),
                "total_requests": total_requests,
                "total_cost_usd": round(total_cost, 6),
                "tenants_over_budget": over_budget,
                "tenants_in_alert": alerts,
                "rate_card": self._rate_card.to_dict(),
                "tenant_ids": [s.tenant_id for s in summaries],
            }

    def export_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "rate_card": self._rate_card.to_dict(),
                "default_budget_usd": self._default_budget_usd,
                "policies": [p.to_dict() for p in self._policies.values()],
                "ledgers": {
                    tid: ledger.to_dict() for tid, ledger in self._ledgers.items()
                },
            }

    def import_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            if "rate_card" in state:
                self._rate_card = CostRateCard.from_dict(state["rate_card"])
            if "default_budget_usd" in state:
                self._default_budget_usd = float(state["default_budget_usd"])
            if "policies" in state:
                self._policies = {
                    p.tenant_id: p
                    for p in (
                        TenantBudgetPolicy.from_dict(item) for item in state["policies"]
                    )
                }
            if "ledgers" in state:
                self._ledgers = {
                    str(tid): _TenantLedger.from_dict(val)
                    for tid, val in state["ledgers"].items()
                }

    def save_state(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.export_state(), indent=2), encoding="utf-8")
        return target

    def load_state(self, path: str | Path) -> None:
        source = Path(path)
        self.import_state(json.loads(source.read_text(encoding="utf-8")))


_GLOBAL_COST_ENGINE: CostAttributionEngine | None = None
_GLOBAL_LOCK = threading.Lock()


def get_global_cost_engine() -> CostAttributionEngine:
    global _GLOBAL_COST_ENGINE
    with _GLOBAL_LOCK:
        if _GLOBAL_COST_ENGINE is None:
            _GLOBAL_COST_ENGINE = CostAttributionEngine()
        return _GLOBAL_COST_ENGINE


def set_global_cost_engine(engine: CostAttributionEngine | None) -> None:
    global _GLOBAL_COST_ENGINE
    with _GLOBAL_LOCK:
        _GLOBAL_COST_ENGINE = engine
