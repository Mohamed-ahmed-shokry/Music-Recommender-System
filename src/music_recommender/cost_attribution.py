"""Multi-tenant cost attribution, serving SLO budgeting, and capacity forecasting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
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
