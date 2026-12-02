"""Tests for multi-tenant cost attribution, SLO budgeting, and capacity forecasting."""

from __future__ import annotations

import pytest

from music_recommender.cost_attribution import (
    CapacityForecast,
    CostRateCard,
    ResourceCategory,
    TenantBudgetPolicy,
    TenantCostSummary,
)


def test_rate_card_and_budget_policy_validation_and_roundtrip() -> None:
    card = CostRateCard(usd_per_1k_requests=0.05, usd_per_training_minute=0.10)
    assert CostRateCard.from_dict(card.to_dict()) == card

    with pytest.raises(ValueError, match="usd_per_1k_requests"):
        CostRateCard(usd_per_1k_requests=-0.01)

    policy = TenantBudgetPolicy(
        tenant_id="acme",
        monthly_budget_usd=250.0,
        alert_threshold_pct=85.0,
        slo_target_p99_ms=120.0,
    )
    assert TenantBudgetPolicy.from_dict(policy.to_dict()) == policy

    with pytest.raises(ValueError, match="tenant_id"):
        TenantBudgetPolicy(tenant_id="  ")
    with pytest.raises(ValueError, match="monthly_budget_usd"):
        TenantBudgetPolicy(tenant_id="acme", monthly_budget_usd=0.0)
    with pytest.raises(ValueError, match="alert_threshold_pct"):
        TenantBudgetPolicy(tenant_id="acme", alert_threshold_pct=150.0)
    with pytest.raises(ValueError, match="slo_target_p99_ms"):
        TenantBudgetPolicy(tenant_id="acme", slo_target_p99_ms=0.0)


def test_cost_summary_and_capacity_forecast_serialization() -> None:
    summary = TenantCostSummary(
        tenant_id="acme",
        requests_count=10000,
        cpu_seconds=120.0,
        storage_gb=5.0,
        egress_gb=2.0,
        training_minutes=10.0,
        cost_by_category={ResourceCategory.INFERENCE.value: 0.4},
        total_cost_usd=1.2,
        monthly_budget_usd=100.0,
        budget_utilization_pct=1.2,
        alert_triggered=False,
        budget_exceeded=False,
    )
    assert summary.to_dict()["tenant_id"] == "acme"

    forecast = CapacityForecast(
        horizon_days=30,
        current_daily_requests=100000.0,
        projected_daily_requests=150000.0,
        growth_rate_daily_pct=1.5,
        current_replicas=2,
        recommended_replicas=3,
        headroom_pct=35.0,
        projected_monthly_cost_usd=180.0,
    )
    assert forecast.to_dict()["recommended_replicas"] == 3
