"""Tests for multi-tenant cost attribution, SLO budgeting, and capacity forecasting."""

from __future__ import annotations

from pathlib import Path

import pytest

from music_recommender.cost_attribution import (
    CapacityForecast,
    CostAttributionEngine,
    CostRateCard,
    ResourceCategory,
    TenantBudgetPolicy,
    TenantCostSummary,
    get_global_cost_engine,
    set_global_cost_engine,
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


def test_cost_attribution_engine_usage_and_budget_alerts() -> None:
    engine = CostAttributionEngine(
        rate_card=CostRateCard(
            usd_per_1k_requests=0.10,
            usd_per_training_minute=1.0,
        ),
        default_monthly_budget_usd=100.0,
    )
    engine.set_tenant_budget(
        TenantBudgetPolicy(
            tenant_id="tenant_a",
            monthly_budget_usd=10.0,
            alert_threshold_pct=80.0,
        )
    )
    s1 = engine.record_usage(
        "tenant_a",
        requests=50000,
        cpu_seconds=1000.0,
        storage_gb=10.0,
        egress_gb=5.0,
        training_minutes=4.0,
    )
    # 5.0 (inf) + 0.018 (cpu) + 0.23 (storage) + 0.45 (egress) + 4.0 (train) = 9.698
    assert s1.alert_triggered is True
    assert s1.budget_exceeded is False
    assert s1.total_cost_usd > 9.0

    s2 = engine.record_usage("tenant_a", training_minutes=2.0)
    assert s2.budget_exceeded is True
    assert engine.get_status()["tenants_over_budget"] == 1

    with pytest.raises(ValueError, match="non-negative"):
        engine.record_usage("tenant_a", requests=-5)


def test_capacity_forecast_and_state_persistence(tmp_path: Path) -> None:
    engine = CostAttributionEngine()
    engine.record_usage("tenant_b", requests=25000, training_minutes=5.0)

    forecast = engine.forecast_capacity(
        daily_request_samples=[100_000, 120_000, 140_000, 160_000],
        horizon_days=30,
        replica_capacity_rps=50.0,
        current_replicas=2,
    )
    assert forecast.projected_daily_requests == pytest.approx(760_000.0)
    assert forecast.growth_rate_daily_pct > 0.0
    assert forecast.recommended_replicas >= 1
    assert forecast.projected_monthly_cost_usd > 0.0

    # Default forecast without explicit samples uses recorded requests
    default_fc = engine.forecast_capacity(horizon_days=14)
    assert default_fc.current_daily_requests == pytest.approx(25000.0)

    state_file = tmp_path / "cost_state.json"
    engine.save_state(state_file)
    restored = CostAttributionEngine()
    restored.load_state(state_file)
    assert restored.get_tenant_summary("tenant_b").requests_count == 25000
    assert restored.get_status()["tenants_tracked"] == 1

    original = get_global_cost_engine()
    try:
        set_global_cost_engine(restored)
        assert get_global_cost_engine() is restored
    finally:
        set_global_cost_engine(original)
