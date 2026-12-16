"""Unit tests for chaos fault-injection models and rollback controller."""

from __future__ import annotations

import pytest

from music_recommender.chaos_rollback import (
    BlastRadiusReport,
    ChaosFaultRule,
    FaultInjectionResult,
    FaultType,
    PlaybookExecutionStatus,
    RollbackActionType,
    RollbackExecutionRecord,
    RollbackPlaybook,
    RollbackPlaybookStep,
)


def test_chaos_fault_rule_roundtrip_and_validation() -> None:
    rule = ChaosFaultRule(
        rule_id="canary-lat-1",
        fault_type=FaultType.LATENCY_SPIKE,
        target_arm="canary",
        probability=0.5,
        latency_ms=250.0,
        error_rate_boost=0.02,
        blast_radius_pct=25.0,
        description="Simulate canary tail latency spike",
    )
    restored = ChaosFaultRule.from_dict(rule.to_dict())
    assert restored == rule
    assert restored.fault_type == FaultType.LATENCY_SPIKE
    assert PlaybookExecutionStatus.EXECUTED.value == "executed"
    assert RollbackActionType.SHIFT_TRAFFIC_TO_CHAMPION.value == (
        "shift_traffic_to_champion"
    )

    with pytest.raises(ValueError, match="rule_id"):
        ChaosFaultRule(rule_id="  ", fault_type=FaultType.TIMEOUT)
    with pytest.raises(ValueError, match="target_arm"):
        ChaosFaultRule(rule_id="r1", fault_type=FaultType.TIMEOUT, target_arm="shadow")
    with pytest.raises(ValueError, match="probability"):
        ChaosFaultRule(rule_id="r1", fault_type=FaultType.TIMEOUT, probability=1.5)
    with pytest.raises(ValueError, match="latency_ms"):
        ChaosFaultRule(rule_id="r1", fault_type=FaultType.TIMEOUT, latency_ms=-10.0)
    with pytest.raises(ValueError, match="error_rate_boost"):
        ChaosFaultRule(
            rule_id="r1", fault_type=FaultType.ERROR_BURST, error_rate_boost=1.2
        )
    with pytest.raises(ValueError, match="blast_radius_pct"):
        ChaosFaultRule(
            rule_id="r1", fault_type=FaultType.ERROR_BURST, blast_radius_pct=120.0
        )


def test_fault_injection_result_and_blast_radius_serialization() -> None:
    result = FaultInjectionResult(
        rule_id="canary-err-1",
        entity_id="user-42",
        arm="canary",
        injected=True,
        fault_type=FaultType.ERROR_BURST,
        added_latency_ms=12.5,
        simulated_error=True,
    )
    payload = result.to_dict()
    assert payload["injected"] is True
    assert payload["fault_type"] == "error_burst"
    assert payload["simulated_error"] is True

    report = BlastRadiusReport(
        rule_id="canary-err-1",
        fault_type=FaultType.ERROR_BURST,
        target_arm="canary",
        simulated_requests=100,
        affected_requests=20,
        affected_pct=20.0,
        baseline_error_rate=0.01,
        projected_error_rate=0.11,
        baseline_p95_ms=80.0,
        projected_p95_ms=120.0,
        guardrail_breached=True,
        recommended_rollback=True,
    )
    report_dict = report.to_dict()
    assert report_dict["guardrail_breached"] is True
    assert report_dict["recommended_rollback"] is True
    assert report_dict["affected_pct"] == 20.0


def test_rollback_playbook_and_execution_record_roundtrip() -> None:
    step = RollbackPlaybookStep(
        step_order=1,
        action=RollbackActionType.SHIFT_TRAFFIC_TO_CHAMPION,
        description="Shift 100% traffic back to champion",
        timeout_seconds=15.0,
    )
    assert RollbackPlaybookStep.from_dict(step.to_dict()) == step

    playbook = RollbackPlaybook(
        playbook_id="pb-err",
        name="Error Burst Rollback",
        trigger_fault_types=(FaultType.ERROR_BURST, FaultType.TIMEOUT),
        max_error_rate=0.05,
        max_p95_latency_ms=400.0,
        steps=(step,),
    )
    assert RollbackPlaybook.from_dict(playbook.to_dict()) == playbook

    record = RollbackExecutionRecord(
        execution_id="exec-001",
        playbook_id="pb-err",
        trigger_reason="error_rate=0.12 > 0.05",
        status=PlaybookExecutionStatus.EXECUTED,
        dry_run=False,
        steps_executed=("shift_traffic_to_champion",),
        canary_rolled_back=True,
    )
    assert RollbackExecutionRecord.from_dict(record.to_dict()) == record

    with pytest.raises(ValueError, match="step_order"):
        RollbackPlaybookStep(
            step_order=0,
            action=RollbackActionType.FREEZE_CANARY,
            description="Invalid order",
        )
    with pytest.raises(ValueError, match="trigger_fault_types"):
        RollbackPlaybook(
            playbook_id="pb-empty",
            name="Empty",
            trigger_fault_types=(),
        )
    with pytest.raises(ValueError, match="max_error_rate"):
        RollbackPlaybook(
            playbook_id="pb-bad",
            name="Bad",
            trigger_fault_types=(FaultType.TIMEOUT,),
            max_error_rate=1.5,
        )
