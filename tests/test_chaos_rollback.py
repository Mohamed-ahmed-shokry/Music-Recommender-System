"""Unit tests for chaos fault-injection models and rollback controller."""

from __future__ import annotations

from pathlib import Path

import pytest

from music_recommender.canary import CanaryPolicy, DeploymentMode, ShadowCanaryRouter
from music_recommender.chaos_rollback import (
    BlastRadiusReport,
    ChaosFaultRule,
    ChaosRollbackController,
    FaultInjectionResult,
    FaultType,
    PlaybookExecutionStatus,
    RollbackActionType,
    RollbackExecutionRecord,
    RollbackPlaybook,
    RollbackPlaybookStep,
    get_chaos_controller,
    reset_chaos_controller,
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


def test_fault_registry_deterministic_evaluation_and_blast_radius() -> None:
    controller = ChaosRollbackController()
    rule = ChaosFaultRule(
        rule_id="canary-latency-spike",
        fault_type=FaultType.LATENCY_SPIKE,
        target_arm="canary",
        probability=1.0,
        latency_ms=450.0,
        blast_radius_pct=100.0,
    )
    controller.register_fault_rule(rule)
    assert len(controller.list_fault_rules()) == 1

    # Deterministic injection on canary, untouched on champion
    res1 = controller.evaluate_fault("user-1", arm="canary")
    res2 = controller.evaluate_fault("user-1", arm="canary")
    assert res1.injected is True
    assert res1.rule_id == "canary-latency-spike"
    assert res1.added_latency_ms == 450.0
    assert res2.injected is True

    champ_res = controller.evaluate_fault("user-1", arm="champion")
    assert champ_res.injected is False

    # Blast-radius simulation detects guardrail breach
    report = controller.simulate_blast_radius(
        "canary-latency-spike",
        sample_size=100,
        baseline_p95_ms=80.0,
        latency_threshold_ms=500.0,
    )
    assert report.affected_requests == 100
    assert report.projected_p95_ms == 530.0
    assert report.guardrail_breached is True
    assert report.recommended_rollback is True

    # Disabling rule stops injection
    controller.set_fault_enabled("canary-latency-spike", False)
    assert controller.evaluate_fault("user-1", arm="canary").injected is False
    assert controller.remove_fault_rule("canary-latency-spike") is True
    assert controller.remove_fault_rule("missing") is False

    with pytest.raises(KeyError):
        controller.set_fault_enabled("missing", True)
    with pytest.raises(KeyError):
        controller.simulate_blast_radius("missing")
    with pytest.raises(ValueError, match="arm"):
        controller.evaluate_fault("user-1", arm="invalid")


def test_rollback_playbooks_canary_integration_and_persistence(tmp_path: Path) -> None:
    controller = ChaosRollbackController()
    assert len(controller.list_playbooks()) == 3

    router = ShadowCanaryRouter(
        policy=CanaryPolicy(canary_weight=0.25, mode=DeploymentMode.CANARY)
    )
    # Dry run should not roll back the canary router
    dry_record = controller.trigger_rollback(
        "default-latency-rollback",
        reason="dry-run latency drill",
        canary_router=router,
        dry_run=True,
    )
    assert dry_record.status == PlaybookExecutionStatus.DRY_RUN
    assert dry_record.canary_rolled_back is False
    assert router.policy.mode == DeploymentMode.CANARY

    # Auto-rollback below thresholds returns None
    no_trigger = controller.evaluate_and_auto_rollback(
        error_rate=0.01,
        p95_latency_ms=100.0,
        fault_type=FaultType.ERROR_BURST,
        canary_router=router,
    )
    assert no_trigger is None

    # Auto-rollback above error threshold rolls back canary router
    exec_record = controller.evaluate_and_auto_rollback(
        error_rate=0.12,
        p95_latency_ms=120.0,
        fault_type=FaultType.ERROR_BURST,
        canary_router=router,
    )
    assert exec_record is not None
    assert exec_record.status == PlaybookExecutionStatus.EXECUTED
    assert exec_record.canary_rolled_back is True
    assert router.policy.mode == DeploymentMode.ROLLED_BACK
    assert router.policy.canary_weight == 0.0

    # Status summary and JSON state persistence
    status = controller.get_status()
    assert status["rollbacks_executed_total"] == 1
    assert status["executions_total"] == 2

    state_file = tmp_path / "chaos_state.json"
    controller.save_state(state_file)
    restored = ChaosRollbackController()
    restored.load_state(state_file)
    assert restored.get_status()["executions_total"] == 2
    assert len(restored.list_playbooks()) == 3

    with pytest.raises(KeyError):
        controller.trigger_rollback("unknown-playbook", reason="test")

    # Global accessors
    c1 = reset_chaos_controller()
    assert get_chaos_controller() is c1
