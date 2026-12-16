"""Automated canary rollback playbooks and chaos fault-injection harness."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

_VALID_TARGET_ARMS = frozenset({"canary", "champion", "all"})


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _deterministic_score(key: str) -> float:
    """Return a deterministic float in [0.0, 1.0) from a SHA-256 digest."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


class FaultType(StrEnum):
    """Supported chaos fault-injection failure modes."""

    LATENCY_SPIKE = "latency_spike"
    ERROR_BURST = "error_burst"
    TIMEOUT = "timeout"
    DEGRADED_FALLBACK = "degraded_fallback"
    DEPENDENCY_OUTAGE = "dependency_outage"


class RollbackActionType(StrEnum):
    """Ordered remediation steps executed during a canary rollback playbook."""

    SHIFT_TRAFFIC_TO_CHAMPION = "shift_traffic_to_champion"
    FREEZE_CANARY = "freeze_canary"
    INVALIDATE_EDGE_CACHE = "invalidate_edge_cache"
    OPEN_CIRCUIT_BREAKER = "open_circuit_breaker"
    NOTIFY_ONCALL = "notify_oncall"


class PlaybookExecutionStatus(StrEnum):
    """Lifecycle outcome of a rollback playbook execution."""

    TRIGGERED = "triggered"
    EXECUTED = "executed"
    DRY_RUN = "dry_run"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ChaosFaultRule:
    """Deterministic chaos fault-injection rule scoped to a serving arm."""

    rule_id: str
    fault_type: FaultType
    target_arm: str = "canary"
    probability: float = 0.25
    latency_ms: float = 0.0
    error_rate_boost: float = 0.0
    blast_radius_pct: float = 10.0
    enabled: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if not self.rule_id.strip():
            raise ValueError("rule_id must not be empty")
        if self.target_arm not in _VALID_TARGET_ARMS:
            raise ValueError("target_arm must be one of 'canary', 'champion', 'all'")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be between 0.0 and 1.0")
        if self.latency_ms < 0.0:
            raise ValueError("latency_ms must be >= 0.0")
        if not 0.0 <= self.error_rate_boost <= 1.0:
            raise ValueError("error_rate_boost must be between 0.0 and 1.0")
        if not 0.0 <= self.blast_radius_pct <= 100.0:
            raise ValueError("blast_radius_pct must be between 0.0 and 100.0")

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault rule to a JSON-compatible dictionary."""
        return {
            "rule_id": self.rule_id,
            "fault_type": self.fault_type.value,
            "target_arm": self.target_arm,
            "probability": round(self.probability, 6),
            "latency_ms": round(self.latency_ms, 3),
            "error_rate_boost": round(self.error_rate_boost, 6),
            "blast_radius_pct": round(self.blast_radius_pct, 3),
            "enabled": self.enabled,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ChaosFaultRule:
        """Deserialize a ChaosFaultRule from a dictionary."""
        return cls(
            rule_id=str(payload["rule_id"]),
            fault_type=FaultType(payload["fault_type"]),
            target_arm=str(payload.get("target_arm", "canary")),
            probability=float(payload.get("probability", 0.25)),
            latency_ms=float(payload.get("latency_ms", 0.0)),
            error_rate_boost=float(payload.get("error_rate_boost", 0.0)),
            blast_radius_pct=float(payload.get("blast_radius_pct", 10.0)),
            enabled=bool(payload.get("enabled", True)),
            description=str(payload.get("description", "")),
        )


@dataclass(frozen=True, slots=True)
class FaultInjectionResult:
    """Outcome of evaluating chaos fault rules for a single entity request."""

    rule_id: str | None
    entity_id: str
    arm: str
    injected: bool
    fault_type: FaultType | None = None
    added_latency_ms: float = 0.0
    simulated_error: bool = False
    evaluated_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault injection result to a JSON-compatible dictionary."""
        return {
            "rule_id": self.rule_id,
            "entity_id": self.entity_id,
            "arm": self.arm,
            "injected": self.injected,
            "fault_type": self.fault_type.value if self.fault_type else None,
            "added_latency_ms": round(self.added_latency_ms, 3),
            "simulated_error": self.simulated_error,
            "evaluated_at": self.evaluated_at,
        }


@dataclass(frozen=True, slots=True)
class BlastRadiusReport:
    """Projected latency and error-rate impact of a chaos fault rule."""

    rule_id: str
    fault_type: FaultType
    target_arm: str
    simulated_requests: int
    affected_requests: int
    affected_pct: float
    baseline_error_rate: float
    projected_error_rate: float
    baseline_p95_ms: float
    projected_p95_ms: float
    guardrail_breached: bool
    recommended_rollback: bool
    simulated_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        """Serialize blast-radius simulation report to a dictionary."""
        return {
            "rule_id": self.rule_id,
            "fault_type": self.fault_type.value,
            "target_arm": self.target_arm,
            "simulated_requests": self.simulated_requests,
            "affected_requests": self.affected_requests,
            "affected_pct": round(self.affected_pct, 3),
            "baseline_error_rate": round(self.baseline_error_rate, 6),
            "projected_error_rate": round(self.projected_error_rate, 6),
            "baseline_p95_ms": round(self.baseline_p95_ms, 3),
            "projected_p95_ms": round(self.projected_p95_ms, 3),
            "guardrail_breached": self.guardrail_breached,
            "recommended_rollback": self.recommended_rollback,
            "simulated_at": self.simulated_at,
        }


@dataclass(frozen=True, slots=True)
class RollbackPlaybookStep:
    """Single ordered remediation step within a canary rollback playbook."""

    step_order: int
    action: RollbackActionType
    description: str
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.step_order < 1:
            raise ValueError("step_order must be >= 1")
        if not self.description.strip():
            raise ValueError("description must not be empty")
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be > 0.0")

    def to_dict(self) -> dict[str, Any]:
        """Serialize playbook step to a JSON-compatible dictionary."""
        return {
            "step_order": self.step_order,
            "action": self.action.value,
            "description": self.description,
            "timeout_seconds": round(self.timeout_seconds, 3),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RollbackPlaybookStep:
        """Deserialize a RollbackPlaybookStep from a dictionary."""
        return cls(
            step_order=int(payload["step_order"]),
            action=RollbackActionType(payload["action"]),
            description=str(payload["description"]),
            timeout_seconds=float(payload.get("timeout_seconds", 30.0)),
        )


@dataclass(frozen=True, slots=True)
class RollbackPlaybook:
    """Automated canary rollback playbook with trigger thresholds and steps."""

    playbook_id: str
    name: str
    trigger_fault_types: tuple[FaultType, ...]
    max_error_rate: float = 0.05
    max_p95_latency_ms: float = 500.0
    steps: tuple[RollbackPlaybookStep, ...] = ()
    auto_execute: bool = True

    def __post_init__(self) -> None:
        if not self.playbook_id.strip():
            raise ValueError("playbook_id must not be empty")
        if not self.name.strip():
            raise ValueError("name must not be empty")
        if not self.trigger_fault_types:
            raise ValueError("trigger_fault_types must not be empty")
        if not 0.0 <= self.max_error_rate <= 1.0:
            raise ValueError("max_error_rate must be between 0.0 and 1.0")
        if self.max_p95_latency_ms <= 0.0:
            raise ValueError("max_p95_latency_ms must be > 0.0")

    def to_dict(self) -> dict[str, Any]:
        """Serialize rollback playbook to a JSON-compatible dictionary."""
        return {
            "playbook_id": self.playbook_id,
            "name": self.name,
            "trigger_fault_types": [ft.value for ft in self.trigger_fault_types],
            "max_error_rate": round(self.max_error_rate, 6),
            "max_p95_latency_ms": round(self.max_p95_latency_ms, 3),
            "steps": [step.to_dict() for step in self.steps],
            "auto_execute": self.auto_execute,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RollbackPlaybook:
        """Deserialize a RollbackPlaybook from a dictionary."""
        return cls(
            playbook_id=str(payload["playbook_id"]),
            name=str(payload["name"]),
            trigger_fault_types=tuple(
                FaultType(ft) for ft in payload.get("trigger_fault_types", ())
            ),
            max_error_rate=float(payload.get("max_error_rate", 0.05)),
            max_p95_latency_ms=float(payload.get("max_p95_latency_ms", 500.0)),
            steps=tuple(
                RollbackPlaybookStep.from_dict(s) for s in payload.get("steps", ())
            ),
            auto_execute=bool(payload.get("auto_execute", True)),
        )


@dataclass(frozen=True, slots=True)
class RollbackExecutionRecord:
    """Auditable record of a canary rollback playbook execution."""

    execution_id: str
    playbook_id: str
    trigger_reason: str
    status: PlaybookExecutionStatus
    dry_run: bool
    steps_executed: tuple[str, ...]
    canary_rolled_back: bool
    executed_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        """Serialize execution record to a JSON-compatible dictionary."""
        return {
            "execution_id": self.execution_id,
            "playbook_id": self.playbook_id,
            "trigger_reason": self.trigger_reason,
            "status": self.status.value,
            "dry_run": self.dry_run,
            "steps_executed": list(self.steps_executed),
            "canary_rolled_back": self.canary_rolled_back,
            "executed_at": self.executed_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RollbackExecutionRecord:
        """Deserialize a RollbackExecutionRecord from a dictionary."""
        return cls(
            execution_id=str(payload["execution_id"]),
            playbook_id=str(payload["playbook_id"]),
            trigger_reason=str(payload["trigger_reason"]),
            status=PlaybookExecutionStatus(payload["status"]),
            dry_run=bool(payload.get("dry_run", False)),
            steps_executed=tuple(str(s) for s in payload.get("steps_executed", ())),
            canary_rolled_back=bool(payload.get("canary_rolled_back", False)),
            executed_at=str(payload.get("executed_at", _utc_now_iso())),
        )


def _default_playbooks() -> dict[str, RollbackPlaybook]:
    """Return built-in default canary rollback playbooks."""
    return {
        "default-latency-rollback": RollbackPlaybook(
            playbook_id="default-latency-rollback",
            name="High-Latency Canary Rollback",
            trigger_fault_types=(FaultType.LATENCY_SPIKE, FaultType.TIMEOUT),
            max_error_rate=0.05,
            max_p95_latency_ms=400.0,
            steps=(
                RollbackPlaybookStep(
                    step_order=1,
                    action=RollbackActionType.SHIFT_TRAFFIC_TO_CHAMPION,
                    description="Shift 100% traffic to champion arm",
                ),
                RollbackPlaybookStep(
                    step_order=2,
                    action=RollbackActionType.FREEZE_CANARY,
                    description="Freeze canary deployment promotion",
                ),
                RollbackPlaybookStep(
                    step_order=3,
                    action=RollbackActionType.NOTIFY_ONCALL,
                    description="Emit rollback alert to on-call channel",
                ),
            ),
        ),
        "default-error-burst-rollback": RollbackPlaybook(
            playbook_id="default-error-burst-rollback",
            name="Error-Burst Canary Rollback",
            trigger_fault_types=(FaultType.ERROR_BURST, FaultType.DEGRADED_FALLBACK),
            max_error_rate=0.05,
            max_p95_latency_ms=500.0,
            steps=(
                RollbackPlaybookStep(
                    step_order=1,
                    action=RollbackActionType.OPEN_CIRCUIT_BREAKER,
                    description="Trip canary circuit breaker",
                ),
                RollbackPlaybookStep(
                    step_order=2,
                    action=RollbackActionType.SHIFT_TRAFFIC_TO_CHAMPION,
                    description="Drain canary traffic to champion",
                ),
                RollbackPlaybookStep(
                    step_order=3,
                    action=RollbackActionType.NOTIFY_ONCALL,
                    description="Notify on-call responders of error-burst rollback",
                ),
            ),
        ),
        "default-outage-rollback": RollbackPlaybook(
            playbook_id="default-outage-rollback",
            name="Dependency Outage Emergency Rollback",
            trigger_fault_types=(FaultType.DEPENDENCY_OUTAGE,),
            max_error_rate=0.02,
            max_p95_latency_ms=300.0,
            steps=(
                RollbackPlaybookStep(
                    step_order=1,
                    action=RollbackActionType.SHIFT_TRAFFIC_TO_CHAMPION,
                    description="Immediate failover to champion artifact",
                ),
                RollbackPlaybookStep(
                    step_order=2,
                    action=RollbackActionType.INVALIDATE_EDGE_CACHE,
                    description="Invalidate stale regional edge cache entries",
                ),
                RollbackPlaybookStep(
                    step_order=3,
                    action=RollbackActionType.NOTIFY_ONCALL,
                    description="Escalate dependency outage rollback",
                ),
            ),
        ),
    }


class ChaosRollbackController:
    """Thread-safe chaos fault-injection controller and rollback playbook engine."""

    def __init__(self, *, salt: str = "music-recommender-chaos-v1") -> None:
        self._lock = threading.RLock()
        self._salt = salt
        self._rules: dict[str, ChaosFaultRule] = {}
        self._playbooks: dict[str, RollbackPlaybook] = _default_playbooks()
        self._executions: list[RollbackExecutionRecord] = []
        self._injections_total: int = 0
        self._evaluations_total: int = 0

    def register_fault_rule(self, rule: ChaosFaultRule) -> ChaosFaultRule:
        """Register or update a chaos fault-injection rule."""
        with self._lock:
            self._rules[rule.rule_id] = rule
            return rule

    def remove_fault_rule(self, rule_id: str) -> bool:
        """Remove a fault rule by ID; return True if removed."""
        with self._lock:
            return self._rules.pop(rule_id, None) is not None

    def set_fault_enabled(self, rule_id: str, enabled: bool) -> ChaosFaultRule:
        """Enable or disable a registered fault rule."""
        with self._lock:
            if rule_id not in self._rules:
                raise KeyError(f"Unknown fault rule: {rule_id}")
            current = self._rules[rule_id]
            updated = ChaosFaultRule(
                rule_id=current.rule_id,
                fault_type=current.fault_type,
                target_arm=current.target_arm,
                probability=current.probability,
                latency_ms=current.latency_ms,
                error_rate_boost=current.error_rate_boost,
                blast_radius_pct=current.blast_radius_pct,
                enabled=enabled,
                description=current.description,
            )
            self._rules[rule_id] = updated
            return updated

    def list_fault_rules(self) -> list[ChaosFaultRule]:
        """Return all registered fault rules sorted by rule_id."""
        with self._lock:
            return [self._rules[k] for k in sorted(self._rules)]

    def _matches_rule(self, rule: ChaosFaultRule, entity_id: str, arm: str) -> bool:
        if not rule.enabled:
            return False
        if rule.target_arm != "all" and rule.target_arm != arm:
            return False
        blast_score = (
            _deterministic_score(f"{self._salt}:blast:{rule.rule_id}:{entity_id}")
            * 100.0
        )
        if blast_score >= rule.blast_radius_pct:
            return False
        prob_score = _deterministic_score(
            f"{self._salt}:prob:{rule.rule_id}:{entity_id}:{arm}"
        )
        return prob_score < rule.probability

    def evaluate_fault(
        self, entity_id: str, *, arm: str = "canary"
    ) -> FaultInjectionResult:
        """Evaluate registered fault rules deterministically for an entity and arm."""
        if arm not in ("canary", "champion"):
            raise ValueError("arm must be 'canary' or 'champion'")
        with self._lock:
            self._evaluations_total += 1
            for rule_id in sorted(self._rules):
                rule = self._rules[rule_id]
                if self._matches_rule(rule, entity_id, arm):
                    self._injections_total += 1
                    simulated_error = rule.fault_type in (
                        FaultType.ERROR_BURST,
                        FaultType.TIMEOUT,
                        FaultType.DEPENDENCY_OUTAGE,
                    ) or (
                        rule.error_rate_boost > 0.0
                        and _deterministic_score(
                            f"{self._salt}:err:{rule.rule_id}:{entity_id}"
                        )
                        < rule.error_rate_boost
                    )
                    return FaultInjectionResult(
                        rule_id=rule.rule_id,
                        entity_id=entity_id,
                        arm=arm,
                        injected=True,
                        fault_type=rule.fault_type,
                        added_latency_ms=rule.latency_ms,
                        simulated_error=simulated_error,
                    )
            return FaultInjectionResult(
                rule_id=None,
                entity_id=entity_id,
                arm=arm,
                injected=False,
            )

    def simulate_blast_radius(
        self,
        rule: ChaosFaultRule | str,
        *,
        sample_size: int = 200,
        baseline_error_rate: float = 0.01,
        baseline_p95_ms: float = 80.0,
        error_threshold: float = 0.05,
        latency_threshold_ms: float = 500.0,
    ) -> BlastRadiusReport:
        """Simulate latency and error-rate blast radius for a fault rule."""
        if sample_size < 1:
            raise ValueError("sample_size must be >= 1")
        with self._lock:
            target_rule = self._rules.get(rule) if isinstance(rule, str) else rule
            if target_rule is None:
                raise KeyError(f"Unknown fault rule: {rule}")

        target_arm = (
            "canary" if target_rule.target_arm == "all" else target_rule.target_arm
        )
        affected = 0
        error_hits = 0
        for idx in range(sample_size):
            entity_id = f"sim-entity-{idx}"
            if self._matches_rule(target_rule, entity_id, target_arm):
                affected += 1
                if target_rule.fault_type in (
                    FaultType.ERROR_BURST,
                    FaultType.TIMEOUT,
                    FaultType.DEPENDENCY_OUTAGE,
                ):
                    error_hits += 1
                elif target_rule.error_rate_boost > 0.0:
                    err_score = _deterministic_score(
                        f"{self._salt}:err:{target_rule.rule_id}:{entity_id}"
                    )
                    if err_score < target_rule.error_rate_boost:
                        error_hits += 1

        affected_pct = (affected / sample_size) * 100.0
        projected_error_rate = min(
            1.0,
            baseline_error_rate
            + (error_hits / sample_size)
            + (affected / sample_size) * target_rule.error_rate_boost * 0.5,
        )
        # If >= 5% of traffic is affected, p95 reflects the added latency
        projected_p95_ms = (
            baseline_p95_ms + target_rule.latency_ms
            if affected_pct >= 5.0
            else baseline_p95_ms + target_rule.latency_ms * (affected_pct / 5.0)
        )
        guardrail_breached = (
            projected_error_rate > error_threshold
            or projected_p95_ms > latency_threshold_ms
        )
        return BlastRadiusReport(
            rule_id=target_rule.rule_id,
            fault_type=target_rule.fault_type,
            target_arm=target_rule.target_arm,
            simulated_requests=sample_size,
            affected_requests=affected,
            affected_pct=affected_pct,
            baseline_error_rate=baseline_error_rate,
            projected_error_rate=projected_error_rate,
            baseline_p95_ms=baseline_p95_ms,
            projected_p95_ms=projected_p95_ms,
            guardrail_breached=guardrail_breached,
            recommended_rollback=guardrail_breached,
        )
