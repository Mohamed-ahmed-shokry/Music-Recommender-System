"""Automated canary rollback playbooks and chaos fault-injection harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

_VALID_TARGET_ARMS = frozenset({"canary", "champion", "all"})


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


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
