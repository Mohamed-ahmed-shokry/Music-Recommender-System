"""Automated canary rollback playbooks and chaos fault-injection harness."""

from __future__ import annotations

from dataclasses import dataclass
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
