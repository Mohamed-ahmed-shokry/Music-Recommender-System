"""Automated model card generation, bias & fairness auditing, and compliance export."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ComplianceStatus(StrEnum):
    """Governance compliance verdict for a fairness audit or model card."""

    COMPLIANT = "compliant"
    WARNING = "warning"
    NON_COMPLIANT = "non_compliant"


@dataclass(frozen=True)
class FairnessThresholds:
    """Configurable fairness and exposure balance thresholds."""

    max_exposure_gini: float = 0.65
    min_long_tail_share: float = 0.15
    min_catalog_coverage: float = 0.25
    max_group_disparity: float = 0.35

    def __post_init__(self) -> None:
        if not (0.0 <= self.max_exposure_gini <= 1.0):
            raise ValueError("max_exposure_gini must be in [0, 1]")
        if not (0.0 <= self.min_long_tail_share <= 1.0):
            raise ValueError("min_long_tail_share must be in [0, 1]")
        if not (0.0 <= self.min_catalog_coverage <= 1.0):
            raise ValueError("min_catalog_coverage must be in [0, 1]")
        if not (0.0 <= self.max_group_disparity <= 1.0):
            raise ValueError("max_group_disparity must be in [0, 1]")

    def to_dict(self) -> dict[str, float]:
        return {
            "max_exposure_gini": self.max_exposure_gini,
            "min_long_tail_share": self.min_long_tail_share,
            "min_catalog_coverage": self.min_catalog_coverage,
            "max_group_disparity": self.max_group_disparity,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FairnessThresholds:
        return cls(
            max_exposure_gini=float(payload.get("max_exposure_gini", 0.65)),
            min_long_tail_share=float(payload.get("min_long_tail_share", 0.15)),
            min_catalog_coverage=float(payload.get("min_catalog_coverage", 0.25)),
            max_group_disparity=float(payload.get("max_group_disparity", 0.35)),
        )


def compute_gini(values: list[float] | tuple[float, ...]) -> float:
    """Compute standard Gini coefficient in [0.0, 1.0] for non-negative values."""
    clean = [float(v) for v in values if v >= 0.0]
    if not clean:
        return 0.0
    total = sum(clean)
    if total <= 0.0:
        return 0.0
    ordered = sorted(clean)
    n = len(ordered)
    weighted_sum = sum((idx + 1) * val for idx, val in enumerate(ordered))
    gini = (2.0 * weighted_sum) / (n * total) - (n + 1.0) / n
    return max(0.0, min(1.0, gini))


@dataclass(frozen=True)
class FairnessAuditReport:
    """Quantitative popularity/exposure fairness audit report."""

    audit_id: str
    exposure_gini: float
    long_tail_share: float
    catalog_coverage: float
    group_disparity: float
    group_exposure_shares: dict[str, float]
    status: ComplianceStatus
    findings: tuple[str, ...] = ()
    audited_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "exposure_gini": round(self.exposure_gini, 6),
            "long_tail_share": round(self.long_tail_share, 6),
            "catalog_coverage": round(self.catalog_coverage, 6),
            "group_disparity": round(self.group_disparity, 6),
            "group_exposure_shares": {
                k: round(v, 6) for k, v in self.group_exposure_shares.items()
            },
            "status": self.status.value,
            "findings": list(self.findings),
            "audited_at": self.audited_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FairnessAuditReport:
        return cls(
            audit_id=str(payload["audit_id"]),
            exposure_gini=float(payload["exposure_gini"]),
            long_tail_share=float(payload["long_tail_share"]),
            catalog_coverage=float(payload["catalog_coverage"]),
            group_disparity=float(payload["group_disparity"]),
            group_exposure_shares={
                str(k): float(v)
                for k, v in payload.get("group_exposure_shares", {}).items()
            },
            status=ComplianceStatus(str(payload["status"])),
            findings=tuple(str(f) for f in payload.get("findings", ())),
            audited_at=str(payload.get("audited_at", _utc_now_iso())),
        )


@dataclass(frozen=True)
class ModelCard:
    """Structured ML compliance model card with Markdown export."""

    card_id: str
    model_name: str
    model_version: str
    intended_use: str
    training_summary: dict[str, Any]
    fairness_audit: FairnessAuditReport
    limitations: tuple[str, ...] = ()
    governance_checks: dict[str, bool] = field(default_factory=dict)
    compliance_status: ComplianceStatus = ComplianceStatus.COMPLIANT
    generated_at: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        if not self.card_id.strip():
            raise ValueError("card_id must not be empty")
        if not self.model_name.strip():
            raise ValueError("model_name must not be empty")
        if not self.model_version.strip():
            raise ValueError("model_version must not be empty")

    def to_markdown(self) -> str:
        fa = self.fairness_audit
        lines = [
            f"# Model Card: {self.model_name} (v{self.model_version})",
            "",
            f"- **Card ID**: `{self.card_id}`",
            f"- **Compliance Status**: `{self.compliance_status.value.upper()}`",
            f"- **Generated At**: {self.generated_at}",
            "",
            "## Intended Use",
            self.intended_use,
            "",
            "## Training Summary",
        ]
        for key, val in self.training_summary.items():
            lines.append(f"- **{key}**: {val}")
        lines.extend(
            [
                "",
                "## Bias & Fairness Audit",
                f"- **Exposure Gini**: {fa.exposure_gini:.4f}",
                f"- **Long-Tail Share**: {fa.long_tail_share:.4f}",
                f"- **Catalog Coverage**: {fa.catalog_coverage:.4f}",
                f"- **Group Disparity**: {fa.group_disparity:.4f}",
                f"- **Audit Verdict**: `{fa.status.value}`",
            ]
        )
        if fa.findings:
            lines.append("- **Findings**:")
            for finding in fa.findings:
                lines.append(f"  - {finding}")
        lines.extend(["", "## Governance Checks"])
        for check, passed in self.governance_checks.items():
            mark = "PASS" if passed else "FAIL"
            lines.append(f"- [{mark}] {check}")
        lines.extend(["", "## Limitations"])
        for lim in self.limitations:
            lines.append(f"- {lim}")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "intended_use": self.intended_use,
            "training_summary": dict(self.training_summary),
            "fairness_audit": self.fairness_audit.to_dict(),
            "limitations": list(self.limitations),
            "governance_checks": dict(self.governance_checks),
            "compliance_status": self.compliance_status.value,
            "generated_at": self.generated_at,
            "markdown": self.to_markdown(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelCard:
        return cls(
            card_id=str(payload["card_id"]),
            model_name=str(payload["model_name"]),
            model_version=str(payload["model_version"]),
            intended_use=str(payload["intended_use"]),
            training_summary=dict(payload.get("training_summary", {})),
            fairness_audit=FairnessAuditReport.from_dict(payload["fairness_audit"]),
            limitations=tuple(str(lim) for lim in payload.get("limitations", ())),
            governance_checks={
                str(k): bool(v) for k, v in payload.get("governance_checks", {}).items()
            },
            compliance_status=ComplianceStatus(str(payload["compliance_status"])),
            generated_at=str(payload.get("generated_at", _utc_now_iso())),
        )
