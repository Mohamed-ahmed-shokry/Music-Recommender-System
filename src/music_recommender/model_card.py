"""Automated model card generation, bias & fairness auditing, and compliance export."""

from __future__ import annotations

import json
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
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


class ModelCardFairnessEngine:
    """Thread-safe bias/fairness auditor and compliance model card generator."""

    def __init__(self, thresholds: FairnessThresholds | None = None) -> None:
        self._lock = threading.RLock()
        self._thresholds = thresholds or FairnessThresholds()
        self._audits: list[FairnessAuditReport] = []
        self._cards: dict[str, ModelCard] = {}
        self._audits_run_total: int = 0
        self._cards_generated_total: int = 0

    @property
    def thresholds(self) -> FairnessThresholds:
        with self._lock:
            return self._thresholds

    def run_fairness_audit(
        self,
        recommendations_by_user: dict[str, list[str]],
        *,
        catalog_item_ids: list[str] | tuple[str, ...] | None = None,
        item_groups: dict[str, str] | None = None,
        popularity_ranks: dict[str, int] | None = None,
        audit_id: str | None = None,
    ) -> FairnessAuditReport:
        """Audit exposure Gini, long-tail share, coverage, and group disparity."""
        if not recommendations_by_user:
            raise ValueError("recommendations_by_user must not be empty")

        exposure_counts: Counter[str] = Counter()
        total_exposures = 0
        for rec_list in recommendations_by_user.values():
            for item_id in rec_list:
                exposure_counts[str(item_id)] += 1
                total_exposures += 1

        if total_exposures == 0:
            raise ValueError("recommendations_by_user contains no recommended items")

        catalog_set = (
            {str(i) for i in catalog_item_ids}
            if catalog_item_ids
            else set(exposure_counts.keys())
        )
        all_exposures = [float(exposure_counts.get(iid, 0)) for iid in catalog_set]
        exposure_gini = compute_gini(all_exposures)
        recommended_in_catalog = set(exposure_counts.keys()) & catalog_set
        catalog_coverage = (
            len(recommended_in_catalog) / len(catalog_set) if catalog_set else 0.0
        )

        # Long-tail share: exposures to bottom 50% of catalog by popularity rank
        if popularity_ranks:
            ranked_items = sorted(
                popularity_ranks.items(), key=lambda pair: int(pair[1])
            )
            cutoff = max(1, len(ranked_items) // 2)
            tail_items = {str(iid) for iid, _ in ranked_items[cutoff:]}
            tail_exposures = sum(
                cnt for iid, cnt in exposure_counts.items() if iid in tail_items
            )
            long_tail_share = tail_exposures / total_exposures
        else:
            sorted_counts = sorted(exposure_counts.values())
            half = max(1, len(sorted_counts) // 2)
            long_tail_share = sum(sorted_counts[:half]) / total_exposures

        # Group exposure share & disparity
        group_shares: dict[str, float] = {}
        group_disparity = 0.0
        if item_groups:
            group_counts: Counter[str] = Counter()
            for iid, cnt in exposure_counts.items():
                grp = item_groups.get(iid, "other")
                group_counts[grp] += cnt
            total_g = sum(group_counts.values())
            if total_g > 0:
                group_shares = {g: c / total_g for g, c in sorted(group_counts.items())}
                if len(group_shares) >= 2:
                    group_disparity = max(group_shares.values()) - min(
                        group_shares.values()
                    )

        with self._lock:
            th = self._thresholds
            findings: list[str] = []
            if exposure_gini > th.max_exposure_gini:
                findings.append(
                    f"Exposure Gini {exposure_gini:.3f} exceeds max "
                    f"{th.max_exposure_gini:.3f}."
                )
            if long_tail_share < th.min_long_tail_share:
                findings.append(
                    f"Long-tail share {long_tail_share:.3f} below min "
                    f"{th.min_long_tail_share:.3f}."
                )
            if catalog_coverage < th.min_catalog_coverage:
                findings.append(
                    f"Catalog coverage {catalog_coverage:.3f} below min "
                    f"{th.min_catalog_coverage:.3f}."
                )
            if group_disparity > th.max_group_disparity:
                findings.append(
                    f"Group disparity {group_disparity:.3f} exceeds max "
                    f"{th.max_group_disparity:.3f}."
                )

            if not findings:
                status = ComplianceStatus.COMPLIANT
            elif len(findings) == 1:
                status = ComplianceStatus.WARNING
            else:
                status = ComplianceStatus.NON_COMPLIANT

            self._audits_run_total += 1
            resolved_id = audit_id or f"audit-{self._audits_run_total:04d}"
            report = FairnessAuditReport(
                audit_id=resolved_id,
                exposure_gini=exposure_gini,
                long_tail_share=long_tail_share,
                catalog_coverage=catalog_coverage,
                group_disparity=group_disparity,
                group_exposure_shares=group_shares,
                status=status,
                findings=tuple(findings),
            )
            self._audits.append(report)
            return report

    def generate_model_card(
        self,
        model_name: str = "hybrid-als-music-recommender",
        model_version: str = "0.53.0",
        *,
        intended_use: str = (
            "Personalized, session-aware, and cold-start music artist recommendations."
        ),
        training_summary: dict[str, Any] | None = None,
        fairness_audit: FairnessAuditReport | None = None,
        limitations: list[str] | tuple[str, ...] | None = None,
        governance_checks: dict[str, bool] | None = None,
        card_id: str | None = None,
    ) -> ModelCard:
        """Synthesize a structured compliance model card with Markdown export."""
        with self._lock:
            audit = fairness_audit or (
                self._audits[-1]
                if self._audits
                else FairnessAuditReport(
                    audit_id="audit-default",
                    exposure_gini=0.0,
                    long_tail_share=1.0,
                    catalog_coverage=1.0,
                    group_disparity=0.0,
                    group_exposure_shares={},
                    status=ComplianceStatus.COMPLIANT,
                )
            )
            checks = (
                dict(governance_checks)
                if governance_checks is not None
                else {
                    "fairness_audit_passed": audit.status == ComplianceStatus.COMPLIANT,
                    "consent_ledger_active": True,
                    "drift_monitoring_enabled": True,
                }
            )
            all_checks_ok = all(checks.values())
            if audit.status == ComplianceStatus.NON_COMPLIANT or not all_checks_ok:
                compliance = (
                    ComplianceStatus.NON_COMPLIANT
                    if audit.status == ComplianceStatus.NON_COMPLIANT
                    else ComplianceStatus.WARNING
                )
            else:
                compliance = audit.status

            self._cards_generated_total += 1
            resolved_card_id = card_id or f"mc-{self._cards_generated_total:04d}"
            default_limits = (
                "Cold-start items with zero interactions rely on metadata transfer.",
                "Exposure balance depends on catalog freshness and popularity penalty.",
            )
            card = ModelCard(
                card_id=resolved_card_id,
                model_name=model_name,
                model_version=model_version,
                intended_use=intended_use,
                training_summary=dict(training_summary or {}),
                fairness_audit=audit,
                limitations=tuple(limitations) if limitations else default_limits,
                governance_checks=checks,
                compliance_status=compliance,
            )
            self._cards[card.card_id] = card
            return card

    def get_card(self, card_id: str) -> ModelCard | None:
        with self._lock:
            return self._cards.get(card_id)

    def get_latest_card(self) -> ModelCard | None:
        with self._lock:
            if not self._cards:
                return None
            return list(self._cards.values())[-1]

    def list_cards(self) -> list[ModelCard]:
        with self._lock:
            return list(self._cards.values())

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            latest_audit = self._audits[-1] if self._audits else None
            latest_card = list(self._cards.values())[-1] if self._cards else None
            return {
                "audits_run_total": self._audits_run_total,
                "cards_generated_total": self._cards_generated_total,
                "latest_exposure_gini": (
                    round(latest_audit.exposure_gini, 6) if latest_audit else 0.0
                ),
                "latest_compliance_status": (
                    latest_card.compliance_status.value
                    if latest_card
                    else (
                        latest_audit.status.value
                        if latest_audit
                        else ComplianceStatus.COMPLIANT.value
                    )
                ),
                "thresholds": self._thresholds.to_dict(),
                "recent_card_ids": list(self._cards.keys())[-10:],
            }

    def export_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "thresholds": self._thresholds.to_dict(),
                "audits": [a.to_dict() for a in self._audits],
                "cards": [c.to_dict() for c in self._cards.values()],
                "audits_run_total": self._audits_run_total,
                "cards_generated_total": self._cards_generated_total,
            }

    def import_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            if "thresholds" in state:
                self._thresholds = FairnessThresholds.from_dict(state["thresholds"])
            if "audits" in state:
                self._audits = [
                    FairnessAuditReport.from_dict(a) for a in state["audits"]
                ]
            if "cards" in state:
                self._cards = {
                    c.card_id: c
                    for c in (ModelCard.from_dict(item) for item in state["cards"])
                }
            self._audits_run_total = int(
                state.get("audits_run_total", len(self._audits))
            )
            self._cards_generated_total = int(
                state.get("cards_generated_total", len(self._cards))
            )

    def save_state(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.export_state(), indent=2), encoding="utf-8")
        return target

    def load_state(self, path: str | Path) -> None:
        source = Path(path)
        self.import_state(json.loads(source.read_text(encoding="utf-8")))


_GLOBAL_MODEL_CARD_ENGINE: ModelCardFairnessEngine | None = None
_GLOBAL_LOCK = threading.Lock()


def get_global_model_card_engine() -> ModelCardFairnessEngine:
    global _GLOBAL_MODEL_CARD_ENGINE
    with _GLOBAL_LOCK:
        if _GLOBAL_MODEL_CARD_ENGINE is None:
            _GLOBAL_MODEL_CARD_ENGINE = ModelCardFairnessEngine()
        return _GLOBAL_MODEL_CARD_ENGINE


def set_global_model_card_engine(engine: ModelCardFairnessEngine | None) -> None:
    global _GLOBAL_MODEL_CARD_ENGINE
    with _GLOBAL_LOCK:
        _GLOBAL_MODEL_CARD_ENGINE = engine
