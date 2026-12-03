"""Tests for automated model card generation, bias & fairness auditing, and export."""

from __future__ import annotations

import pytest

from music_recommender.model_card import (
    ComplianceStatus,
    FairnessAuditReport,
    FairnessThresholds,
    ModelCard,
    compute_gini,
)


def test_gini_and_fairness_thresholds_validation() -> None:
    assert compute_gini([]) == 0.0
    assert compute_gini([0.0, 0.0]) == 0.0
    assert compute_gini([10.0, 10.0, 10.0]) == pytest.approx(0.0)
    assert compute_gini([0.0, 0.0, 0.0, 100.0]) == pytest.approx(0.75)

    thresholds = FairnessThresholds(
        max_exposure_gini=0.60,
        min_long_tail_share=0.20,
        min_catalog_coverage=0.30,
        max_group_disparity=0.25,
    )
    assert FairnessThresholds.from_dict(thresholds.to_dict()) == thresholds

    with pytest.raises(ValueError, match="max_exposure_gini"):
        FairnessThresholds(max_exposure_gini=1.5)
    with pytest.raises(ValueError, match="min_long_tail_share"):
        FairnessThresholds(min_long_tail_share=-0.1)


def test_model_card_markdown_export_and_roundtrip() -> None:
    audit = FairnessAuditReport(
        audit_id="audit-001",
        exposure_gini=0.35,
        long_tail_share=0.30,
        catalog_coverage=0.65,
        group_disparity=0.12,
        group_exposure_shares={"pop": 0.56, "jazz": 0.44},
        status=ComplianceStatus.COMPLIANT,
        findings=(),
    )
    card = ModelCard(
        card_id="mc-001",
        model_name="hybrid-als-music",
        model_version="0.53.0",
        intended_use="Personalized music artist recommendations.",
        training_summary={"users": 1200, "artists": 500},
        fairness_audit=audit,
        limitations=("Cold-start items rely on metadata transfer.",),
        governance_checks={"dp_consent_enabled": True, "fairness_pass": True},
        compliance_status=ComplianceStatus.COMPLIANT,
    )
    md = card.to_markdown()
    assert "# Model Card: hybrid-als-music (v0.53.0)" in md
    assert "`COMPLIANT`" in md
    assert "[PASS] dp_consent_enabled" in md
    restored = ModelCard.from_dict(card.to_dict())
    assert restored.card_id == "mc-001"
    assert restored.fairness_audit.exposure_gini == pytest.approx(0.35)
