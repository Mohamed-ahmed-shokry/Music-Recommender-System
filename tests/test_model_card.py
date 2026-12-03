"""Tests for automated model card generation, bias & fairness auditing, and export."""

from __future__ import annotations

from pathlib import Path

import pytest

from music_recommender.model_card import (
    ComplianceStatus,
    FairnessAuditReport,
    FairnessThresholds,
    ModelCard,
    ModelCardFairnessEngine,
    compute_gini,
    get_global_model_card_engine,
    set_global_model_card_engine,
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


def test_fairness_audit_compliant_vs_skewed() -> None:
    engine = ModelCardFairnessEngine()
    catalog = ["a1", "a2", "a3", "a4"]
    groups = {"a1": "pop", "a2": "pop", "a3": "jazz", "a4": "jazz"}
    ranks = {"a1": 1, "a2": 2, "a3": 3, "a4": 4}

    # Balanced recommendations -> COMPLIANT
    balanced = engine.run_fairness_audit(
        {"u1": ["a1", "a3"], "u2": ["a2", "a4"]},
        catalog_item_ids=catalog,
        item_groups=groups,
        popularity_ranks=ranks,
    )
    assert balanced.status == ComplianceStatus.COMPLIANT
    assert balanced.exposure_gini == pytest.approx(0.0)
    assert balanced.catalog_coverage == pytest.approx(1.0)
    assert balanced.long_tail_share == pytest.approx(0.5)
    assert balanced.group_disparity == pytest.approx(0.0)

    # Skewed recommendations (only a1 recommended) -> NON_COMPLIANT
    skewed = engine.run_fairness_audit(
        {"u1": ["a1", "a1"], "u2": ["a1", "a1"]},
        catalog_item_ids=catalog,
        item_groups=groups,
        popularity_ranks=ranks,
    )
    assert skewed.status == ComplianceStatus.NON_COMPLIANT
    assert skewed.exposure_gini > 0.65
    assert skewed.long_tail_share == pytest.approx(0.0)
    assert len(skewed.findings) >= 2

    with pytest.raises(ValueError, match="recommendations_by_user"):
        engine.run_fairness_audit({})


def test_model_card_generation_persistence_and_global_accessor(
    tmp_path: Path,
) -> None:
    engine = ModelCardFairnessEngine()
    audit = engine.run_fairness_audit(
        {"u1": ["a1", "a2"], "u2": ["a2", "a3"]},
        catalog_item_ids=["a1", "a2", "a3"],
    )
    card = engine.generate_model_card(
        model_name="music-hybrid",
        model_version="0.53.0",
        training_summary={"num_users": 12, "num_artists": 18},
        fairness_audit=audit,
    )
    assert card.compliance_status == ComplianceStatus.COMPLIANT
    assert engine.get_latest_card() == card
    assert engine.get_card(card.card_id) == card

    state_file = tmp_path / "model_card_state.json"
    engine.save_state(state_file)
    restored = ModelCardFairnessEngine()
    restored.load_state(state_file)
    assert restored.get_status()["cards_generated_total"] == 1
    assert restored.get_latest_card() is not None

    original = get_global_model_card_engine()
    try:
        set_global_model_card_engine(restored)
        assert get_global_model_card_engine() is restored
    finally:
        set_global_model_card_engine(original)
