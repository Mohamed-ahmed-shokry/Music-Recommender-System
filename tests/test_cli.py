from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from typer.testing import CliRunner

import music_recommender.cli as cli
from music_recommender import __version__
from music_recommender.cli import (
    _check_quality_threshold,
    _format_artifact_age,
    _parse_csv_option,
    _parse_label_option,
)
from music_recommender.tracking import ExperimentTrackingError

runner = CliRunner()


def test_cli_reports_installed_version() -> None:
    result = runner.invoke(cli.app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


class RecordingRun:
    enabled = True
    run_id = "run-123"
    tracking_uri = "https://mlflow.example"

    def __init__(self) -> None:
        self.params: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.tags: dict[str, Any] = {}
        self.artifacts: list[tuple[Any, str | None]] = []
        self.dict_artifacts: list[tuple[dict[str, Any], str]] = []

    def log_params(self, params: dict[str, Any]) -> None:
        self.params.update(params)

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        self.metrics.update(metrics)

    def set_tags(self, tags: dict[str, Any]) -> None:
        self.tags.update(tags)

    def log_artifact(
        self,
        path: Any,
        artifact_path: str | None = None,
    ) -> None:
        self.artifacts.append((path, artifact_path))

    def log_dict(self, payload: dict[str, Any], artifact_file: str) -> None:
        self.dict_artifacts.append((payload, artifact_file))


def tracking_context(
    run: RecordingRun,
    captured_config: dict[str, Any],
):
    @contextmanager
    def fake_tracking_run(**kwargs: Any) -> Iterator[RecordingRun]:
        captured_config.update(kwargs)
        yield run

    return fake_tracking_run


def metric_row() -> dict[str, float]:
    return {
        "precision_at_k": 0.25,
        "recall_at_k": 0.5,
        "map_at_k": 0.4,
        "ndcg_at_k": 0.45,
        "catalog_coverage": 0.8,
        "average_popularity": 42.0,
        "novelty_at_k": 0.6,
        "unexpectedness_at_k": 0.3,
        "serendipity_at_k": 0.2,
        "explanation_coverage": 1.0,
        "intra_list_diversity": 0.7,
    }


def test_train_command_logs_configuration_and_dataset_metrics(monkeypatch) -> None:
    recorded_run = RecordingRun()
    tracking_config: dict[str, Any] = {}
    matrix = csr_matrix([[10.0, 0.0], [0.0, 5.0]])
    mappings = {
        "user_id_to_index": {"user_1": 0, "user_2": 1},
        "artist_id_to_index": {"artist_1": 0, "artist_2": 1},
    }
    model = SimpleNamespace(training_device="cpu", gpu_fallback_reason=None)
    monkeypatch.setattr(
        cli,
        "tracking_run",
        tracking_context(recorded_run, tracking_config),
    )
    monkeypatch.setattr(
        cli,
        "train_and_save_model",
        lambda **_: (model, matrix, mappings),
    )

    result = runner.invoke(
        cli.app,
        [
            "train",
            "--factors",
            "8",
            "--iterations",
            "2",
            "--no-use-gpu",
            "--track",
            "--tracking-uri",
            "https://mlflow.example",
            "--experiment-name",
            "training-tests",
            "--run-name",
            "small-als",
            "--no-log-artifact",
        ],
    )

    assert result.exit_code == 0
    assert tracking_config["enabled"] is True
    assert tracking_config["experiment_name"] == "training-tests"
    assert tracking_config["run_name"] == "small-als"
    assert recorded_run.params["factors"] == 8
    assert recorded_run.params["iterations"] == 2
    assert recorded_run.params["use_gpu"] is False
    assert recorded_run.metrics == {
        "num_users": 2,
        "num_artists": 2,
        "num_interactions": 2,
        "matrix_density": 0.5,
    }
    assert recorded_run.tags["training_device"] == "cpu"
    assert not recorded_run.artifacts
    assert "MLflow run ID: run-123" in result.output


def test_train_command_logs_champion_ranking_settings(monkeypatch) -> None:
    recorded_run = RecordingRun()
    tracking_config: dict[str, Any] = {}
    matrix = csr_matrix([[10.0, 0.0], [0.0, 5.0]])
    mappings = {
        "user_id_to_index": {"user_1": 0, "user_2": 1},
        "artist_id_to_index": {"artist_1": 0, "artist_2": 1},
    }
    model = SimpleNamespace(training_device="cpu", gpu_fallback_reason=None)
    trained_settings: dict[str, Any] = {}
    monkeypatch.setattr(
        cli,
        "tracking_run",
        tracking_context(recorded_run, tracking_config),
    )

    def record_training(**kwargs: Any) -> tuple[Any, Any, Any]:
        trained_settings.update(kwargs)
        return model, matrix, mappings

    monkeypatch.setattr(cli, "train_and_save_model", record_training)

    result = runner.invoke(
        cli.app,
        [
            "train",
            "--no-use-gpu",
            "--track",
            "--popularity-penalty",
            "0.2",
            "--diversity",
            "0.5",
            "--include-listened",
        ],
    )

    assert result.exit_code == 0
    assert trained_settings["popularity_penalty"] == 0.2
    assert trained_settings["diversity"] == 0.5
    assert trained_settings["include_listened"] is True
    assert recorded_run.params["popularity_penalty"] == 0.2
    assert recorded_run.params["diversity"] == 0.5
    assert recorded_run.params["include_listened"] is True
    assert (
        "Default ranking settings: penalty=0.2, diversity=0.5, include_listened=True"
        in result.output
    )


def test_evaluate_command_logs_all_strategy_metrics(monkeypatch) -> None:
    recorded_run = RecordingRun()
    tracking_config: dict[str, Any] = {}
    metrics = {
        strategy: metric_row()
        for strategy in ("als", "popularity", "content", "hybrid")
    }
    monkeypatch.setattr(
        cli,
        "tracking_run",
        tracking_context(recorded_run, tracking_config),
    )
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    monkeypatch.setattr(
        cli,
        "load_and_validate_artist_metadata",
        lambda *_: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    monkeypatch.setattr(
        cli,
        "evaluate_repeated_holdout",
        lambda *_args, **_kwargs: metrics,
    )

    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--top-k",
            "5",
            "--folds",
            "2",
            "--compare-all",
            "--no-use-gpu",
            "--track",
            "--tracking-uri",
            "https://mlflow.example",
            "--experiment-name",
            "evaluation-tests",
        ],
    )

    assert result.exit_code == 0
    assert tracking_config["experiment_name"] == "evaluation-tests"
    assert recorded_run.params["top_k"] == 5
    assert recorded_run.params["folds"] == 2
    assert recorded_run.params["compare_all"] is True
    assert recorded_run.metrics == metrics
    assert recorded_run.tags["strategies"] == "als,popularity,content,hybrid"
    assert recorded_run.dict_artifacts == [(metrics, "evaluation/metrics.json")]
    assert "Evaluation over 2 fold(s):" in result.output
    assert "MLflow run ID: run-123" in result.output


def test_evaluate_command_with_compare_settings_logs_and_prints_labels(
    monkeypatch,
) -> None:
    recorded_run = RecordingRun()
    tracking_config: dict[str, Any] = {}
    diverse_row = metric_row()
    diverse_row["ndcg_at_k"] = 0.9
    diverse_row["precision_at_k"] = 0.8
    comparison = {"control": metric_row(), "diverse": diverse_row}
    monkeypatch.setattr(
        cli,
        "tracking_run",
        tracking_context(recorded_run, tracking_config),
    )
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    monkeypatch.setattr(
        cli,
        "compare_parameter_settings",
        lambda *_args, **_kwargs: comparison,
    )

    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--top-k",
            "5",
            "--no-use-gpu",
            "--track",
            "--compare-settings",
            "control:;diverse:popularity_penalty=0.2,diversity=0.5",
        ],
    )

    assert result.exit_code == 0
    assert recorded_run.params["compare_settings"] == (
        "control:;diverse:popularity_penalty=0.2,diversity=0.5"
    )
    assert not recorded_run.metrics
    assert recorded_run.tags["strategies"] == "control,diverse"
    assert recorded_run.dict_artifacts == [(comparison, "evaluation/metrics.json")]
    assert "control:" in result.output
    assert "diverse:" in result.output
    assert "  precision_at_k: diverse" in result.output
    assert "Overall: control won 8 of 10 metrics." in result.output


def test_evaluate_command_rejects_compare_settings_with_all(monkeypatch) -> None:
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )

    result = runner.invoke(
        cli.app,
        ["evaluate", "--compare-all", "--compare-settings", "control:;diverse:"],
    )

    assert result.exit_code == 2


def test_evaluate_command_promotes_winning_setting(monkeypatch) -> None:
    trained: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    diverse_row = metric_row()
    diverse_row["ndcg_at_k"] = 0.9
    diverse_row["precision_at_k"] = 0.8
    comparison = {"control": metric_row(), "diverse": diverse_row}
    monkeypatch.setattr(
        cli,
        "compare_parameter_settings",
        lambda *_args, **_kwargs: comparison,
    )
    monkeypatch.setattr(
        cli,
        "train_and_save_model",
        lambda **kwargs: trained.append(kwargs),
    )

    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--no-use-gpu",
            "--compare-settings",
            "control:;diverse:popularity_penalty=0.2,diversity=0.5",
            "--promote-winner",
        ],
    )

    assert result.exit_code == 0
    assert "Promoting the winning setting" in result.output
    assert "Promoted 'control' ranking settings" in result.output
    assert trained == [
        {
            "popularity_penalty": 0.0,
            "diversity": 0.0,
            "include_listened": False,
        }
    ]


def test_evaluate_command_promotes_diverse_winner_with_params(monkeypatch) -> None:
    trained: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    diverse_row = metric_row()
    for key, value in diverse_row.items():
        if isinstance(value, float):
            diverse_row[key] = value + 0.1
    comparison = {"control": metric_row(), "diverse": diverse_row}
    monkeypatch.setattr(
        cli,
        "compare_parameter_settings",
        lambda *_args, **_kwargs: comparison,
    )
    monkeypatch.setattr(
        cli,
        "train_and_save_model",
        lambda **kwargs: trained.append(kwargs),
    )

    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--no-use-gpu",
            "--compare-settings",
            "control:;diverse:popularity_penalty=0.2,diversity=0.5",
            "--promote-winner",
        ],
    )

    assert result.exit_code == 0
    assert "Promoted 'diverse' ranking settings" in result.output
    assert trained == [
        {
            "popularity_penalty": 0.2,
            "diversity": 0.5,
            "include_listened": False,
        }
    ]


def test_evaluate_command_requires_compare_settings_for_promotion(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )

    result = runner.invoke(cli.app, ["evaluate", "--promote-winner"])

    assert result.exit_code == 2
    assert "--promote-winner requires --compare-settings" in result.output


def test_evaluate_command_rejects_threshold_without_promotion() -> None:
    result = runner.invoke(
        cli.app, ["evaluate", "--min-quality-threshold", "ndcg_at_k=0.4"]
    )

    assert result.exit_code == 2
    assert "--min-quality-threshold requires --promote-winner" in result.output


def test_evaluate_command_rejects_strict_gate_without_threshold() -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--compare-settings",
            "control:;",
            "--promote-winner",
            "--fail-on-quality-gate",
        ],
    )

    assert result.exit_code == 2
    assert "--fail-on-quality-gate requires --min-quality-threshold" in result.output


def _mock_ab_comparison(monkeypatch, comparison: dict[str, dict[str, float]]) -> None:
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    monkeypatch.setattr(
        cli,
        "compare_parameter_settings",
        lambda *_args, **_kwargs: comparison,
    )


def test_evaluate_command_promotes_when_quality_gate_passes(monkeypatch) -> None:
    trained: list[dict[str, Any]] = []
    diverse_row = metric_row()
    for key, value in diverse_row.items():
        if isinstance(value, float):
            diverse_row[key] = value + 0.1
    _mock_ab_comparison(monkeypatch, {"control": metric_row(), "diverse": diverse_row})
    monkeypatch.setattr(
        cli,
        "train_and_save_model",
        lambda **kwargs: trained.append(kwargs),
    )

    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--no-use-gpu",
            "--compare-settings",
            "control:;diverse:popularity_penalty=0.2",
            "--promote-winner",
            "--min-quality-threshold",
            "ndcg_at_k=0.4",
        ],
    )

    assert result.exit_code == 0
    assert "Promoted 'diverse' ranking settings" in result.output
    assert trained == [
        {"popularity_penalty": 0.2, "diversity": 0.0, "include_listened": False}
    ]


def test_evaluate_command_skips_promotion_when_quality_gate_fails(
    monkeypatch,
) -> None:
    trained: list[dict[str, Any]] = []
    _mock_ab_comparison(monkeypatch, {"control": metric_row(), "diverse": metric_row()})
    monkeypatch.setattr(
        cli,
        "train_and_save_model",
        lambda **kwargs: trained.append(kwargs),
    )

    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--no-use-gpu",
            "--compare-settings",
            "control:;diverse:popularity_penalty=0.2",
            "--promote-winner",
            "--min-quality-threshold",
            "ndcg_at_k=0.99",
        ],
    )

    assert result.exit_code == 0
    assert "Quality gate failed" in result.output
    assert "Promotion skipped" in result.output
    assert trained == []


def test_evaluate_command_fails_when_strict_quality_gate_fails(monkeypatch) -> None:
    trained: list[dict[str, Any]] = []
    _mock_ab_comparison(monkeypatch, {"control": metric_row(), "diverse": metric_row()})
    monkeypatch.setattr(
        cli,
        "train_and_save_model",
        lambda **kwargs: trained.append(kwargs),
    )

    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--no-use-gpu",
            "--compare-settings",
            "control:;diverse:popularity_penalty=0.2",
            "--promote-winner",
            "--min-quality-threshold",
            "ndcg_at_k=0.99",
            "--fail-on-quality-gate",
        ],
    )

    assert result.exit_code == 1
    assert "quality gate failed" in result.output
    assert trained == []


@pytest.mark.parametrize(
    ("threshold_spec", "expected_error"),
    [
        ("ndcg_at_k", "Expected 'metric=value'"),
        ("ndcg_at_k=", "Must be a number"),
        ("=0.4", "Expected 'metric=value'"),
        ("ndcg_at_k=turbo", "Must be a number"),
        ("missing_metric=0.5", "Unknown metric 'missing_metric'"),
    ],
)
def test_check_quality_threshold_rejects_invalid_specs(
    threshold_spec: str,
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        _check_quality_threshold(
            {"ndcg_at_k": 0.4, "precision_at_k": 0.2}, threshold_spec
        )


def test_check_quality_threshold_accepts_met_or_exceeded_metrics() -> None:
    assert _check_quality_threshold(
        {"ndcg_at_k": 0.4, "precision_at_k": 0.2},
        "ndcg_at_k=0.4, precision_at_k=0.15",
    )


def test_check_quality_threshold_fails_when_a_metric_is_below_floor() -> None:
    assert not _check_quality_threshold(
        {"ndcg_at_k": 0.4, "precision_at_k": 0.2},
        "ndcg_at_k=0.4, precision_at_k=0.25",
    )


def test_evaluate_command_promotion_reports_retrain_failure(monkeypatch) -> None:
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    monkeypatch.setattr(
        cli,
        "compare_parameter_settings",
        lambda *_args, **_kwargs: {"diverse": metric_row()},
    )
    monkeypatch.setattr(
        cli,
        "train_and_save_model",
        lambda **_kwargs: (_ for _ in ()).throw(ValueError("retrain boom")),
    )

    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--no-use-gpu",
            "--compare-settings",
            "diverse:popularity_penalty=0.2",
            "--promote-winner",
        ],
    )

    assert result.exit_code == 1
    assert "promotion failed: retrain boom" in result.output


def test_parse_parameter_value_dict_parses_rank_values() -> None:
    assert cli._parse_parameter_value_dict(
        "popularity_penalty=0.2,diversity=0.5,include_listened=true,count=5,raw=xyz"
    ) == {
        "popularity_penalty": 0.2,
        "diversity": 0.5,
        "include_listened": True,
        "count": 5,
        "raw": "xyz",
    }


def test_parse_parameter_value_dict_rejects_empty_or_bad_config() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        cli._parse_parameter_value_dict("  ")
    with pytest.raises(ValueError, match="Invalid pair"):
        cli._parse_parameter_value_dict("popularity_penalty")


def test_evaluate_command_ablations_prints_arms_and_importance(
    monkeypatch,
    tmp_path,
) -> None:
    diverse = metric_row()
    diverse["ndcg_at_k"] = 0.9
    comparison = {
        "champion": metric_row(),
        "no_popularity_penalty": metric_row(),
        "no_ranking": metric_row(),
    }
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    monkeypatch.setattr(
        cli,
        "compare_parameter_settings",
        lambda *_args, **_kwargs: comparison,
    )

    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--top-k",
            "5",
            "--no-use-gpu",
            "--ablations",
            "popularity_penalty=0.2,diversity=0.5",
            "--report-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert "Ablation over 1 fold(s):" in result.output
    assert result.output.count("Champion:") == 1
    assert "no_popularity_penalty:" in result.output
    assert "no_ranking:" in result.output
    assert "Knob importance (absolute per-metric impact vs champion):" in result.output
    assert f"Ablation report written to: {tmp_path / 'ablation_importance.json'}" in (
        result.output
    )
    assert (tmp_path / "ablation_importance.json").exists()


def test_evaluate_command_ablations_tracks_arms(monkeypatch) -> None:
    recorded_run = RecordingRun()
    tracking_config: dict[str, Any] = {}
    comparison = {
        "champion": metric_row(),
        "no_popularity_penalty": metric_row(),
    }
    monkeypatch.setattr(
        cli,
        "tracking_run",
        tracking_context(recorded_run, tracking_config),
    )
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    monkeypatch.setattr(
        cli,
        "compare_parameter_settings",
        lambda *_args, **_kwargs: comparison,
    )

    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--no-use-gpu",
            "--track",
            "--ablations",
            "popularity_penalty=0.2",
        ],
    )

    assert result.exit_code == 0
    assert recorded_run.params["ablations"] == "popularity_penalty=0.2"
    assert recorded_run.tags["strategies"] == "champion,no_popularity_penalty"
    assert recorded_run.dict_artifacts == [(comparison, "evaluation/metrics.json")]


def test_evaluate_command_ablations_rejects_combined_flags() -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--ablations",
            "popularity_penalty=0.2",
            "--compare-baseline",
        ],
    )

    assert result.exit_code == 2
    assert "--ablations cannot be combined" in result.output


def test_evaluate_command_ablations_reports_neutral_champion_error(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )

    result = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--ablations",
            "popularity_penalty=0.0",
        ],
    )

    assert result.exit_code == 1
    assert "already neutral; nothing to ablate" in result.output


def test_parse_parameter_settings_parses_labels_and_values() -> None:
    parameter_sets = cli._parse_parameter_settings(
        "control:;diverse:popularity_penalty=0.2,diversity=0.5;flag:include_listened=true,count=5;raw:name=xyz"
    )

    assert parameter_sets["control"] == {}
    assert parameter_sets["diverse"] == {
        "popularity_penalty": 0.2,
        "diversity": 0.5,
    }
    assert parameter_sets["flag"] == {"include_listened": True, "count": 5}
    assert parameter_sets["raw"] == {"name": "xyz"}


def test_parse_parameter_settings_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        cli._parse_parameter_settings("not-a-setting")
    with pytest.raises(ValueError):
        cli._parse_parameter_settings("label:key")
    with pytest.raises(ValueError):
        cli._parse_parameter_settings("dup:;dup:")


def test_train_command_reports_tracking_configuration_error(monkeypatch) -> None:
    @contextmanager
    def failing_tracking_run(**_: Any) -> Iterator[RecordingRun]:
        raise ExperimentTrackingError("tracking server is required")
        yield RecordingRun()

    monkeypatch.setattr(cli, "tracking_run", failing_tracking_run)

    result = runner.invoke(cli.app, ["train", "--track"])

    assert result.exit_code == 1
    assert "Error: tracking server is required" in result.output


def test_train_command_reports_validation_error(monkeypatch) -> None:
    def fail_training(**_: Any) -> None:
        raise ValueError("factors must be a positive integer")

    monkeypatch.setattr(cli, "train_and_save_model", fail_training)

    result = runner.invoke(cli.app, ["train", "--no-use-gpu"])

    assert result.exit_code == 1
    assert "Error: factors must be a positive integer" in result.output
    assert result.exception is not None


def test_evaluate_command_reports_missing_data(monkeypatch) -> None:
    def fail_to_load_data(_path: Any) -> None:
        raise FileNotFoundError("interactions file is missing")

    monkeypatch.setattr(cli, "load_and_validate_interactions", fail_to_load_data)

    result = runner.invoke(cli.app, ["evaluate", "--no-use-gpu"])

    assert result.exit_code == 1
    assert "Error: interactions file is missing" in result.output
    assert result.exception is not None


def test_format_artifact_age_returns_hours() -> None:
    result = _format_artifact_age("2026-01-01T00:00:00+00:00")

    assert result.endswith("h")


def test_format_artifact_age_returns_minutes() -> None:
    created = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()

    result = _format_artifact_age(created)

    assert result.endswith("m")


def test_format_artifact_age_treats_naive_timestamp_as_utc() -> None:
    result = _format_artifact_age("2026-01-01T00:00:00")

    assert result.endswith("h") or result.endswith("m") or result.endswith("s")


def test_format_artifact_age_returns_seconds_for_recent_timestamp() -> None:
    created = datetime.now(UTC).isoformat()

    result = _format_artifact_age(created)

    assert result.endswith("s")


def test_parse_csv_option_splits_comma_separated_values() -> None:
    result = _parse_csv_option("artist_1,artist_2,artist_3")

    assert result == ["artist_1", "artist_2", "artist_3"]


def test_parse_csv_option_strips_whitespace() -> None:
    result = _parse_csv_option(" a , b , c ")

    assert result == ["a", "b", "c"]


def test_parse_csv_option_returns_empty_list_for_empty_string() -> None:
    result = _parse_csv_option("")

    assert result == []


class FakeService:
    def __init__(self) -> None:
        self.user_response = {
            "strategy": "hybrid_personalized",
            "message": "welcome",
            "recommendations": [
                {
                    "artist_id": "artist_7",
                    "artist_name": "Taylor Swift",
                    "score": 0.42,
                    "popularity_rank": 5,
                    "reasons": ["Shares pop with The Weeknd"],
                }
            ],
        }
        self.profile_response = {
            "strategy": "content_profile",
            "recommendations": [
                {
                    "artist_id": "artist_7",
                    "artist_name": "Taylor Swift",
                    "score": 0.5,
                    "score_components": {"content_score": 0.5},
                }
            ],
        }
        self.session_response = {
            "strategy": "session_hybrid",
            "message": "session built",
            "recommendations": [
                {
                    "artist_id": "artist_7",
                    "artist_name": "Taylor Swift",
                    "score": 0.3,
                }
            ],
        }
        self.popular_response = {
            "strategy": "popular_fallback",
            "recommendations": [
                {
                    "artist_id": "artist_2",
                    "artist_name": "Drake",
                    "score": 174.0,
                    "popularity_rank": 1,
                }
            ],
        }
        self.similar_response = {
            "strategy": "hybrid_similarity",
            "similar_artists": [
                {
                    "artist_id": "artist_3",
                    "artist_name": "Kendrick Lamar",
                    "score": 0.6,
                }
            ],
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "version": "4",
            "metadata": {
                "created_at": "2026-08-28T12:00:00+00:00",
                "num_users": 50,
                "num_artists": 100,
                "num_interactions": 500,
                "training_device": "cpu",
                "gpu_fallback_reason": None,
                "dataset": {"sha256": "abc123"},
                "metadata_dataset": {"sha256": "def456"},
            },
            "training_config": {
                "factors": 8,
                "regularization": 0.1,
                "iterations": 2,
                "alpha": 40.0,
            },
            "hybrid_config": {"default_content_weight": 0.25},
            "ranking_config": {
                "include_listened": True,
                "popularity_penalty": 0.2,
                "diversity": 0.4,
            },
            "content": {"num_features": 5, "feature_names": ["a", "b"]},
        }

    def recommend_user(self, **_: Any) -> dict[str, Any]:
        return self.user_response

    def recommend_user_ltr(self, **_: Any) -> dict[str, Any]:
        response = dict(self.user_response)
        response["strategy"] = "ltr_personalized"
        return response

    def recommend_profile(self, **_: Any) -> dict[str, Any]:
        return self.profile_response

    def recommend_session(self, **_: Any) -> dict[str, Any]:
        return self.session_response

    def popular_artists(self, **_: Any) -> dict[str, Any]:
        return self.popular_response

    def similar_artists(self, **_: Any) -> dict[str, Any]:
        return self.similar_response

    def content_similar_artists(self, **_: Any) -> dict[str, Any]:
        return self.similar_response


def install_fake_service(
    monkeypatch,
    service: FakeService | None = None,
) -> FakeService:
    fake = service or FakeService()
    monkeypatch.setattr(
        cli,
        "RecommenderService",
        SimpleNamespace(from_artifacts=lambda *_, **__: fake),
    )
    return fake


def test_prepare_data_command_reports_counts(monkeypatch) -> None:
    df = pd.DataFrame({"user_id": ["u1"], "artist_id": ["a1"]})
    matrix = csr_matrix([[1.0]])
    mappings = {
        "user_id_to_index": {"u1": 0},
        "artist_id_to_index": {"a1": 0},
    }
    monkeypatch.setattr(
        cli,
        "prepare_training_data",
        lambda **_: (df, matrix, mappings),
    )

    result = runner.invoke(cli.app, ["prepare-data"])

    assert result.exit_code == 0
    assert "Data prepared successfully." in result.output
    assert "Users: 1" in result.output
    assert "Artists: 1" in result.output


def test_artifact_info_command_prints_metadata(monkeypatch) -> None:
    install_fake_service(monkeypatch)

    result = runner.invoke(cli.app, ["artifact-info"])

    assert result.exit_code == 0
    assert "Artifact version: 4" in result.output
    assert "Users: 50" in result.output
    assert "Artists: 100" in result.output
    assert "Factors: 8" in result.output
    assert (
        "Default ranking settings: penalty=0.2, diversity=0.4, include_listened=True"
        in result.output
    )


def test_artifact_info_defaults_ranking_settings_without_config(monkeypatch) -> None:
    fake = FakeService()
    original_metadata = fake.metadata

    def metadata_without_ranking() -> dict[str, Any]:
        metadata = original_metadata()
        metadata.pop("ranking_config")
        return metadata

    fake.metadata = metadata_without_ranking
    install_fake_service(monkeypatch, service=fake)

    result = runner.invoke(cli.app, ["artifact-info"])

    assert result.exit_code == 0
    assert (
        "Default ranking settings: penalty=0.0, diversity=0.0, include_listened=False"
        in result.output
    )


def test_recommend_user_command_prints_recommendations(monkeypatch) -> None:
    install_fake_service(monkeypatch)

    result = runner.invoke(
        cli.app,
        ["recommend-user", "--user-id", "user_1", "--top-k", "5"],
    )

    assert result.exit_code == 0
    assert "Recommendations for user_1:" in result.output
    assert "Strategy: hybrid_personalized" in result.output
    assert "Taylor Swift" in result.output
    assert "popularity rank: 5" in result.output


def test_recommend_user_command_reports_unknown_user(monkeypatch) -> None:
    fake = FakeService()
    fake.user_response = {
        "strategy": "popular_fallback",
        "message": "Unknown user_id 'new_user'. Returning popular artists.",
        "recommendations": [
            {
                "artist_id": "artist_2",
                "artist_name": "Drake",
                "score": 174.0,
            }
        ],
    }
    install_fake_service(monkeypatch, fake)

    result = runner.invoke(cli.app, ["recommend-user", "--user-id", "new_user"])

    assert result.exit_code == 0
    assert "Unknown user_id 'new_user'." in result.output


def test_recommend_user_command_accepts_cold_start_policy_path(monkeypatch) -> None:
    fake = FakeService()
    install_fake_service(monkeypatch, fake)

    result = runner.invoke(
        cli.app,
        [
            "recommend-user",
            "--user-id",
            "user_1",
            "--cold-start-policy-path",
            "some/policy.json",
        ],
    )

    assert result.exit_code == 0
    assert "Strategy: hybrid_personalized" in result.output


def test_recommend_user_command_with_ltr_uses_ltr_strategy(monkeypatch) -> None:
    fake = FakeService()
    install_fake_service(monkeypatch, fake)

    result = runner.invoke(
        cli.app,
        ["recommend-user", "--user-id", "user_1", "--top-k", "5", "--ltr"],
    )

    assert result.exit_code == 0
    assert "Strategy: ltr_personalized" in result.output


def test_recommend_profile_command_prints_recommendations(monkeypatch) -> None:
    install_fake_service(monkeypatch)

    result = runner.invoke(
        cli.app,
        ["recommend-profile", "--artist-ids", "artist_1,artist_6", "--top-k", "10"],
    )

    assert result.exit_code == 0
    assert "Profile recommendations:" in result.output
    assert "Strategy: content_profile" in result.output
    assert "content score: 0.5000" in result.output


def test_recommend_session_command_prints_recommendations_with_message(
    monkeypatch,
) -> None:
    install_fake_service(monkeypatch)

    result = runner.invoke(
        cli.app,
        [
            "recommend-session",
            "--user-id",
            "user_1",
            "--artist-ids",
            "artist_1",
            "--exclude-artist-ids",
            "artist_2",
        ],
    )

    assert result.exit_code == 0
    assert "Session recommendations:" in result.output
    assert "Strategy: session_hybrid" in result.output
    assert "session built" in result.output


def test_popular_artists_command_prints_recommendations(monkeypatch) -> None:
    install_fake_service(monkeypatch)

    result = runner.invoke(cli.app, ["popular-artists", "--top-k", "5"])

    assert result.exit_code == 0
    assert "Popular artists:" in result.output
    assert "Strategy: popular_fallback" in result.output
    assert "popularity rank: 1" in result.output


def test_similar_artists_command_prints_similar_artists(monkeypatch) -> None:
    install_fake_service(monkeypatch)

    result = runner.invoke(
        cli.app,
        ["similar-artists", "--artist-id", "artist_2", "--method", "hybrid"],
    )

    assert result.exit_code == 0
    assert "Artists similar to artist_2:" in result.output
    assert "Strategy: hybrid_similarity" in result.output


def test_content_similar_artists_command_prints_similar_artists(monkeypatch) -> None:
    install_fake_service(monkeypatch)

    result = runner.invoke(
        cli.app,
        ["content-similar-artists", "--artist-id", "artist_2"],
    )

    assert result.exit_code == 0
    assert "Content-similar artists for artist_2:" in result.output


def test_demo_command_trains_and_prints_recommendations(monkeypatch) -> None:
    install_fake_service(monkeypatch)
    trained = []
    monkeypatch.setattr(
        cli,
        "ARTIFACT_BUNDLE_PATH",
        SimpleNamespace(exists=lambda: False),
    )
    monkeypatch.setattr(cli, "train_and_save_model", lambda **_: trained.append(True))

    result = runner.invoke(cli.app, ["demo"])

    assert result.exit_code == 0
    assert trained
    assert "Recommendations for user_1:" in result.output
    assert "Content-similar artists for artist_2:" in result.output


def test_command_reports_service_load_error(monkeypatch) -> None:
    def fail_load(*_: Any) -> None:
        raise FileNotFoundError("artifact bundle is missing")

    monkeypatch.setattr(
        cli,
        "RecommenderService",
        SimpleNamespace(from_artifacts=fail_load),
    )

    result = runner.invoke(cli.app, ["artifact-info"])

    assert result.exit_code == 1
    assert "Error: artifact bundle is missing" in result.output
    assert result.exception is not None


def test_train_command_catches_training_runtime_error(monkeypatch) -> None:
    def fail_training(**_: Any) -> None:
        raise RuntimeError("implicit training failed")

    monkeypatch.setattr(cli, "train_and_save_model", fail_training)

    result = runner.invoke(cli.app, ["train", "--no-use-gpu"])

    assert result.exit_code == 1
    assert "Error: training failed: implicit training failed" in result.output
    assert result.exception is not None


def test_demo_command_catches_training_runtime_error(monkeypatch) -> None:
    monkeypatch.setattr(
        cli,
        "ARTIFACT_BUNDLE_PATH",
        SimpleNamespace(exists=lambda: False),
    )

    def fail_training(**_: Any) -> None:
        raise RuntimeError("implicit training failed")

    monkeypatch.setattr(cli, "train_and_save_model", fail_training)

    result = runner.invoke(cli.app, ["demo"])

    assert result.exit_code == 1
    assert "Error: demo failed: implicit training failed" in result.output
    assert result.exception is not None


def test_prepare_metadata_command_validates_metadata(monkeypatch) -> None:
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"user_id": ["u1"], "artist_id": ["a1"]}),
    )
    monkeypatch.setattr(
        cli,
        "load_and_validate_artist_metadata",
        lambda *_: pd.DataFrame({"artist_id": ["a1"]}),
    )

    result = runner.invoke(cli.app, ["prepare-metadata"])

    assert result.exit_code == 0
    assert "Metadata validated successfully." in result.output
    assert "Metadata rows: 1" in result.output


def test_prepare_metadata_command_reports_validation_error(monkeypatch) -> None:
    def fail_to_load(_: Any) -> None:
        raise ValueError("metadata validation failed")

    monkeypatch.setattr(cli, "load_and_validate_interactions", fail_to_load)

    result = runner.invoke(cli.app, ["prepare-metadata"])

    assert result.exit_code == 1
    assert "Error: metadata validation failed" in result.output


def test_train_command_logs_serving_artifact_when_enabled(monkeypatch) -> None:
    recorded_run = RecordingRun()
    tracking_config: dict[str, Any] = {}
    model = SimpleNamespace(training_device="cpu", gpu_fallback_reason=None)
    matrix = csr_matrix([[10.0, 0.0], [0.0, 5.0]])
    mappings = {
        "user_id_to_index": {"user_1": 0, "user_2": 1},
        "artist_id_to_index": {"artist_1": 0, "artist_2": 1},
    }
    monkeypatch.setattr(
        cli,
        "tracking_run",
        tracking_context(recorded_run, tracking_config),
    )
    monkeypatch.setattr(
        cli,
        "train_and_save_model",
        lambda **_: (model, matrix, mappings),
    )

    result = runner.invoke(
        cli.app,
        [
            "train",
            "--no-use-gpu",
            "--track",
            "--tracking-uri",
            "https://mlflow.example",
        ],
    )

    assert result.exit_code == 0
    assert recorded_run.artifacts == [(cli.ARTIFACT_BUNDLE_PATH, "serving")]


def test_train_command_reports_gpu_fallback_reason(monkeypatch) -> None:
    model = SimpleNamespace(
        training_device="cpu",
        gpu_fallback_reason="cuda unavailable",
    )
    monkeypatch.setattr(
        cli,
        "train_and_save_model",
        lambda **_: (
            model,
            csr_matrix([[10.0]]),
            {"user_id_to_index": {"u1": 0}, "artist_id_to_index": {"a1": 0}},
        ),
    )

    result = runner.invoke(cli.app, ["train", "--no-use-gpu"])

    assert result.exit_code == 0
    assert "GPU fallback reason: cuda unavailable" in result.output


def test_artifact_info_reports_gpu_fallback_reason(monkeypatch) -> None:
    class FallbackFakeService(FakeService):
        def metadata(self) -> dict[str, Any]:
            metadata = super().metadata()
            metadata["metadata"]["gpu_fallback_reason"] = "cuda unavailable"
            return metadata

    install_fake_service(monkeypatch, FallbackFakeService())

    result = runner.invoke(cli.app, ["artifact-info"])

    assert result.exit_code == 0
    assert "GPU fallback reason: cuda unavailable" in result.output


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["recommend-user", "--user-id", "user_1"], "service unavailable"),
        (["recommend-profile", "--artist-ids", "artist_1"], "service unavailable"),
        (["recommend-session"], "service unavailable"),
        (["popular-artists"], "service unavailable"),
        (["similar-artists", "--artist-id", "artist_2"], "service unavailable"),
        (
            ["content-similar-artists", "--artist-id", "artist_2"],
            "service unavailable",
        ),
    ],
)
def test_recommendation_commands_report_service_errors(
    monkeypatch,
    arguments: list[str],
    message: str,
) -> None:
    def fail_load(*_: Any, **__: Any) -> None:
        raise ValueError(message)

    monkeypatch.setattr(
        cli,
        "RecommenderService",
        SimpleNamespace(from_artifacts=fail_load),
    )

    result = runner.invoke(cli.app, arguments)

    assert result.exit_code == 1
    assert f"Error: {message}" in result.output
    assert result.exception is not None


def test_evaluate_command_compare_baseline_prints_both_rows(monkeypatch) -> None:
    metrics = dict.fromkeys(("als", "popularity"), metric_row())
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    monkeypatch.setattr(
        cli,
        "evaluate_repeated_holdout",
        lambda *_args, **_kwargs: metrics,
    )

    result = runner.invoke(cli.app, ["evaluate", "--compare-baseline"])

    assert result.exit_code == 0
    assert "ALS:" in result.output
    assert "Popularity:" in result.output


def test_evaluate_command_als_only_prints_single_row(monkeypatch) -> None:
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    monkeypatch.setattr(
        cli,
        "evaluate_repeated_holdout",
        lambda *_args, **_kwargs: metric_row(),
    )

    result = runner.invoke(cli.app, ["evaluate"])

    assert result.exit_code == 0
    assert "ALS:" in result.output
    assert "Popularity:" not in result.output


def test_evaluate_command_learn_to_rank_forwards_flag_and_prints_ltr(
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}
    metrics = {"als": metric_row(), "ltr": metric_row()}

    def fake_holdout(*args, **kwargs) -> str:
        captured.update(kwargs)
        return metrics

    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    monkeypatch.setattr(cli, "evaluate_repeated_holdout", fake_holdout)

    result = runner.invoke(
        cli.app,
        ["evaluate", "--no-use-gpu", "--learn-to-rank"],
    )

    assert result.exit_code == 0
    assert captured["learn_to_rank"] is True
    assert "ALS:" in result.output
    assert "LTR:" in result.output


def test_evaluate_command_learn_to_rank_tags_ltr_strategy(monkeypatch) -> None:
    recorded_run = RecordingRun()
    tracking_config: dict[str, Any] = {}
    monkeypatch.setattr(
        cli,
        "tracking_run",
        tracking_context(recorded_run, tracking_config),
    )
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )

    def fake_holdout(*args, **kwargs) -> str:
        return {"als": metric_row(), "ltr": metric_row()}

    monkeypatch.setattr(cli, "evaluate_repeated_holdout", fake_holdout)

    result = runner.invoke(
        cli.app,
        ["evaluate", "--no-use-gpu", "--track", "--learn-to-rank"],
    )

    assert result.exit_code == 0
    assert recorded_run.tags["strategies"] == "als,ltr"
    assert recorded_run.params["learn_to_rank"] is True


def test_evaluate_command_learn_to_rank_with_compare_all_prints_ltr(
    monkeypatch,
) -> None:
    metrics = dict.fromkeys(
        ("als", "popularity", "content", "hybrid", "ltr"), metric_row()
    )
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )

    def fake_holdout(*args, **kwargs) -> str:
        return metrics

    monkeypatch.setattr(cli, "evaluate_repeated_holdout", fake_holdout)

    result = runner.invoke(
        cli.app,
        ["evaluate", "--no-use-gpu", "--compare-all", "--learn-to-rank"],
    )

    assert result.exit_code == 0
    assert "ALS:" in result.output
    assert "Hybrid:" in result.output
    assert "LTR:" in result.output


def test_evaluate_command_learn_to_rank_with_compare_baseline_prints_ltr(
    monkeypatch,
) -> None:
    metrics = dict.fromkeys(("als", "popularity", "ltr"), metric_row())
    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )

    def fake_holdout(*args, **kwargs) -> str:
        return metrics

    monkeypatch.setattr(cli, "evaluate_repeated_holdout", fake_holdout)

    result = runner.invoke(
        cli.app,
        ["evaluate", "--no-use-gpu", "--compare-baseline", "--learn-to-rank"],
    )

    assert result.exit_code == 0
    assert "ALS:" in result.output
    assert "Popularity:" in result.output
    assert "LTR:" in result.output


def test_demo_command_reports_service_error(monkeypatch) -> None:
    def fail_load(*_: Any) -> None:
        raise ValueError("artifact is invalid")

    monkeypatch.setattr(
        cli,
        "RecommenderService",
        SimpleNamespace(from_artifacts=fail_load),
    )

    result = runner.invoke(cli.app, ["demo"])

    assert result.exit_code == 1
    assert "Error: artifact is invalid" in result.output
    assert result.exception is not None


def _write_report(path: Any, importance: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(
            {
                "generated_at": "2026-09-02T00:00:00+00:00",
                "champion_label": "champion",
                "arms": {},
                "importance": importance,
                "ranking": [],
            }
        ),
        encoding="utf-8",
    )


def test_ablation_summary_prints_aggregated_knob_importance(tmp_path) -> None:
    _write_report(
        tmp_path / "run-a.json",
        {"popularity_penalty": {"ndcg_at_k": 0.1}, "diversity": {"ndcg_at_k": 0.2}},
    )
    _write_report(
        tmp_path / "run-b.json",
        {"popularity_penalty": {"ndcg_at_k": 0.3}, "diversity": {"ndcg_at_k": 0.2}},
    )

    result = runner.invoke(
        cli.app,
        [
            "ablation-summary",
            "--report-dir",
            str(tmp_path),
            "--summary-path",
            str(tmp_path / "summary.json"),
        ],
    )

    assert result.exit_code == 0
    assert "Aggregated 2 ablation report(s)" in result.output
    assert "Knob importance by mean total impact:" in result.output
    assert "diversity: mean=0.2000" in result.output
    assert "popularity_penalty: mean=0.2000" in result.output
    assert f"Aggregated summary written to: {tmp_path / 'summary.json'}" in (
        result.output
    )
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["reports_loaded"] == 2
    assert summary["knobs"]["diversity"]["mean_impact"] == 0.2


def test_ablation_summary_reports_error_when_no_reports(tmp_path) -> None:
    result = runner.invoke(cli.app, ["ablation-summary", "--report-dir", str(tmp_path)])

    assert result.exit_code == 1
    assert "No ablation reports found" in result.output
    assert result.exception is not None


def _stub_spotify_client() -> SimpleNamespace:
    def artist_top_tracks(artist_id: str, country: str = "US") -> dict[str, Any]:
        assert country
        return {
            "tracks": [
                {
                    "id": f"{artist_id}_track",
                    "name": "Hit",
                    "artists": [{"id": artist_id, "name": "Test Artist"}],
                    "album": {"id": "album_1", "name": "Album"},
                    "duration_ms": 200000,
                    "popularity": 90,
                    "explicit": False,
                    "external_urls": {},
                    "preview_url": None,
                }
            ]
        }

    def audio_features(ids: list[str]) -> list[dict[str, Any] | None]:
        return [
            {
                "id": track_id,
                "danceability": 0.7,
                "energy": 0.8,
                "key": 5,
                "loudness": -5.0,
                "mode": 1,
                "speechiness": 0.05,
                "acousticness": 0.1,
                "instrumentalness": 0.0,
                "liveness": 0.1,
                "valence": 0.9,
                "tempo": 120.0,
                "time_signature": 4,
            }
            for track_id in ids
        ]

    return SimpleNamespace(
        artist_top_tracks=artist_top_tracks, audio_features=audio_features
    )


def test_spotify_import_catalog_writes_metadata_csv(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli, "_get_spotify_client", lambda: (_stub_spotify_client(), None)
    )
    output = tmp_path / "catalog.csv"

    result = runner.invoke(
        cli.app,
        [
            "spotify-import-catalog",
            "--artist-ids",
            "artist_1,artist_2",
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 0
    assert "Imported 2 tracks from 2 artist(s)" in result.output
    catalog = pd.read_csv(output, dtype=str)
    assert list(catalog["track_id"]) == ["artist_1_track", "artist_2_track"]


def test_spotify_import_catalog_rejects_empty_ids() -> None:
    result = runner.invoke(cli.app, ["spotify-import-catalog", "--artist-ids", " , "])

    assert result.exit_code == 1
    assert "No artist IDs provided" in result.output


def test_evaluate_tracks_prints_holdout_metrics() -> None:
    result = runner.invoke(cli.app, ["evaluate-tracks", "--top-k", "5", "--folds", "1"])

    assert result.exit_code == 0
    assert "Track evaluation over 1 fold(s):" in result.output
    assert "Precision@5:" in result.output
    assert "NDCG@5:" in result.output
    assert "Catalog coverage:" in result.output
    assert "Average popularity:" in result.output
    assert "Novelty@5:" in result.output


def test_evaluate_tracks_compare_baseline_prints_both_arms() -> None:
    result = runner.invoke(
        cli.app,
        ["evaluate-tracks", "--top-k", "5", "--folds", "1", "--compare-baseline"],
    )

    assert result.exit_code == 0
    assert "Similarity:" in result.output
    assert "Popularity:" in result.output


def test_evaluate_tracks_compare_all_prints_three_arms() -> None:
    result = runner.invoke(
        cli.app,
        ["evaluate-tracks", "--top-k", "5", "--folds", "1", "--compare-all"],
    )

    assert result.exit_code == 0
    assert "Similarity:" in result.output
    assert "Popularity:" in result.output
    assert "Hybrid:" in result.output


def test_evaluate_tracks_learn_to_rank_prints_two_arms() -> None:
    result = runner.invoke(
        cli.app,
        ["evaluate-tracks", "--top-k", "5", "--folds", "1", "--learn-to-rank"],
    )

    assert result.exit_code == 0
    assert "Track evaluation over 1 fold(s):" in result.output
    assert "Similarity:" in result.output
    assert "LTR:" in result.output
    assert "NDCG@5:" in result.output
    assert "Intra-list diversity:" in result.output


def test_evaluate_tracks_compare_baseline_learn_to_rank() -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--top-k",
            "5",
            "--folds",
            "1",
            "--compare-baseline",
            "--learn-to-rank",
        ],
    )

    assert result.exit_code == 0
    assert "Similarity:" in result.output
    assert "Popularity:" in result.output
    assert "LTR:" in result.output


def test_evaluate_tracks_compare_all_learn_to_rank() -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--top-k",
            "5",
            "--folds",
            "1",
            "--compare-all",
            "--learn-to-rank",
        ],
    )

    assert result.exit_code == 0
    assert "Similarity:" in result.output
    assert "Popularity:" in result.output
    assert "Hybrid:" in result.output
    assert "LTR:" in result.output


def test_evaluate_tracks_compare_settings_prints_labeled_rows() -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--top-k",
            "5",
            "--folds",
            "1",
            "--compare-settings",
            "control:;penalty:popularity_penalty=0.2",
        ],
    )

    assert result.exit_code == 0
    assert "control:" in result.output
    assert "penalty:" in result.output
    assert "Winners by metric:" in result.output
    assert "Overall:" in result.output


def test_evaluate_tracks_compare_settings_rejects_baseline() -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--top-k",
            "5",
            "--folds",
            "1",
            "--compare-settings",
            "control:;penalty:popularity_penalty=0.2",
            "--compare-baseline",
        ],
    )

    assert result.exit_code != 0
    assert "--compare-settings cannot be combined with" in result.output


def test_evaluate_tracks_supports_ranking_knobs() -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--top-k",
            "5",
            "--folds",
            "1",
            "--popularity-penalty",
            "0.5",
            "--diversity",
            "0.7",
        ],
    )

    assert result.exit_code == 0
    assert "Track evaluation over 1 fold(s):" in result.output


def test_evaluate_tracks_hybrid_method_prints_metrics() -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--top-k",
            "5",
            "--folds",
            "1",
            "--method",
            "hybrid",
            "--content-weight",
            "0.5",
        ],
    )

    assert result.exit_code == 0
    assert "Track evaluation over 1 fold(s):" in result.output
    assert "Precision@5:" in result.output
    assert "Catalog coverage:" in result.output


def test_evaluate_tracks_writes_report(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cli, "REPORTS_DIR", tmp_path)

    result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--top-k",
            "5",
            "--folds",
            "1",
            "--report-name",
            "clf_track",
        ],
    )

    assert result.exit_code == 0
    assert "Wrote track evaluation report to:" in result.output
    assert (tmp_path / "clf_track.json").exists()


def test_evaluate_tracks_ablations_prints_arms_and_importance(tmp_path) -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--top-k",
            "5",
            "--folds",
            "1",
            "--ablations",
            "popularity_penalty=0.2,diversity=0.5",
            "--report-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert "Ablation over 1 fold(s):" in result.output
    assert "Champion:" in result.output
    assert "no_popularity_penalty:" in result.output
    assert "no_diversity:" in result.output
    assert "no_ranking:" in result.output
    assert "Knob importance (absolute per-metric impact vs champion):" in result.output
    expected_path = tmp_path / "track_ablation_importance.json"
    assert f"Ablation report written to: {expected_path}" in result.output
    assert expected_path.exists()


def test_evaluate_tracks_ablations_custom_report_name(tmp_path) -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--top-k",
            "5",
            "--folds",
            "1",
            "--ablations",
            "popularity_penalty=0.2",
            "--report-dir",
            str(tmp_path),
            "--report-name",
            "custom_track_ablation",
        ],
    )

    assert result.exit_code == 0
    assert (tmp_path / "custom_track_ablation.json").exists()


@pytest.mark.parametrize(
    "conflicting_flag",
    [
        ["--compare-baseline"],
        ["--compare-all"],
        ["--compare-settings", "control:;penalty:popularity_penalty=0.2"],
        ["--learn-to-rank"],
    ],
)
def test_evaluate_tracks_ablations_rejects_conflicting_flags(
    conflicting_flag: list[str],
) -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--ablations",
            "popularity_penalty=0.2",
            *conflicting_flag,
        ],
    )

    assert result.exit_code == 2
    assert "--ablations cannot be combined with" in result.output


def test_evaluate_tracks_ablations_reports_neutral_champion_error() -> None:
    result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--ablations",
            "popularity_penalty=0.0",
        ],
    )

    assert result.exit_code == 1
    assert "already neutral; nothing to ablate" in result.output


def test_evaluate_tracks_ablations_aggregates_with_ablation_summary(tmp_path) -> None:
    eval_result = runner.invoke(
        cli.app,
        [
            "evaluate-tracks",
            "--top-k",
            "5",
            "--folds",
            "1",
            "--ablations",
            "popularity_penalty=0.2",
            "--report-dir",
            str(tmp_path),
        ],
    )
    assert eval_result.exit_code == 0

    summary_file = tmp_path / "summary.json"
    summary_result = runner.invoke(
        cli.app,
        [
            "ablation-summary",
            "--report-dir",
            str(tmp_path),
            "--summary-path",
            str(summary_file),
        ],
    )
    assert summary_result.exit_code == 0
    assert "Aggregated 1 ablation report(s)" in summary_result.output
    assert summary_file.exists()


def test_prepare_track_data_reports_counts() -> None:
    result = runner.invoke(cli.app, ["prepare-track-data"])

    assert result.exit_code == 0
    assert "Track data prepared successfully." in result.output
    assert "Track metadata rows:" in result.output


def test_track_recommendations_command_prints_tracks() -> None:
    result = runner.invoke(
        cli.app, ["track-recommendations", "--user-id", "user_1", "--top-k", "3"]
    )

    assert result.exit_code == 0
    assert "Track recommendations for user_1 (method: similarity):" in result.output


def test_popular_tracks_command_prints_ranked_hits() -> None:
    result = runner.invoke(cli.app, ["popular-tracks", "--top-k", "3"])

    assert result.exit_code == 0
    assert "Popular tracks:" in result.output
    assert "plays:" in result.output


def test_track_recommendations_command_supports_ranking_knobs() -> None:
    result = runner.invoke(
        cli.app,
        [
            "track-recommendations",
            "--user-id",
            "user_1",
            "--top-k",
            "3",
            "--popularity-penalty",
            "0.5",
            "--diversity",
            "0.7",
        ],
    )

    assert result.exit_code == 0
    assert "Track recommendations for user_1 (method: similarity):" in result.output


def test_track_recommendations_command_explains_reasons() -> None:
    result = runner.invoke(
        cli.app,
        [
            "track-recommendations",
            "--user-id",
            "user_1",
            "--top-k",
            "1",
            "--explain",
        ],
    )

    assert result.exit_code == 0
    assert "- Because you listened to" in result.output


def test_track_recommendations_command_hybrid_method() -> None:
    result = runner.invoke(
        cli.app,
        [
            "track-recommendations",
            "--user-id",
            "user_1",
            "--top-k",
            "3",
            "--method",
            "hybrid",
            "--content-weight",
            "0.5",
        ],
    )

    assert result.exit_code == 0
    assert "Track recommendations for user_1 (method: hybrid):" in result.output


def test_track_recommendations_command_with_ltr() -> None:
    result = runner.invoke(
        cli.app,
        [
            "track-recommendations",
            "--user-id",
            "user_1",
            "--top-k",
            "3",
            "--ltr",
        ],
    )

    assert result.exit_code == 0
    assert (
        "Track recommendations for user_1 (method: similarity, LTR):" in result.output
    )
    assert "1. " in result.output


def test_track_recommendations_command_with_novelty_weight() -> None:
    result = runner.invoke(
        cli.app,
        [
            "track-recommendations",
            "--user-id",
            "user_1",
            "--top-k",
            "3",
            "--novelty-weight",
            "0.5",
        ],
    )

    assert result.exit_code == 0
    assert "Track recommendations for user_1 (method: similarity):" in result.output
    assert "1. " in result.output


def test_recommend_user_command_with_novelty_weight() -> None:
    result = runner.invoke(
        cli.app,
        [
            "recommend-user",
            "--user-id",
            "user_1",
            "--top-k",
            "3",
            "--novelty-weight",
            "0.4",
        ],
    )

    assert result.exit_code == 0
    assert "Recommendations for user_1:" in result.output
    assert "1. " in result.output


def test_evaluate_command_pareto_frontier(monkeypatch, tmp_path: Path) -> None:
    fake_report = {
        "generated_at": "2026-09-19T00:00:00Z",
        "top_k": 3,
        "folds": 1,
        "objectives": ["ndcg_at_k", "intra_list_diversity", "novelty_at_k"],
        "configurations": [
            {
                "label": "relevance_pure",
                "weights": {"relevance": 1.0, "diversity": 0.0, "novelty": 0.0},
                "metrics": {
                    "ndcg_at_k": 0.4,
                    "intra_list_diversity": 0.1,
                    "novelty_at_k": 0.05,
                },
                "is_pareto_optimal": True,
            },
            {
                "label": "balanced",
                "weights": {"relevance": 0.4, "diversity": 0.3, "novelty": 0.3},
                "metrics": {
                    "ndcg_at_k": 0.35,
                    "intra_list_diversity": 0.5,
                    "novelty_at_k": 0.4,
                },
                "is_pareto_optimal": True,
            },
        ],
        "pareto_frontier": [
            {"label": "relevance_pure"},
            {"label": "balanced"},
        ],
        "best_balanced_configuration": {
            "label": "balanced",
            "weights": {"relevance": 0.4, "diversity": 0.3, "novelty": 0.3},
        },
    }

    monkeypatch.setattr(
        cli,
        "load_and_validate_interactions",
        lambda _: pd.DataFrame({"artist_id": ["artist_1"]}),
    )
    monkeypatch.setattr(
        cli,
        "evaluate_pareto_frontier",
        lambda *args, **kwargs: fake_report,
    )

    result = runner.invoke(
        cli.app,
        ["evaluate", "--pareto-frontier", "--report-dir", str(tmp_path)],
    )

    assert result.exit_code == 0
    assert "Multi-Objective Pareto Frontier Evaluation" in result.output
    assert "relevance_pure" in result.output
    assert "balanced" in result.output
    assert "Best balanced configuration: balanced" in result.output
    assert (tmp_path / "pareto_frontier.json").exists()


def test_evaluate_command_pareto_frontier_rejects_conflicts() -> None:
    result = runner.invoke(
        cli.app,
        ["evaluate", "--pareto-frontier", "--compare-baseline"],
    )

    assert result.exit_code != 0
    assert "--pareto-frontier cannot be combined with" in result.output


def test_track_recommendations_command_rejects_invalid_method() -> None:
    result = runner.invoke(
        cli.app,
        [
            "track-recommendations",
            "--user-id",
            "user_1",
            "--method",
            "bogus",
        ],
    )

    assert result.exit_code != 0
    assert "method must be one of: similarity, hybrid." in result.output


def test_similar_tracks_command_prints_tracks() -> None:
    result = runner.invoke(
        cli.app, ["similar-tracks", "--track-id", "track_1", "--top-k", "3"]
    )

    assert result.exit_code == 0
    assert "Tracks similar to track_1:" in result.output


@pytest.mark.skipif(not cli.SPOTIFY_AVAILABLE, reason="spotipy extra not installed")
def test_spotify_commands_require_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SPOTIFY_CLIENT_ID", raising=False)
    monkeypatch.delenv("SPOTIFY_CLIENT_SECRET", raising=False)

    result = runner.invoke(cli.app, ["spotify-artist", "artist_1"])

    assert result.exit_code == 1
    assert "SPOTIFY_CLIENT_ID" in result.output


class _FeedbackRecordingService(FakeService):
    def __init__(self) -> None:
        super().__init__()
        self.user_response = {
            "strategy": "bandit_fallback",
            "message": "Unknown user_id 'new_user'. Returned by bandit policy.",
            "feedback": {
                "recorded": True,
                "journal_path": "reports/bandit_feedback.json",
                "arm": "popular",
                "reward": 1.0,
            },
            "recommendations": [
                {
                    "artist_id": "artist_2",
                    "artist_name": "Drake",
                    "score": 174.0,
                }
            ],
        }
        self.captured_kwargs: dict[str, Any] | None = None

    def recommend_user(self, **kwargs: Any) -> dict[str, Any]:
        self.captured_kwargs = dict(kwargs)
        return self.user_response


def test_recommend_user_records_feedback_when_requested(monkeypatch) -> None:
    fake = _FeedbackRecordingService()
    install_fake_service(monkeypatch, fake)

    result = runner.invoke(
        cli.app,
        [
            "recommend-user",
            "--user-id",
            "new_user",
            "--record-feedback",
            "--feedback-path",
            "reports/bandit_feedback.json",
        ],
    )

    assert result.exit_code == 0
    assert fake.captured_kwargs is not None
    assert fake.captured_kwargs["record_feedback"] is True
    assert (
        fake.captured_kwargs["feedback_journal_path"] == "reports/bandit_feedback.json"
    )
    assert "Served feedback recorded to reports/bandit_feedback.json" in result.output


def test_recommend_user_no_feedback_flag_keeps_false_and_default_path(
    monkeypatch,
) -> None:
    fake = _FeedbackRecordingService()
    install_fake_service(monkeypatch, fake)

    result = runner.invoke(cli.app, ["recommend-user", "--user-id", "new_user"])

    assert result.exit_code == 0
    assert fake.captured_kwargs is not None
    assert fake.captured_kwargs["record_feedback"] is False
    assert fake.captured_kwargs["feedback_journal_path"] == str(
        cli.BANDIT_FEEDBACK_PATH
    )


def test_recommend_user_rejects_record_feedback_with_ltr(monkeypatch) -> None:
    fake = _FeedbackRecordingService()
    install_fake_service(monkeypatch, fake)

    result = runner.invoke(
        cli.app,
        ["recommend-user", "--user-id", "user_1", "--ltr", "--record-feedback"],
    )

    assert result.exit_code == 1
    assert "--record-feedback only applies" in result.output


def test_recommend_user_rejects_context_without_record_feedback(monkeypatch) -> None:
    fake = _FeedbackRecordingService()
    install_fake_service(monkeypatch, fake)

    result = runner.invoke(
        cli.app,
        ["recommend-user", "--user-id", "new_user", "--context", "1.0,0.5,2.0"],
    )

    assert result.exit_code == 1
    assert "--context requires --record-feedback" in result.output


def test_recommend_user_rejects_context_with_ltr(monkeypatch) -> None:
    fake = _FeedbackRecordingService()
    install_fake_service(monkeypatch, fake)

    result = runner.invoke(
        cli.app,
        [
            "recommend-user",
            "--user-id",
            "user_1",
            "--ltr",
            "--context",
            "1.0,0.5,2.0",
        ],
    )

    assert result.exit_code == 1
    assert "--context only applies" in result.output


def test_recommend_user_forwards_parsed_context(monkeypatch) -> None:
    fake = _FeedbackRecordingService()
    install_fake_service(monkeypatch, fake)

    result = runner.invoke(
        cli.app,
        [
            "recommend-user",
            "--user-id",
            "new_user",
            "--record-feedback",
            "--context",
            "1.0, 0.5, 2.0",
        ],
    )

    assert result.exit_code == 0
    assert fake.captured_kwargs is not None
    assert fake.captured_kwargs["context"] == [1.0, 0.5, 2.0]
    assert "credited arms: popular" in result.output


def test_bandit_snapshot_cli(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        snapshot_bandit_state,
        write_bandit_state,
    )

    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=3)
    state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(state, tmp_path, state_name="bandit_state")
    sn_dir = tmp_path / "snapshots"

    # 1. create snapshot
    res_create = runner.invoke(
        cli.app,
        [
            "bandit-snapshot",
            "--create",
            "--label",
            "first_snap",
            "--state-path",
            str(state_file),
            "--snapshot-dir",
            str(sn_dir),
        ],
    )
    assert res_create.exit_code == 0
    assert "Bandit state snapshot saved to:" in res_create.output

    # 2. list snapshots
    res_list = runner.invoke(
        cli.app,
        ["bandit-snapshot", "--list", "--snapshot-dir", str(sn_dir)],
    )
    assert res_list.exit_code == 0
    assert "first_snap" in res_list.output

    # 3. restore snapshot
    snap_files = list(sn_dir.glob("*.json"))
    assert len(snap_files) == 1
    res_restore = runner.invoke(
        cli.app,
        [
            "bandit-snapshot",
            "--restore",
            str(snap_files[0]),
            "--state-path",
            str(state_file),
        ],
    )
    assert res_restore.exit_code == 0
    assert "Restored snapshot" in res_restore.output

    # 4. prune snapshots
    res_prune = runner.invoke(
        cli.app,
        ["bandit-snapshot", "--prune", "1", "--snapshot-dir", str(sn_dir)],
    )
    assert res_prune.exit_code == 0
    assert "Pruned 0 snapshot(s)" in res_prune.output


def test_bandit_drift_cli(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        save_bandit_snapshot,
        snapshot_bandit_state,
        write_bandit_state,
    )

    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=3)
    prior_state = snapshot_bandit_state(bandit)
    sn_dir = tmp_path / "snapshots"
    snap_path = save_bandit_snapshot(prior_state, snapshot_dir=sn_dir, label="baseline")

    bandit.update("popular", [1.0, 0.5, 0.0], 1.0)
    current_state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(current_state, tmp_path, state_name="current_state")

    res = runner.invoke(
        cli.app,
        [
            "bandit-drift",
            "--state-path",
            str(state_file),
            "--reference",
            str(snap_path),
        ],
    )
    assert res.exit_code == 0
    assert "Bandit state drift" in res.output
    assert "L2 Drift" in res.output
    assert "Summary: max L2 drift=" in res.output
    assert "drift detected=yes" in res.output


def test_bandit_sweep_cli(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        append_bandit_feedback,
        snapshot_bandit_state,
        write_bandit_state,
    )

    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=3)
    state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(state, tmp_path, state_name="bandit_state")
    journal = tmp_path / "feedback.json"
    append_bandit_feedback(
        {"arm": "popular", "context": [0.0, 0.0, 0.0], "reward": 1.0},
        journal,
    )

    # 1. sweep once
    res_sweep = runner.invoke(
        cli.app,
        [
            "bandit-sweep",
            "--state-path",
            str(state_file),
            "--journal-path",
            str(journal),
            "--threshold",
            "1",
        ],
    )
    assert res_sweep.exit_code == 0
    assert "Folded 1 pending feedback record(s)" in res_sweep.output

    # 2. sweep again (already folded, pending = 0 < 1)
    res_sweep_again = runner.invoke(
        cli.app,
        [
            "bandit-sweep",
            "--state-path",
            str(state_file),
            "--journal-path",
            str(journal),
            "--threshold",
            "1",
        ],
    )
    assert res_sweep_again.exit_code == 0
    assert "Pending records (0) below threshold (1)" in res_sweep_again.output

    # 3. invalid threshold
    res_invalid = runner.invoke(
        cli.app,
        ["bandit-sweep", "--threshold", "0"],
    )
    assert res_invalid.exit_code == 1
    assert "must be a positive integer" in res_invalid.output


def test_simulate_bandit_cli_with_policy_and_decay(tmp_path: Path) -> None:
    state_file = tmp_path / "bandit_state.json"
    result = runner.invoke(
        cli.app,
        [
            "simulate-bandit",
            "--rounds",
            "5",
            "--policy-type",
            "thompson_sampling",
            "--alpha-decay",
            "0.05",
            "--gamma",
            "0.9",
            "--report-dir",
            str(tmp_path),
            "--report-name",
            "report",
            "--write-state",
            str(state_file),
        ],
    )
    assert result.exit_code == 0
    assert (
        "Cold-start exploration bandit simulation (policy=thompson_sampling"
        in result.output
    )

    res_status = runner.invoke(
        cli.app,
        ["bandit-status", "--state-path", str(state_file)],
    )
    assert res_status.exit_code == 0
    assert "Policy model: thompson_sampling" in res_status.output
    assert "alpha_decay=0.05" in res_status.output


def test_bandit_update_cli_with_gamma(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        append_bandit_feedback,
        snapshot_bandit_state,
        write_bandit_state,
    )

    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=3)
    state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(state, tmp_path, state_name="bandit_state")
    journal = tmp_path / "feedback.json"
    append_bandit_feedback(
        {"arm": "popular", "context": [1.0, 0.0, 0.0], "reward": 1.0},
        journal,
    )

    res = runner.invoke(
        cli.app,
        [
            "bandit-update",
            "--state-path",
            str(state_file),
            "--journal-path",
            str(journal),
            "--gamma",
            "0.8",
        ],
    )
    assert res.exit_code == 0
    assert "gamma=0.8" in res.output


def test_bandit_sweep_cli_with_gamma(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        append_bandit_feedback,
        snapshot_bandit_state,
        write_bandit_state,
    )

    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=3)
    state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(state, tmp_path, state_name="bandit_state")
    journal = tmp_path / "feedback.json"
    append_bandit_feedback(
        {"arm": "popular", "context": [1.0, 0.0, 0.0], "reward": 1.0},
        journal,
    )

    res = runner.invoke(
        cli.app,
        [
            "bandit-sweep",
            "--state-path",
            str(state_file),
            "--journal-path",
            str(journal),
            "--threshold",
            "1",
            "--gamma",
            "0.85",
        ],
    )
    assert res.exit_code == 0
    assert "gamma=0.85" in res.output


def test_simulate_bandit_cli_compare_policies(tmp_path: Path) -> None:
    report_file = tmp_path / "cmp_report.json"
    res = runner.invoke(
        cli.app,
        [
            "simulate-bandit",
            "--compare-policies",
            "--rounds",
            "3",
            "--policies",
            "linucb,thompson_sampling,epsilon_greedy",
            "--report-dir",
            str(tmp_path),
            "--report-name",
            "cmp_report",
        ],
    )
    assert res.exit_code == 0
    assert "Multi-Policy Contextual Bandit Benchmark" in res.output
    assert "Rank" in res.output
    assert "Win Rate" in res.output
    assert "Best performing policy:" in res.output
    assert report_file.exists()


def test_simulate_bandit_cli_epsilon_greedy(tmp_path: Path) -> None:
    state_file = tmp_path / "bandit_state.json"
    res = runner.invoke(
        cli.app,
        [
            "simulate-bandit",
            "--rounds",
            "3",
            "--policy-type",
            "epsilon_greedy",
            "--alpha",
            "0.2",
            "--alpha-decay",
            "0.01",
            "--report-dir",
            str(tmp_path),
            "--report-name",
            "eps_report",
            "--write-state",
            str(state_file),
        ],
    )
    assert res.exit_code == 0
    assert (
        "Cold-start exploration bandit simulation (policy=epsilon_greedy" in res.output
    )
    assert state_file.exists()


def test_bandit_policy_cli_from_state(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        snapshot_bandit_state,
        write_bandit_state,
    )

    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=2)
    state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(state, tmp_path, state_name="test_state")

    res = runner.invoke(
        cli.app,
        [
            "bandit-policy",
            "--from-state",
            str(state_file),
            "--temperature",
            "1.2",
            "--temperature-decay",
            "0.01",
            "--policy-dir",
            str(tmp_path),
            "--policy-name",
            "derived_policy",
        ],
    )
    assert res.exit_code == 0
    assert "Learned cold-start policy arm weights:" in res.output
    assert "Source: state" in res.output
    assert (tmp_path / "derived_policy.json").exists()


def test_bandit_eval_offline_cli(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        append_bandit_feedback,
        snapshot_bandit_state,
        write_bandit_state,
    )

    journal = tmp_path / "test_feedback.jsonl"
    for i in range(5):
        append_bandit_feedback(
            {
                "arm": "popular" if i % 2 == 0 else "balanced",
                "context": [0.5, 1.2],
                "reward": 0.8 if i % 2 == 0 else 0.4,
                "behavior_propensities": {
                    "popular": 0.4,
                    "balanced": 0.3,
                    "long_tail": 0.3,
                },
            },
            journal,
        )

    # 1. Default evaluation (constructs policy from policy_type)
    res = runner.invoke(
        cli.app,
        [
            "bandit-eval-offline",
            "--feedback-path",
            str(journal),
            "--policy-type",
            "epsilon_greedy",
            "--alpha",
            "0.1",
            "--write-report",
            "--report-dir",
            str(tmp_path),
            "--report-name",
            "test_ope_report",
        ],
    )
    assert res.exit_code == 0
    assert "Off-Policy Evaluation" in res.output
    assert "Inverse Propensity (IPS)" in res.output
    assert "Self-Normalized (SnIPS)" in res.output
    assert "Direct Method (DM)" in res.output
    assert "Doubly Robust (DR)" in res.output
    assert (tmp_path / "test_ope_report.json").exists()

    # 2. Evaluation from candidate state snapshot
    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=2)
    state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(state, tmp_path, state_name="eval_cand_state")

    res_state = runner.invoke(
        cli.app,
        [
            "bandit-eval-offline",
            "--feedback-path",
            str(journal),
            "--from-state",
            str(state_file),
        ],
    )
    assert res_state.exit_code == 0
    assert "Off-Policy Evaluation" in res_state.output


def test_bandit_snapshot_cli_tag_champion(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        snapshot_bandit_state,
        write_bandit_state,
    )

    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=3)
    state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(state, tmp_path, state_name="active_state")
    sn_dir = tmp_path / "snapshots"

    # Create snapshot
    res_create = runner.invoke(
        cli.app,
        [
            "bandit-snapshot",
            "--create",
            "--label",
            "v1_base",
            "--state-path",
            str(state_file),
            "--snapshot-dir",
            str(sn_dir),
        ],
    )
    assert res_create.exit_code == 0
    snap_files = list(sn_dir.glob("*.json"))
    assert len(snap_files) == 1
    target_snap = snap_files[0]

    # Tag as champion
    res_tag = runner.invoke(
        cli.app,
        [
            "bandit-snapshot",
            "--tag-champion",
            str(target_snap),
            "--snapshot-dir",
            str(sn_dir),
        ],
    )
    assert res_tag.exit_code == 0
    assert "Tagged snapshot as verified champion" in res_tag.output

    # List snapshots and check champion column
    res_list = runner.invoke(
        cli.app,
        ["bandit-snapshot", "--list", "--snapshot-dir", str(sn_dir)],
    )
    assert res_list.exit_code == 0
    assert "yes" in res_list.output
    assert "Champion" in res_list.output


def test_bandit_rollback_cli(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        load_bandit_state,
        save_bandit_snapshot,
        snapshot_bandit_state,
        tag_champion_snapshot,
        write_bandit_state,
    )

    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=3)
    bandit.update("popular", [1.0, 0.0, 0.0], 1.0)
    champ_state = snapshot_bandit_state(bandit)

    sn_dir = tmp_path / "snapshots"
    champ_snap = save_bandit_snapshot(
        champ_state, snapshot_dir=sn_dir, label="champion"
    )
    tag_champion_snapshot(champ_snap, snapshot_dir=sn_dir)

    # Corrupt or alter active state
    bandit.update("long_tail", [0.0, 0.0, 1.0], 100.0)
    degraded_state = snapshot_bandit_state(bandit)
    active_state = write_bandit_state(
        degraded_state, tmp_path, state_name="active_state"
    )
    policy_path = tmp_path / "active_policy.json"

    # Roll back using champion lookup
    res = runner.invoke(
        cli.app,
        [
            "bandit-rollback",
            "--state-path",
            str(active_state),
            "--snapshot-dir",
            str(sn_dir),
            "--update-policy",
            "--policy-path",
            str(policy_path),
        ],
    )
    assert res.exit_code == 0
    assert "Rolled back bandit state to:" in res.output
    assert "champion=yes" in res.output
    assert "Refreshed active cold-start policy at:" in res.output
    assert policy_path.exists()

    # Active state was reverted to champion selections
    restored = load_bandit_state(active_state)
    assert restored["arms"]["popular"]["selections"] == 1
    assert restored["arms"]["long_tail"]["selections"] == 0


def test_bandit_drift_cli_check_safety(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        save_bandit_snapshot,
        snapshot_bandit_state,
        write_bandit_state,
    )

    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=3)
    base_state = snapshot_bandit_state(bandit)
    sn_dir = tmp_path / "snapshots"
    snap_path = save_bandit_snapshot(base_state, snapshot_dir=sn_dir, label="base")

    # Slight update -> safe under default thresholds
    bandit.update("popular", [1.0, 0.0, 0.0], 0.1)
    safe_state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(safe_state, tmp_path, state_name="curr_state")

    res_pass = runner.invoke(
        cli.app,
        [
            "bandit-drift",
            "--state-path",
            str(state_file),
            "--reference",
            str(snap_path),
            "--check-safety",
        ],
    )
    assert res_pass.exit_code == 0
    assert "PASSED: Drift is within safe operating thresholds." in res_pass.output

    # Severe breach -> fail with exit code 1
    res_fail = runner.invoke(
        cli.app,
        [
            "bandit-drift",
            "--state-path",
            str(state_file),
            "--reference",
            str(snap_path),
            "--check-safety",
            "--max-l2",
            "0.0001",
        ],
    )
    assert res_fail.exit_code == 1
    assert "FAILED: Drift safety guardrails violated" in res_fail.output


def test_bandit_sweep_cli_with_guardrails_and_auto_rollback(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        append_bandit_feedback_batch,
        load_bandit_state,
        save_bandit_snapshot,
        snapshot_bandit_state,
        tag_champion_snapshot,
        write_bandit_state,
    )

    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=3)
    base_state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(base_state, tmp_path, state_name="active_state")
    sn_dir = tmp_path / "snapshots"
    champ = save_bandit_snapshot(base_state, snapshot_dir=sn_dir, label="champ")
    tag_champion_snapshot(champ, snapshot_dir=sn_dir)

    journal = tmp_path / "feedback.json"
    records = [
        {"arm": "popular", "context": [1.0, 1.0, 1.0], "reward": 10.0} for _ in range(5)
    ]
    append_bandit_feedback_batch(records, journal)

    # Sweep with strict max_l2 and auto-rollback
    res = runner.invoke(
        cli.app,
        [
            "bandit-sweep",
            "--state-path",
            str(state_file),
            "--journal-path",
            str(journal),
            "--snapshot-dir",
            str(sn_dir),
            "--enable-guardrails",
            "--auto-rollback",
            "--max-l2",
            "0.01",
        ],
    )
    assert res.exit_code == 0
    assert "Warning: Drift safety guardrails violated" in res.output
    assert "Auto-rollback active: reverted state changes." in res.output

    # State file on disk was not corrupted/overwritten
    loaded = load_bandit_state(state_file)
    assert loaded["arms"]["popular"]["selections"] == 0


def test_bandit_status_json_output(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        snapshot_bandit_state,
        write_bandit_state,
    )

    runner = CliRunner()
    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=3)
    state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(state, tmp_path, state_name="status_state")

    res = runner.invoke(
        cli.app,
        [
            "bandit-status",
            "--state-path",
            str(state_file),
            "--journal-path",
            str(tmp_path / "nonexistent_feedback.json"),
            "--json",
        ],
    )
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["available"] is True
    assert "journal" in data
    assert "arms" in data["state"]


def test_bandit_observability_cli(tmp_path: Path) -> None:
    from music_recommender.bandit import (
        LinUCBContextualBandit,
        append_bandit_feedback_batch,
        save_bandit_snapshot,
        snapshot_bandit_state,
        tag_champion_snapshot,
        write_bandit_state,
    )

    runner = CliRunner()
    bandit = LinUCBContextualBandit(["popular", "balanced", "long_tail"], context_dim=3)
    state = snapshot_bandit_state(bandit)
    state_file = write_bandit_state(state, tmp_path, state_name="obs_state")
    sn_dir = tmp_path / "snapshots"
    champ = save_bandit_snapshot(state, snapshot_dir=sn_dir, label="prod_v1")
    tag_champion_snapshot(champ, snapshot_dir=sn_dir)

    journal = tmp_path / "feedback.json"
    records = [
        {"arm": "popular", "context": [1.0, 0.5, 0.2], "reward": 0.8},
        {"arm": "balanced", "context": [0.2, 1.0, 0.5], "reward": 0.4},
    ]
    append_bandit_feedback_batch(records, journal)

    # 1. Text output
    res_text = runner.invoke(
        cli.app,
        [
            "bandit-observability",
            "--state-path",
            str(state_file),
            "--journal-path",
            str(journal),
            "--snapshot-dir",
            str(sn_dir),
        ],
    )
    assert res_text.exit_code == 0
    assert "Bandit Observability Diagnostics:" in res_text.output
    assert "State: available" in res_text.output
    assert "Health: healthy" in res_text.output
    assert "Champion: " in res_text.output

    # 2. JSON output with OPE
    res_json = runner.invoke(
        cli.app,
        [
            "bandit-observability",
            "--state-path",
            str(state_file),
            "--journal-path",
            str(journal),
            "--snapshot-dir",
            str(sn_dir),
            "--include-ope",
            "--json",
        ],
    )
    assert res_json.exit_code == 0
    data = json.loads(res_json.output)
    assert data["health"]["status"] == "healthy"
    assert data["state"]["available"] is True
    assert data["journal"]["total_records"] == 2
    assert data["snapshots"]["total_count"] == 1
    assert data["snapshots"]["champion"] == champ.name
    assert data["off_policy_evaluation"] is not None
    assert "ci_95" in data["off_policy_evaluation"]["metrics"]["ips"]


def test_parse_label_option() -> None:
    assert _parse_label_option(None) == {}
    assert _parse_label_option([]) == {}
    assert _parse_label_option([""]) == {}
    assert _parse_label_option(["env=prod", "region=us-east-1"]) == {
        "env": "prod",
        "region": "us-east-1",
    }
    assert _parse_label_option(["service=music=recommender"]) == {
        "service": "music=recommender",
    }

    with pytest.raises(ValueError, match="Invalid label format"):
        _parse_label_option(["no_equal_sign"])

    with pytest.raises(ValueError, match="Invalid Prometheus label name"):
        _parse_label_option(["invalid-name=value"])

    with pytest.raises(ValueError, match="Invalid Prometheus label name"):
        _parse_label_option(["123start_with_num=value"])


def test_export_metrics_default_prometheus() -> None:
    result = runner.invoke(cli.app, ["export-metrics"])
    assert result.exit_code == 0
    assert "music_recommender_info{" in result.output
    assert "music_recommender_up" in result.output
    assert "# HELP" in result.output
    assert "# TYPE" in result.output


def test_export_metrics_json_format() -> None:
    result = runner.invoke(cli.app, ["export-metrics", "--format", "json"])
    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert "metrics" in parsed
    names = {m["name"] for m in parsed["metrics"]}
    assert "music_recommender_info" in names
    assert "music_recommender_up" in names


def test_export_metrics_custom_labels_and_timestamps() -> None:
    result = runner.invoke(
        cli.app,
        [
            "export-metrics",
            "--format",
            "json",
            "--label",
            "cluster=us-east-1a",
            "--label",
            "env=staging",
            "--include-timestamps",
        ],
    )
    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert "metrics" in parsed
    metrics_by_name = {m["name"]: m for m in parsed["metrics"]}
    assert "music_recommender_info" in metrics_by_name
    info_labels = metrics_by_name["music_recommender_info"]["samples"][0]["labels"]
    assert info_labels.get("cluster") == "us-east-1a"
    assert info_labels.get("env") == "staging"

    for metric in parsed["metrics"]:
        for sample in metric["samples"]:
            assert sample.get("timestamp_ms") is not None


def test_export_metrics_to_output_file(tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "metrics.prom"
    result = runner.invoke(
        cli.app,
        [
            "export-metrics",
            "-o",
            str(out_file),
            "-l",
            "tier=production",
        ],
    )
    assert result.exit_code == 0
    assert f"Metrics successfully exported to {out_file}" in result.output
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "music_recommender_up" in content
    assert 'tier="production"' in content


def test_export_metrics_invalid_format() -> None:
    result = runner.invoke(cli.app, ["export-metrics", "--format", "yaml"])
    assert result.exit_code == 1
    assert "Unsupported format 'yaml'" in result.output


def test_export_metrics_invalid_label() -> None:
    result = runner.invoke(cli.app, ["export-metrics", "--label", "invalid-key=val"])
    assert result.exit_code == 1
    assert "Invalid Prometheus label name" in result.output


def test_export_metrics_uninitialized_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_artifacts():
        raise RuntimeError("Artifact storage missing")

    monkeypatch.setattr(
        "music_recommender.service.RecommenderService.from_artifacts",
        _fail_artifacts,
    )
    result = runner.invoke(cli.app, ["export-metrics"])
    assert result.exit_code == 0
    assert "music_recommender_up 0" in result.output


def test_validate_dashboard_cli_default_success() -> None:
    res = runner.invoke(cli.app, ["validate-dashboard"])
    assert res.exit_code == 0
    assert "Validation PASSED" in res.output
    assert "Music Recommender System - Overview" in res.output
    assert "Panels: 23" in res.output


def test_validate_dashboard_cli_json_output() -> None:
    res = runner.invoke(cli.app, ["validate-dashboard", "--json"])
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["is_valid"] is True
    assert data["dashboard_title"] == "Music Recommender System - Overview"
    assert data["total_panels"] == 23
    assert "music_recommender_up" in data["referenced_metrics"]


def test_validate_dashboard_cli_invalid_file_fails(tmp_path: Path) -> None:
    bad_dash = tmp_path / "bad.json"
    bad_dash.write_text(
        json.dumps(
            {
                "title": "Bad Dashboard",
                "panels": [
                    {
                        "title": "P1",
                        "targets": [
                            {"expr": "music_recommender_totally_fictional_gauge"}
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    res = runner.invoke(cli.app, ["validate-dashboard", str(bad_dash)])
    assert res.exit_code == 1
    assert "Validation FAILED" in res.output
    assert "references unknown metric" in res.output


def test_maintenance_status_cli_with_artifact(tmp_path: Path) -> None:
    """maintenance-status reports worker status when artifact exists."""
    res = runner.invoke(cli.app, ["maintenance-status"])
    assert res.exit_code == 0
    assert "Bandit Maintenance Worker Status" in res.output
    assert "Running:" in res.output
    assert "Interval:" in res.output


def test_maintenance_status_cli_json_output(tmp_path: Path) -> None:
    """maintenance-status --json emits structured output."""
    res = runner.invoke(cli.app, ["maintenance-status", "--json"])
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert "is_running" in data or "Running" in str(data)


def test_trigger_fold_cli_invalid_gamma(tmp_path: Path) -> None:
    """trigger-fold rejects invalid gamma values."""
    res = runner.invoke(
        cli.app,
        [
            "trigger-fold",
            "--gamma",
            "2.0",
        ],
    )
    assert res.exit_code == 1
    assert "gamma must be in the range (0, 1]" in res.output


def test_trigger_fold_cli_with_artifact(tmp_path: Path) -> None:
    """trigger-fold executes with default artifact."""
    res = runner.invoke(cli.app, ["trigger-fold"])
    # Should succeed or fail gracefully (state may not exist)
    assert res.exit_code in (0, 1)
    if res.exit_code == 0:
        assert "Folded" in res.output
    else:
        assert "Error" in res.output or "not found" in res.output.lower()


def test_write_maintenance_heartbeat_creates_fresh_file(tmp_path: Path) -> None:
    from music_recommender.cli import _write_maintenance_heartbeat

    heartbeat = tmp_path / "nested" / "maintenance_heartbeat.json"
    before = time.time()
    _write_maintenance_heartbeat(heartbeat, worker=None)
    after = time.time()

    data = json.loads(heartbeat.read_text(encoding="utf-8"))
    assert data["running"] is True
    assert before <= data["timestamp"] <= after


class _HeartbeatMetrics:
    @staticmethod
    def to_dict() -> dict[str, int]:
        return {"sweeps_count": 3, "errors_count": 0}


class _HeartbeatWorker:
    @staticmethod
    def get_metrics() -> _HeartbeatMetrics:
        return _HeartbeatMetrics()


def test_write_maintenance_heartbeat_includes_worker_metrics(tmp_path: Path) -> None:
    from music_recommender.cli import _write_maintenance_heartbeat

    heartbeat = tmp_path / "heartbeat.json"
    _write_maintenance_heartbeat(heartbeat, worker=_HeartbeatWorker())

    data = json.loads(heartbeat.read_text(encoding="utf-8"))
    assert data["sweeps_count"] == 3
    assert data["errors_count"] == 0
    assert data["running"] is True


def test_write_maintenance_heartbeat_survives_broken_worker(tmp_path: Path) -> None:
    from music_recommender.cli import _write_maintenance_heartbeat

    heartbeat = tmp_path / "heartbeat.json"

    class BrokenWorker:
        def get_metrics(self) -> object:
            raise RuntimeError("boom")

    _write_maintenance_heartbeat(heartbeat, worker=BrokenWorker())

    data = json.loads(heartbeat.read_text(encoding="utf-8"))
    assert data["running"] is True
    assert "sweeps_count" not in data


def test_maintenance_daemon_writes_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The daemon loop beats once immediately, then sleeps until interrupted."""
    import time as time_module

    heartbeat = tmp_path / "maintenance_heartbeat.json"

    def interrupt(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(time_module, "sleep", interrupt)

    res = runner.invoke(
        cli.app,
        [
            "maintenance-daemon",
            "--heartbeat-path",
            str(heartbeat),
            "--interval",
            "60",
        ],
    )

    assert res.exit_code == 0
    assert "Maintenance daemon stopped." in res.output
    data = json.loads(heartbeat.read_text(encoding="utf-8"))
    assert data["running"] is True
    assert data["is_running"] is True


def test_check_alerts_table_format() -> None:
    res = runner.invoke(cli.app, ["check-alerts"])
    assert res.exit_code == 0
    assert "Music Recommender Alert Status" in res.output
    assert "ServiceDown" in res.output
    assert "StreamingHealthUnhealthy" in res.output


def test_check_alerts_json_format() -> None:
    res = runner.invoke(cli.app, ["check-alerts", "--format", "json"])
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["total_rules"] == 10
    assert data["service_available"] is True
    assert len(data["alerts"]) == 10


def test_check_alerts_filters_and_validation() -> None:
    res_crit = runner.invoke(
        cli.app, ["check-alerts", "--severity", "critical", "--format", "json"]
    )
    assert res_crit.exit_code == 0
    data_crit = json.loads(res_crit.output)
    assert all(a["severity"] == "critical" for a in data_crit["alerts"])

    res_firing = runner.invoke(cli.app, ["check-alerts", "--firing-only"])
    assert res_firing.exit_code == 0

    res_inv_fmt = runner.invoke(cli.app, ["check-alerts", "--format", "yaml"])
    assert res_inv_fmt.exit_code == 2

    res_inv_sev = runner.invoke(cli.app, ["check-alerts", "--severity", "emergency"])
    assert res_inv_sev.exit_code == 2


def test_check_alerts_fail_on_critical_when_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_offline() -> None:
        raise FileNotFoundError("Artifact bundle not found")

    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(raise_offline),
    )

    res = runner.invoke(cli.app, ["check-alerts", "--fail-on-critical"])
    assert res.exit_code == 1
    assert "ServiceDown" in res.output
    assert "Failing with exit code 1" in res.output


def test_test_alert_dry_run() -> None:
    res = runner.invoke(
        cli.app,
        [
            "test-alert",
            "--dry-run",
            "--alert-name",
            "CustomTestAlert",
            "--severity",
            "critical",
        ],
    )
    assert res.exit_code == 0
    assert "Dry-run mode" in res.output
    assert '"alert": "CustomTestAlert"' in res.output
    assert '"severity": "critical"' in res.output


def test_test_alert_missing_webhook_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUSIC_RECOMMENDER_ALERT_WEBHOOK_URL", raising=False)
    res = runner.invoke(cli.app, ["test-alert"])
    assert res.exit_code == 1
    assert "No webhook URL provided" in res.output


def test_test_alert_invalid_options() -> None:
    res_sev = runner.invoke(cli.app, ["test-alert", "--severity", "fatal"])
    assert res_sev.exit_code == 2

    res_stat = runner.invoke(cli.app, ["test-alert", "--status", "unknown"])
    assert res_stat.exit_code == 2


def test_test_alert_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    def mock_dispatch_success(self: Any, transitions: Any) -> int:
        return 1

    monkeypatch.setattr(
        cli.WebhookDispatcher,
        "dispatch",
        mock_dispatch_success,
    )

    res_ok = runner.invoke(
        cli.app,
        ["test-alert", "--webhook-url", "http://localhost:8000/hook"],
    )
    assert res_ok.exit_code == 0
    assert "successfully dispatched" in res_ok.output

    def mock_dispatch_failure(self: Any, transitions: Any) -> int:
        return 0

    monkeypatch.setattr(
        cli.WebhookDispatcher,
        "dispatch",
        mock_dispatch_failure,
    )

    res_fail = runner.invoke(
        cli.app,
        ["test-alert", "--webhook-url", "http://localhost:8000/hook"],
    )
    assert res_fail.exit_code == 1
    assert "Failed to dispatch" in res_fail.output


def test_alert_history_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_service = SimpleNamespace(
        get_alert_history=lambda **_: [],
    )
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(lambda: fake_service),
    )

    res = runner.invoke(cli.app, ["alert-history"])
    assert res.exit_code == 0
    assert "No matching alert events found in history." in res.output


def test_alert_history_table_and_json(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_events = [
        {
            "alertname": "HighDriftAlert",
            "status": "firing",
            "severity": "critical",
            "summary": "High drift in popularity feature",
            "channel": "alertmanager",
            "received_at": "2026-10-24T12:00:00Z",
            "metric": "drift_score",
            "value": 0.45,
            "labels": {"service": "recommender"},
        }
    ]
    fake_service = SimpleNamespace(
        get_alert_history=lambda **_: fake_events,
    )
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(lambda: fake_service),
    )

    # Test table output
    res_table = runner.invoke(cli.app, ["alert-history"])
    assert res_table.exit_code == 0
    assert "HighDriftAlert" in res_table.output
    assert "critical" in res_table.output
    assert "alertmanager" in res_table.output

    # Test json output
    res_json = runner.invoke(cli.app, ["alert-history", "--format", "json"])
    assert res_json.exit_code == 0
    import json

    parsed = json.loads(res_json.output)
    assert parsed["total"] == 1
    assert parsed["events"][0]["alertname"] == "HighDriftAlert"
    assert parsed["events"][0]["channel"] == "alertmanager"


def test_alert_history_filters_and_invalid_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called_kwargs: dict[str, Any] = {}

    def fake_get_alert_history(**kwargs: Any) -> list[dict[str, Any]]:
        called_kwargs.update(kwargs)
        return []

    fake_service = SimpleNamespace(
        get_alert_history=fake_get_alert_history,
    )
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(lambda: fake_service),
    )

    res_filt = runner.invoke(
        cli.app,
        [
            "alert-history",
            "--channel",
            "alertmanager",
            "--status",
            "firing",
            "--severity",
            "critical",
            "--limit",
            "10",
        ],
    )
    assert res_filt.exit_code == 0
    assert called_kwargs == {
        "limit": 10,
        "channel": "alertmanager",
        "status": "firing",
        "severity": "critical",
        "include_spillover": False,
    }

    res_invalid = runner.invoke(cli.app, ["alert-history", "--format", "xml"])
    assert res_invalid.exit_code == 2


def test_alert_history_service_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_service():
        raise RuntimeError("Artifacts unavailable")

    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(fail_service),
    )
    res = runner.invoke(cli.app, ["alert-history"])
    assert res.exit_code == 0
    assert "No matching alert events found in history." in res.output


def test_alert_dlq_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_service = SimpleNamespace(
        get_dead_letter_history=lambda **_: [],
    )
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(lambda: fake_service),
    )

    res = runner.invoke(cli.app, ["alert-dlq"])
    assert res.exit_code == 0
    assert "No dead-letter alert records found in DLQ." in res.output


def test_alert_dlq_table_and_json(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_records = [
        {
            "timestamp": "2026-10-29T12:00:00Z",
            "reason": "malformed_json",
            "channel": "critical",
            "error_message": "Unexpected token",
        }
    ]
    fake_service = SimpleNamespace(
        get_dead_letter_history=lambda **_: fake_records,
    )
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(lambda: fake_service),
    )

    res_table = runner.invoke(cli.app, ["alert-dlq"])
    assert res_table.exit_code == 0
    assert "malformed_json" in res_table.output
    assert "critical" in res_table.output

    res_json = runner.invoke(cli.app, ["alert-dlq", "--format", "json"])
    assert res_json.exit_code == 0
    import json

    data = json.loads(res_json.output)
    assert data["total"] == 1
    assert data["records"][0]["reason"] == "malformed_json"


def test_alert_dlq_purge(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_service = SimpleNamespace(
        purge_dead_letters=lambda: 5,
    )
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(lambda: fake_service),
    )

    res_text = runner.invoke(cli.app, ["alert-dlq", "--purge"])
    assert res_text.exit_code == 0
    assert "5 record(s) removed" in res_text.output

    res_json = runner.invoke(cli.app, ["alert-dlq", "--purge", "--format", "json"])
    assert res_json.exit_code == 0
    import json

    data = json.loads(res_json.output)
    assert data["status"] == "purged"
    assert data["purged_count"] == 5

    res_bad = runner.invoke(cli.app, ["alert-dlq", "--format", "yaml"])
    assert res_bad.exit_code == 2


def test_replay_alerts_dry_run(tmp_path: Path) -> None:
    replay_file = tmp_path / "replay.jsonl"
    replay_file.write_text(
        '{"alertname": "TestReplay1", "status": "firing"}\n'
        '{"alertname": "TestReplay2", "status": "resolved"}\n',
        encoding="utf-8",
    )

    res = runner.invoke(
        cli.app,
        ["replay-alerts", str(replay_file), "--dry-run"],
    )
    assert res.exit_code == 0
    assert "Alert Replay Sequence (DRY-RUN)" in res.output
    assert "TestReplay1" in res.output
    assert "TestReplay2" in res.output

    res_json = runner.invoke(
        cli.app,
        ["replay-alerts", str(replay_file), "--dry-run", "--format", "json"],
    )
    assert res_json.exit_code == 0
    import json

    data = json.loads(res_json.output)
    assert data["dry_run"] is True
    assert data["total_events"] == 2
    assert data["dispatched"] == 2


def test_replay_alerts_empty_and_invalid(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.json"
    empty_file.write_text("", encoding="utf-8")

    res_empty = runner.invoke(cli.app, ["replay-alerts", str(empty_file)])
    assert res_empty.exit_code == 0
    assert "No alert events found" in res_empty.output

    res_missing = runner.invoke(
        cli.app, ["replay-alerts", str(tmp_path / "absent.json")]
    )
    assert res_missing.exit_code == 2


def test_alert_history_include_spillover_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    called_kwargs: dict[str, object] = {}

    def fake_get_alert_history(**kwargs: object) -> list[dict[str, object]]:
        called_kwargs.update(kwargs)
        return []

    fake_service = SimpleNamespace(
        get_alert_history=fake_get_alert_history,
    )
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(lambda: fake_service),
    )

    res = runner.invoke(cli.app, ["alert-history", "--include-spillover"])
    assert res.exit_code == 0
    assert called_kwargs.get("include_spillover") is True


def test_export_metrics_influxdb_format(tmp_path: Path) -> None:
    # 1. Stdout output
    res_stdout = runner.invoke(cli.app, ["export-metrics", "--format", "influxdb"])
    assert res_stdout.exit_code == 0
    assert "music_recommender" in res_stdout.output
    assert "music_recommender_up=" in res_stdout.output

    # 2. File output
    out_file = tmp_path / "metrics.lp"
    res_file = runner.invoke(
        cli.app,
        ["export-metrics", "--format", "influxdb", "--output", str(out_file)],
    )
    assert res_file.exit_code == 0
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "music_recommender_up=" in content


def test_push_metrics_cli_dry_run_and_json() -> None:
    # Dry-run tabular output
    res_dry = runner.invoke(
        cli.app,
        [
            "push-metrics",
            "--endpoint-url",
            "http://collector.local/api/v2/write",
            "--protocol",
            "influxdb",
            "--header",
            "Authorization: Token secret-tok",
            "--dry-run",
        ],
    )
    assert res_dry.exit_code == 0
    assert "Telemetry Push: SUCCESS (DRY-RUN)" in res_dry.output
    assert "Samples pushed:" in res_dry.output

    # Dry-run JSON output
    res_json = runner.invoke(
        cli.app,
        [
            "push-metrics",
            "--endpoint-url",
            "http://collector.local/api/v2/write",
            "--dry-run",
            "--json",
        ],
    )
    assert res_json.exit_code == 0
    data = json.loads(res_json.output)
    assert data["success"] is True
    assert data["samples_pushed"] > 0


def test_push_metrics_cli_errors() -> None:
    # 1. Invalid header format
    res_hdr = runner.invoke(
        cli.app,
        [
            "push-metrics",
            "--endpoint-url",
            "http://collector.local",
            "--header",
            "BadHeaderNoColon",
            "--dry-run",
        ],
    )
    assert res_hdr.exit_code == 1
    assert "Invalid header format" in res_hdr.output

    # 2. Invalid URL
    res_url = runner.invoke(
        cli.app,
        [
            "push-metrics",
            "--endpoint-url",
            "ftp://invalid.scheme",
            "--dry-run",
        ],
    )
    assert res_url.exit_code == 1
    assert "Configuration error" in res_url.output


def test_alert_correlate_cli_with_input_file(tmp_path: Path) -> None:
    incident_file = tmp_path / "incident.json"
    incident_data = [
        {"alertname": "MaintenanceWorkerStopped", "status": "firing"},
        {"alertname": "StreamingQueueHighUtilization", "status": "firing"},
        {"alertname": "StreamingRecordsDropped", "status": "firing"},
    ]
    incident_file.write_text(json.dumps(incident_data), encoding="utf-8")

    # Table format
    res_table = runner.invoke(
        cli.app,
        ["alert-correlate", "--input-file", str(incident_file)],
    )
    assert res_table.exit_code == 0
    assert "Alert Root-Cause Correlation Report" in res_table.output
    assert "MaintenanceWorkerStopped" in res_table.output
    assert "StreamingQueueHighUtilization" in res_table.output
    assert "StreamingRecordsDropped" in res_table.output

    # JSON format
    res_json = runner.invoke(
        cli.app,
        ["alert-correlate", "--input-file", str(incident_file), "--format", "json"],
    )
    assert res_json.exit_code == 0
    data = json.loads(res_json.output)
    assert "MaintenanceWorkerStopped" in data["root_causes"]
    assert "StreamingRecordsDropped" in data["symptoms"]
    assert len(data["causal_chains"]) >= 1

    # Invalid format
    res_bad = runner.invoke(
        cli.app,
        ["alert-correlate", "--format", "invalid_fmt"],
    )
    assert res_bad.exit_code == 2


def test_alert_correlate_cli_service_history(monkeypatch: pytest.MonkeyPatch) -> None:
    from music_recommender.alerting import AlertSeverity, ReceivedAlertEvent

    def fake_get_alert_history(**kwargs: object) -> list[ReceivedAlertEvent]:
        return [
            ReceivedAlertEvent(
                alertname="BanditDriftViolation",
                status="firing",
                severity=AlertSeverity.WARNING,
                summary="Drift detected",
            ),
            ReceivedAlertEvent(
                alertname="BanditAutoRollback",
                status="firing",
                severity=AlertSeverity.CRITICAL,
                summary="Rollback occurred",
            ),
        ]

    fake_service = SimpleNamespace(
        get_alert_history=fake_get_alert_history,
    )
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(lambda: fake_service),
    )

    res = runner.invoke(cli.app, ["alert-correlate"])
    assert res.exit_code == 0
    assert "BanditDriftViolation" in res.output
    assert "BanditAutoRollback" in res.output


def test_rotate_alerts_cli(tmp_path: Path) -> None:
    storage_dir = tmp_path / "alerts_cli_rot"
    storage_dir.mkdir(parents=True, exist_ok=True)
    (storage_dir / "alerts_spillover.jsonl").write_text('{"a": 1}\n', encoding="utf-8")

    # Table output
    res_table = runner.invoke(
        cli.app,
        ["rotate-alerts", "--storage-dir", str(storage_dir), "--max-backups", "2"],
    )
    assert res_table.exit_code == 0
    assert "Alert Storage Rotation" in res_table.output

    # JSON output
    res_json = runner.invoke(
        cli.app,
        [
            "rotate-alerts",
            "--storage-dir",
            str(storage_dir),
            "--format",
            "json",
        ],
    )
    assert res_json.exit_code == 0
    data = json.loads(res_json.output)
    assert "spillover_rotated" in data
    assert "pruned_files" in data


def test_retry_dlq_cli(tmp_path: Path) -> None:
    from music_recommender.alerting import AlertSpilloverStorage, DeadLetterAlertRecord

    storage_dir = tmp_path / "alerts_cli_dlq"
    storage = AlertSpilloverStorage(storage_dir=storage_dir)
    storage.record_dead_letter(
        DeadLetterAlertRecord(reason="unparseable", raw_payload="bad-data")
    )

    # Dry-run
    res_dry = runner.invoke(
        cli.app,
        ["retry-dlq", "--storage-dir", str(storage_dir), "--dry-run"],
    )
    assert res_dry.exit_code == 0
    assert "Dead-Letter Queue Retry" in res_dry.output
    assert "Scanned: 1" in res_dry.output

    # JSON output
    res_json = runner.invoke(
        cli.app,
        [
            "retry-dlq",
            "--storage-dir",
            str(storage_dir),
            "--dry-run",
            "--format",
            "json",
        ],
    )
    assert res_json.exit_code == 0
    data = json.loads(res_json.output)
    assert data["dry_run"] is True
    assert data["total_scanned"] == 1


def test_archive_alerts_cli(tmp_path: Path) -> None:
    storage_dir = tmp_path / "alerts_cli_arch"
    storage_dir.mkdir(parents=True, exist_ok=True)
    (storage_dir / "alerts_spillover.jsonl").write_text(
        '{"event": "test"}\n', encoding="utf-8"
    )

    tar_out = tmp_path / "cli_backup.tar.gz"
    res_tar = runner.invoke(
        cli.app,
        ["archive-alerts", str(tar_out), "--storage-dir", str(storage_dir)],
    )
    assert res_tar.exit_code == 0
    assert "Successfully created alert archive" in res_tar.output
    assert tar_out.exists()

    zip_out = tmp_path / "cli_backup.zip"
    res_zip = runner.invoke(
        cli.app,
        [
            "archive-alerts",
            str(zip_out),
            "--storage-dir",
            str(storage_dir),
            "--format",
            "zip",
        ],
    )
    assert res_zip.exit_code == 0
    assert zip_out.exists()

    # Invalid format
    bad_out = tmp_path / "bad.rar"
    res_bad = runner.invoke(
        cli.app,
        ["archive-alerts", str(bad_out), "--format", "rar"],
    )
    assert res_bad.exit_code == 2


def test_cli_throttle_stats_command() -> None:
    runner = CliRunner()
    res = runner.invoke(cli.app, ["throttle-stats"])
    assert res.exit_code == 0
    assert "Alert Notification Throttling Metrics" in res.output

    res_json = runner.invoke(cli.app, ["throttle-stats", "--json"])
    assert res_json.exit_code == 0
    data = json.loads(res_json.output)
    assert "total_evaluated" in data
    assert "allowed_count" in data

    res_reset = runner.invoke(cli.app, ["throttle-stats", "--reset"])
    assert res_reset.exit_code == 0
    assert "reset" in res_reset.output.lower()


def test_cli_test_gateway_command(monkeypatch: pytest.MonkeyPatch) -> None:
    from music_recommender import alerting

    # Mock sender to avoid real network calls
    def mock_send(
        url: str,
        body: bytes,
        headers: dict[str, str],
        timeout: float,
        method: str = "POST",
    ) -> tuple[int, str]:
        return 202, '{"status": "success"}'

    monkeypatch.setattr(alerting, "_send_http_request", mock_send)

    runner = CliRunner()
    # Invalid gateway
    res_invalid = runner.invoke(cli.app, ["test-gateway", "unsupported_gw"])
    assert res_invalid.exit_code == 2

    # PagerDuty without routing key
    res_pd_nokey = runner.invoke(cli.app, ["test-gateway", "pagerduty"])
    assert res_pd_nokey.exit_code == 2

    # PagerDuty with routing key
    res_pd = runner.invoke(
        cli.app,
        [
            "test-gateway",
            "pagerduty",
            "--routing-key",
            "mock-routing-key",
            "--alert-name",
            "HighLatency",
            "--severity",
            "critical",
        ],
    )
    assert res_pd.exit_code == 0
    assert "Successfully dispatched test alert to pagerduty" in res_pd.output

    # Opsgenie without api key
    res_og_nokey = runner.invoke(cli.app, ["test-gateway", "opsgenie"])
    assert res_og_nokey.exit_code == 2

    # Opsgenie with api key and json output
    res_og = runner.invoke(
        cli.app,
        [
            "test-gateway",
            "opsgenie",
            "--api-key",
            "mock-api-key",
            "--json",
        ],
    )
    assert res_og.exit_code == 0
    data_og = json.loads(res_og.output)
    assert data_og["gateway"] == "opsgenie"
    assert data_og["success"] is True


def test_remediation_history_cli() -> None:
    runner = CliRunner()
    res_empty = runner.invoke(cli.app, ["remediation-history"])
    assert res_empty.exit_code == 0

    res_json = runner.invoke(cli.app, ["remediation-history", "--json"])
    assert res_json.exit_code == 0
    data = json.loads(res_json.output)
    assert isinstance(data, list)


def test_trigger_action_cli() -> None:
    runner = CliRunner()

    # Invalid JSON parameters
    res_bad_params = runner.invoke(
        cli.app, ["trigger-action", "flush_feedback_queue", "-p", "not_json"]
    )
    assert res_bad_params.exit_code == 1

    # Dry run
    res_dry = runner.invoke(
        cli.app,
        ["trigger-action", "flush_feedback_queue", "--dry-run", "--json"],
    )
    assert res_dry.exit_code == 0
    data_dry = json.loads(res_dry.output)
    assert data_dry["status"] == "dry_run"
    assert data_dry["action_type"] == "flush_feedback_queue"

    # Executed
    res_exec = runner.invoke(
        cli.app,
        [
            "trigger-action",
            "trip_circuit_breaker",
            "-r",
            "test-rule",
            "-p",
            '{"channel": "webhook", "reason": "cli test"}',
            "--json",
        ],
    )
    assert res_exec.exit_code == 0
    data_exec = json.loads(res_exec.output)
    assert data_exec["status"] == "executed"
    assert data_exec["rule_name"] == "test-rule"


def test_circuit_stats_cli() -> None:
    runner = CliRunner()

    # Reset circuit breakers
    res_reset = runner.invoke(cli.app, ["circuit-stats", "--reset", "--json"])
    assert res_reset.exit_code == 0
    assert "ok" in res_reset.output

    # Inspect stats
    res_stats = runner.invoke(cli.app, ["circuit-stats", "--json"])
    assert res_stats.exit_code == 0
    stats = json.loads(res_stats.output)
    assert isinstance(stats, dict)

    # Human-readable format
    res_human = runner.invoke(cli.app, ["circuit-stats"])
    assert res_human.exit_code == 0


def test_silence_alert_cli() -> None:
    runner = CliRunner()

    # Create silence with JSON output
    res_create = runner.invoke(
        cli.app,
        [
            "silence-alert",
            "HighLatency",
            "--duration",
            "1800",
            "--severity",
            "warning",
            "--author",
            "cli-tester",
            "--comment",
            "deploying patch",
            "--json",
        ],
    )
    assert res_create.exit_code == 0
    data = json.loads(res_create.output)
    silence_id = data["silence_id"]
    assert data["author"] == "cli-tester"
    assert len(data["matchers"]) == 2

    # Human-readable list
    res_list_human = runner.invoke(cli.app, ["list-silences"])
    assert res_list_human.exit_code == 0
    assert silence_id in res_list_human.output

    # JSON list
    res_list_json = runner.invoke(cli.app, ["list-silences", "--json"])
    assert res_list_json.exit_code == 0
    silences = json.loads(res_list_json.output)
    assert any(s["silence_id"] == silence_id for s in silences)

    # Expire silence
    res_expire = runner.invoke(cli.app, ["expire-silence", silence_id, "--json"])
    assert res_expire.exit_code == 0
    assert json.loads(res_expire.output)["removed"] is True

    # Expire nonexistent fails
    res_expire_bad = runner.invoke(cli.app, ["expire-silence", "nonexistent"])
    assert res_expire_bad.exit_code != 0

    p = Path("data/alerts/silences.json")
    if p.exists():
        with suppress(OSError):
            p.unlink()


def test_maintenance_window_cli() -> None:
    runner = CliRunner()

    # Schedule maintenance with JSON output
    res_sched = runner.invoke(
        cli.app,
        [
            "schedule-maintenance",
            "--name",
            "Cluster Upgrade",
            "--duration",
            "3600",
            "--rules",
            "HighLatency,HighErrors",
            "--author",
            "sre-cli",
            "--description",
            "upgrading node pool",
            "--json",
        ],
    )
    assert res_sched.exit_code == 0
    data = json.loads(res_sched.output)
    window_id = data["window_id"]
    assert data["name"] == "Cluster Upgrade"
    assert data["suppress_all"] is False
    assert len(data["affected_rules"]) == 2

    # Human readable list
    res_list_human = runner.invoke(cli.app, ["list-maintenance"])
    assert res_list_human.exit_code == 0
    assert window_id in res_list_human.output

    # JSON list
    res_list_json = runner.invoke(cli.app, ["list-maintenance", "--json"])
    assert res_list_json.exit_code == 0
    windows = json.loads(res_list_json.output)
    assert any(w["window_id"] == window_id for w in windows)

    # Clean up test maintenance window
    p = Path("data/alerts/silences.json")
    if p.exists():
        with suppress(OSError):
            p.unlink()


def test_alert_analytics_and_incident_history_cli(tmp_path: Path) -> None:
    from music_recommender.alerting import (
        AlertIncidentTracker,
        AlertRule,
        AlertSeverity,
        AlertTransition,
    )

    runner = CliRunner()
    incident_file = Path("data/alerts/incidents.json")
    incident_file.parent.mkdir(parents=True, exist_ok=True)

    # 1. Populate incident data in default tracker storage
    tracker = AlertIncidentTracker(storage_dir=Path("data/alerts"))
    tracker.clear()
    rule = AlertRule(
        name="LatencySpike",
        metric="http_latency",
        comparator=">",
        threshold=0.5,
        severity=AlertSeverity.CRITICAL,
        summary="High Latency",
    )
    t_fire = AlertTransition(rule, "firing", 1.2, "2026-11-12T10:00:00Z")
    t_res = AlertTransition(rule, "resolved", 0.3, "2026-11-12T10:01:00Z")
    tracker.record_transition(t_fire, now=100.0)
    tracker.record_transition(t_res, now=160.0)

    # 2. Test alert-analytics --json
    res_analytics_json = runner.invoke(
        cli.app, ["alert-analytics", "--window", "3600", "--json"]
    )
    assert res_analytics_json.exit_code == 0
    data = json.loads(res_analytics_json.output)
    assert data["total_incidents"] == 1
    assert data["resolved_incidents"] == 1
    assert "LatencySpike" in data["rules"]

    # 3. Test alert-analytics human-readable
    res_analytics_human = runner.invoke(
        cli.app, ["alert-analytics", "--slo-target", "99.0"]
    )
    assert res_analytics_human.exit_code == 0
    assert "Alert Incident Analytics" in res_analytics_human.output
    assert "LatencySpike" in res_analytics_human.output

    # 4. Test incident-history --json
    res_history_json = runner.invoke(
        cli.app, ["incident-history", "--limit", "10", "--json"]
    )
    assert res_history_json.exit_code == 0
    incidents = json.loads(res_history_json.output)
    assert len(incidents) == 1
    assert incidents[0]["rule_name"] == "LatencySpike"

    # 5. Test incident-history human-readable
    res_history_human = runner.invoke(cli.app, ["incident-history"])
    assert res_history_human.exit_code == 0
    assert "Alert Incident Lifecycle History" in res_history_human.output
    assert "LatencySpike" in res_history_human.output

    # 6. Test incident-history --active-only
    res_active = runner.invoke(cli.app, ["incident-history", "--active-only"])
    assert res_active.exit_code == 0

    # Cleanup
    tracker.clear()


def test_list_traces_and_trace_inspect_cli() -> None:
    from typer.testing import CliRunner

    from music_recommender.tracing import (
        SpanKind,
        SpanStatus,
        get_global_tracer,
    )

    runner = CliRunner()
    tracer = get_global_tracer()
    tracer.clear()

    # Empty state
    res_empty = runner.invoke(cli.app, ["list-traces"])
    assert res_empty.exit_code == 0
    assert "No spans recorded" in res_empty.output

    # Inject spans into tracer
    with tracer.span(
        "cli.root_op",
        attributes={"user": "admin"},
        kind=SpanKind.SERVER,
    ) as s1:
        trace_id = s1.trace_id
        with tracer.span(
            "cli.child_op",
            attributes={"step": 2},
            kind=SpanKind.INTERNAL,
        ) as s2:
            s2.finish(status=SpanStatus.ERROR, message="database timeout")

    # 1. Test list-traces --json
    res_list_json = runner.invoke(cli.app, ["list-traces", "--json"])
    assert res_list_json.exit_code == 0
    spans_data = json.loads(res_list_json.output)
    assert len(spans_data) == 2
    assert any(s["name"] == "cli.root_op" for s in spans_data)
    assert any(s["name"] == "cli.child_op" for s in spans_data)

    # 2. Test list-traces human-readable
    res_list_human = runner.invoke(cli.app, ["list-traces", "--limit", "10"])
    assert res_list_human.exit_code == 0
    assert "Distributed Trace Spans" in res_list_human.output
    assert "cli.root_op" in res_list_human.output

    # 3. Test trace-inspect human-readable
    res_inspect_human = runner.invoke(cli.app, ["trace-inspect", trace_id])
    assert res_inspect_human.exit_code == 0
    assert f"Distributed Trace Timeline: {trace_id}" in res_inspect_human.output
    assert "cli.root_op" in res_inspect_human.output
    assert "cli.child_op" in res_inspect_human.output

    # 4. Test trace-inspect --json
    res_inspect_json = runner.invoke(cli.app, ["trace-inspect", trace_id, "--json"])
    assert res_inspect_json.exit_code == 0
    trace_spans = json.loads(res_inspect_json.output)
    assert len(trace_spans) == 2

    # 5. Test trace-inspect --otlp
    res_inspect_otlp = runner.invoke(cli.app, ["trace-inspect", trace_id, "--otlp"])
    assert res_inspect_otlp.exit_code == 0
    otlp_payload = json.loads(res_inspect_otlp.output)
    assert "resourceSpans" in otlp_payload

    # 6. Test trace-inspect non-existent trace
    res_inspect_missing = runner.invoke(
        cli.app, ["trace-inspect", "00000000000000000000000000000000"]
    )
    assert res_inspect_missing.exit_code == 1
    assert "not found" in res_inspect_missing.output

    # Cleanup
    tracer.clear()


def test_ratelimit_and_tenant_quota_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.ratelimit import RateLimiterEngine, set_global_rate_limiter

    engine = RateLimiterEngine(enabled=True)
    set_global_rate_limiter(engine)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()
    engine.check_and_consume("cli-tenant")
    engine.block_tenant("cli-tenant", duration_seconds=60.0, reason="cli_test")

    # 1. ratelimit-stats --json and human-readable
    res_stats_json = runner.invoke(cli.app, ["ratelimit-stats", "--json"])
    assert res_stats_json.exit_code == 0
    stats = json.loads(res_stats_json.output)
    assert stats["requests_allowed_total"] == 1
    assert stats["blocked_tenants"] == 1

    res_stats_human = runner.invoke(cli.app, ["ratelimit-stats"])
    assert res_stats_human.exit_code == 0
    assert "Distributed Rate Limiter Stats" in res_stats_human.output
    assert "cli-tenant" in res_stats_human.output

    # 2. tenant-quota --set-tier --unblock --json
    res_update = runner.invoke(
        cli.app,
        ["tenant-quota", "cli-tenant", "--set-tier", "pro", "--unblock", "--json"],
    )
    assert res_update.exit_code == 0
    quota = json.loads(res_update.output)
    assert quota["tier"] == "pro"
    assert quota["blocked"] is False

    # 3. tenant-quota human-readable
    res_human = runner.invoke(cli.app, ["tenant-quota", "cli-tenant"])
    assert res_human.exit_code == 0
    assert "Tenant Quota: cli-tenant" in res_human.output

    # 4. Invalid tier returns exit code 1
    res_bad = runner.invoke(
        cli.app, ["tenant-quota", "cli-tenant", "--set-tier", "invalid"]
    )
    assert res_bad.exit_code == 1


def test_canary_status_and_configure_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.canary import ShadowCanaryRouter, set_global_canary_router

    router = ShadowCanaryRouter()
    set_global_canary_router(router)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. Configure canary & shadow via CLI
    res_cfg = runner.invoke(
        cli.app,
        [
            "canary-configure",
            "--weight",
            "0.25",
            "--shadow",
            "--shadow-rate",
            "0.5",
            "--candidate-version",
            "v2-cli",
            "--evaluate",
            "--json",
        ],
    )
    assert res_cfg.exit_code == 0
    cfg_payload = json.loads(res_cfg.output)
    assert cfg_payload["policy"]["canary_weight"] == 0.25
    assert cfg_payload["policy"]["candidate_version"] == "v2-cli"
    assert cfg_payload["evaluation"]["status"] == "insufficient_data"

    # 2. canary-status human & --json
    res_status = runner.invoke(cli.app, ["canary-status"])
    assert res_status.exit_code == 0
    assert "Shadow & Canary Deployment Status" in res_status.output

    res_status_json = runner.invoke(cli.app, ["canary-status", "--json"])
    assert res_status_json.exit_code == 0
    assert json.loads(res_status_json.output)["policy"]["canary_weight"] == 0.25

    # 3. Rollback & mutual exclusion check
    res_rb = runner.invoke(cli.app, ["canary-configure", "--rollback"])
    assert res_rb.exit_code == 0
    assert "rolled_back" in res_rb.output

    res_conflict = runner.invoke(
        cli.app, ["canary-configure", "--rollback", "--promote"]
    )
    assert res_conflict.exit_code == 1


def test_drift_status_and_evaluate_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.feature_drift import (
        DriftMonitorConfig,
        FeatureDriftMonitor,
        set_global_drift_monitor,
    )

    monitor = FeatureDriftMonitor(config=DriftMonitorConfig(min_samples=5))
    monitor.register_baseline("log_plays", [1.0, 2.0, 3.0, 4.0, 5.0], bins=5)
    monitor.record_observations("log_plays", [25.0] * 10)
    set_global_drift_monitor(monitor)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. drift-status human & --json
    res_status = runner.invoke(cli.app, ["drift-status"])
    assert res_status.exit_code == 0
    assert "Feature Drift & Embedding Status" in res_status.output

    res_status_json = runner.invoke(cli.app, ["drift-status", "--json"])
    assert res_status_json.exit_code == 0
    assert json.loads(res_status_json.output)["baseline_count"] == 1

    # 2. drift-evaluate --json & human
    res_eval_json = runner.invoke(cli.app, ["drift-evaluate", "--json"])
    assert res_eval_json.exit_code == 0
    assert json.loads(res_eval_json.output)["decision"]["should_retrain"] is True

    res_eval = runner.invoke(cli.app, ["drift-evaluate"])
    assert res_eval.exit_code == 0
    assert "Feature Drift Evaluation" in res_eval.output

    # 3. Acknowledge retrain
    res_ack = runner.invoke(
        cli.app, ["drift-evaluate", "--acknowledge-retrain", "--json"]
    )
    assert res_ack.exit_code == 0
    assert json.loads(res_ack.output)["acknowledged"] is True


def test_replication_status_and_sync_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.replication import (
        MultiRegionReplicator,
        set_global_replicator,
    )

    rep = MultiRegionReplicator()
    rep.register_region("us-east-1", "https://us-east.example.com")
    rep.register_region("eu-west-1", "https://eu-west.example.com")
    set_global_replicator(rep)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. Publish and sync all via CLI
    res_sync = runner.invoke(
        cli.app,
        ["replication-sync", "--publish-version", "v3.1.0", "--json"],
    )
    assert res_sync.exit_code == 0
    sync_data = json.loads(res_sync.output)
    assert sync_data["model_version"] == "v3.1.0"
    assert len(sync_data["synced_regions"]) == 2

    # 2. replication-status human & --json
    res_status = runner.invoke(cli.app, ["replication-status"])
    assert res_status.exit_code == 0
    assert "Multi-Region Replication Status" in res_status.output
    assert "us-east-1" in res_status.output

    res_status_json = runner.invoke(cli.app, ["replication-status", "--json"])
    assert res_status_json.exit_code == 0
    assert json.loads(res_status_json.output)["regions_synced"] == 2

    # 3. Unknown region fails with exit code 1
    res_bad = runner.invoke(cli.app, ["replication-sync", "--region", "unknown-region"])
    assert res_bad.exit_code == 1


def test_explain_graph_and_user_preferences_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from music_recommender.explainability import (
        ExplainabilityEngine,
        set_global_explainability_engine,
    )

    engine = ExplainabilityEngine()
    set_global_explainability_engine(engine)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. Update preferences via CLI
    res_pref = runner.invoke(
        cli.app,
        [
            "user-preferences",
            "u_cli",
            "--boost-genre",
            "jazz:0.5",
            "--mute-genre",
            "metal",
            "--block-artist",
            "a_9",
            "--json",
        ],
    )
    assert res_pref.exit_code == 0
    pref_data = json.loads(res_pref.output)
    assert pref_data["boosted_genres"] == {"jazz": 0.5}
    assert pref_data["muted_genres"] == ["metal"]
    assert pref_data["blocked_artists"] == ["a_9"]

    # 2. Human-readable user-preferences & clear
    res_human = runner.invoke(cli.app, ["user-preferences", "u_cli"])
    assert res_human.exit_code == 0
    assert "User Preferences: u_cli" in res_human.output

    # 3. explain-graph --json & human
    res_graph_json = runner.invoke(cli.app, ["explain-graph", "u_cli", "--json"])
    assert res_graph_json.exit_code == 0
    assert json.loads(res_graph_json.output)["user_id"] == "u_cli"

    res_graph = runner.invoke(cli.app, ["explain-graph", "u_cli"])
    assert res_graph.exit_code == 0
    assert "Explanation Graph: u_cli" in res_graph.output

    # 4. Clear preferences
    res_clear = runner.invoke(
        cli.app, ["user-preferences", "u_cli", "--clear", "--json"]
    )
    assert res_clear.exit_code == 0
    assert json.loads(res_clear.output)["boosted_genres"] == {}


def test_privacy_status_and_consent_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.privacy import (
        FederatedPrivacyManager,
        set_global_privacy_manager,
    )

    mgr = FederatedPrivacyManager()
    set_global_privacy_manager(mgr)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. Grant consent via CLI
    res_grant = runner.invoke(
        cli.app,
        [
            "privacy-consent",
            "u_priv_cli",
            "--grant",
            "personalization,federated_updates",
            "--json",
        ],
    )
    assert res_grant.exit_code == 0
    payload = json.loads(res_grant.output)
    assert payload["consent"]["granted_scopes"] == [
        "federated_updates",
        "personalization",
    ]

    # 2. privacy-status human & --json
    res_status = runner.invoke(cli.app, ["privacy-status"])
    assert res_status.exit_code == 0
    assert "Federated Privacy & DP Budget Status" in res_status.output

    res_status_json = runner.invoke(cli.app, ["privacy-status", "--json"])
    assert res_status_json.exit_code == 0
    assert json.loads(res_status_json.output)["consent_records_count"] == 1

    # 3. Revoke & conflict check
    res_rev = runner.invoke(cli.app, ["privacy-consent", "u_priv_cli", "--revoke"])
    assert res_rev.exit_code == 0
    assert "User Privacy: u_priv_cli" in res_rev.output

    res_conflict = runner.invoke(
        cli.app,
        ["privacy-consent", "u_priv_cli", "--grant", "analytics", "--revoke"],
    )
    assert res_conflict.exit_code == 1


def test_postmortem_and_sla_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.postmortem import (
        PostmortemEngine,
        set_global_postmortem_engine,
    )

    engine = PostmortemEngine()
    set_global_postmortem_engine(engine)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. Generate postmortem in JSON and Markdown modes
    res_json = runner.invoke(
        cli.app,
        [
            "postmortem-generate",
            "inc-cli-01",
            "--title",
            "CLI Latency Incident",
            "--severity",
            "sev2",
            "--duration",
            "15",
            "--symptoms",
            "latency,p99",
            "--json",
        ],
    )
    assert res_json.exit_code == 0
    payload = json.loads(res_json.output)
    assert payload["incident_id"] == "inc-cli-01"
    assert "rb-latency-spike" in payload["matched_runbook_ids"]

    res_md = runner.invoke(
        cli.app,
        [
            "postmortem-generate",
            "inc-cli-02",
            "--title",
            "Drift Alert",
            "--severity",
            "sev3",
            "--duration",
            "5",
            "--symptoms",
            "drift,stale",
        ],
    )
    assert res_md.exit_code == 0
    assert "# Incident Postmortem: Drift Alert (inc-cli-02)" in res_md.output

    # 2. Invalid severity returns exit code 1
    res_bad = runner.invoke(
        cli.app,
        ["postmortem-generate", "inc-bad", "--severity", "invalid"],
    )
    assert res_bad.exit_code == 1

    # 3. sla-report text & --json
    res_sla = runner.invoke(cli.app, ["sla-report"])
    assert res_sla.exit_code == 0
    assert "Rolling SLA Compliance Report" in res_sla.output

    res_sla_json = runner.invoke(cli.app, ["sla-report", "--json"])
    assert res_sla_json.exit_code == 0
    sla_data = json.loads(res_sla_json.output)
    assert sla_data["total_downtime_minutes"] == pytest.approx(20.0)
    assert sla_data["incident_count"] == 2


def test_onboarding_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.cold_start_transfer import (
        AnchorArtist,
        ColdStartTransferEngine,
        set_global_transfer_engine,
    )

    engine = ColdStartTransferEngine(default_embedding_dim=4)
    engine.register_anchor(
        AnchorArtist(
            artist_id="anchor_cli_1",
            artist_name="Indie Hero",
            embedding=(0.0, 1.0, 0.0, 0.0),
            genres=("indie", "rock"),
            mood_tags=("chill",),
            country="UK",
        )
    )
    set_global_transfer_engine(engine)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. Onboard artist in JSON and text modes
    res_json = runner.invoke(
        cli.app,
        [
            "onboard-artist",
            "ext_cli_1",
            "--name",
            "Bristol Echo",
            "--platform",
            "bandcamp",
            "--genres",
            "indie,rock",
            "--moods",
            "chill",
            "--country",
            "UK",
            "--popularity",
            "0.5",
            "--json",
        ],
    )
    assert res_json.exit_code == 0
    payload = json.loads(res_json.output)
    assert payload["status"] == "active"
    assert payload["nearest_anchors"][0]["anchor_artist_id"] == "anchor_cli_1"

    res_text = runner.invoke(
        cli.app,
        ["onboard-artist", "ext_cli_2", "--name", "Echo Two", "--genres", "indie"],
    )
    assert res_text.exit_code == 0
    assert "Onboarded Artist: Echo Two (ext_cli_2)" in res_text.output

    # 2. Invalid popularity returns exit code 1
    res_bad = runner.invoke(
        cli.app,
        ["onboard-artist", "ext_bad", "--popularity", "2.0"],
    )
    assert res_bad.exit_code == 1

    # 3. onboarding-status text & --json
    res_status = runner.invoke(cli.app, ["onboarding-status"])
    assert res_status.exit_code == 0
    assert "Cold-Start Metadata Transfer Status" in res_status.output

    res_status_json = runner.invoke(cli.app, ["onboarding-status", "--json"])
    assert res_status_json.exit_code == 0
    data = json.loads(res_status_json.output)
    assert data["onboarded_count"] == 2
    assert data["anchors_registered"] == 1


def test_trajectory_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.mood_trajectory import (
        MoodTrajectoryEngine,
        set_global_trajectory_engine,
    )

    engine = MoodTrajectoryEngine()
    set_global_trajectory_engine(engine)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. Sequence playlist in JSON and text modes
    res_json = runner.invoke(
        cli.app,
        ["trajectory-sequence", "sess-cli-1", "--arc", "cool_down", "--json"],
    )
    assert res_json.exit_code == 0
    payload = json.loads(res_json.output)
    assert payload["arc"] == "cool_down"
    assert payload["items"][0]["item_id"] == "sample_3"

    res_text = runner.invoke(
        cli.app,
        ["trajectory-sequence", "sess-cli-2", "--arc", "warm_up"],
    )
    assert res_text.exit_code == 0
    assert "Sequenced Playlist: sess-cli-2 (warm_up)" in res_text.output

    # 2. Invalid arc returns exit code 1
    res_bad = runner.invoke(
        cli.app,
        ["trajectory-sequence", "sess-bad", "--arc", "invalid_arc"],
    )
    assert res_bad.exit_code == 1

    # 3. trajectory-status text & --json
    res_status = runner.invoke(cli.app, ["trajectory-status"])
    assert res_status.exit_code == 0
    assert "Real-Time Mood Trajectory Status" in res_status.output

    res_status_json = runner.invoke(cli.app, ["trajectory-status", "--json"])
    assert res_status_json.exit_code == 0
    status = json.loads(res_status_json.output)
    assert status["active_sessions"] == 2
    assert status["playlists_sequenced_total"] == 2


def test_cost_and_capacity_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.cost_attribution import (
        CostAttributionEngine,
        set_global_cost_engine,
    )

    engine = CostAttributionEngine()
    engine.record_usage("tenant_cli", requests=50000, training_minutes=4.0)
    set_global_cost_engine(engine)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. cost-status text & --json
    res_status = runner.invoke(cli.app, ["cost-status"])
    assert res_status.exit_code == 0
    assert "Multi-Tenant Cost Attribution Status" in res_status.output

    res_status_json = runner.invoke(cli.app, ["cost-status", "--json"])
    assert res_status_json.exit_code == 0
    status = json.loads(res_status_json.output)
    assert status["tenants_tracked"] == 1
    assert status["total_requests"] == 50000

    # 2. capacity-forecast text, --json, and invalid samples
    res_fc_json = runner.invoke(
        cli.app,
        [
            "capacity-forecast",
            "--samples",
            "100000,120000,140000",
            "--horizon-days",
            "30",
            "--current-replicas",
            "2",
            "--json",
        ],
    )
    assert res_fc_json.exit_code == 0
    fc_data = json.loads(res_fc_json.output)
    assert fc_data["projected_daily_requests"] == pytest.approx(740000.0)

    res_fc_text = runner.invoke(
        cli.app, ["capacity-forecast", "--samples", "50000,60000"]
    )
    assert res_fc_text.exit_code == 0
    assert "Capacity Forecast (30d Horizon)" in res_fc_text.output

    res_bad = runner.invoke(cli.app, ["capacity-forecast", "--samples", "not_a_number"])
    assert res_bad.exit_code == 1


def test_fairness_and_model_card_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.model_card import (
        ModelCardFairnessEngine,
        set_global_model_card_engine,
    )

    engine = ModelCardFairnessEngine()
    set_global_model_card_engine(engine)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. fairness-audit text & --json
    res_audit_text = runner.invoke(cli.app, ["fairness-audit"])
    assert res_audit_text.exit_code == 0
    assert "Bias & Fairness Audit Report" in res_audit_text.output

    res_audit_json = runner.invoke(cli.app, ["fairness-audit", "--json"])
    assert res_audit_json.exit_code == 0
    audit_data = json.loads(res_audit_json.output)
    assert audit_data["status"] == "compliant"

    # 2. model-card Markdown & --json
    res_md = runner.invoke(
        cli.app, ["model-card", "--model-name", "cli-als", "--model-version", "0.53.0"]
    )
    assert res_md.exit_code == 0
    assert "# Model Card: cli-als (v0.53.0)" in res_md.output

    res_card_json = runner.invoke(
        cli.app,
        [
            "model-card",
            "--model-name",
            "cli-als",
            "--model-version",
            "0.53.0",
            "--json",
        ],
    )
    assert res_card_json.exit_code == 0
    card_data = json.loads(res_card_json.output)
    assert card_data["model_version"] == "0.53.0"


def test_vector_index_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.multimodal_index import (
        MultiModalItem,
        MultiModalVectorIndex,
        set_global_vector_index,
    )

    idx = MultiModalVectorIndex(num_planes=4, seed=5)
    idx.upsert_item(MultiModalItem("c1", "Track 1", (1.0, 0.0), (1.0, 0.0)))
    idx.upsert_item(MultiModalItem("c2", "Track 2", (0.8, 0.2), (0.9, 0.1)))
    idx.upsert_item(MultiModalItem("c3", "Track 3", (0.0, 1.0), (0.0, 1.0)))
    set_global_vector_index(idx)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. vector-index-benchmark text & --json
    res_bench_json = runner.invoke(
        cli.app,
        ["vector-index-benchmark", "--top-k", "2", "--max-queries", "3", "--json"],
    )
    assert res_bench_json.exit_code == 0
    bench = json.loads(res_bench_json.output)
    assert bench["num_queries"] == 3
    assert bench["recall_at_k"] > 0.0

    res_bench_text = runner.invoke(cli.app, ["vector-index-benchmark", "--top-k", "2"])
    assert res_bench_text.exit_code == 0
    assert "Hybrid ANN Recall@2 Benchmark" in res_bench_text.output

    # 2. vector-index-status text & --json
    res_status = runner.invoke(cli.app, ["vector-index-status"])
    assert res_status.exit_code == 0
    assert "Multi-Modal Vector Index & ANN Status" in res_status.output

    res_status_json = runner.invoke(cli.app, ["vector-index-status", "--json"])
    assert res_status_json.exit_code == 0
    assert json.loads(res_status_json.output)["items_indexed"] == 3


def test_chaos_rollback_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from music_recommender.canary import DeploymentMode, get_global_canary_router
    from music_recommender.chaos_rollback import reset_chaos_controller

    reset_chaos_controller()
    router = get_global_canary_router()
    router.update_policy(canary_weight=0.3, mode=DeploymentMode.CANARY)
    monkeypatch.setattr(
        cli.RecommenderService,
        "from_artifacts",
        staticmethod(
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    runner = CliRunner()

    # 1. chaos-simulate text & --json
    res_sim_json = runner.invoke(
        cli.app,
        [
            "chaos-simulate",
            "--fault-type",
            "latency_spike",
            "--probability",
            "1.0",
            "--latency-ms",
            "450.0",
            "--blast-radius-pct",
            "100.0",
            "--sample-size",
            "50",
            "--json",
        ],
    )
    assert res_sim_json.exit_code == 0
    sim = json.loads(res_sim_json.output)
    assert sim["guardrail_breached"] is True
    assert sim["recommended_rollback"] is True

    res_sim_text = runner.invoke(cli.app, ["chaos-simulate", "--sample-size", "20"])
    assert res_sim_text.exit_code == 0
    assert "Chaos Blast-Radius Simulation" in res_sim_text.output

    # 2. chaos-rollback dry-run & real execution
    res_dry = runner.invoke(
        cli.app,
        [
            "chaos-rollback",
            "--playbook-id",
            "default-latency-rollback",
            "--reason",
            "drill",
            "--dry-run",
            "--json",
        ],
    )
    assert res_dry.exit_code == 0
    assert json.loads(res_dry.output)["status"] == "dry_run"

    res_rb = runner.invoke(
        cli.app,
        [
            "chaos-rollback",
            "--playbook-id",
            "default-latency-rollback",
            "--reason",
            "cli latency breach",
        ],
    )
    assert res_rb.exit_code == 0
    assert "Canary Rollback Playbook Execution" in res_rb.output
    assert router.policy.mode == DeploymentMode.ROLLED_BACK

    # 3. chaos-status text & --json
    res_status = runner.invoke(cli.app, ["chaos-status"])
    assert res_status.exit_code == 0
    assert "Chaos Fault-Injection & Rollback Status" in res_status.output

    res_status_json = runner.invoke(cli.app, ["chaos-status", "--json"])
    assert res_status_json.exit_code == 0
    assert json.loads(res_status_json.output)["rollbacks_executed_total"] == 1


def test_cli_graph_community_and_playlist_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from music_recommender.graph_community import (
        get_graph_community_engine,
        reset_graph_community_engine,
    )

    reset_graph_community_engine()
    engine = get_graph_community_engine()
    engine.record_interaction("u1", "a1", 8.0, "Alpha")
    engine.record_interaction("u1", "a2", 4.0, "Beta")
    engine.record_interaction("u2", "a1", 7.0, "Alpha")
    engine.record_interaction("u2", "a3", 5.0, "Gamma")

    monkeypatch.setattr(
        cli,
        "_get_graph_engine_or_service",
        lambda: (None, engine),
    )

    # 1. graph-communities text & --json
    res_comms_json = runner.invoke(cli.app, ["graph-communities", "--json"])
    assert res_comms_json.exit_code == 0
    assert json.loads(res_comms_json.output)["count"] >= 1

    res_comms_text = runner.invoke(cli.app, ["graph-communities"])
    assert res_comms_text.exit_code == 0
    assert "Listening Graph Communities" in res_comms_text.output

    # 2. co-author-playlist text, --json, and error path
    res_pl_json = runner.invoke(
        cli.app,
        [
            "co-author-playlist",
            "--users",
            "u1,u2",
            "--title",
            "CLI Collab",
            "--strategy",
            "borda",
            "--top-k",
            "3",
            "--json",
        ],
    )
    assert res_pl_json.exit_code == 0
    pl = json.loads(res_pl_json.output)
    assert pl["title"] == "CLI Collab"
    assert pl["entry_count"] == 3

    res_pl_text = runner.invoke(
        cli.app,
        ["co-author-playlist", "--users", "u1,u2", "--strategy", "least_misery"],
    )
    assert res_pl_text.exit_code == 0
    assert "Collaborative Playlist:" in res_pl_text.output

    res_pl_err = runner.invoke(
        cli.app,
        ["co-author-playlist", "--users", "u1,ghost"],
    )
    assert res_pl_err.exit_code == 1

    # 3. graph-status text & --json
    res_status_text = runner.invoke(cli.app, ["graph-status"])
    assert res_status_text.exit_code == 0
    assert "Listening Graph & Collaborative Playlist Status" in res_status_text.output

    res_status_json = runner.invoke(cli.app, ["graph-status", "--json"])
    assert res_status_json.exit_code == 0
    assert json.loads(res_status_json.output)["playlists_generated"] == 2
    reset_graph_community_engine()
