"""Command line interface for the music recommender."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import numpy as np
import typer

from music_recommender import __version__
from music_recommender.alerting import (
    AlertCorrelationGraph,
    AlertEvaluator,
    AlertIncidentTracker,
    AlertNotificationThrottler,
    AlertReplayEngine,
    AlertRule,
    AlertSeverity,
    AlertSilenceRule,
    AlertSilencingEngine,
    AlertSpilloverStorage,
    AlertTransition,
    DLQRetryPolicy,
    IncidentRemediationRunner,
    MaintenanceWindow,
    OpsgenieGateway,
    PagerDutyGateway,
    SilenceMatcher,
    WebhookDispatcher,
)
from music_recommender.bandit import (
    DEFAULT_COLD_START_ARMS,
    BaseContextualBandit,
    DriftSafetyThresholds,
    EpsilonGreedyContextualBandit,
    LinUCBContextualBandit,
    ThompsonSamplingContextualBandit,
    append_bandit_feedback,
    compare_bandit_simulation_policies,
    compute_bandit_drift,
    compute_off_policy_evaluation,
    derive_cold_start_policy,
    evaluate_drift_safety,
    feedback_from_report,
    fold_bandit_state,
    get_champion_snapshot,
    list_bandit_snapshots,
    load_bandit_feedback,
    load_bandit_report,
    load_bandit_snapshot,
    load_bandit_state,
    load_cold_start_policy,
    pending_feedback_count,
    prune_bandit_snapshots,
    resolve_context_features,
    restore_bandit_snapshot,
    rollback_bandit_state,
    save_bandit_context_features,
    save_bandit_snapshot,
    simulate_cold_start_exploration,
    snapshot_bandit_state,
    summarize_bandit_lifecycle,
    sweep_bandit_journal,
    tag_champion_snapshot,
    validate_state_context_features,
    write_bandit_comparison_report,
    write_bandit_report,
    write_bandit_state,
    write_cold_start_policy,
    write_ope_report,
)
from music_recommender.config import (
    ALERT_WEBHOOK_URL_ENV_VAR,
    ARTIFACT_BUNDLE_PATH,
    BANDIT_CONTEXT_FEATURES_PATH,
    BANDIT_FEEDBACK_PATH,
    BANDIT_SNAPSHOTS_DIR,
    BANDIT_STATE_PATH,
    COLD_START_POLICY_PATH,
    CONTEXT_FEATURES_ENV_VAR,
    DATA_DIR,
    DEFAULT_ALS_ALPHA,
    DEFAULT_ALS_FACTORS,
    DEFAULT_ALS_ITERATIONS,
    DEFAULT_ALS_REGULARIZATION,
    DEFAULT_BANDIT_DRIFT_MAX_L2,
    DEFAULT_BANDIT_DRIFT_MAX_REWARD_DROP,
    DEFAULT_BANDIT_DRIFT_MIN_COSINE,
    DEFAULT_CONTENT_WEIGHT,
    DEFAULT_MIN_ARTIST_INTERACTIONS,
    DEFAULT_MIN_USER_INTERACTIONS,
    DEFAULT_TOP_K,
    DEFAULT_USE_GPU,
    MAPPINGS_PATH,
    MODEL_PATH,
    RAW_DATA_PATH,
    RAW_METADATA_PATH,
    RAW_TRACK_DATA_PATH,
    RAW_TRACK_METADATA_PATH,
    REPORTS_DIR,
)
from music_recommender.data import load_and_validate_interactions
from music_recommender.evaluate import (
    ablation_importances,
    aggregate_ablation_reports,
    build_ablation_settings,
    compare_parameter_settings,
    evaluate_pareto_frontier,
    evaluate_repeated_holdout,
    ranking_params_for_training,
    select_winning_strategies,
    strategy_leaderboard,
    write_ablation_report,
    write_ablation_summary_report,
    write_pareto_report,
)
from music_recommender.logging_setup import configure_logging
from music_recommender.metadata import load_and_validate_artist_metadata
from music_recommender.model import train_and_save_model
from music_recommender.preprocessing import prepare_training_data
from music_recommender.recommend import format_recommendations
from music_recommender.service import RecommenderService
from music_recommender.surfaces import (
    compare_surface_metrics,
    write_surface_comparison_report,
)
from music_recommender.telemetry import (
    TelemetryPushAdapter,
    TelemetryPushConfig,
    collect_service_metric_families,
    export_influxdb_metrics,
    export_metrics_json,
    export_prometheus_metrics,
    validate_dashboard_metrics,
)
from music_recommender.track_evaluate import (
    ablate_track_parameter_settings,
    compare_track_parameter_settings,
    evaluate_track_holdout,
    write_track_report,
)
from music_recommender.tracking import (
    DEFAULT_EVALUATION_EXPERIMENT,
    DEFAULT_TRAINING_EXPERIMENT,
    ExperimentTrackingError,
    tracking_run,
)
from music_recommender.tracks import (
    artist_affinity_to_track_scores,
    artist_taste_scores_for_user,
    build_track_content_matrix,
    build_track_stats,
    get_similar_tracks,
    load_and_validate_track_interactions,
    load_and_validate_track_metadata,
    recommend_tracks_for_user,
    train_track_artist_taste,
)
from music_recommender.tracks import (
    popular_tracks as rank_tracks_by_popularity,
)

# Optional Spotify imports
try:
    from music_recommender.spotify import (
        SpotifyConfig,
        build_track_metadata_frame,
        create_spotify_client,
        fetch_artist,
        fetch_artist_top_tracks,
        fetch_artists,
        fetch_audio_features,
        get_artist_related_artists,
        search_artists,
        search_tracks,
    )

    SPOTIFY_AVAILABLE = True
except ImportError:
    SPOTIFY_AVAILABLE = False

logger = logging.getLogger(__name__)

app = typer.Typer(help="Train and use an ALS music artist recommender.")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the installed package version and exit.",
    ),
) -> None:
    """Train, evaluate, and serve hybrid artist recommendations."""
    configure_logging()


def _format_artifact_age(created_at: str) -> str:
    created = datetime.fromisoformat(created_at)
    if created.tzinfo is None:
        created = created.replace(tzinfo=UTC)
    age = datetime.now(UTC) - created
    total_seconds = int(age.total_seconds())
    if total_seconds < 60:
        return f"{total_seconds}s"
    if total_seconds < 3600:
        return f"{total_seconds // 60}m"
    return f"{total_seconds // 3600}h"


def _parse_csv_option(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


_VALID_CLI_LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _parse_label_option(labels: list[str] | None) -> dict[str, str]:
    """Parse a list of 'key=value' label strings into a dictionary.

    Validates that label names conform to Prometheus label naming conventions.
    """
    result: dict[str, str] = {}
    if not labels:
        return result
    for entry in labels:
        entry_str = entry.strip()
        if not entry_str:
            continue
        if "=" not in entry_str:
            raise ValueError(f"Invalid label format '{entry}'; expected 'key=value'")
        k, v = entry_str.split("=", 1)
        key = k.strip()
        val = v.strip()
        if not _VALID_CLI_LABEL_NAME_RE.match(key):
            raise ValueError(f"Invalid Prometheus label name: '{key}'")
        result[key] = val
    return result


@app.command()
def prepare_data(
    min_user_interactions: int = DEFAULT_MIN_USER_INTERACTIONS,
    min_artist_interactions: int = DEFAULT_MIN_ARTIST_INTERACTIONS,
) -> None:
    """Validate sample data, build the interaction matrix, and save mappings."""
    df, user_item_matrix, mappings = prepare_training_data(
        raw_data_path=RAW_DATA_PATH,
        mappings_path=MAPPINGS_PATH,
        min_user_interactions=min_user_interactions,
        min_artist_interactions=min_artist_interactions,
    )
    typer.echo("Data prepared successfully.")
    typer.echo(f"Users: {len(mappings['user_id_to_index'])}")
    typer.echo(f"Artists: {len(mappings['artist_id_to_index'])}")
    typer.echo(f"Interactions: {len(df)}")
    typer.echo(f"Matrix shape: {user_item_matrix.shape}")


@app.command()
def prepare_metadata(
    metadata_path: Path = RAW_METADATA_PATH,
    data_path: Path = RAW_DATA_PATH,
) -> None:
    """Validate artist metadata and sample interaction coverage."""
    try:
        interactions_df = load_and_validate_interactions(data_path)
        metadata_df = load_and_validate_artist_metadata(metadata_path, interactions_df)
    except ValueError as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo("Metadata validated successfully.")
    typer.echo(f"Metadata rows: {len(metadata_df)}")
    typer.echo(f"Interaction artists covered: {interactions_df['artist_id'].nunique()}")
    typer.echo(f"Metadata path: {metadata_path}")


@app.command()
def train(
    data_path: Path = RAW_DATA_PATH,
    metadata_path: Path = RAW_METADATA_PATH,
    track_data_path: Path = RAW_TRACK_DATA_PATH,
    track_metadata_path: Path = RAW_TRACK_METADATA_PATH,
    factors: int = DEFAULT_ALS_FACTORS,
    regularization: float = DEFAULT_ALS_REGULARIZATION,
    iterations: int = DEFAULT_ALS_ITERATIONS,
    alpha: float = DEFAULT_ALS_ALPHA,
    use_gpu: bool = DEFAULT_USE_GPU,
    content_weight: float = DEFAULT_CONTENT_WEIGHT,
    popularity_penalty: float = 0.0,
    diversity: float = 0.0,
    include_listened: bool = typer.Option(
        False,
        "--include-listened/--no-include-listened",
        help="Include previously listened artists by default.",
    ),
    track: bool = typer.Option(
        False,
        "--track/--no-track",
        help="Log this training run to MLflow.",
    ),
    tracking_uri: str | None = typer.Option(
        None,
        help="Remote MLflow server URI; defaults to MLFLOW_TRACKING_URI.",
    ),
    experiment_name: str = typer.Option(
        DEFAULT_TRAINING_EXPERIMENT,
        help="MLflow experiment name.",
    ),
    run_name: str | None = typer.Option(None, help="Optional MLflow run name."),
    log_artifact: bool = typer.Option(
        True,
        "--log-artifact/--no-log-artifact",
        help="Upload the serving artifact when tracking is enabled.",
    ),
) -> None:
    """Train and save the ALS model."""
    try:
        with tracking_run(
            enabled=track,
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            run_name=run_name,
            tags={"workflow": "training", "model_type": "implicit_als"},
        ) as tracked_run:
            tracked_run.log_params(
                {
                    "data_path": str(data_path),
                    "metadata_path": str(metadata_path),
                    "track_data_path": str(track_data_path),
                    "track_metadata_path": str(track_metadata_path),
                    "factors": factors,
                    "regularization": regularization,
                    "iterations": iterations,
                    "alpha": alpha,
                    "use_gpu": use_gpu,
                    "content_weight": content_weight,
                    "popularity_penalty": popularity_penalty,
                    "diversity": diversity,
                    "include_listened": include_listened,
                }
            )
            model, user_item_matrix, mappings = train_and_save_model(
                raw_data_path=data_path,
                metadata_path=metadata_path,
                track_data_path=track_data_path,
                track_metadata_path=track_metadata_path,
                factors=factors,
                regularization=regularization,
                iterations=iterations,
                alpha=alpha,
                use_gpu=use_gpu,
                content_weight=content_weight,
                popularity_penalty=popularity_penalty,
                diversity=diversity,
                include_listened=include_listened,
            )
            matrix_size = user_item_matrix.shape[0] * user_item_matrix.shape[1]
            tracked_run.log_metrics(
                {
                    "num_users": len(mappings["user_id_to_index"]),
                    "num_artists": len(mappings["artist_id_to_index"]),
                    "num_interactions": user_item_matrix.nnz,
                    "matrix_density": (
                        user_item_matrix.nnz / matrix_size if matrix_size else 0.0
                    ),
                }
            )
            tracked_run.set_tags(
                {
                    "training_device": getattr(
                        model,
                        "training_device",
                        "unknown",
                    ),
                    "gpu_fallback": bool(getattr(model, "gpu_fallback_reason", None)),
                }
            )
            if track and log_artifact:
                tracked_run.log_artifact(
                    ARTIFACT_BUNDLE_PATH,
                    artifact_path="serving",
                )
    except (ExperimentTrackingError, FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error
    except RuntimeError as error:
        typer.secho(
            f"Error: training failed: {error}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1) from error

    typer.echo("Model trained successfully.")
    typer.echo(f"Training device: {getattr(model, 'training_device', 'unknown')}")
    fallback_reason = getattr(model, "gpu_fallback_reason", None)
    if fallback_reason:
        typer.echo(f"GPU fallback reason: {fallback_reason}")
    typer.echo(f"Saved model to: {MODEL_PATH}")
    typer.echo(f"Saved mappings to: {MAPPINGS_PATH}")
    typer.echo(f"Saved artifact bundle to: {ARTIFACT_BUNDLE_PATH}")
    typer.echo(f"Training matrix shape: {user_item_matrix.shape}")
    typer.echo(f"Users: {len(mappings['user_id_to_index'])}")
    typer.echo(f"Artists: {len(mappings['artist_id_to_index'])}")
    typer.echo(f"Default content weight: {content_weight}")
    typer.echo(
        f"Default ranking settings: penalty={popularity_penalty}, "
        f"diversity={diversity}, include_listened={include_listened}"
    )
    if tracked_run.enabled:
        typer.echo(f"MLflow run ID: {tracked_run.run_id}")
        typer.echo(f"MLflow tracking URI: {tracked_run.tracking_uri}")


@app.command()
def artifact_info() -> None:
    """Print details about the saved recommender artifact."""
    try:
        service = RecommenderService.from_artifacts()
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    metadata = service.metadata()
    artifact_metadata = metadata["metadata"]
    training_config = metadata["training_config"]
    hybrid_config = metadata["hybrid_config"]
    content_metadata = metadata["content"]
    typer.echo(f"Artifact version: {metadata['version']}")
    typer.echo(f"Created at: {artifact_metadata['created_at']}")
    typer.echo(f"Artifact age: {_format_artifact_age(artifact_metadata['created_at'])}")
    typer.echo(f"Users: {artifact_metadata['num_users']}")
    typer.echo(f"Artists: {artifact_metadata['num_artists']}")
    typer.echo(f"Interactions: {artifact_metadata['num_interactions']}")
    typer.echo(f"Training device: {artifact_metadata['training_device']}")
    if artifact_metadata.get("gpu_fallback_reason"):
        typer.echo(f"GPU fallback reason: {artifact_metadata['gpu_fallback_reason']}")
    typer.echo(f"Factors: {training_config['factors']}")
    typer.echo(f"Regularization: {training_config['regularization']}")
    typer.echo(f"Iterations: {training_config['iterations']}")
    typer.echo(f"Alpha: {training_config['alpha']}")
    typer.echo(f"Default content weight: {hybrid_config['default_content_weight']}")
    ranking_config = metadata.get("ranking_config", {})
    typer.echo(
        "Default ranking settings: "
        f"penalty={ranking_config.get('popularity_penalty', 0.0)}, "
        f"diversity={ranking_config.get('diversity', 0.0)}, "
        f"include_listened={ranking_config.get('include_listened', False)}"
    )
    typer.echo(f"Content features: {content_metadata['num_features']}")
    typer.echo(f"Dataset hash: {artifact_metadata['dataset']['sha256']}")
    typer.echo(
        f"Metadata dataset hash: {artifact_metadata['metadata_dataset']['sha256']}"
    )


@app.command()
def recommend_user(
    user_id: str = typer.Option(..., help="Original user ID, for example user_1."),
    top_k: int = DEFAULT_TOP_K,
    include_listened: bool = typer.Option(
        False,
        "--include-listened/--exclude-listened",
        help="Include or exclude artists the user already listened to.",
    ),
    popularity_penalty: float = 0.0,
    diversity: float = 0.0,
    novelty_weight: float = typer.Option(
        0.0,
        "--novelty-weight",
        min=0.0,
        max=1.0,
        help="Weight for novelty/unpopular discovery in multi-objective ranking.",
    ),
    content_weight: float = DEFAULT_CONTENT_WEIGHT,
    explain: bool = False,
    cold_start_policy_path: str | None = typer.Option(
        None,
        "--cold-start-policy-path",
        help="Path to a cold-start bandit policy JSON for unknown-user serving.",
    ),
    record_feedback: bool = typer.Option(
        False,
        "--record-feedback",
        help=(
            "Record served bandit feedback (context, arm, reward) for unknown "
            "users to the feedback journal."
        ),
    ),
    feedback_journal_path: str = typer.Option(
        str(BANDIT_FEEDBACK_PATH),
        "--feedback-path",
        help="Journal path for recorded serve feedback.",
    ),
    context: str | None = typer.Option(
        None,
        "--context",
        help=(
            "Comma-separated cold-start context features observed for this "
            "request (log_plays, log_unique_artists, mean_popularity_rank); "
            "recorded with --record-feedback instead of the neutral context."
        ),
    ),
    ltr: bool = typer.Option(
        False,
        "--ltr/--no-ltr",
        help="Re-rank the ALS candidates with the bundled learning-to-rank model.",
    ),
) -> None:
    """Recommend artists for a user."""
    try:
        if cold_start_policy_path is not None:
            service = RecommenderService.from_artifacts(
                cold_start_policy_path=cold_start_policy_path
            )
        else:
            service = RecommenderService.from_artifacts()
        if ltr:
            if record_feedback:
                raise ValueError(
                    "--record-feedback only applies to the cold-start bandit "
                    "serving branch (use without --ltr)."
                )
            if context is not None:
                raise ValueError(
                    "--context only applies to the cold-start bandit "
                    "serving branch (use without --ltr)."
                )
            response = service.recommend_user_ltr(
                user_id=user_id,
                top_k=top_k,
                include_listened=include_listened,
                popularity_penalty=popularity_penalty,
                diversity=diversity,
                novelty_weight=novelty_weight,
            )
        else:
            parsed_context: list[float] | None = None
            if context is not None:
                if not record_feedback:
                    raise ValueError(
                        "--context requires --record-feedback so the served "
                        "observation is actually journaled."
                    )
                parsed_context = [
                    float(value.strip())
                    for value in context.split(",")
                    if value.strip()
                ]
            response = service.recommend_user(
                user_id=user_id,
                top_k=top_k,
                include_listened=include_listened,
                popularity_penalty=popularity_penalty,
                diversity=diversity,
                novelty_weight=novelty_weight,
                content_weight=content_weight,
                explain=explain,
                record_feedback=record_feedback,
                feedback_journal_path=feedback_journal_path,
                context=parsed_context,
            )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Recommendations for {user_id}:")
    typer.echo(f"Strategy: {response['strategy']}")
    if response.get("message"):
        typer.echo(response["message"])
    typer.echo(format_recommendations(response["recommendations"]))
    if response.get("feedback"):
        feedback = response["feedback"]
        arms = ", ".join(feedback["arms"]) if feedback.get("arms") else feedback["arm"]
        typer.secho(
            f"Served feedback recorded to {feedback['journal_path']} "
            f"(arm='{feedback['arm']}', reward={feedback['reward']}, "
            f"credited arms: {arms})",
            fg=typer.colors.GREEN,
        )


@app.command()
def recommend_profile(
    artist_ids: str = typer.Option(
        "",
        help="Comma-separated favorite artist IDs, for example artist_1,artist_6.",
    ),
    genres: str = typer.Option(
        "",
        help="Comma-separated preferred genres, for example pop,electronic.",
    ),
    mood_tags: str = typer.Option(
        "",
        help="Comma-separated mood tags, for example bright,dancefloor.",
    ),
    top_k: int = DEFAULT_TOP_K,
    explain: bool = False,
) -> None:
    """Recommend artists from onboarding preferences."""
    try:
        service = RecommenderService.from_artifacts()
        response = service.recommend_profile(
            artist_ids=_parse_csv_option(artist_ids),
            genres=_parse_csv_option(genres),
            mood_tags=_parse_csv_option(mood_tags),
            top_k=top_k,
            explain=explain,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo("Profile recommendations:")
    typer.echo(f"Strategy: {response['strategy']}")
    typer.echo(format_recommendations(response["recommendations"]))


@app.command()
def recommend_session(
    user_id: str | None = typer.Option(
        None,
        help="Optional known user ID to blend long-term taste into the session.",
    ),
    artist_ids: str = typer.Option(
        "",
        help="Comma-separated seed artist IDs, for example artist_1,artist_6.",
    ),
    genres: str = typer.Option(
        "",
        help="Comma-separated session genres, for example pop,electronic.",
    ),
    mood_tags: str = typer.Option(
        "",
        help="Comma-separated session moods, for example bright,dancefloor.",
    ),
    exclude_artist_ids: str = typer.Option(
        "",
        help="Comma-separated artist IDs to exclude from the session.",
    ),
    top_k: int = DEFAULT_TOP_K,
    include_listened: bool = typer.Option(
        False,
        "--include-listened/--exclude-listened",
        help="Include or exclude artists the user already listened to.",
    ),
    popularity_penalty: float = 0.0,
    diversity: float = 0.0,
    content_weight: float = DEFAULT_CONTENT_WEIGHT,
    explain: bool = False,
) -> None:
    """Recommend artists for a short-term listening session."""
    try:
        service = RecommenderService.from_artifacts()
        response = service.recommend_session(
            artist_ids=_parse_csv_option(artist_ids),
            genres=_parse_csv_option(genres),
            mood_tags=_parse_csv_option(mood_tags),
            user_id=user_id,
            top_k=top_k,
            exclude_artist_ids=_parse_csv_option(exclude_artist_ids),
            include_listened=include_listened,
            popularity_penalty=popularity_penalty,
            diversity=diversity,
            content_weight=content_weight,
            explain=explain,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo("Session recommendations:")
    typer.echo(f"Strategy: {response['strategy']}")
    if response.get("message"):
        typer.echo(response["message"])
    typer.echo(format_recommendations(response["recommendations"]))


@app.command()
def popular_artists(top_k: int = DEFAULT_TOP_K) -> None:
    """Show globally popular artists from the training data."""
    try:
        service = RecommenderService.from_artifacts()
        response = service.popular_artists(top_k=top_k)
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo("Popular artists:")
    typer.echo(f"Strategy: {response['strategy']}")
    typer.echo(format_recommendations(response["recommendations"]))


@app.command()
def similar_artists(
    artist_id: str = typer.Option(
        ..., help="Original artist ID, for example artist_2."
    ),
    top_k: int = DEFAULT_TOP_K,
    method: Literal["als", "content", "hybrid"] = typer.Option(
        "als", help="Similarity method: als, content, hybrid."
    ),
    content_weight: float = DEFAULT_CONTENT_WEIGHT,
    explain: bool = False,
) -> None:
    """Find artists similar to a selected artist."""
    try:
        service = RecommenderService.from_artifacts()
        response = service.similar_artists(
            artist_id=artist_id,
            top_k=top_k,
            method=method,
            content_weight=content_weight,
            explain=explain,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Artists similar to {artist_id}:")
    typer.echo(f"Strategy: {response['strategy']}")
    typer.echo(format_recommendations(response["similar_artists"]))


@app.command()
def content_similar_artists(
    artist_id: str = typer.Option(
        ..., help="Original artist ID, for example artist_2."
    ),
    top_k: int = DEFAULT_TOP_K,
    explain: bool = False,
) -> None:
    """Find artists similar to a selected artist using metadata only."""
    try:
        service = RecommenderService.from_artifacts()
        response = service.content_similar_artists(
            artist_id=artist_id,
            top_k=top_k,
            explain=explain,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Content-similar artists for {artist_id}:")
    typer.echo(f"Strategy: {response['strategy']}")
    typer.echo(format_recommendations(response["similar_artists"]))


@app.command()
def evaluate(
    top_k: int = DEFAULT_TOP_K,
    folds: int = 1,
    compare_baseline: bool = False,
    compare_all: bool = False,
    use_gpu: bool = DEFAULT_USE_GPU,
    track: bool = typer.Option(
        False,
        "--track/--no-track",
        help="Log this evaluation run to MLflow.",
    ),
    tracking_uri: str | None = typer.Option(
        None,
        help="Remote MLflow server URI; defaults to MLFLOW_TRACKING_URI.",
    ),
    experiment_name: str = typer.Option(
        DEFAULT_EVALUATION_EXPERIMENT,
        help="MLflow experiment name.",
    ),
    run_name: str | None = typer.Option(None, help="Optional MLflow run name."),
    compare_settings: str | None = typer.Option(
        None,
        "--compare-settings",
        help=(
            "A/B test ALS reranking settings as 'label:key=value,...;label2:...'. "
            "Same holdout for every label. Example: "
            "'control:;diversity:popularity_penalty=0.2,diversity=0.5'."
        ),
    ),
    promote_winner: bool = typer.Option(
        False,
        "--promote-winner/--no-promote-winner",
        help=(
            "After an A/B comparison, retrain the model with the winning "
            "setting's ranking parameters and save the new artifact."
        ),
    ),
    min_quality_threshold: str | None = typer.Option(
        None,
        "--min-quality-threshold",
        help=(
            "Minimum quality thresholds for auto-promotion as 'metric=value,...'. "
            "Example: 'ndcg_at_k=0.3,precision_at_k=0.15'. "
            "Only promotes winner if all thresholds are met."
        ),
    ),
    fail_on_quality_gate: bool = typer.Option(
        False,
        "--fail-on-quality-gate/--no-fail-on-quality-gate",
        help=(
            "Exit with a non-zero status when the winning setting does not "
            "meet --min-quality-threshold, for CI quality gates."
        ),
    ),
    learn_to_rank: bool = typer.Option(
        False,
        "--learn-to-rank/--no-learn-to-rank",
        help=(
            "Fit a lightweight ranking model on the training fold and re-rank "
            "the ALS candidates, reporting the additional 'ltr' arm."
        ),
    ),
    ablations: str | None = typer.Option(
        None,
        "--ablations",
        help=(
            "Ablate each active knob of the champion ranking config "
            "'key=value,...' (e.g. 'popularity_penalty=0.2,diversity=0.5') and "
            "report per-metric impact plus knob importance."
        ),
    ),
    pareto_frontier: bool = typer.Option(
        False,
        "--pareto-frontier/--no-pareto-frontier",
        help="Sweep multi-objective trade-offs and compute the Pareto frontier.",
    ),
    report_dir: str = typer.Option(
        str(REPORTS_DIR),
        "--report-dir",
        help="Directory for the persistent ablation-importance report.",
    ),
) -> None:
    """Evaluate recommendations with ranking metrics."""
    if promote_winner and compare_settings is None:
        raise typer.BadParameter("--promote-winner requires --compare-settings.")
    if min_quality_threshold is not None and not promote_winner:
        raise typer.BadParameter("--min-quality-threshold requires --promote-winner.")
    if fail_on_quality_gate and min_quality_threshold is None:
        raise typer.BadParameter(
            "--fail-on-quality-gate requires --min-quality-threshold."
        )
    if compare_settings is not None and (compare_baseline or compare_all):
        raise typer.BadParameter(
            "--compare-settings cannot be combined with"
            " --compare-baseline or --compare-all."
        )
    if ablations is not None and (
        compare_settings is not None
        or compare_baseline
        or compare_all
        or promote_winner
        or learn_to_rank
        or pareto_frontier
    ):
        raise typer.BadParameter(
            "--ablations cannot be combined with --compare-settings,"
            " --compare-baseline, --compare-all, --promote-winner,"
            " --learn-to-rank, or --pareto-frontier."
        )
    if pareto_frontier and (
        compare_settings is not None
        or compare_baseline
        or compare_all
        or promote_winner
    ):
        raise typer.BadParameter(
            "--pareto-frontier cannot be combined with --compare-settings,"
            " --compare-baseline, --compare-all, or --promote-winner."
        )
    try:
        with tracking_run(
            enabled=track,
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            run_name=run_name,
            tags={"workflow": "evaluation", "model_type": "implicit_als"},
        ) as tracked_run:
            tracked_run.log_params(
                {
                    "top_k": top_k,
                    "folds": folds,
                    "compare_baseline": compare_baseline,
                    "compare_all": compare_all,
                    "compare_settings": compare_settings,
                    "use_gpu": use_gpu,
                    "learn_to_rank": learn_to_rank,
                    "ablations": str(ablations),
                    "pareto_frontier": pareto_frontier,
                    "data_path": str(RAW_DATA_PATH),
                    "metadata_path": str(RAW_METADATA_PATH) if compare_all else None,
                }
            )
            df = load_and_validate_interactions(RAW_DATA_PATH)
            metadata_df = (
                load_and_validate_artist_metadata(RAW_METADATA_PATH, df)
                if compare_all
                else None
            )
            if pareto_frontier:
                pareto_report = evaluate_pareto_frontier(
                    df,
                    top_k=top_k,
                    folds=folds,
                    use_gpu=use_gpu,
                )
                tracked_run.log_dict(pareto_report, "evaluation/pareto_frontier.json")
                tracked_run.set_tags({"analysis": "pareto_frontier"})
                pareto_report_path = write_pareto_report(
                    pareto_report,
                    Path(report_dir),
                )
            elif ablations is not None:
                champion = _parse_parameter_value_dict(ablations)
                ablation_settings = build_ablation_settings(champion)
                arm_metrics = compare_parameter_settings(
                    df,
                    top_k=top_k,
                    parameter_sets=ablation_settings,
                    folds=folds,
                    use_gpu=use_gpu,
                )
                tracked_run.log_dict(arm_metrics, "evaluation/metrics.json")
                tracked_run.set_tags({"strategies": ",".join(arm_metrics.keys())})
                ablation_report_path = write_ablation_report(
                    arm_metrics,
                    Path(report_dir),
                )
            elif compare_settings is not None:
                parameter_sets = _parse_parameter_settings(compare_settings)
                comparison_metrics = compare_parameter_settings(
                    df,
                    top_k=top_k,
                    parameter_sets=parameter_sets,
                    folds=folds,
                    use_gpu=use_gpu,
                )
                tracked_run.log_dict(comparison_metrics, "evaluation/metrics.json")
                tracked_run.set_tags(
                    {"strategies": ",".join(comparison_metrics.keys())}
                )
                metrics = cast(
                    dict[str, float] | dict[str, dict[str, float]],
                    comparison_metrics,
                )
            else:
                metrics = evaluate_repeated_holdout(
                    df,
                    top_k=top_k,
                    folds=folds,
                    compare_baseline=compare_baseline,
                    compare_all=compare_all,
                    metadata_df=metadata_df,
                    use_gpu=use_gpu,
                    learn_to_rank=learn_to_rank,
                )
                tracked_run.log_metrics(metrics)
                tracked_run.log_dict(metrics, "evaluation/metrics.json")
                strategy_list = []
                if compare_all:
                    strategy_list = ["als", "popularity", "content", "hybrid"]
                elif compare_baseline:
                    strategy_list = ["als", "popularity"]
                else:
                    strategy_list = ["als"]
                if learn_to_rank:
                    strategy_list.append("ltr")
                tracked_run.set_tags({"strategies": ",".join(strategy_list)})
    except (ExperimentTrackingError, FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    if pareto_frontier:
        typer.echo(
            f"Multi-Objective Pareto Frontier Evaluation ({folds} fold(s), "
            f"top_k={top_k}):"
        )
        typer.echo(
            f"{'Label':<20} {'Weights (Rel/Div/Nov)':<24} "
            f"{'NDCG@K':<10} {'Diversity':<10} {'Novelty':<10} {'Pareto?'}"
        )
        typer.echo("-" * 84)
        for config in pareto_report["configurations"]:
            w = config["weights"]
            weights_str = (
                f"{w['relevance']:.2f} / {w['diversity']:.2f} / {w['novelty']:.2f}"
            )
            is_opt = "*" if config.get("is_pareto_optimal") else ""
            m = config["metrics"]
            typer.echo(
                f"{config['label']:<20} {weights_str:<24} "
                f"{m.get('ndcg_at_k', 0.0):<10.4f} "
                f"{m.get('intra_list_diversity', 0.0):<10.4f} "
                f"{m.get('novelty_at_k', 0.0):<10.4f} {is_opt}"
            )
        typer.echo("-" * 84)
        typer.echo(
            "* Marked configurations belong to the non-dominated Pareto frontier."
        )
        best = pareto_report.get("best_balanced_configuration")
        if best:
            bw = best["weights"]
            typer.echo(
                f"Best balanced configuration: {best['label']} "
                f"(relevance={bw['relevance']:.2f}, diversity={bw['diversity']:.2f}, "
                f"novelty={bw['novelty']:.2f})"
            )
        typer.echo(f"Pareto report written to: {pareto_report_path}")
    elif ablations is not None:
        _print_ablation_report(arm_metrics, top_k, folds)
        typer.echo(f"Ablation report written to: {ablation_report_path}")
    elif compare_settings is not None:
        typer.echo(f"Evaluation over {folds} fold(s):")
        for label, label_metrics in comparison_metrics.items():
            _print_metric_row(label, label_metrics, top_k)
        winners = select_winning_strategies(comparison_metrics)
        typer.echo("Winners by metric:")
        for metric, label in winners.items():
            typer.echo(f"  {metric}: {label}")
        best_label, wins = strategy_leaderboard(comparison_metrics)[0]
        typer.echo(f"Overall: {best_label} won {wins} of {len(winners)} metrics.")
        if promote_winner:
            if min_quality_threshold and not _check_quality_threshold(
                comparison_metrics[best_label], min_quality_threshold
            ):
                if fail_on_quality_gate:
                    typer.secho(
                        "Error: quality gate failed: winning setting does not "
                        "meet minimum thresholds.",
                        fg=typer.colors.RED,
                        err=True,
                    )
                    raise typer.Exit(code=1)
                typer.secho(
                    "Quality gate failed: winning setting does not meet "
                    "minimum thresholds. Promotion skipped.",
                    fg=typer.colors.YELLOW,
                )
            else:
                _promote_ranking_settings(best_label, parameter_sets)
    elif compare_all:
        comparison_metrics = cast(dict[str, dict[str, float]], metrics)
        typer.echo(f"Evaluation over {folds} fold(s):")
        _print_metric_row("ALS", comparison_metrics["als"], top_k)
        _print_metric_row("Popularity", comparison_metrics["popularity"], top_k)
        _print_metric_row("Content", comparison_metrics["content"], top_k)
        _print_metric_row("Hybrid", comparison_metrics["hybrid"], top_k)
        if learn_to_rank:
            _print_metric_row("LTR", comparison_metrics["ltr"], top_k)
    elif compare_baseline:
        comparison_metrics = cast(dict[str, dict[str, float]], metrics)
        typer.echo(f"Evaluation over {folds} fold(s):")
        _print_metric_row("ALS", comparison_metrics["als"], top_k)
        _print_metric_row("Popularity", comparison_metrics["popularity"], top_k)
        if learn_to_rank:
            _print_metric_row("LTR", comparison_metrics["ltr"], top_k)
    elif learn_to_rank:
        comparison_metrics = cast(dict[str, dict[str, float]], metrics)
        typer.echo(f"Evaluation over {folds} fold(s):")
        _print_metric_row("ALS", comparison_metrics["als"], top_k)
        _print_metric_row("LTR", comparison_metrics["ltr"], top_k)
    else:
        _print_metric_row("ALS", cast(dict[str, float], metrics), top_k)

    if tracked_run.enabled:
        typer.echo(f"MLflow run ID: {tracked_run.run_id}")
        typer.echo(f"MLflow tracking URI: {tracked_run.tracking_uri}")


def _print_metric_row(name: str, metrics: dict[str, float], top_k: int) -> None:
    typer.echo(f"{name}:")
    typer.echo(f"  Precision@{top_k}: {metrics['precision_at_k']:.4f}")
    typer.echo(f"  Recall@{top_k}: {metrics['recall_at_k']:.4f}")
    typer.echo(f"  MAP@{top_k}: {metrics['map_at_k']:.4f}")
    typer.echo(f"  NDCG@{top_k}: {metrics['ndcg_at_k']:.4f}")
    typer.echo(f"  Catalog coverage: {metrics['catalog_coverage']:.4f}")
    typer.echo(f"  Average popularity: {metrics['average_popularity']:.4f}")
    typer.echo(f"  Novelty@{top_k}: {metrics['novelty_at_k']:.4f}")
    typer.echo(f"  Unexpectedness@{top_k}: {metrics['unexpectedness_at_k']:.4f}")
    typer.echo(f"  Serendipity@{top_k}: {metrics['serendipity_at_k']:.4f}")
    typer.echo(f"  Explanation coverage: {metrics['explanation_coverage']:.4f}")
    typer.echo(f"  Intra-list diversity: {metrics['intra_list_diversity']:.4f}")


def _print_ablation_report(
    arm_metrics: dict[str, dict[str, float]],
    top_k: int,
    folds: int,
) -> None:
    """Print the champion-first arm rows and the knob importance ranking."""
    typer.echo(f"Ablation over {folds} fold(s):")
    champion = arm_metrics["champion"]
    _print_metric_row("Champion", champion, top_k)
    for label, label_metrics in arm_metrics.items():
        if label == "champion":
            continue
        _print_metric_row(label, label_metrics, top_k)
    _, ranking = ablation_importances(arm_metrics)
    typer.echo("Knob importance (absolute per-metric impact vs champion):")
    for knob, impact in ranking:
        typer.echo(f"  {knob}: {impact:.4f}")


def _promote_ranking_settings(
    label: str,
    parameter_sets: dict[str, dict[str, float | int | bool | str]],
) -> None:
    """Retrain the model with the winning setting's ranking parameters."""
    typer.echo("Promoting the winning setting into the serving bundle...")
    params = ranking_params_for_training(parameter_sets[label])
    try:
        train_and_save_model(
            popularity_penalty=float(params.get("popularity_penalty", 0.0)),
            diversity=float(params.get("diversity", 0.0)),
            include_listened=bool(params.get("include_listened", False)),
        )
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        typer.secho(
            f"Error: promotion failed: {error}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1) from error
    typer.echo(f"Promoted '{label}' ranking settings into the artifact.")


def _parse_parameter_settings(
    text: str,
) -> dict[str, dict[str, float | int | bool | str]]:
    """Parse 'label:key=value,key2=value2;label2:...' into labeled parameter sets."""
    parameter_sets: dict[str, dict[str, float | int | bool | str]] = {}
    for item in text.split(";"):
        label, separator, config = item.partition(":")
        label = label.strip()
        if not label or not separator:
            raise ValueError(
                f"Invalid parameter setting '{item}'. Expected 'label:key=value,...'."
            )
        if label in parameter_sets:
            raise ValueError(f"Duplicate parameter setting label: {label}.")
        kwargs: dict[str, float | int | bool | str] = {}
        if config.strip():
            for pair in config.split(","):
                key, equals, raw_value = pair.partition("=")
                key = key.strip()
                raw_value = raw_value.strip()
                if not key or not equals:
                    raise ValueError(f"Invalid pair '{pair}'. Expected 'key=value'.")
                kwargs[key] = _parse_parameter_value(raw_value)
        parameter_sets[label] = kwargs
    return parameter_sets


def _parse_parameter_value(raw: str) -> float | int | bool | str:
    """Parse a setting value as bool, then int, then float, else keep a string."""
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _parse_parameter_value_dict(text: str) -> dict[str, float | int | bool | str]:
    """Parse 'key=value,key2=value2' into a setting dictionary."""
    settings: dict[str, float | int | bool | str] = {}
    if not text.strip():
        raise ValueError("--ablations requires a non-empty 'key=value,...' config.")
    for pair in text.split(","):
        key, equals, raw_value = pair.partition("=")
        key = key.strip()
        raw_value = raw_value.strip()
        if not key or not equals:
            raise ValueError(f"Invalid pair '{pair}'. Expected 'key=value'.")
        settings[key] = _parse_parameter_value(raw_value)
    return settings


def _check_quality_threshold(metrics: dict[str, float], threshold_str: str) -> bool:
    """Check if all metrics meet their minimum thresholds.

    Args:
        metrics: Dictionary of metric names to values.
        threshold_str: Comma-separated 'metric=value' pairs, e.g.
            'ndcg_at_k=0.3,precision_at_k=0.15'.

    Returns:
        True if all thresholds are met, False otherwise.
    """
    for pair in threshold_str.split(","):
        key, equals, raw_value = pair.partition("=")
        key = key.strip()
        raw_value = raw_value.strip()
        if not key or not equals:
            raise ValueError(f"Invalid threshold '{pair}'. Expected 'metric=value'.")
        try:
            threshold = float(raw_value)
        except ValueError as err:
            raise ValueError(
                f"Invalid threshold value '{raw_value}' for metric '{key}'. "
                "Must be a number."
            ) from err
        if key not in metrics:
            raise ValueError(f"Unknown metric '{key}' in threshold specification.")
        if metrics[key] < threshold:
            return False
    return True


@app.command()
def demo(use_gpu: bool = DEFAULT_USE_GPU) -> None:
    """Train when needed and show example recommendations."""
    try:
        if not ARTIFACT_BUNDLE_PATH.exists():
            typer.echo("No saved model found. Training on the sample dataset first.")
            train_and_save_model(use_gpu=use_gpu)

        service = RecommenderService.from_artifacts()
        response = service.recommend_user(user_id="user_1", top_k=5, explain=True)
        similar_response = service.content_similar_artists(
            artist_id="artist_2",
            top_k=5,
            explain=True,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error
    except RuntimeError as error:
        typer.secho(
            f"Error: demo failed: {error}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1) from error

    typer.echo("Recommendations for user_1:")
    typer.echo(f"Strategy: {response['strategy']}")
    typer.echo(format_recommendations(response["recommendations"]))
    typer.echo("")
    typer.echo("Content-similar artists for artist_2:")
    typer.echo(format_recommendations(similar_response["similar_artists"]))


@app.command()
def ablation_summary(
    report_dir: str = typer.Option(
        str(REPORTS_DIR),
        "--report-dir",
        help="Directory of persisted ablation reports to aggregate.",
    ),
    summary_path: str = typer.Option(
        str(REPORTS_DIR / "ablation_summary.json"),
        "--summary-path",
        help="Where to write the aggregated summary JSON report.",
    ),
) -> None:
    """Aggregate ablation-importance reports across runs or datasets."""
    try:
        summary = aggregate_ablation_reports(Path(report_dir))
        written = write_ablation_summary_report(summary, Path(summary_path))
    except (FileNotFoundError, ValueError, OSError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(
        f"Aggregated {summary['reports_loaded']} ablation report(s) from {report_dir}:"
    )
    typer.echo("Knob importance by mean total impact:")
    for item in summary["ranking"]:
        knob = summary["knobs"][item["knob"]]
        typer.echo(
            f"  {item['knob']}: mean={item['mean_impact']:.4f} "
            f"std={knob['std_impact']:.4f} runs={knob['count']}"
        )
    typer.echo(f"Aggregated summary written to: {written}")


def _get_spotify_client() -> tuple[object, SpotifyConfig]:
    """Get Spotify client and config, handling missing credentials gracefully."""
    if not SPOTIFY_AVAILABLE:
        typer.secho(
            "Error: Spotify integration not installed. "
            "Install with: uv sync --extra spotify",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    try:
        config = SpotifyConfig.from_env()
    except ValueError as error:
        typer.secho(
            f"Error: {error}. Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1) from error
    return create_spotify_client(config), config


@app.command()
def spotify_artist(
    artist_id: str = typer.Argument(..., help="Spotify artist ID."),
) -> None:
    """Fetch and display artist information from Spotify."""
    try:
        client, _ = _get_spotify_client()
        artist = fetch_artist(client, artist_id)
    except Exception as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Artist: {artist.name}")
    typer.echo(f"Spotify ID: {artist.id}")
    typer.echo(f"Genres: {', '.join(artist.genres) if artist.genres else 'N/A'}")
    typer.echo(f"Popularity: {artist.popularity}")
    typer.echo(f"Followers: {artist.followers:,}")
    if artist.external_urls:
        typer.echo(f"Spotify URL: {artist.external_urls.get('spotify', 'N/A')}")


@app.command()
def spotify_artists(
    artist_ids: str = typer.Option(
        ..., "--ids", help="Comma-separated Spotify artist IDs."
    ),
) -> None:
    """Fetch and display multiple artists from Spotify."""
    ids = [aid.strip() for aid in artist_ids.split(",") if aid.strip()]
    if not ids:
        typer.secho("Error: No artist IDs provided.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        client, _ = _get_spotify_client()
        artists = fetch_artists(client, ids)
    except Exception as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    for artist in artists:
        typer.echo(f"  {artist.name} ({artist.id}) - Popularity: {artist.popularity}")


@app.command()
def spotify_artist_top_tracks(
    artist_id: str = typer.Argument(..., help="Spotify artist ID."),
    country: str = typer.Option("US", help="Country code for top tracks."),
) -> None:
    """Fetch and display an artist's top tracks from Spotify."""
    try:
        client, _ = _get_spotify_client()
        tracks = fetch_artist_top_tracks(client, artist_id, country=country)
    except Exception as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Top tracks for artist {artist_id} (country: {country}):")
    for i, track in enumerate(tracks, 1):
        artists_str = ", ".join(track.artist_names)
        typer.echo(
            f"  {i}. {track.name} by {artists_str} (popularity: {track.popularity})"
        )


@app.command()
def spotify_related_artists(
    artist_id: str = typer.Argument(..., help="Spotify artist ID."),
) -> None:
    """Fetch and display related artists for a given artist."""
    try:
        client, _ = _get_spotify_client()
        artists = get_artist_related_artists(client, artist_id)
    except Exception as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Related artists for {artist_id}:")
    for i, artist in enumerate(artists, 1):
        typer.echo(
            f"  {i}. {artist.name} ({artist.id}) - Popularity: {artist.popularity}"
        )


@app.command()
def spotify_search_artists(
    query: str = typer.Argument(..., help="Search query for artist name."),
    limit: int = typer.Option(20, help="Maximum number of results."),
) -> None:
    """Search for artists by name on Spotify."""
    try:
        client, _ = _get_spotify_client()
        artists = search_artists(client, query, limit=limit)
    except Exception as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Search results for '{query}':")
    for i, artist in enumerate(artists, 1):
        typer.echo(
            f"  {i}. {artist.name} ({artist.id}) - Popularity: {artist.popularity}"
        )


@app.command()
def spotify_search_tracks(
    query: str = typer.Argument(..., help="Search query for track name."),
    limit: int = typer.Option(20, help="Maximum number of results."),
) -> None:
    """Search for tracks by name on Spotify."""
    try:
        client, _ = _get_spotify_client()
        tracks = search_tracks(client, query, limit=limit)
    except Exception as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Search results for '{query}':")
    for i, track in enumerate(tracks, 1):
        artists_str = ", ".join(track.artist_names)
        typer.echo(
            f"  {i}. {track.name} by {artists_str} (popularity: {track.popularity})"
        )


@app.command()
def spotify_audio_features(
    track_ids: str = typer.Option(
        ..., "--ids", help="Comma-separated Spotify track IDs."
    ),
) -> None:
    """Fetch and display audio features for tracks."""
    ids = [tid.strip() for tid in track_ids.split(",") if tid.strip()]
    if not ids:
        typer.secho("Error: No track IDs provided.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        client, _ = _get_spotify_client()
        features = fetch_audio_features(client, ids)
    except Exception as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    for i, feature in enumerate(features):
        if feature:
            typer.echo(
                f"  {ids[i]}: danceability={feature.danceability:.3f}, "
                f"energy={feature.energy:.3f}, valence={feature.valence:.3f}, "
                f"tempo={feature.tempo:.1f}, key={feature.key}, mode={feature.mode}"
            )
        else:
            typer.echo(f"  {ids[i]}: No audio features available")


@app.command()
def spotify_import_catalog(
    artist_ids: str = typer.Option(
        ..., "--artist-ids", help="Comma-separated Spotify artist IDs."
    ),
    country: str = typer.Option("US", help="Country code for top tracks."),
    output: str = typer.Option(
        str(DATA_DIR / "raw" / "spotify_track_metadata.csv"),
        "--output",
        help="Where to write the track metadata CSV.",
    ),
) -> None:
    """Import a track metadata catalog from Spotify top tracks.

    Fetches each artist's top tracks plus audio features and writes a CSV
    matching the track metadata contract, ready for track recommendations.
    """
    ids = [aid.strip() for aid in artist_ids.split(",") if aid.strip()]
    if not ids:
        typer.secho("Error: No artist IDs provided.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        client, _ = _get_spotify_client()
        all_tracks = []
        for artist_id in ids:
            all_tracks.extend(
                fetch_artist_top_tracks(client, artist_id, country=country)
            )
        seen: set[str] = set()
        unique_tracks = []
        for track in all_tracks:
            if track.id not in seen:
                seen.add(track.id)
                unique_tracks.append(track)
        features = fetch_audio_features(client, [track.id for track in unique_tracks])
        frame = build_track_metadata_frame(unique_tracks, features)
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
    except Exception as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    skipped = len(unique_tracks) - len(frame)
    typer.echo(f"Imported {len(frame)} tracks from {len(ids)} artist(s).")
    if skipped:
        typer.echo(f"Skipped {skipped} track(s) without audio features.")
    typer.echo(f"Wrote track metadata to: {output_path}")


@app.command()
def prepare_track_data(
    min_user_interactions: int = DEFAULT_MIN_USER_INTERACTIONS,
    min_track_interactions: int = DEFAULT_MIN_ARTIST_INTERACTIONS,
) -> None:
    """Validate track sample data, build interaction matrix, and save mappings."""
    df = load_and_validate_track_interactions(RAW_TRACK_DATA_PATH)
    metadata_df = load_and_validate_track_metadata(RAW_TRACK_METADATA_PATH, df)

    typer.echo("Track data prepared successfully.")
    typer.echo(f"Users: {df['user_id'].nunique()}")
    typer.echo(f"Tracks: {df['track_id'].nunique()}")
    typer.echo(f"Artists: {df['artist_id'].nunique()}")
    typer.echo(f"Interactions: {len(df)}")
    typer.echo(f"Track metadata rows: {len(metadata_df)}")


@app.command()
def popular_tracks(top_k: int = DEFAULT_TOP_K) -> None:
    """Show globally popular tracks from the track data."""
    try:
        df = load_and_validate_track_interactions(RAW_TRACK_DATA_PATH)
        track_stats = build_track_stats(df)
        recommendations = rank_tracks_by_popularity(track_stats, top_k=top_k)

        metadata_df = load_and_validate_track_metadata(RAW_TRACK_METADATA_PATH, df)
        lookup = {
            row.track_id: row.track_name for row in metadata_df.itertuples(index=False)
        }
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo("Popular tracks:")
    if not recommendations:
        typer.echo("  No tracks available.")
    else:
        for i, rec in enumerate(recommendations, 1):
            track_name = lookup.get(rec["track_id"], rec["track_id"])
            typer.echo(f"  {i}. {track_name} (plays: {rec['score']:.0f})")


@app.command()
def track_recommendations(
    user_id: str = typer.Option(..., help="User ID for recommendations."),
    top_k: int = DEFAULT_TOP_K,
    include_listened: bool = typer.Option(
        False,
        "--include-listened/--exclude-listened",
        help="Include or exclude listened tracks in the recommendations.",
    ),
    popularity_penalty: float = typer.Option(
        0.0,
        "--popularity-penalty",
        min=0.0,
        max=1.0,
        help="Penalize globally popular tracks (0.0 to 1.0).",
    ),
    diversity: float = typer.Option(
        0.0,
        "--diversity",
        min=0.0,
        max=1.0,
        help="Diversify recommendations by audio features (0.0 to 1.0).",
    ),
    novelty_weight: float = typer.Option(
        0.0,
        "--novelty-weight",
        min=0.0,
        max=1.0,
        help="Weight for novelty in multi-objective ranking (0.0 to 1.0).",
    ),
    explain: bool = typer.Option(
        False,
        "--explain/--no-explain",
        help="Show why each track is recommended.",
    ),
    method: str = typer.Option(
        "similarity",
        "--method",
        help="Recommendation method: similarity or hybrid.",
    ),
    content_weight: float = typer.Option(
        DEFAULT_CONTENT_WEIGHT,
        "--content-weight",
        min=0.0,
        max=1.0,
        help="Balance hybrid tracks between artist taste and audio features.",
    ),
    ltr: bool = typer.Option(
        False,
        "--ltr/--no-ltr",
        help="Re-rank track candidates with the learning-to-rank model.",
    ),
) -> None:
    """Recommend tracks for a user using track similarity (or hybrid)."""
    if method not in ("similarity", "hybrid"):
        raise typer.BadParameter("method must be one of: similarity, hybrid.")
    try:
        import numpy as np

        df = load_and_validate_track_interactions(RAW_TRACK_DATA_PATH)
        metadata_df = load_and_validate_track_metadata(RAW_TRACK_METADATA_PATH, df)

        # Build user-track matrix
        user_track_matrix = df.pivot_table(
            index="user_id",
            columns="track_id",
            values="play_count",
            fill_value=0,
        )

        # Build track similarity matrix from audio features
        feature_df, feature_names = build_track_content_matrix(metadata_df)
        track_ids = feature_df.index.tolist()
        track_id_to_index = {tid: i for i, tid in enumerate(track_ids)}

        # Compute cosine similarity
        from sklearn.metrics.pairwise import cosine_similarity

        track_similarity_matrix = cosine_similarity(feature_df.values)

        track_stats = build_track_stats(df)
        track_name_lookup = dict(
            zip(
                metadata_df["track_id"].astype(str),
                metadata_df["track_name"].astype(str),
                strict=True,
            )
        )
        track_artist_name_lookup = dict(
            zip(
                metadata_df["track_id"].astype(str),
                metadata_df["artist_name"].astype(str),
                strict=True,
            )
        )

        artist_taste_per_track = None
        if method == "hybrid":
            from music_recommender.artifacts import load_artifact

            artifact = load_artifact()
            if (
                artifact.taste_model is not None
                and artifact.taste_user_id_to_index is not None
                and artifact.taste_artist_id_to_index is not None
            ):
                taste_model = artifact.taste_model
                user_id_to_index = artifact.taste_user_id_to_index
                artist_id_to_index = artifact.taste_artist_id_to_index
                logger.info("taste_model_source=artifact")
            else:
                taste_model, user_id_to_index, artist_id_to_index = (
                    train_track_artist_taste(df)
                )
                logger.info("taste_model_source=trained")
            artist_scores = artist_taste_scores_for_user(
                taste_model, user_id_to_index, artist_id_to_index, user_id
            )
            if artist_scores is None:
                raise ValueError(
                    f"Unknown user_id for hybrid track recommendations: {user_id}"
                )
            track_artists = dict(
                zip(
                    metadata_df["track_id"].astype(str),
                    metadata_df["artist_id"].astype(str),
                    strict=True,
                )
            )
            artist_taste_per_track = artist_affinity_to_track_scores(
                artist_scores=artist_scores,
                artist_id_to_index=artist_id_to_index,
                track_id_to_index=track_id_to_index,
                track_artists=track_artists,
            )

        # Get recommendations
        recommendations = recommend_tracks_for_user(
            user_id=user_id,
            user_track_matrix=user_track_matrix,
            track_similarity_matrix=track_similarity_matrix,
            track_id_to_index=track_id_to_index,
            top_k=top_k,
            include_listened=include_listened,
            track_stats=track_stats,
            feature_matrix=np.asarray(feature_df.values, dtype=float),
            popularity_penalty=popularity_penalty,
            diversity=diversity,
            novelty_weight=novelty_weight,
            explain=explain,
            track_name_lookup=track_name_lookup,
            track_artist_lookup=track_artist_name_lookup,
            artist_taste_per_track=artist_taste_per_track,
            content_weight=content_weight,
        )

        if ltr:
            from music_recommender.artifacts import load_artifact
            from music_recommender.ltr import (
                rank_tracks_with_ltr,
                train_track_ltr_ranker,
            )
            from music_recommender.tracks import build_track_serving_resources

            track_resources = build_track_serving_resources(df, metadata_df)
            ranker = None
            try:
                artifact = load_artifact()
                ranker = getattr(artifact, "track_ltr_model", None)
            except Exception:
                pass
            if ranker is None:
                ranker = train_track_ltr_ranker(
                    train_df=df,
                    resources=track_resources,
                )
            recommendations = rank_tracks_with_ltr(
                ranker,
                recommendations=recommendations,
                user_id=user_id,
                resources=track_resources,
                top_k=top_k,
            )

    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    ltr_suffix = ", LTR" if ltr else ""
    typer.echo(f"Track recommendations for {user_id} (method: {method}{ltr_suffix}):")
    if not recommendations:
        typer.echo("  No recommendations available.")
    else:
        for i, rec in enumerate(recommendations, 1):
            track_id = rec["track_id"]
            track_name = metadata_df.loc[
                metadata_df["track_id"] == track_id, "track_name"
            ].values[0]
            artist_name = metadata_df.loc[
                metadata_df["track_id"] == track_id, "artist_name"
            ].values[0]
            typer.echo(
                f"  {i}. {track_name} by {artist_name} (score: {rec['score']:.4f})"
            )
            for reason in rec.get("reasons") or []:
                typer.echo(f"     - {reason}")


@app.command()
def similar_tracks(
    track_id: str = typer.Option(..., help="Track ID to find similar tracks for."),
    top_k: int = DEFAULT_TOP_K,
) -> None:
    """Find tracks similar to a given track using audio features."""
    try:
        df = load_and_validate_track_interactions(RAW_TRACK_DATA_PATH)
        metadata_df = load_and_validate_track_metadata(RAW_TRACK_METADATA_PATH, df)

        feature_df, feature_names = build_track_content_matrix(metadata_df)
        track_ids = feature_df.index.tolist()
        track_id_to_index = {tid: i for i, tid in enumerate(track_ids)}

        from sklearn.metrics.pairwise import cosine_similarity

        track_similarity_matrix = cosine_similarity(feature_df.values)

        similar = get_similar_tracks(
            track_id=track_id,
            track_similarity_matrix=track_similarity_matrix,
            track_id_to_index=track_id_to_index,
            top_k=top_k,
        )

    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Tracks similar to {track_id}:")
    if not similar:
        typer.echo("  No similar tracks found.")
    else:
        for i, rec in enumerate(similar, 1):
            track_id = rec["track_id"]
            track_name = metadata_df.loc[
                metadata_df["track_id"] == track_id, "track_name"
            ].values[0]
            artist_name = metadata_df.loc[
                metadata_df["track_id"] == track_id, "artist_name"
            ].values[0]
            typer.echo(
                f"  {i}. {track_name} by {artist_name} (score: {rec['score']:.4f})"
            )


@app.command()
def evaluate_tracks(
    top_k: int = DEFAULT_TOP_K,
    folds: int = 1,
    include_listened: bool = typer.Option(
        False,
        "--include-listened/--exclude-listened",
        help="Include or exclude listened tracks when evaluating.",
    ),
    compare_baseline: bool = typer.Option(
        False,
        "--compare-baseline/--no-compare-baseline",
        help="Compare track similarity against a global-popularity baseline.",
    ),
    compare_all: bool = typer.Option(
        False,
        "--compare-all/--no-compare-all",
        help="Compare similarity, popularity, and hybrid strategies in a single pass.",
    ),
    compare_settings: str | None = typer.Option(
        None,
        "--compare-settings",
        help=(
            "A/B test track reranking settings as 'label:key=value,...;label2:...'. "
            "Same holdout for every label. Example: "
            "'control:;penalty:popularity_penalty=0.2,diversity=0.5'."
        ),
    ),
    ablations: str | None = typer.Option(
        None,
        "--ablations",
        help=(
            "Ablate each active knob of the champion ranking config "
            "'key=value,...' (e.g. 'popularity_penalty=0.2,diversity=0.5') and "
            "report per-metric impact plus knob importance."
        ),
    ),
    popularity_penalty: float = typer.Option(
        0.0,
        "--popularity-penalty",
        min=0.0,
        max=1.0,
        help="Penalize globally popular tracks during evaluation (0.0 to 1.0).",
    ),
    diversity: float = typer.Option(
        0.0,
        "--diversity",
        min=0.0,
        max=1.0,
        help="Diversify recommendations by audio features (0.0 to 1.0).",
    ),
    method: str = typer.Option(
        "similarity",
        "--method",
        help="Evaluation method: similarity or hybrid.",
    ),
    content_weight: float = typer.Option(
        DEFAULT_CONTENT_WEIGHT,
        "--content-weight",
        min=0.0,
        max=1.0,
        help="Balance hybrid tracks between artist taste and audio features.",
    ),
    learn_to_rank: bool = typer.Option(
        False,
        "--learn-to-rank/--no-learn-to-rank",
        help=(
            "Fit a lightweight ranking model on the training fold and re-rank "
            "the track candidates, reporting the additional 'ltr' arm."
        ),
    ),
    report_name: str | None = typer.Option(
        None,
        "--report-name",
        help=(
            "Name for the evaluation JSON report (stored under the reports directory)."
        ),
    ),
    report_dir: str | None = typer.Option(
        None,
        "--report-dir",
        help="Directory for the persistent evaluation or ablation report.",
    ),
) -> None:
    """Evaluate track similarity with repeated per-user holdout splits."""
    if compare_settings is not None and (compare_baseline or compare_all):
        raise typer.BadParameter(
            "--compare-settings cannot be combined with"
            " --compare-baseline or --compare-all."
        )
    if ablations is not None and (
        compare_settings is not None or compare_baseline or compare_all or learn_to_rank
    ):
        raise typer.BadParameter(
            "--ablations cannot be combined with --compare-settings,"
            " --compare-baseline, --compare-all, or --learn-to-rank."
        )
    resolved_report_dir = Path(report_dir) if report_dir is not None else REPORTS_DIR
    try:
        df = load_and_validate_track_interactions(RAW_TRACK_DATA_PATH)
        metadata_df = load_and_validate_track_metadata(RAW_TRACK_METADATA_PATH, df)
        compare_metrics: dict[str, dict[str, float]] | None = None
        single_metrics: dict[str, float] | dict[str, dict[str, float]] | None = None
        ablation_arm_metrics: dict[str, dict[str, float]] | None = None
        ablation_report_path: Path | None = None
        if ablations is not None:
            champion = _parse_parameter_value_dict(ablations)
            ablation_arm_metrics, _, _ = ablate_track_parameter_settings(
                df,
                metadata_df,
                champion=champion,
                top_k=top_k,
                folds=folds,
                method=method,
                content_weight=content_weight,
            )
            ablation_report_path = write_ablation_report(
                ablation_arm_metrics,
                resolved_report_dir,
                report_name=report_name or "track_ablation_importance",
            )
        elif compare_settings is not None:
            parameter_sets = _parse_parameter_settings(compare_settings)
            compare_metrics = compare_track_parameter_settings(
                df,
                metadata_df,
                top_k=top_k,
                parameter_sets=parameter_sets,
                folds=folds,
            )
        else:
            single_metrics = evaluate_track_holdout(
                df,
                metadata_df,
                top_k=top_k,
                folds=folds,
                include_listened=include_listened,
                compare_baseline=compare_baseline,
                compare_all=compare_all,
                popularity_penalty=popularity_penalty,
                diversity=diversity,
                method=method,
                content_weight=content_weight,
                learn_to_rank=learn_to_rank,
            )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    if ablations is not None:
        assert ablation_arm_metrics is not None
        typer.echo(f"Ablation over {folds} fold(s):")
        champion_metrics = ablation_arm_metrics["champion"]
        _print_track_metric_row("Champion", champion_metrics, top_k)
        for label, label_metrics in ablation_arm_metrics.items():
            if label == "champion":
                continue
            _print_track_metric_row(label, label_metrics, top_k)
        _, ranking = ablation_importances(ablation_arm_metrics)
        typer.echo("Knob importance (absolute per-metric impact vs champion):")
        for knob, impact in ranking:
            typer.echo(f"  {knob}: {impact:.4f}")
        typer.echo(f"Ablation report written to: {ablation_report_path}")
    elif compare_metrics is not None:
        typer.echo(f"Track evaluation over {folds} fold(s):")
        for label, label_metrics in compare_metrics.items():
            _print_track_metric_row(label, label_metrics, top_k)
        winners = select_winning_strategies(compare_metrics)
        typer.echo("Winners by metric:")
        for metric, label in winners.items():
            typer.echo(f"  {metric}: {label}")
        best_label, wins = strategy_leaderboard(compare_metrics)[0]
        typer.echo(f"Overall: {best_label} won {wins} of {len(winners)} metrics.")
    elif compare_all:
        typer.echo(f"Track evaluation over {folds} fold(s):")
        arm_metrics = cast(dict[str, dict[str, float]], single_metrics)
        for arm in ("similarity", "popularity", "hybrid"):
            _print_track_metric_row(arm.title(), arm_metrics[arm], top_k)
        if learn_to_rank:
            _print_track_metric_row("LTR", arm_metrics["ltr"], top_k)
    elif compare_baseline:
        typer.echo(f"Track evaluation over {folds} fold(s):")
        arm_metrics = cast(dict[str, dict[str, float]], single_metrics)
        for arm in ("similarity", "popularity"):
            _print_track_metric_row(arm.title(), arm_metrics[arm], top_k)
        if learn_to_rank:
            _print_track_metric_row("LTR", arm_metrics["ltr"], top_k)
    elif learn_to_rank:
        typer.echo(f"Track evaluation over {folds} fold(s):")
        arm_metrics = cast(dict[str, dict[str, float]], single_metrics)
        _print_track_metric_row("Similarity", arm_metrics["similarity"], top_k)
        _print_track_metric_row("LTR", arm_metrics["ltr"], top_k)
    else:
        typer.echo(f"Track evaluation over {folds} fold(s):")
        _print_track_metric_row(
            "Similarity", cast(dict[str, float], single_metrics), top_k, header=False
        )
    if report_name and ablations is None:
        report_data = cast(
            dict[str, float] | dict[str, dict[str, float]],
            compare_metrics if compare_metrics is not None else single_metrics,
        )
        written = write_track_report(
            report_data,
            resolved_report_dir,
            top_k=top_k,
            folds=folds,
            report_name=report_name,
        )
        typer.echo(f"Wrote track evaluation report to: {written}")


def _print_track_metric_row(
    name: str, metrics: dict[str, float], top_k: int, header: bool = True
) -> None:
    """Print one labeled row of track evaluation metrics."""
    if header:
        typer.echo(f"{name}:")
    typer.echo(f"  Precision@{top_k}: {metrics['precision_at_k']:.4f}")
    typer.echo(f"  Recall@{top_k}: {metrics['recall_at_k']:.4f}")
    typer.echo(f"  MAP@{top_k}: {metrics['map_at_k']:.4f}")
    typer.echo(f"  NDCG@{top_k}: {metrics['ndcg_at_k']:.4f}")
    typer.echo(f"  Catalog coverage: {metrics['catalog_coverage']:.4f}")
    typer.echo(f"  Average popularity: {metrics['average_popularity']:.4f}")
    typer.echo(f"  Novelty@{top_k}: {metrics['novelty_at_k']:.4f}")
    typer.echo(f"  Serendipity@{top_k}: {metrics['serendipity_at_k']:.4f}")
    typer.echo(f"  Unexpectedness@{top_k}: {metrics['unexpectedness_at_k']:.4f}")
    typer.echo(f"  Intra-list diversity: {metrics['intra_list_diversity']:.4f}")
    typer.echo(f"  Explanation coverage: {metrics['explanation_coverage']:.4f}")


@app.command()
def evaluate_surfaces(
    top_k: int = DEFAULT_TOP_K,
    folds: int = 1,
    compare_all: bool = False,
    report_name: str | None = typer.Option(
        None,
        "--report-name",
        help="Name for the surface comparison JSON report.",
    ),
    report_dir: str | None = typer.Option(
        None,
        "--report-dir",
        help="Directory for the persistent surface comparison report.",
    ),
) -> None:
    """Evaluate and compare artist and track recommendation surfaces side by side."""
    resolved_report_dir = Path(report_dir) if report_dir is not None else REPORTS_DIR
    try:
        df = load_and_validate_interactions(RAW_DATA_PATH)
        metadata_df = (
            load_and_validate_artist_metadata(RAW_METADATA_PATH, df)
            if compare_all
            else None
        )
        track_df = load_and_validate_track_interactions(RAW_TRACK_DATA_PATH)
        track_metadata_df = load_and_validate_track_metadata(
            RAW_TRACK_METADATA_PATH, track_df
        )

        artist_metrics = evaluate_repeated_holdout(
            df=df,
            top_k=top_k,
            folds=folds,
            compare_baseline=False,
            compare_all=compare_all,
            metadata_df=metadata_df,
            use_gpu=DEFAULT_USE_GPU,
        )
        track_metrics = evaluate_track_holdout(
            df=track_df,
            metadata_df=track_metadata_df,
            top_k=top_k,
            folds=folds,
            compare_baseline=False,
            compare_all=compare_all,
        )
        comparison = compare_surface_metrics(
            artist_metrics=cast(dict[str, Any], artist_metrics),
            track_metrics=cast(dict[str, Any], track_metrics),
            top_k=top_k,
            folds=folds,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"Cross-surface evaluation over {folds} fold(s) (top_k={top_k}):")
    typer.echo(f"{'Metric':<25} {'Artist (ALS)':>14} {'Track (Sim)':>14} {'Delta':>10}")
    typer.echo("-" * 65)
    for metric, stats in comparison["comparison"].items():
        typer.echo(
            f"{metric:<25} {stats['artist']:>14.4f} "
            f"{stats['track']:>14.4f} {stats['delta']:>+10.4f}"
        )
    if compare_all:
        typer.echo("\nDetailed surface arm breakdowns:")
        typer.echo("Artist surface arms:")
        for arm, arm_metrics in comparison["artist"].items():
            _print_metric_row(arm.upper(), arm_metrics, top_k)
        typer.echo("Track surface arms:")
        for arm, arm_metrics in comparison["track"].items():
            _print_track_metric_row(arm.title(), arm_metrics, top_k)

    written = write_surface_comparison_report(
        comparison,
        resolved_report_dir,
        report_name=report_name,
    )
    typer.echo(f"Surface comparison report written to: {written}")


@app.command()
def simulate_bandit(
    top_k: int = DEFAULT_TOP_K,
    rounds: int = 50,
    seed: int = 42,
    arms: str = ",".join(DEFAULT_COLD_START_ARMS),
    holdout_ratio: float = 0.25,
    alpha: float = 1.0,
    policy_type: str = typer.Option(
        "linucb",
        "--policy-type",
        help="Bandit policy algorithm: 'linucb' or 'thompson_sampling'.",
    ),
    alpha_decay: float = typer.Option(
        0.0,
        "--alpha-decay",
        help="Exploration decay rate lambda >= 0 for alpha(t) = alpha/(1 + lambda*t).",
    ),
    gamma: float = typer.Option(
        1.0,
        "--gamma",
        help="Recency discount factor gamma in range (0, 1].",
    ),
    context_features: str | None = typer.Option(
        None,
        "--context-features",
        help=(
            "Comma-separated bandit context feature names, e.g. "
            "'log_plays,mean_popularity_rank'. Overrides the "
            "MUSIC_RECOMMENDER_CONTEXT_FEATURES env var and any persisted "
            "bandit_context_features.json config."
        ),
    ),
    compare_policies: bool = typer.Option(
        False,
        "--compare-policies",
        help="Run comparative multi-policy benchmarking on identical holdouts.",
    ),
    policies: str = typer.Option(
        "linucb,thompson_sampling,epsilon_greedy",
        "--policies",
        help=(
            "Comma-separated policy types to benchmark when --compare-policies is set."
        ),
    ),
    report_name: str | None = typer.Option(
        None,
        "--report-name",
        help="Name for the bandit simulation JSON report.",
    ),
    report_dir: str | None = typer.Option(
        None,
        "--report-dir",
        help="Directory for the persistent bandit simulation report.",
    ),
    from_state: str | None = typer.Option(
        None,
        "--from-state",
        help="Path to a persisted bandit state to resume learning from (prior).",
    ),
    write_state: str | None = typer.Option(
        None,
        "--write-state",
        help="Path to persist the trained bandit state after the simulation.",
    ),
) -> None:
    """Simulate a contextual cold-start bandit against the current fallback."""
    resolved_report_dir = Path(report_dir) if report_dir is not None else REPORTS_DIR
    try:
        df = load_and_validate_interactions(RAW_DATA_PATH)
        selected_arms = tuple(arm.strip() for arm in arms.split(",") if arm.strip())
        features_arg = (
            tuple(
                feature.strip()
                for feature in context_features.split(",")
                if feature.strip()
            )
            if context_features is not None
            else None
        )
        resolved_features = resolve_context_features(
            features=features_arg,
            env=os.getenv(CONTEXT_FEATURES_ENV_VAR),
            config_path=BANDIT_CONTEXT_FEATURES_PATH,
        )

        if compare_policies:
            policy_names = tuple(p.strip() for p in policies.split(",") if p.strip())
            policy_specs = [
                {
                    "name": p,
                    "policy_type": p,
                    "alpha": alpha if p != "epsilon_greedy" else min(alpha, 0.5),
                    "alpha_decay": alpha_decay,
                    "gamma": gamma,
                }
                for p in policy_names
            ]
            comparison_report = compare_bandit_simulation_policies(
                df,
                policies=policy_specs,
                top_k=top_k,
                rounds=rounds,
                seed=seed,
                arms=selected_arms,
                holdout_ratio=holdout_ratio,
                context_features=resolved_features,
            )
            typer.echo(
                f"Multi-Policy Contextual Bandit Benchmark "
                f"(rounds={rounds}, top_k={top_k}):"
            )
            typer.echo(f"Context features: {', '.join(resolved_features)}")
            typer.echo(
                f"{'Rank':<6} {'Policy':<20} {'Cum. Reward':>12} "
                f"{'Mean Reward':>12} {'Regret':>10} {'Win Rate':>10}"
            )
            typer.echo("-" * 74)
            leaderboard = comparison_report["summary"]["leaderboard"]
            for rank, item in enumerate(leaderboard, start=1):
                p_name = item["name"]
                p_stats = comparison_report["policies"][p_name]
                typer.echo(
                    f"{rank:<6} {p_name:<20} "
                    f"{p_stats['cumulative_reward']:>12.4f} "
                    f"{p_stats['mean_reward']:>12.4f} "
                    f"{p_stats['regret']:>10.4f} "
                    f"{item['win_rate']:>9.1%}"
                )
            typer.echo("-" * 74)
            champ_name = comparison_report["summary"]["champion"]
            champ_rew = comparison_report["policies"][champ_name]["cumulative_reward"]
            typer.echo(
                f"Best performing policy: {champ_name} "
                f"(cumulative_reward={champ_rew:.4f})"
            )
            written = write_bandit_comparison_report(
                comparison_report,
                resolved_report_dir,
                report_name=report_name,
            )
            typer.echo(f"Bandit comparison report written to: {written}")
            return

        initial_state = (
            load_bandit_state(from_state) if from_state is not None else None
        )
        report = simulate_cold_start_exploration(
            df,
            top_k=top_k,
            rounds=rounds,
            seed=seed,
            arms=selected_arms,
            holdout_ratio=holdout_ratio,
            alpha=alpha,
            alpha_decay=alpha_decay,
            gamma=gamma,
            policy_type=policy_type,
            context_features=resolved_features,
            initial_state=initial_state,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    if from_state is not None:
        prior = report["config"]["prior"]
        typer.echo(
            f"Resumed from a prior state ({prior['selections']} selections, "
            f"total reward {prior['total_reward']:.4f})."
        )
    typer.echo(
        f"Cold-start exploration bandit simulation "
        f"(policy={policy_type}, top_k={top_k}):"
    )
    typer.echo(f"Context features: {', '.join(resolved_features)}")
    typer.echo(f"{'Arm':<12} {'Selected':>9} {'Cum. Reward':>12} {'Mean Reward':>12}")
    typer.echo("-" * 48)
    for arm, stats in report["arms"].items():
        typer.echo(
            f"{arm:<12} {stats['selections']:>9} {stats['total_reward']:>12.4f} "
            f"{stats['mean_reward']:>12.4f}"
        )
    summary = report["summary"]
    typer.echo("-" * 48)
    typer.echo(f"Rounds completed: {summary['rounds_completed']}")
    typer.echo(f"Cumulative reward: {summary['cumulative_reward']:.4f}")
    typer.echo(f"Best in hindsight: {summary['best_in_hindsight']:.4f}")
    typer.echo(f"Regret: {summary['regret']:.4f}")
    typer.echo(
        f"Always-popular control mean reward: "
        f"{summary['always_popular']['mean_reward']:.4f}"
    )

    written = write_bandit_report(
        report,
        resolved_report_dir,
        report_name=report_name,
    )
    typer.echo(f"Bandit simulation report written to: {written}")

    if write_state is not None:
        target_cls: Any
        if policy_type == "thompson_sampling":
            target_cls = ThompsonSamplingContextualBandit
        elif policy_type == "epsilon_greedy":
            target_cls = EpsilonGreedyContextualBandit
        else:
            target_cls = LinUCBContextualBandit

        base_state = (
            initial_state
            if initial_state is not None
            else snapshot_bandit_state(
                target_cls(
                    selected_arms,
                    len(report["config"]["context_features"]),
                    alpha=report["config"]["alpha"],
                    alpha_decay=alpha_decay,
                    context_features=report["config"]["context_features"],
                )
            )
        )
        trained = fold_bandit_state(
            base_state, feedback_from_report(report), gamma=gamma
        )
        state_path = write_bandit_state(
            trained,
            Path(write_state).parent,
            state_name=Path(write_state).stem,
        )
        typer.echo(f"Bandit state written to: {state_path}")


@app.command()
def bandit_policy(
    report_path: str = typer.Option(
        REPORTS_DIR / "bandit_simulation.json",
        "--report-path",
        help="Path to a bandit simulation JSON report to derive weights from.",
    ),
    from_state: str | None = typer.Option(
        None,
        "--from-state",
        help="Path to a bandit state JSON snapshot to derive weights directly from.",
    ),
    temperature: float = typer.Option(
        1.0,
        "--temperature",
        min=0.01,
        help="Softmax temperature scaling arm weights from mean rewards.",
    ),
    temperature_decay: float = typer.Option(
        0.0,
        "--temperature-decay",
        help="Temperature annealing decay rate lambda >= 0.",
    ),
    min_temperature: float = typer.Option(
        0.05,
        "--min-temperature",
        min=0.001,
        help="Minimum temperature floor under annealing schedule.",
    ),
    policy_name: str | None = typer.Option(
        None,
        "--policy-name",
        help="Name for the cold-start policy JSON file.",
    ),
    policy_dir: str | None = typer.Option(
        None,
        "--policy-dir",
        help="Directory for the persisted cold-start policy.",
    ),
) -> None:
    """Derive cold-start arm weights from a bandit report or state."""
    resolved_policy_dir = Path(policy_dir) if policy_dir is not None else REPORTS_DIR
    try:
        if from_state is not None:
            source_data = load_bandit_state(from_state)
            source_desc = f"state '{from_state}'"
        else:
            source_data = load_bandit_report(report_path)
            source_desc = f"report '{report_path}'"

        policy = derive_cold_start_policy(
            source_data,
            temperature=temperature,
            temperature_decay=temperature_decay,
            min_temperature=min_temperature,
        )
        written = write_cold_start_policy(
            policy,
            resolved_policy_dir,
            policy_name=policy_name,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo("Learned cold-start policy arm weights:")
    typer.echo(f"Source: {source_desc}")
    typer.echo(f"{'Arm':<12} {'Weight':>12}")
    typer.echo("-" * 26)
    for arm, weight in sorted(policy.items(), key=lambda item: (-item[1], item[0])):
        typer.echo(f"{arm:<12} {weight:>12.6f}")
    typer.echo(f"Cold-start policy written to: {written}")
    if Path(written).resolve() == COLD_START_POLICY_PATH.resolve():
        typer.echo(
            "Policy saved to the default serving location; "
            "recommend-user will now use it for unknown users."
        )


@app.command()
def bandit_eval_offline(
    feedback_path: str = typer.Option(
        BANDIT_FEEDBACK_PATH,
        "--feedback-path",
        help="Path to JSONL feedback journal for off-policy evaluation.",
    ),
    policy_type: str = typer.Option(
        "linucb",
        "--policy-type",
        help=(
            "Candidate policy algorithm: 'linucb', 'thompson_sampling', "
            "or 'epsilon_greedy'."
        ),
    ),
    alpha: float = typer.Option(
        1.0,
        "--alpha",
        help="Candidate policy exploration parameter alpha (or epsilon).",
    ),
    alpha_decay: float = typer.Option(
        0.0,
        "--alpha-decay",
        help="Exploration decay rate lambda for candidate policy.",
    ),
    from_state: str | None = typer.Option(
        None,
        "--from-state",
        help="Path to a candidate bandit state JSON snapshot to evaluate.",
    ),
    policy_path: str | None = typer.Option(
        None,
        "--policy-path",
        help="Path to a cold-start static policy weights JSON to evaluate.",
    ),
    min_propensity: float = typer.Option(
        0.01,
        "--min-propensity",
        help="Minimum propensity clipping threshold.",
    ),
    ridge_lambda: float = typer.Option(
        1.0,
        "--ridge-lambda",
        help="L2 regularization for direct method reward regression model.",
    ),
    write_report: bool = typer.Option(
        False,
        "--write-report",
        help="Persist evaluation results to a JSON report.",
    ),
    report_name: str | None = typer.Option(
        None,
        "--report-name",
        help="Name for the OPE JSON report.",
    ),
    report_dir: str | None = typer.Option(
        None,
        "--report-dir",
        help="Directory for the persistent OPE report.",
    ),
) -> None:
    """Evaluate candidate bandit policies offline using OPE (IPS/SnIPS/DM/DR)."""
    journal_path = Path(feedback_path)
    try:
        records = load_bandit_feedback(journal_path)
        if not records:
            raise ValueError(f"Feedback journal '{journal_path}' contains no records.")

        target: BaseContextualBandit | dict[str, float] | str
        if from_state is not None:
            target = BaseContextualBandit.from_state(load_bandit_state(from_state))
        elif policy_path is not None:
            target = load_cold_start_policy(policy_path)
        else:
            ctx_array = np.asarray(records[0].get("context"), dtype=float)
            dim = int(ctx_array.size)
            if dim == 0:
                raise ValueError(
                    "Logged feedback records contain empty context vectors."
                )
            behavior_props = records[0].get("behavior_propensities")
            arm_names = (
                tuple(behavior_props.keys())
                if isinstance(behavior_props, dict) and behavior_props
                else DEFAULT_COLD_START_ARMS
            )
            target_cls: Any
            if policy_type == "thompson_sampling":
                target_cls = ThompsonSamplingContextualBandit
            elif policy_type == "epsilon_greedy":
                target_cls = EpsilonGreedyContextualBandit
            else:
                target_cls = LinUCBContextualBandit
            target = target_cls(arm_names, dim, alpha=alpha, alpha_decay=alpha_decay)

        results = compute_off_policy_evaluation(
            records,
            target,
            min_propensity=min_propensity,
            ridge_lambda=ridge_lambda,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    summary = results["summary"]
    metrics = results["metrics"]
    typer.echo(f"Off-Policy Evaluation (Target Policy: {results['target_policy']}):")
    typer.echo(f"Logged records evaluated: {summary['records_evaluated']}")
    typer.echo(f"Match rate: {summary['match_rate']:.1%}")
    typer.echo(f"Effective Sample Size (ESS): {summary['effective_sample_size']:.2f}")
    typer.echo(f"Mean logged reward: {summary['logging_mean_reward']:.4f}")
    typer.echo("-" * 52)
    typer.echo(f"{'Estimator':<24} {'Value':>12} {'Std Error':>12}")
    typer.echo("-" * 52)
    estimators_table = [
        (
            "Inverse Propensity (IPS)",
            metrics["ips"].get("value"),
            metrics["ips"].get("standard_error"),
        ),
        (
            "Self-Normalized (SnIPS)",
            metrics["snips"].get("value"),
            None,
        ),
        (
            "Direct Method (DM)",
            metrics["direct_method"].get("value"),
            metrics["direct_method"].get("standard_error"),
        ),
        (
            "Doubly Robust (DR)",
            metrics["doubly_robust"].get("value"),
            metrics["doubly_robust"].get("standard_error"),
        ),
    ]
    for est, v, se in estimators_table:
        v_str = f"{v:.4f}" if v is not None else "N/A"
        se_str = f"{se:.4f}" if se is not None else "N/A"
        typer.echo(f"{est:<24} {v_str:>12} {se_str:>12}")
    typer.echo("-" * 52)

    if write_report:
        resolved_report_dir = (
            Path(report_dir) if report_dir is not None else REPORTS_DIR
        )
        written = write_ope_report(
            results,
            resolved_report_dir,
            report_name=report_name,
        )
        typer.echo(f"OPE report written to: {written}")


@app.command()
def bandit_update(
    state_path: str = typer.Option(
        BANDIT_STATE_PATH,
        "--state-path",
        help="Path to the persisted bandit state to fold feedback into.",
    ),
    report_path: str | None = typer.Option(
        None,
        "--report-path",
        help="Bandit report whose per-round observations become offline feedback.",
    ),
    journal_path: str | None = typer.Option(
        BANDIT_FEEDBACK_PATH,
        "--journal-path",
        help="Feedback journal to fold (skipped when the journal is absent).",
    ),
    output_state: str | None = typer.Option(
        None,
        "--output-state",
        help="Path to write the updated state (defaults to --state-path).",
    ),
    gamma: float = typer.Option(
        1.0,
        "--gamma",
        help="Recency discount factor gamma in range (0, 1].",
    ),
    context_features: str | None = typer.Option(
        None,
        "--context-features",
        help=(
            "Comma-separated feature names expected by the state. Verified "
            "against the state's recorded feature set when present, so folding "
            "with the wrong context dimension fails fast."
        ),
    ),
) -> None:
    """Fold observed feedback into a bandit state as its new prior.

    Offline observations come from --report-path; served observations are
    folded from the feedback journal through an idempotent sweep, so reruns
    (or a scheduled maintenance loop) never double-count already-folded
    records.
    """
    try:
        if not np.isfinite(gamma) or gamma <= 0.0 or gamma > 1.0:
            raise ValueError(f"gamma must be in the range (0, 1], got {gamma}.")
        state = load_bandit_state(state_path)
        report = load_bandit_report(report_path) if report_path else None

        if context_features is not None:
            requested_features = tuple(
                feature.strip()
                for feature in context_features.split(",")
                if feature.strip()
            )
            validate_state_context_features(state, requested_features)

        journal = (
            Path(journal_path) if journal_path is not None else BANDIT_FEEDBACK_PATH
        )
        if report is None and not journal.exists():
            raise ValueError(
                "No feedback to fold: provide --report-path or a journal file."
            )

        updated = state
        if report is not None:
            updated = fold_bandit_state(
                updated, feedback_from_report(report), gamma=gamma
            )

        if journal.exists():
            updated, sweep = sweep_bandit_journal(
                updated, load_bandit_feedback(journal), gamma=gamma
            )
            typer.echo(
                f"Folded {sweep['folded_count']} pending journal record(s) "
                f"(gamma={gamma}); "
                f"{sweep['journal_length'] - sweep['offset']} remain pending."
            )

        target = Path(output_state) if output_state is not None else Path(state_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(updated, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo("Bandit state after folding feedback:")
    typer.echo(f"{'Arm':<12} {'Selected':>9} {'Cum. Reward':>12} {'Mean Reward':>12}")
    typer.echo("-" * 48)
    for arm, stats in updated["arms"].items():
        selections = stats["selections"]
        total_reward = stats["rewards"]
        mean_reward = total_reward / selections if selections else 0.0
        typer.echo(
            f"{arm:<12} {selections:>9} {total_reward:>12.4f} {mean_reward:>12.4f}"
        )
    typer.echo(f"Updated bandit state written to: {target}")


@app.command()
def bandit_status(
    state_path: str = typer.Option(
        str(BANDIT_STATE_PATH),
        "--state-path",
        help="Path to the persisted bandit state to inspect.",
    ),
    journal_path: str = typer.Option(
        str(BANDIT_FEEDBACK_PATH),
        "--journal-path",
        help="Feedback journal to account for in the summary.",
    ),
    policy_path: str = typer.Option(
        str(COLD_START_POLICY_PATH),
        "--policy-path",
        help="Cold-start policy file to report as active.",
    ),
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Emit JSON output for monitoring pipelines.",
    ),
) -> None:
    """Report the cold-start bandit lifecycle (state, policy, journal, folds)."""
    state_path_obj, journal_path_obj = Path(state_path), Path(journal_path)
    try:
        state = load_bandit_state(state_path) if state_path_obj.exists() else None
        journal = (
            load_bandit_feedback(journal_path) if journal_path_obj.exists() else []
        )
        policy = (
            load_cold_start_policy(policy_path) if Path(policy_path).exists() else None
        )
        summary = summarize_bandit_lifecycle(
            state=state, policy=policy, feedback=journal
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    if as_json:
        typer.echo(json.dumps(summary, indent=2))
        return

    typer.echo("Cold-start bandit lifecycle:")
    if summary["available"]:
        typer.echo(f"State: available ({state_path_obj})")
        st_info = summary["state"]
        pol_type = st_info.get("policy_type", "linucb")
        alpha_val = st_info.get("alpha", 1.0)
        decay_val = st_info.get("alpha_decay", 0.0)
        eff_alpha = st_info.get("effective_alpha", alpha_val)
        typer.echo(
            f"Policy model: {pol_type} (alpha={alpha_val}, "
            f"alpha_decay={decay_val}, effective_alpha={eff_alpha})"
        )
    else:
        typer.echo("State: none (run simulate-bandit --write-state or bandit-update)")
    recorded_features = None
    if summary["available"] and summary["state"]:
        recorded_features = summary["state"].get("context_features")
    active_features = (
        tuple(recorded_features)
        if recorded_features
        else resolve_context_features(
            env=os.getenv(CONTEXT_FEATURES_ENV_VAR),
            config_path=BANDIT_CONTEXT_FEATURES_PATH,
        )
    )
    typer.echo(
        f"Context features ({len(active_features)}): {', '.join(active_features)}"
    )
    typer.echo(f"{'Arm':<12} {'Selected':>9} {'Cum. Reward':>12} {'Mean Reward':>12}")
    typer.echo("-" * 48)
    arms = summary["state"]["arms"] if summary["available"] else {}
    for arm, stats in arms.items():
        typer.echo(
            f"{arm:<12} {stats['selections']:>9} {stats['total_reward']:>12.4f} "
            f"{stats['mean_reward']:>12.4f}"
        )
    if summary["policy"]:
        typer.echo(
            "Policy: "
            + " | ".join(
                f"{arm} {weight:.4f}" for arm, weight in summary["policy"].items()
            )
        )
    else:
        typer.echo("Policy: none (cold start serves popular items)")
    last_fold = summary["last_fold"]
    if last_fold:
        typer.echo(
            f"Journal: {summary['journal']['length']} record(s), "
            f"{summary['journal']['pending']} pending (last fold {last_fold['at']})"
        )
    else:
        typer.echo(
            f"Journal: {summary['journal']['length']} record(s), "
            f"{summary['journal']['pending']} pending (no fold yet)"
        )


@app.command()
def bandit_observability(
    state_path: str = typer.Option(
        str(BANDIT_STATE_PATH),
        "--state-path",
        help="Path to the persisted bandit state to inspect.",
    ),
    journal_path: str = typer.Option(
        str(BANDIT_FEEDBACK_PATH),
        "--journal-path",
        help="Path to the feedback journal.",
    ),
    snapshot_dir: str = typer.Option(
        str(BANDIT_SNAPSHOTS_DIR),
        "--snapshot-dir",
        help="Directory where bandit snapshots are stored.",
    ),
    policy_path: str = typer.Option(
        str(COLD_START_POLICY_PATH),
        "--policy-path",
        help="Cold-start policy file to evaluate.",
    ),
    include_ope: bool = typer.Option(
        False,
        "--include-ope",
        help="Calculate and include off-policy evaluation on the feedback journal.",
    ),
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Emit JSON output for monitoring systems.",
    ),
) -> None:
    """Report observability telemetry across streaming, maintenance, and guardrails."""
    st_path_obj = Path(state_path)
    j_path_obj = Path(journal_path)
    sn_dir_obj = Path(snapshot_dir)
    pol_path_obj = Path(policy_path)

    state = load_bandit_state(st_path_obj) if st_path_obj.exists() else None
    journal = load_bandit_feedback(j_path_obj) if j_path_obj.exists() else []
    snapshots = list_bandit_snapshots(sn_dir_obj) if sn_dir_obj.exists() else []
    champ_path = get_champion_snapshot(sn_dir_obj) if sn_dir_obj.exists() else None
    champ_name = champ_path.name if champ_path is not None else None

    warnings: list[str] = []
    if not state:
        warnings.append("No active bandit state file found.")
    pending = pending_feedback_count(state, journal) if state else len(journal)
    if pending >= 50:
        warnings.append(f"{pending} pending feedback records waiting to be folded.")

    health_status = "healthy" if not warnings else "degraded"

    ope_data: dict[str, Any] | None = None
    if include_ope:
        if not journal:
            ope_data = {"available": False, "reason": "No feedback records found."}
        else:
            pol = (
                load_cold_start_policy(pol_path_obj)
                if pol_path_obj.exists()
                else "popular"
            )
            try:
                ope_data = compute_off_policy_evaluation(journal, pol)
            except Exception as ope_err:
                ope_data = {"available": False, "error": str(ope_err)}

    st_cfg = state.get("config", {}) if state else {}
    pol_model = str(st_cfg.get("policy_type", "linucb")) if state else None
    alpha_val = float(st_cfg.get("alpha", 1.0)) if state else None
    ctx_feat: list[str] = list(state.get("context_features") or []) if state else []
    total_sel = (
        sum(
            int(arm.get("selections", 0))
            for arm in state.get("arms", {}).values()
            if isinstance(arm, dict)
        )
        if state
        else 0
    )

    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "health": {
            "status": health_status,
            "warnings": warnings,
        },
        "state": {
            "available": state is not None,
            "path": str(st_path_obj),
            "policy_type": pol_model,
            "alpha": alpha_val,
            "context_features": ctx_feat if state else None,
            "total_selections": total_sel,
        },
        "journal": {
            "path": str(j_path_obj),
            "total_records": len(journal),
            "pending_records": pending,
        },
        "snapshots": {
            "directory": str(sn_dir_obj),
            "total_count": len(snapshots),
            "champion": champ_name,
            "latest": snapshots[0]["filename"] if snapshots else None,
        },
        "off_policy_evaluation": ope_data,
    }

    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return

    typer.echo("Bandit Observability Diagnostics:")
    typer.echo("=================================")
    if state:
        typer.echo(f"State: available ({st_path_obj})")
        typer.echo(f"  Policy model: {pol_model} (alpha={alpha_val})")
        typer.echo(f"  Context features ({len(ctx_feat)}): {', '.join(ctx_feat)}")
        typer.echo(f"  Total selections: {total_sel}")
    else:
        typer.echo("State: unavailable (run simulate-bandit or bandit-update)")

    typer.echo(f"Journal: {j_path_obj}")
    typer.echo(f"  Total records: {len(journal)}, Pending records: {pending}")

    typer.echo(f"Snapshots: {sn_dir_obj} ({len(snapshots)} total)")
    typer.echo(f"  Champion: {champ_name or 'none'}")
    if snapshots:
        typer.echo(f"  Latest: {snapshots[0]['filename']}")

    typer.echo(f"Health: {health_status} ({len(warnings)} warning(s))")
    for w in warnings:
        typer.echo(f"  - Warning: {w}")

    if include_ope and ope_data:
        typer.echo("Off-Policy Evaluation (OPE):")
        if ope_data.get("available") is False:
            err_msg = ope_data.get("reason") or ope_data.get("error")
            typer.echo(f"  OPE unavailable: {err_msg}")
        else:
            summ = ope_data.get("summary", {})
            mets = ope_data.get("metrics", {})
            typer.echo(f"  Target policy: {ope_data.get('target_policy')}")
            typer.echo(f"  Records evaluated: {summ.get('records_evaluated')}")
            typer.echo(f"  Effective sample size: {summ.get('effective_sample_size')}")
            for m_key, m_val in mets.items():
                if isinstance(m_val, dict):
                    v = m_val.get("value")
                    ci = m_val.get("ci_95")
                    if ci and v is not None:
                        typer.echo(
                            f"    {m_key.upper():<14}: {v:.4f} "
                            f"(95% CI: [{ci[0]:.4f}, {ci[1]:.4f}])"
                        )
                    elif v is not None:
                        typer.echo(f"    {m_key.upper():<14}: {v:.4f}")


@app.command()
def bandit_context(
    features: str | None = typer.Option(
        None,
        "--set",
        help="Comma-separated feature names to persist as the active set.",
    ),
    config_path: str = typer.Option(
        BANDIT_CONTEXT_FEATURES_PATH,
        "--config-path",
        help="Path to the bandit context feature config to inspect or update.",
    ),
) -> None:
    """Show or update the active bandit context feature set.

    Without --set, prints the effective feature set by precedence (env var,
    then the persisted config, then the project default) together with its
    source. With --set, validates and persists the feature names as the
    project's active config.
    """
    config = Path(config_path)
    try:
        if features is not None:
            names = tuple(part.strip() for part in features.split(",") if part.strip())
            save_bandit_context_features(names, config)
            typer.echo(
                f"Bandit context features saved to: {config} ({', '.join(names)})."
            )
            return
        resolved = resolve_context_features(
            env=os.getenv(CONTEXT_FEATURES_ENV_VAR),
            config_path=config,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    if os.getenv(CONTEXT_FEATURES_ENV_VAR):
        source = "environment variable MUSIC_RECOMMENDER_CONTEXT_FEATURES"
    elif config.exists():
        source = f"persisted config ({config})"
    else:
        source = "project default"
    typer.echo(f"Bandit context features ({len(resolved)}): {', '.join(resolved)}")
    typer.echo(f"Source: {source}.")


@app.command()
def record_bandit_feedback(
    context: str = typer.Option(
        ...,
        "--context",
        help="Comma-separated context feature values served for the request.",
    ),
    arm: str = typer.Option(
        ...,
        "--arm",
        help="Arm the service chose for this request.",
    ),
    reward: float = typer.Option(
        ...,
        "--reward",
        help="Engagement reward observed for the served recommendation.",
    ),
    user_id: str | None = typer.Option(
        None,
        "--user-id",
        help="Optional identifier of the served user.",
    ),
    journal_path: str = typer.Option(
        BANDIT_FEEDBACK_PATH,
        "--journal-path",
        help="Feedback journal to append the observation to.",
    ),
) -> None:
    """Record a served-request bandit observation into the feedback journal."""
    try:
        parsed = [float(value.strip()) for value in context.split(",") if value.strip()]
        record = {"context": parsed, "arm": arm, "reward": reward}
        if user_id:
            record["user_id"] = user_id
        journal = append_bandit_feedback(record, journal_path)
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    typer.echo(
        f"Recorded reward {reward:.4f} for arm '{arm}' into feedback journal: {journal}"
    )


@app.command()
def bandit_snapshot(
    create: bool = typer.Option(
        False,
        "--create",
        help="Create a new timestamped snapshot of the bandit state.",
    ),
    label: str | None = typer.Option(
        None,
        "--label",
        help="Optional label to attach to the created snapshot.",
    ),
    list_snapshots: bool = typer.Option(
        False,
        "--list",
        help="List existing bandit state snapshots.",
    ),
    restore: str | None = typer.Option(
        None,
        "--restore",
        help="Path to snapshot file to restore into the active bandit state.",
    ),
    prune: int | None = typer.Option(
        None,
        "--prune",
        help="Prune older snapshots keeping the specified number of newest snapshots.",
    ),
    tag_champion: str | None = typer.Option(
        None,
        "--tag-champion",
        help="Path to snapshot file to pin as verified champion.",
    ),
    state_path: str = typer.Option(
        str(BANDIT_STATE_PATH),
        "--state-path",
        help="Path to the active bandit state file.",
    ),
    snapshot_dir: str = typer.Option(
        str(BANDIT_SNAPSHOTS_DIR),
        "--snapshot-dir",
        help="Directory where snapshots are saved and listed.",
    ),
) -> None:
    """Manage cold-start bandit state snapshots (create, list, restore, prune)."""
    sn_dir = Path(snapshot_dir)
    st_path = Path(state_path)

    try:
        if create:
            state = load_bandit_state(st_path)
            created = save_bandit_snapshot(state, snapshot_dir=sn_dir, label=label)
            typer.echo(f"Bandit state snapshot saved to: {created}")
            return

        if tag_champion is not None:
            tagged = tag_champion_snapshot(Path(tag_champion), snapshot_dir=sn_dir)
            typer.echo(f"Tagged snapshot as verified champion: {tagged}")
            return

        if restore is not None:
            restored = restore_bandit_snapshot(Path(restore), target_state_path=st_path)
            typer.echo(f"Restored snapshot '{restore}' into active state: {restored}")
            return

        if prune is not None:
            deleted = prune_bandit_snapshots(sn_dir, max_keep=prune)
            typer.echo(
                f"Pruned {len(deleted)} snapshot(s), keeping {prune} newest in: "
                f"{sn_dir}"
            )
            return

        # default or explicit --list
        snapshots = list_bandit_snapshots(sn_dir)
        if not snapshots:
            typer.echo(f"No bandit state snapshots found in: {sn_dir}")
            return

        typer.echo(f"Bandit state snapshots ({len(snapshots)}) in {sn_dir}:")
        typer.echo(
            f"{'Filename':<36} {'Created At':<22} {'Label':<15} "
            f"{'Champion':<10} {'Selections':>10}"
        )
        typer.echo("-" * 98)
        for s in snapshots:
            fn = s["filename"]
            ca = s["created_at"] or "-"
            lbl = s["label"] or "-"
            champ = "yes" if s.get("is_champion") else "no"
            sel = s["total_selections"]
            typer.echo(f"{fn:<36} {ca:<22} {lbl:<15} {champ:<10} {sel:>10}")
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error


@app.command()
def bandit_rollback(
    snapshot_path: str | None = typer.Option(
        None,
        "--snapshot-path",
        help="Explicit snapshot file to roll back to (defaults to champion snapshot).",
    ),
    state_path: str = typer.Option(
        str(BANDIT_STATE_PATH),
        "--state-path",
        help="Path to the active bandit state file to overwrite.",
    ),
    snapshot_dir: str = typer.Option(
        str(BANDIT_SNAPSHOTS_DIR),
        "--snapshot-dir",
        help="Directory to search for champion snapshot.",
    ),
    update_policy: bool = typer.Option(
        True,
        "--update-policy",
        help="Whether to derive and overwrite the active cold-start policy file.",
    ),
    policy_path: str = typer.Option(
        str(COLD_START_POLICY_PATH),
        "--policy-path",
        help="Path to write updated policy JSON if --update-policy is set.",
    ),
) -> None:
    """Roll back the active bandit state to a champion or specified snapshot."""
    st_path = Path(state_path)
    sn_dir = Path(snapshot_dir)
    pol_path = Path(policy_path)

    try:
        res = rollback_bandit_state(
            target_state_path=st_path,
            snapshot_path=Path(snapshot_path) if snapshot_path is not None else None,
            snapshot_dir=sn_dir,
        )
        is_champ_str = "yes" if res["is_champion"] else "no"
        lbl_str = res["label"] or "none"
        typer.echo(
            f"Rolled back bandit state to: {res['restored_from']} "
            f"(champion={is_champ_str}, label={lbl_str})"
        )
        if update_policy:
            restored_state = load_bandit_state(st_path)
            new_policy = derive_cold_start_policy(restored_state)
            pol_path.parent.mkdir(parents=True, exist_ok=True)
            pol_path.write_text(
                json.dumps(new_policy, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            typer.echo(f"Refreshed active cold-start policy at: {pol_path}")
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error


@app.command()
def bandit_drift(
    reference: str | None = typer.Option(
        None,
        "--reference",
        help="Reference snapshot or prior state path (defaults to champion/newest).",
    ),
    state_path: str = typer.Option(
        str(BANDIT_STATE_PATH),
        "--state-path",
        help="Path to the current bandit state to evaluate.",
    ),
    snapshot_dir: str = typer.Option(
        str(BANDIT_SNAPSHOTS_DIR),
        "--snapshot-dir",
        help="Directory to look up snapshots when --reference is omitted.",
    ),
    check_safety: bool = typer.Option(
        False,
        "--check-safety",
        help="Evaluate drift against safety guardrails and exit 1 on violation.",
    ),
    max_l2: float = typer.Option(
        DEFAULT_BANDIT_DRIFT_MAX_L2,
        "--max-l2",
        help="Maximum allowable L2 parameter drift threshold.",
    ),
    min_cosine: float = typer.Option(
        DEFAULT_BANDIT_DRIFT_MIN_COSINE,
        "--min-cosine",
        help="Minimum allowable cosine similarity threshold.",
    ),
    max_reward_drop: float = typer.Option(
        DEFAULT_BANDIT_DRIFT_MAX_REWARD_DROP,
        "--max-reward-drop",
        help="Maximum allowable mean reward drop threshold.",
    ),
) -> None:
    """Compute and display parameter and metric drift between bandit states."""
    st_path = Path(state_path)
    sn_dir = Path(snapshot_dir)
    try:
        current_state = load_bandit_state(st_path)
        if reference is not None:
            ref_path = Path(reference)
            if not ref_path.is_file():
                candidate = sn_dir / ref_path.name
                if candidate.is_file():
                    ref_path = candidate
                else:
                    raise FileNotFoundError(
                        f"Reference snapshot not found: {reference}"
                    )
        else:
            champ = get_champion_snapshot(sn_dir)
            if champ is not None and champ.is_file():
                ref_path = champ
            else:
                snapshots = list_bandit_snapshots(sn_dir)
                if snapshots:
                    ref_path = Path(snapshots[0]["path"])
                else:
                    raise FileNotFoundError(
                        "No reference state provided and no snapshots found in "
                        f"'{sn_dir}' to compare against."
                    )
        ref_state = load_bandit_snapshot(ref_path)
        drift = compute_bandit_drift(ref_state, current_state)
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error

    summary = drift["summary"]
    typer.echo(f"Bandit state drift (reference: {ref_path.name}):")
    typer.echo(
        f"{'Arm':<12} {'L2 Drift':>10} {'Cosine Sim':>11} {'Delta Sel':>10} "
        f"{'Delta Rew':>11} {'Delta Mean':>11}"
    )
    typer.echo("-" * 70)
    for arm, d in drift["arms"].items():
        typer.echo(
            f"{arm:<12} {d['l2_drift']:>10.4f} {d['cosine_similarity']:>11.4f} "
            f"{d['delta_selections']:>10} {d['delta_rewards']:>11.4f} "
            f"{d['delta_mean_reward']:>11.4f}"
        )
    typer.echo("-" * 70)
    typer.echo(
        f"Summary: max L2 drift={summary['max_l2_drift']:.4f}, "
        f"mean L2 drift={summary['mean_l2_drift']:.4f}, "
        f"dominant arm={summary['dominant_arm_a']} -> {summary['dominant_arm_b']} "
        f"(changed={'yes' if summary['dominant_arm_changed'] else 'no'}), "
        f"drift detected={'yes' if summary['has_drift'] else 'no'}"
    )

    if check_safety:
        thresholds = DriftSafetyThresholds(
            max_l2_drift=max_l2,
            min_cosine_similarity=min_cosine,
            max_reward_drop=max_reward_drop,
        )
        safety = evaluate_drift_safety(
            target=current_state,
            baseline=ref_state,
            thresholds=thresholds,
            reference_snapshot=ref_path.name,
        )
        typer.echo("\nDrift Safety Evaluation:")
        if safety.is_safe:
            typer.secho(
                "PASSED: Drift is within safe operating thresholds.",
                fg=typer.colors.GREEN,
            )
        else:
            typer.secho(
                f"FAILED: Drift safety guardrails violated "
                f"({len(safety.violations)} violation(s)):",
                fg=typer.colors.RED,
                err=True,
            )
            for v in safety.violations:
                typer.secho(f"  - {v}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)


@app.command()
def bandit_sweep(
    state_path: str = typer.Option(
        str(BANDIT_STATE_PATH),
        "--state-path",
        help="Path to the active bandit state file.",
    ),
    journal_path: str = typer.Option(
        str(BANDIT_FEEDBACK_PATH),
        "--journal-path",
        help="Path to the feedback journal.",
    ),
    threshold: int = typer.Option(
        1,
        "--threshold",
        help="Minimum pending feedback records required to execute a fold.",
    ),
    interval: float = typer.Option(
        5.0,
        "--interval",
        help="Poll interval in seconds when running in --loop mode.",
    ),
    loop: bool = typer.Option(
        False,
        "--loop",
        help="Run continuously as a daemon, sweeping pending feedback periodically.",
    ),
    gamma: float = typer.Option(
        1.0,
        "--gamma",
        help="Recency discount factor gamma in range (0, 1].",
    ),
    snapshot_on_sweep: bool = typer.Option(
        False,
        "--snapshot-on-sweep",
        help="Automatically create a state snapshot when new records are folded.",
    ),
    snapshot_dir: str = typer.Option(
        str(BANDIT_SNAPSHOTS_DIR),
        "--snapshot-dir",
        help="Directory where snapshots are saved if --snapshot-on-sweep is active.",
    ),
    enable_guardrails: bool = typer.Option(
        False,
        "--enable-guardrails",
        help="Enable drift safety guardrails evaluation after folding.",
    ),
    auto_rollback: bool = typer.Option(
        False,
        "--auto-rollback",
        help="Automatically revert state if drift safety guardrails are violated.",
    ),
    max_l2: float = typer.Option(
        DEFAULT_BANDIT_DRIFT_MAX_L2,
        "--max-l2",
        help="Maximum allowable L2 drift threshold for guardrails.",
    ),
    min_cosine: float = typer.Option(
        DEFAULT_BANDIT_DRIFT_MIN_COSINE,
        "--min-cosine",
        help="Minimum allowable cosine similarity threshold for guardrails.",
    ),
    max_reward_drop: float = typer.Option(
        DEFAULT_BANDIT_DRIFT_MAX_REWARD_DROP,
        "--max-reward-drop",
        help="Maximum allowable mean reward drop threshold for guardrails.",
    ),
) -> None:
    """Automate online bandit journal sweeps (one-off or recurring loop)."""
    import time

    if threshold < 1:
        typer.secho(
            "Error: --threshold must be a positive integer.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    if interval <= 0:
        typer.secho(
            "Error: --interval must be a positive number.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    if not np.isfinite(gamma) or gamma <= 0.0 or gamma > 1.0:
        typer.secho(
            f"Error: gamma must be in the range (0, 1], got {gamma}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    st_p = Path(state_path)
    j_p = Path(journal_path)
    sn_dir = Path(snapshot_dir)

    def _execute_sweep_step() -> int:
        if not st_p.exists() or not j_p.exists():
            return 0
        state = load_bandit_state(st_p)
        feedback = load_bandit_feedback(j_p)
        pending = pending_feedback_count(state, feedback)
        if pending < threshold:
            return 0
        updated, sweep = sweep_bandit_journal(state, feedback, gamma=gamma)
        folded = int(sweep.get("folded_count", 0))

        if enable_guardrails and folded > 0:
            champ = get_champion_snapshot(sn_dir)
            ref_st = load_bandit_snapshot(champ) if champ and champ.is_file() else state
            ref_nm = champ.name if champ and champ.is_file() else "prior_state"
            drift_thresh = DriftSafetyThresholds(
                max_l2_drift=max_l2,
                min_cosine_similarity=min_cosine,
                max_reward_drop=max_reward_drop,
            )
            drift_res = evaluate_drift_safety(
                target=updated,
                baseline=ref_st,
                thresholds=drift_thresh,
                reference_snapshot=ref_nm,
            )
            if not drift_res.is_safe:
                typer.secho(
                    f"Warning: Drift safety guardrails violated "
                    f"({len(drift_res.violations)} violation(s)):",
                    fg=typer.colors.YELLOW,
                    err=True,
                )
                for v in drift_res.violations:
                    typer.secho(f"  - {v}", fg=typer.colors.YELLOW, err=True)
                if auto_rollback:
                    typer.secho(
                        "Auto-rollback active: reverted state changes.",
                        fg=typer.colors.RED,
                    )
                    return 0

        st_p.write_text(
            json.dumps(updated, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        typer.echo(
            f"Folded {folded} pending feedback record(s) (gamma={gamma}) into: {st_p}"
        )
        if snapshot_on_sweep:
            snap = save_bandit_snapshot(
                updated, snapshot_dir=sn_dir, label="auto_sweep"
            )
            typer.echo(f"Created automatic snapshot: {snap}")
        return folded

    try:
        if not loop:
            if not st_p.exists():
                raise FileNotFoundError(f"Bandit state not found: {st_p}")
            if not j_p.exists():
                typer.echo(f"Feedback journal not found: {j_p}. No records to sweep.")
                return
            state = load_bandit_state(st_p)
            feedback = load_bandit_feedback(j_p)
            pending = pending_feedback_count(state, feedback)
            if pending < threshold:
                typer.echo(
                    f"Pending records ({pending}) below threshold ({threshold}). "
                    "No sweep executed."
                )
                return
            _execute_sweep_step()
            return

        typer.echo(
            f"Starting bandit sweep daemon (interval={interval}s, "
            f"threshold={threshold})... Press Ctrl+C to stop."
        )
        while True:
            try:
                _execute_sweep_step()
            except Exception as loop_err:
                typer.secho(
                    f"Warning during sweep iteration: {loop_err}",
                    fg=typer.colors.YELLOW,
                )
            time.sleep(interval)
    except KeyboardInterrupt:
        typer.echo("\nBandit sweep daemon stopped.")
    except (FileNotFoundError, ValueError) as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error


def _write_maintenance_heartbeat(heartbeat_path: str | Path, worker: Any) -> None:
    """Write the maintenance daemon heartbeat file for freshness-based health checks.

    The heartbeat records an epoch timestamp plus the worker's metrics snapshot
    so container health checks (and operators) can verify the daemon loop is
    alive without the process exposing an HTTP endpoint.
    """
    import time

    path = Path(heartbeat_path)
    metrics: dict[str, Any] = {}
    if worker is not None:
        try:
            metrics = worker.get_metrics().to_dict()
        except Exception:  # pragma: no cover - metrics are best-effort
            metrics = {}
    payload: dict[str, Any] = {"timestamp": time.time(), "running": True, **metrics}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@app.command()
def maintenance_daemon(
    artifact_path: str = typer.Option(
        str(ARTIFACT_BUNDLE_PATH),
        "--artifact-path",
        help="Path to the trained artifact bundle.",
    ),
    interval: float = typer.Option(
        3600.0,
        "--interval",
        help="Maintenance sweep interval in seconds.",
    ),
    heartbeat_path: str | None = typer.Option(
        None,
        "--heartbeat-path",
        help=(
            "Optional path for a JSON heartbeat file written every cycle so "
            "container health checks can verify loop liveness without HTTP."
        ),
    ),
    threshold: int = typer.Option(
        1,
        "--threshold",
        help="Minimum pending feedback records required to execute a fold.",
    ),
    gamma: float = typer.Option(
        1.0,
        "--gamma",
        help="Recency discount factor gamma in range (0, 1].",
    ),
    snapshot_on_sweep: bool = typer.Option(
        False,
        "--snapshot-on-sweep",
        help="Automatically create a state snapshot when new records are folded.",
    ),
    snapshot_dir: str = typer.Option(
        str(BANDIT_SNAPSHOTS_DIR),
        "--snapshot-dir",
        help="Directory where snapshots are saved if --snapshot-on-sweep is active.",
    ),
    enable_guardrails: bool = typer.Option(
        False,
        "--enable-guardrails",
        help="Enable drift safety guardrails evaluation after folding.",
    ),
    auto_rollback: bool = typer.Option(
        False,
        "--auto-rollback",
        help="Automatically revert state if drift safety guardrails are violated.",
    ),
    max_l2: float = typer.Option(
        DEFAULT_BANDIT_DRIFT_MAX_L2,
        "--max-l2",
        help="Maximum allowable L2 drift threshold for guardrails.",
    ),
    min_cosine: float = typer.Option(
        DEFAULT_BANDIT_DRIFT_MIN_COSINE,
        "--min-cosine",
        help="Minimum allowable cosine similarity threshold for guardrails.",
    ),
    max_reward_drop: float = typer.Option(
        DEFAULT_BANDIT_DRIFT_MAX_REWARD_DROP,
        "--max-reward-drop",
        help="Maximum allowable mean reward drop threshold for guardrails.",
    ),
) -> None:
    """Start the bandit maintenance daemon for scheduled feedback folding."""
    from music_recommender.service import RecommenderService

    if interval <= 0:
        typer.secho(
            "Error: --interval must be a positive number.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    if threshold < 1:
        typer.secho(
            "Error: --threshold must be a positive integer.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    if not np.isfinite(gamma) or gamma <= 0.0 or gamma > 1.0:
        typer.secho(
            f"Error: gamma must be in the range (0, 1], got {gamma}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    service = RecommenderService.from_artifacts(
        artifact_path=artifact_path,
        enable_maintenance=True,
        maintenance_interval_seconds=interval,
    )
    worker = service.maintenance_worker
    if worker is None:
        typer.secho(
            "Error: Failed to create maintenance worker.", fg=typer.colors.RED, err=True
        )
        raise typer.Exit(code=1)

    # Override worker settings from CLI options
    worker.min_pending_records = threshold
    worker.gamma = gamma
    worker.snapshot_on_sweep = snapshot_on_sweep
    worker.snapshot_dir = Path(snapshot_dir)
    worker.drift_guardrails_enabled = enable_guardrails
    worker.auto_rollback_on_drift = auto_rollback
    worker.drift_thresholds = DriftSafetyThresholds(
        max_l2_drift=max_l2,
        min_cosine_similarity=min_cosine,
        max_reward_drop=max_reward_drop,
    )

    typer.echo(
        f"Starting maintenance daemon (interval={interval}s, threshold={threshold})... "
        "Press Ctrl+C to stop."
    )
    import time

    heartbeat = Path(heartbeat_path) if heartbeat_path else None
    try:
        while True:
            if heartbeat is not None:
                _write_maintenance_heartbeat(heartbeat, service.maintenance_worker)
            time.sleep(interval)
    except KeyboardInterrupt:
        typer.echo("\nMaintenance daemon stopped.")
    finally:
        service.stop_maintenance()


@app.command()
def maintenance_status(
    artifact_path: str = typer.Option(
        str(ARTIFACT_BUNDLE_PATH),
        "--artifact-path",
        help="Path to the trained artifact bundle.",
    ),
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Emit JSON output for monitoring pipelines.",
    ),
) -> None:
    """Report the maintenance worker status and metrics."""
    from music_recommender.service import RecommenderService

    service = RecommenderService.from_artifacts(
        artifact_path=artifact_path,
        enable_maintenance=True,
    )
    status = service.maintenance_status()
    if status is None:
        typer.secho("Maintenance worker not active.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=0)

    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return

    typer.echo("Bandit Maintenance Worker Status:")
    typer.echo(f"  Running: {status.get('is_running', False)}")
    typer.echo(f"  Interval: {status.get('interval_seconds', 0)}s")
    typer.echo(f"  Cycles: {status.get('cycles_count', 0)}")
    typer.echo(f"  Sweeps: {status.get('sweeps_count', 0)}")
    typer.echo(f"  Records Folded: {status.get('records_folded_count', 0)}")
    typer.echo(f"  Errors: {status.get('errors_count', 0)}")
    last_sweep = status.get("last_sweep_at")
    if last_sweep:
        typer.echo(f"  Last Sweep: {last_sweep}")
    last_duration = status.get("last_sweep_duration_seconds")
    if last_duration is not None:
        typer.echo(f"  Last Duration: {last_duration:.3f}s")
    avg_duration = status.get("avg_sweep_duration_seconds")
    if avg_duration is not None:
        typer.echo(f"  Avg Duration: {avg_duration:.3f}s")


@app.command()
def trigger_fold(
    artifact_path: str = typer.Option(
        str(ARTIFACT_BUNDLE_PATH),
        "--artifact-path",
        help="Path to the trained artifact bundle.",
    ),
    state_path: str = typer.Option(
        str(BANDIT_STATE_PATH),
        "--state-path",
        help="Path to the persisted bandit state.",
    ),
    journal_path: str = typer.Option(
        str(BANDIT_FEEDBACK_PATH),
        "--journal-path",
        help="Path to the feedback journal.",
    ),
    gamma: float = typer.Option(
        1.0,
        "--gamma",
        help="Recency discount factor gamma in range (0, 1].",
    ),
) -> None:
    """Trigger an immediate bandit feedback fold (manual sweep)."""
    from music_recommender.service import RecommenderService

    if not np.isfinite(gamma) or gamma <= 0.0 or gamma > 1.0:
        typer.secho(
            f"Error: gamma must be in the range (0, 1], got {gamma}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    service = RecommenderService.from_artifacts(
        artifact_path=artifact_path,
        enable_maintenance=False,
    )
    try:
        result = service.trigger_maintenance_sweep()
        typer.echo(f"Folded {result.get('records_folded_count', 0)} record(s).")
        if result.get("errors_count", 0) > 0:
            typer.secho(
                f"Errors: {result.get('errors_count', 0)}", fg=typer.colors.YELLOW
            )
    except Exception as e:
        typer.secho(f"Error during fold: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from e


@app.command()
def export_metrics(
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help=(
                "Target file path to write exported metrics to. "
                "Defaults to standard output."
            ),
        ),
    ] = None,
    format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Export format: 'prometheus', 'json', or 'influxdb'.",
        ),
    ] = "prometheus",
    label: Annotated[
        list[str] | None,
        typer.Option(
            "--label",
            "-l",
            help=(
                "Custom label(s) to attach in 'key=value' format. "
                "Can be specified multiple times."
            ),
        ),
    ] = None,
    include_timestamps: Annotated[
        bool,
        typer.Option(
            "--include-timestamps",
            help="Whether to include current timestamp in exported metric samples.",
        ),
    ] = False,
) -> None:
    """Export recommender system metrics in Prometheus or structured JSON format."""
    normalized_format = format.strip().lower()
    if normalized_format not in ("prometheus", "json", "influxdb"):
        typer.secho(
            f"Error: Unsupported format '{format}'. "
            "Supported formats are: prometheus, json, influxdb",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        custom_labels = _parse_label_option(label)
    except ValueError as val_err:
        typer.secho(f"Error: {val_err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from val_err

    # Gracefully attempt to load the live service from artifacts; if unavailable,
    # export baseline service telemetry indicating service unavailability.
    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable for metrics export: %s", exc)
        service = None

    if normalized_format == "json":
        rendered = export_metrics_json(
            service=service,
            custom_labels=custom_labels or None,
            include_timestamps=include_timestamps,
            indent=2,
        )
    elif normalized_format == "influxdb":
        rendered = export_influxdb_metrics(
            service=service,
            custom_labels=custom_labels or None,
            include_timestamps=include_timestamps,
        )
    else:
        rendered = export_prometheus_metrics(
            service=service,
            custom_labels=custom_labels or None,
            include_timestamps=include_timestamps,
        )

    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            typer.echo(f"Metrics successfully exported to {output}")
        except OSError as os_err:
            typer.secho(
                f"Error writing metrics to {output}: {os_err}",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1) from os_err
    else:
        typer.echo(rendered, nl=False)


@app.command("validate-dashboard")
def validate_dashboard_cmd(
    dashboard: Annotated[
        Path,
        typer.Argument(
            help="Path to the Grafana dashboard JSON file to validate.",
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ] = Path("configs/grafana/dashboards/music-recommender-overview.json"),
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output validation results as a formatted JSON payload.",
        ),
    ] = False,
) -> None:
    """Validate that Grafana dashboard panels reference known Prometheus metrics."""
    result = validate_dashboard_metrics(dashboard)

    if json_output:
        typer.echo(json.dumps(result.to_dict(), indent=2))
    else:
        if result.is_valid:
            typer.secho(
                f"Validation PASSED: '{result.dashboard_title}' ({dashboard})",
                fg=typer.colors.GREEN,
                bold=True,
            )
            typer.echo(
                f"Panels: {result.total_panels} | Queries: {result.total_queries} | "
                f"Metrics: {len(result.referenced_metrics)}"
            )
        else:
            typer.secho(
                f"Validation FAILED: '{result.dashboard_title}' ({dashboard})",
                fg=typer.colors.RED,
                bold=True,
                err=True,
            )
            for err in result.errors:
                typer.secho(f" - {err}", fg=typer.colors.RED, err=True)

    if not result.is_valid:
        raise typer.Exit(code=1)


@app.command("check-alerts")
def check_alerts_cmd(
    format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'table' or 'json'.",
        ),
    ] = "table",
    firing_only: Annotated[
        bool,
        typer.Option(
            "--firing-only",
            help="Show only currently firing alerts.",
        ),
    ] = False,
    severity: Annotated[
        str | None,
        typer.Option(
            "--severity",
            "-s",
            help="Filter alerts by severity ('critical' or 'warning').",
        ),
    ] = None,
    fail_on_critical: Annotated[
        bool,
        typer.Option(
            "--fail-on-critical",
            help="Exit with code 1 if any critical alerts are firing.",
        ),
    ] = False,
    dispatch: Annotated[
        bool,
        typer.Option(
            "--dispatch/--no-dispatch",
            help="Dispatch state change notifications to configured webhook.",
        ),
    ] = False,
) -> None:
    """Evaluate alert rules against live or offline metrics and display status."""
    normalized_format = format.lower().strip()
    if normalized_format not in ("table", "json"):
        typer.secho("Format must be 'table' or 'json'.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    normalized_severity: str | None = None
    if severity is not None:
        normalized_severity = severity.lower().strip()
        if normalized_severity not in ("critical", "warning"):
            typer.secho(
                "Severity must be 'critical' or 'warning'.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2)

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable for alert evaluation: %s", exc)
        service = None

    if service is not None:
        eval_result = service.evaluate_alerts(dispatch=dispatch)
        raw_alerts = cast(list[dict[str, Any]], eval_result.get("alerts", []))
        webhook_configured = bool(eval_result.get("webhook_configured", False))
        service_up = True
    else:
        evaluator = AlertEvaluator()
        evaluator.evaluate(collect_service_metric_families(None))
        raw_alerts = evaluator.states()
        webhook_configured = False
        service_up = False

    displayed_alerts = raw_alerts
    if firing_only:
        displayed_alerts = [a for a in displayed_alerts if a.get("status") == "firing"]
    if normalized_severity is not None:
        displayed_alerts = [
            a for a in displayed_alerts if a.get("severity") == normalized_severity
        ]

    critical_firing = [
        a
        for a in raw_alerts
        if a.get("severity") == "critical" and a.get("status") == "firing"
    ]

    if normalized_format == "json":
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "service_available": service_up,
            "webhook_configured": webhook_configured,
            "total_rules": len(raw_alerts),
            "displayed_alerts": len(displayed_alerts),
            "firing_count": sum(1 for a in raw_alerts if a.get("status") == "firing"),
            "critical_firing_count": len(critical_firing),
            "alerts": displayed_alerts,
        }
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.secho("Music Recommender Alert Status", bold=True)
        service_label = "UP" if service_up else "DOWN (offline/unloaded)"
        webhook_label = "Configured" if webhook_configured else "Not configured"
        typer.echo(f"Service: {service_label} | Webhook: {webhook_label}")
        typer.echo("-" * 88)
        typer.echo(
            f"{'ALERT':<30} {'SEVERITY':<10} {'STATUS':<10} {'VALUE':<10} {'SUMMARY'}"
        )
        typer.echo("-" * 88)
        for a in displayed_alerts:
            name = str(a.get("alert", ""))
            sev = str(a.get("severity", ""))
            stat = str(a.get("status", ""))
            obs = a.get("observed_value")
            val_str = f"{obs:.2f}" if isinstance(obs, (int, float)) else "-"
            summary_text = str(a.get("summary", ""))
            color = (
                typer.colors.RED
                if stat == "firing"
                else (typer.colors.YELLOW if stat == "pending" else typer.colors.GREEN)
            )
            typer.echo(f"{name:<30} {sev:<10} ", nl=False)
            typer.secho(f"{stat:<10}", fg=color, bold=True, nl=False)
            typer.echo(f" {val_str:<10} {summary_text}")
        typer.echo("-" * 88)
        total_firing = sum(1 for a in raw_alerts if a.get("status") == "firing")
        summary_msg = (
            f"Total: {len(raw_alerts)} | "
            f"Firing: {total_firing} | "
            f"Critical Firing: {len(critical_firing)}"
        )
        summary_color = typer.colors.RED if critical_firing else typer.colors.GREEN
        typer.secho(summary_msg, fg=summary_color, bold=True)

    if fail_on_critical and critical_firing:
        count = len(critical_firing)
        typer.secho(
            f"Failing with exit code 1 due to {count} firing critical alert(s).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)


@app.command("test-alert")
def test_alert_cmd(
    webhook_url: Annotated[
        str | None,
        typer.Option(
            "--webhook-url",
            "-u",
            help="Target webhook URL for test alert delivery.",
        ),
    ] = None,
    alert_name: Annotated[
        str,
        typer.Option(
            "--alert-name",
            help="Synthetic alert rule name.",
        ),
    ] = "TestAlert",
    severity: Annotated[
        str,
        typer.Option(
            "--severity",
            "-s",
            help="Alert severity: 'critical' or 'warning'.",
        ),
    ] = "warning",
    status: Annotated[
        str,
        typer.Option(
            "--status",
            help="Alert status: 'firing' or 'resolved'.",
        ),
    ] = "firing",
    summary: Annotated[
        str,
        typer.Option(
            "--summary",
            help="Alert summary description.",
        ),
    ] = "Synthetic test alert dispatched from music-recommender CLI.",
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Format and display synthetic alert payload without sending.",
        ),
    ] = False,
) -> None:
    """Send a synthetic alert notification to verify webhook connectivity."""
    normalized_severity = severity.lower().strip()
    if normalized_severity not in ("critical", "warning"):
        typer.secho(
            "Severity must be 'critical' or 'warning'.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    normalized_status = status.lower().strip()
    if normalized_status not in ("firing", "resolved"):
        typer.secho(
            "Status must be 'firing' or 'resolved'.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    target_url = webhook_url or os.getenv(ALERT_WEBHOOK_URL_ENV_VAR)
    if not target_url and not dry_run:
        err_msg = (
            "No webhook URL provided. Use --webhook-url or set "
            f"{ALERT_WEBHOOK_URL_ENV_VAR}."
        )
        typer.secho(err_msg, fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    rule = AlertRule(
        name=alert_name,
        metric="music_recommender_test_metric",
        comparator=">",
        threshold=0.0,
        severity=AlertSeverity(normalized_severity),
        summary=summary,
    )
    transition = AlertTransition(
        rule=rule,
        event=normalized_status,
        value=1.0,
        timestamp=datetime.now(UTC).isoformat(),
    )

    payload = transition.to_dict()

    if dry_run:
        typer.secho(
            "Dry-run mode: test alert payload formatted but not dispatched.",
            bold=True,
        )
        if target_url:
            typer.echo(f"Configured target: {target_url}")
        typer.echo(json.dumps(payload, indent=2))
        return

    dispatcher = WebhookDispatcher(
        url=str(target_url),
        timeout_seconds=5.0,
        max_attempts=1,
    )
    delivered = dispatcher.dispatch([transition])
    if delivered > 0:
        typer.secho(
            f"Test alert '{alert_name}' ({normalized_status}) successfully "
            f"dispatched to {target_url}.",
            fg=typer.colors.GREEN,
            bold=True,
        )
    else:
        typer.secho(
            f"Failed to dispatch test alert '{alert_name}' to {target_url}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)


@app.command("alert-history")
def alert_history_cmd(
    limit: Annotated[
        int,
        typer.Option(
            "--limit",
            "-n",
            help="Maximum number of historical alert events to display.",
            min=1,
            max=100,
        ),
    ] = 20,
    channel: Annotated[
        str | None,
        typer.Option(
            "--channel",
            "-c",
            help="Filter alert events by channel ('critical', 'warning', etc.).",
        ),
    ] = None,
    status: Annotated[
        str | None,
        typer.Option(
            "--status",
            "-s",
            help="Filter alert events by status ('firing' or 'resolved').",
        ),
    ] = None,
    severity: Annotated[
        str | None,
        typer.Option(
            "--severity",
            help="Filter alert events by severity ('critical' or 'warning').",
        ),
    ] = None,
    format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'table' or 'json'.",
        ),
    ] = "table",
    include_spillover: Annotated[
        bool,
        typer.Option(
            "--include-spillover",
            help="Include disk spillover history alongside in-memory events.",
        ),
    ] = False,
) -> None:
    """View recent alert notifications received by the service."""
    normalized_format = format.lower().strip()
    if normalized_format not in ("table", "json"):
        typer.secho("Format must be 'table' or 'json'.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable for alert history: %s", exc)
        service = None

    if service is not None:
        events = service.get_alert_history(
            limit=limit,
            channel=channel,
            status=status,
            severity=severity,
            include_spillover=include_spillover,
        )
    else:
        events = []

    if normalized_format == "json":
        payload = {
            "total": len(events),
            "limit": limit,
            "channel_filter": channel,
            "status_filter": status,
            "severity_filter": severity,
            "events": events,
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    typer.secho("Recent Alert Notification History", bold=True)
    filter_desc = []
    if channel:
        filter_desc.append(f"channel={channel}")
    if status:
        filter_desc.append(f"status={status}")
    if severity:
        filter_desc.append(f"severity={severity}")
    filters_label = f" (filters: {', '.join(filter_desc)})" if filter_desc else ""
    typer.echo(f"Showing up to {limit} event(s){filters_label}:")
    typer.echo("-" * 96)
    if not events:
        typer.echo("No matching alert events found in history.")
        typer.echo("-" * 96)
        return

    typer.echo(
        f"{'TIMESTAMP':<24} {'ALERT':<26} {'STATUS':<10} {'SEVERITY':<10} "
        f"{'CHANNEL':<10} {'SUMMARY'}"
    )
    typer.echo("-" * 96)
    for e in events:
        ts = str(e.get("received_at", ""))[:19]
        name = str(e.get("alertname", ""))
        st = str(e.get("status", ""))
        sev = str(e.get("severity", ""))
        ch = str(e.get("channel") or "default")
        sum_text = str(e.get("summary", ""))
        color = typer.colors.RED if st == "firing" else typer.colors.GREEN
        typer.echo(f"{ts:<24} {name:<26} ", nl=False)
        typer.secho(f"{st:<10}", fg=color, bold=True, nl=False)
        typer.echo(f" {sev:<10} {ch:<10} {sum_text}")
    typer.echo("-" * 96)
    typer.secho(f"Total: {len(events)} event(s)", bold=True)


@app.command("alert-dlq")
def alert_dlq_cmd(
    limit: Annotated[
        int,
        typer.Option(
            "--limit",
            "-n",
            help="Maximum number of dead-letter records to display.",
            min=1,
            max=100,
        ),
    ] = 20,
    purge: Annotated[
        bool,
        typer.Option(
            "--purge",
            help="Purge all records in the dead-letter queue.",
        ),
    ] = False,
    format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'table' or 'json'.",
        ),
    ] = "table",
) -> None:
    """Inspect or purge captured dead-letter queue (DLQ) alert notifications."""
    normalized_format = format.lower().strip()
    if normalized_format not in ("table", "json"):
        typer.secho("Format must be 'table' or 'json'.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable for alert DLQ: %s", exc)
        service = None

    if purge:
        purged = service.purge_dead_letters() if service is not None else 0
        if normalized_format == "json":
            typer.echo(
                json.dumps({"status": "purged", "purged_count": purged}, indent=2)
            )
        else:
            typer.secho(
                f"Dead-letter queue purged: {purged} record(s) removed.",
                fg=typer.colors.GREEN,
                bold=True,
            )
        return

    records = (
        service.get_dead_letter_history(limit=limit) if service is not None else []
    )
    if normalized_format == "json":
        typer.echo(
            json.dumps(
                {"total": len(records), "limit": limit, "records": records},
                indent=2,
            )
        )
        return

    typer.secho("Captured Dead-Letter Queue (DLQ) Records", bold=True)
    typer.echo(f"Showing up to {limit} record(s):")
    typer.echo("-" * 96)
    if not records:
        typer.echo("No dead-letter alert records found in DLQ.")
        typer.echo("-" * 96)
        return

    typer.echo(f"{'TIMESTAMP':<24} {'REASON':<22} {'CHANNEL':<10} {'ERROR / DETAILS'}")
    typer.echo("-" * 96)
    for r in records:
        ts = str(r.get("timestamp", ""))[:19]
        reason = str(r.get("reason", "unknown"))
        ch = str(r.get("channel", "default"))
        err = str(r.get("error_message") or r.get("raw_payload", "")[:40])
        typer.echo(f"{ts:<24} ", nl=False)
        typer.secho(f"{reason:<22}", fg=typer.colors.RED, bold=True, nl=False)
        typer.echo(f" {ch:<10} {err}")
    typer.echo("-" * 96)
    typer.secho(f"Total: {len(records)} record(s)", bold=True)


@app.command("replay-alerts")
def replay_alerts_cmd(
    file_path: Annotated[
        Path,
        typer.Argument(
            help="Path to JSON or JSONL file containing alert notifications to replay.",
            exists=True,
            readable=True,
            dir_okay=False,
        ),
    ],
    target_url: Annotated[
        str,
        typer.Option(
            "--target-url",
            "-u",
            help="Webhook URL to replay alerts against.",
        ),
    ] = "http://localhost:8000/alerts/webhook",
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Simulate dispatch without sending HTTP requests.",
        ),
    ] = False,
    interval: Annotated[
        float,
        typer.Option(
            "--interval",
            "-i",
            help="Interval in seconds between alert dispatches.",
            min=0.0,
        ),
    ] = 0.0,
    format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'table' or 'json'.",
        ),
    ] = "table",
) -> None:
    """Replay historical or synthetic alert sequences from a file against a webhook."""
    normalized_format = format.lower().strip()
    if normalized_format not in ("table", "json"):
        typer.secho("Format must be 'table' or 'json'.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    engine = AlertReplayEngine(default_target_url=target_url)
    try:
        events = engine.load_events_from_file(file_path)
    except Exception as exc:
        typer.secho(f"Failed to load replay file: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if not events:
        typer.secho(f"No alert events found in {file_path}.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=0)

    report = engine.replay(
        events,
        target_url=target_url,
        dry_run=dry_run,
        interval_seconds=interval,
    )

    if normalized_format == "json":
        typer.echo(json.dumps(report.to_dict(), indent=2))
        if report.failed > 0:
            raise typer.Exit(code=1)
        return

    mode_str = " (DRY-RUN)" if dry_run else ""
    typer.secho(f"Alert Replay Sequence{mode_str}", bold=True)
    typer.echo(f"Target: {report.target_url}")
    typer.echo(
        f"Events loaded: {report.total_events} | "
        f"Dispatched: {report.dispatched} | Failed: {report.failed}"
    )
    typer.echo("-" * 96)
    typer.echo(
        f"{'#':<4} {'ALERT':<30} {'STATUS':<10} {'SUCCESS':<10} {'CODE':<8} {'DETAILS'}"
    )
    typer.echo("-" * 96)
    for r in report.results:
        status_color = typer.colors.GREEN if r.success else typer.colors.RED
        success_str = "OK" if r.success else "FAIL"
        code_str = str(r.status_code) if r.status_code else "-"
        err_str = r.error or ""
        typer.echo(f"{r.index + 1:<4} {r.alertname:<30} {r.status:<10} ", nl=False)
        typer.secho(f"{success_str:<10}", fg=status_color, bold=True, nl=False)
        typer.echo(f"{code_str:<8} {err_str}")
    typer.echo("-" * 96)
    duration_str = f"{report.duration_seconds:.2f}s"
    if report.failed == 0:
        typer.secho(
            f"Replay completed successfully in {duration_str}.",
            fg=typer.colors.GREEN,
            bold=True,
        )
    else:
        typer.secho(
            f"Replay finished with {report.failed} failure(s) in {duration_str}.",
            fg=typer.colors.RED,
            bold=True,
        )
        raise typer.Exit(code=1)


@app.command("rotate-alerts")
def rotate_alerts_cmd(
    storage_dir: Annotated[
        Path,
        typer.Option(
            "--storage-dir",
            "-d",
            help="Path to persistent alert storage directory.",
        ),
    ] = Path("data/alerts"),
    max_backups: Annotated[
        int,
        typer.Option(
            "--max-backups",
            "-b",
            help="Maximum number of rotated backups to keep.",
            min=1,
            max=20,
        ),
    ] = 5,
    max_age_days: Annotated[
        float,
        typer.Option(
            "--max-age-days",
            "-a",
            help="Maximum age in days before pruning rotated logs.",
            min=0.1,
        ),
    ] = 30.0,
    format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'table' or 'json'.",
        ),
    ] = "table",
) -> None:
    """Manually rotate alert spillover and DLQ files and enforce retention policies."""
    normalized_format = format.lower().strip()
    if normalized_format not in ("table", "json"):
        typer.secho("Format must be 'table' or 'json'.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    storage = AlertSpilloverStorage(storage_dir=storage_dir)
    rot = storage.rotate_storage(max_backups=max_backups)
    ret = storage.enforce_retention(max_age_days=max_age_days, max_backups=max_backups)

    payload = {
        "storage_dir": str(storage_dir),
        "spillover_rotated": rot["spillover_rotated"],
        "dlq_rotated": rot["dlq_rotated"],
        "pruned_files": ret.get("pruned_files", 0),
        "max_backups": max_backups,
        "max_age_days": max_age_days,
    }

    if normalized_format == "json":
        typer.echo(json.dumps(payload, indent=2))
        return

    typer.secho("Alert Storage Rotation & Retention Enforcement", bold=True)
    typer.echo(f"Storage dir: {storage_dir}")
    typer.echo(f"Spillover rotated: {rot['spillover_rotated']}")
    typer.echo(f"DLQ rotated:       {rot['dlq_rotated']}")
    typer.echo(f"Pruned files:      {ret.get('pruned_files', 0)}")
    typer.echo("-" * 60)
    typer.secho(
        "Storage rotation completed successfully.", fg=typer.colors.GREEN, bold=True
    )


@app.command("retry-dlq")
def retry_dlq_cmd(
    storage_dir: Annotated[
        Path,
        typer.Option(
            "--storage-dir",
            "-d",
            help="Path to persistent alert storage directory.",
        ),
    ] = Path("data/alerts"),
    target_url: Annotated[
        str,
        typer.Option(
            "--target-url",
            "-u",
            help="Webhook URL to retry alerts against.",
        ),
    ] = "http://localhost:8000/alerts/webhook",
    channel: Annotated[
        str | None,
        typer.Option(
            "--channel",
            "-c",
            help="Filter DLQ records by channel.",
        ),
    ] = None,
    reason: Annotated[
        str | None,
        typer.Option(
            "--reason",
            "-r",
            help="Filter DLQ records by reason.",
        ),
    ] = None,
    max_retries: Annotated[
        int,
        typer.Option(
            "--max-retries",
            "-m",
            help="Maximum retries per DLQ record.",
            min=1,
            max=10,
        ),
    ] = 3,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Simulate retry without modifying DLQ or sending requests.",
        ),
    ] = False,
    format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'table' or 'json'.",
        ),
    ] = "table",
) -> None:
    """Retry dead-letter alert queue records with exponential backoff."""
    normalized_format = format.lower().strip()
    if normalized_format not in ("table", "json"):
        typer.secho("Format must be 'table' or 'json'.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    storage = AlertSpilloverStorage(storage_dir=storage_dir)
    pol = DLQRetryPolicy(max_retries=max_retries)
    report = storage.retry_dead_letters(
        policy=pol,
        target_url=target_url,
        channel=channel,
        reason=reason,
        dry_run=dry_run,
    )

    if normalized_format == "json":
        typer.echo(json.dumps(report.to_dict(), indent=2))
        if report.failed > 0:
            raise typer.Exit(code=1)
        return

    mode_str = " (DRY-RUN)" if dry_run else ""
    typer.secho(f"Dead-Letter Queue Retry{mode_str}", bold=True)
    typer.echo(
        f"Scanned: {report.total_scanned} | Retried: {report.retried} | "
        f"Succeeded: {report.succeeded} | Failed: {report.failed} | "
        f"Exhausted: {report.exhausted}"
    )
    typer.echo("-" * 80)
    for res in report.results:
        color = typer.colors.GREEN if res.success else typer.colors.RED
        status_str = "OK" if res.success else "FAIL"
        err_str = f" - {res.error}" if res.error else ""
        typer.echo(f"#{res.index + 1} [{res.channel}] {res.reason} -> ", nl=False)
        typer.secho(
            f"{status_str} (attempt {res.retry_count})",
            fg=color,
            bold=True,
            nl=False,
        )
        typer.echo(err_str)
    typer.echo("-" * 80)
    if report.failed > 0:
        typer.secho(
            f"Retry finished with {report.failed} failure(s).",
            fg=typer.colors.RED,
            bold=True,
        )
        raise typer.Exit(code=1)
    typer.secho("DLQ retry completed successfully.", fg=typer.colors.GREEN, bold=True)


@app.command("archive-alerts")
def archive_alerts_cmd(
    output_path: Annotated[
        Path,
        typer.Argument(
            help="Path to output archive file (e.g. alerts_backup.tar.gz).",
        ),
    ],
    storage_dir: Annotated[
        Path,
        typer.Option(
            "--storage-dir",
            "-d",
            help="Path to persistent alert storage directory.",
        ),
    ] = Path("data/alerts"),
    format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Archive format: 'tar.gz' or 'zip'.",
        ),
    ] = "tar.gz",
) -> None:
    """Create a compressed disaster recovery archive bundle of alert logs."""
    norm_fmt = format.lower().strip()
    if norm_fmt not in ("tar.gz", "tgz", "zip"):
        typer.secho("Format must be 'tar.gz' or 'zip'.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    storage = AlertSpilloverStorage(storage_dir=storage_dir)
    try:
        created = storage.create_archive_bundle(output_path, format=norm_fmt)
        typer.secho(
            f"Successfully created alert archive: {created}",
            fg=typer.colors.GREEN,
            bold=True,
        )
        typer.echo(f"Archive size: {created.stat().st_size} bytes")
    except Exception as exc:
        typer.secho(
            f"Failed to create alert archive: {exc}", fg=typer.colors.RED, err=True
        )
        raise typer.Exit(code=1) from exc


@app.command("throttle-stats")
def throttle_stats_cmd(
    reset: Annotated[
        bool,
        typer.Option(
            "--reset",
            help="Reset all alert notification throttling counters and state.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output throttling stats as JSON."),
    ] = False,
) -> None:
    """Inspect or reset alert notification rate-limiting metrics."""
    throttler = AlertNotificationThrottler()
    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
        if service is not None:
            throttler = service.alert_throttler
    except Exception as exc:
        logger.debug("RecommenderService unavailable for throttle stats: %s", exc)

    if reset:
        throttler.reset()
        if json_output:
            typer.echo(
                json.dumps({"status": "ok", "message": "Throttling state reset"})
            )
        else:
            typer.secho(
                "Alert notification throttling state reset.",
                fg=typer.colors.GREEN,
            )
        return

    stats = throttler.get_stats()
    if json_output:
        typer.echo(json.dumps(stats, indent=2))
        return

    typer.secho("=== Alert Notification Throttling Metrics ===", bold=True)
    typer.echo(f"Total Evaluated:        {stats.get('total_evaluated', 0)}")
    typer.echo(f"Allowed:                {stats.get('allowed_count', 0)}")
    typer.echo(f"Suppressed Duplicates:  {stats.get('suppressed_duplicate_count', 0)}")
    typer.echo(f"Rate Limited:           {stats.get('rate_limited_count', 0)}")
    typer.echo(f"Repeat Suppressed:      {stats.get('repeat_suppressed_count', 0)}")
    typer.echo(f"Tracked Rules:          {stats.get('tracked_rules', 0)}")


@app.command("test-gateway")
def test_gateway_cmd(
    gateway: Annotated[
        str,
        typer.Argument(
            help="Target incident gateway: 'pagerduty', 'opsgenie', or 'webhook'."
        ),
    ],
    routing_key: Annotated[
        str,
        typer.Option(
            "--routing-key",
            help="PagerDuty routing key (or set PAGERDUTY_ROUTING_KEY).",
        ),
    ] = "",
    api_key: Annotated[
        str,
        typer.Option("--api-key", help="Opsgenie API key (or set OPSGENIE_API_KEY)."),
    ] = "",
    endpoint_url: Annotated[
        str,
        typer.Option("--endpoint-url", help="Custom gateway endpoint URL."),
    ] = "",
    alert_name: Annotated[
        str,
        typer.Option("--alert-name", help="Synthetic alert rule name."),
    ] = "TestAlert",
    severity: Annotated[
        str,
        typer.Option("--severity", help="Alert severity: 'warning' or 'critical'."),
    ] = "warning",
    event: Annotated[
        str,
        typer.Option("--event", help="Alert state: 'firing' or 'resolved'."),
    ] = "firing",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output gateway response as JSON."),
    ] = False,
) -> None:
    """Send a synthetic alert notification to an external incident gateway."""
    norm_gw = gateway.lower().strip()
    if norm_gw not in ("pagerduty", "opsgenie", "webhook"):
        typer.secho(
            f"Unsupported gateway '{gateway}'. "
            "Must be 'pagerduty', 'opsgenie', or 'webhook'.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    rule = AlertRule(
        name=alert_name,
        metric="test_metric",
        comparator=">",
        threshold=1.0,
        severity=severity,
        summary="Synthetic test alert dispatched from CLI",
    )
    transition = AlertTransition(
        rule=rule,
        event=event,
        value=1.5,
        timestamp=datetime.now(UTC).isoformat(),
    )

    if norm_gw == "pagerduty":
        key = routing_key or os.getenv("PAGERDUTY_ROUTING_KEY", "")
        if not key:
            typer.secho(
                "Routing key is required for PagerDuty gateway test "
                "(--routing-key or PAGERDUTY_ROUTING_KEY).",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2)
        url = endpoint_url or "https://events.pagerduty.com/v2/enqueue"
        gw = PagerDutyGateway(routing_key=key, endpoint_url=url)
        ok, code, msg = gw.send(transition)
    elif norm_gw == "opsgenie":
        og_key = api_key or os.getenv("OPSGENIE_API_KEY", "")
        if not og_key:
            typer.secho(
                "API key is required for Opsgenie gateway test "
                "(--api-key or OPSGENIE_API_KEY).",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2)
        url = endpoint_url or "https://api.opsgenie.com/v2/alerts"
        gw_og = OpsgenieGateway(api_key=og_key, endpoint_url=url)
        ok, code, msg = gw_og.send(transition)
    else:
        url = endpoint_url or os.getenv("ALERT_WEBHOOK_URL", "")
        if not url:
            typer.secho(
                "Endpoint URL is required for webhook gateway test "
                "(--endpoint-url or ALERT_WEBHOOK_URL).",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2)
        dispatcher = WebhookDispatcher(url)
        delivered = dispatcher.dispatch([transition])
        ok, code, msg = (
            (delivered > 0),
            (200 if delivered > 0 else 500),
            f"Delivered: {delivered}",
        )

    result_data = {
        "gateway": norm_gw,
        "success": ok,
        "status_code": code,
        "response": msg,
    }

    if json_output:
        typer.echo(json.dumps(result_data, indent=2))
    else:
        if ok:
            typer.secho(
                f"Successfully dispatched test alert to {norm_gw} (HTTP {code}).",
                fg=typer.colors.GREEN,
                bold=True,
            )
        else:
            typer.secho(
                f"Failed to dispatch test alert to {norm_gw} (HTTP {code}): {msg}",
                fg=typer.colors.RED,
                err=True,
            )

    if not ok:
        raise typer.Exit(code=1)


@app.command(name="push-metrics")
def push_metrics(
    endpoint_url: Annotated[
        str,
        typer.Option(
            "--endpoint-url",
            "-u",
            help="Remote collector URL (e.g. http://localhost:8086/api/v2/write).",
        ),
    ],
    protocol: Annotated[
        str,
        typer.Option(
            "--protocol",
            "-p",
            help="Push protocol: 'influxdb', 'prometheus_text', 'prometheus_json'.",
        ),
    ] = "influxdb",
    measurement: Annotated[
        str,
        typer.Option(
            "--measurement",
            "-m",
            help="Default measurement name for InfluxDB line protocol.",
        ),
    ] = "music_recommender",
    header: Annotated[
        list[str] | None,
        typer.Option(
            "--header",
            "-H",
            help="Custom HTTP header in 'Key: Value' format. Can be repeated.",
        ),
    ] = None,
    timeout: Annotated[
        float,
        typer.Option(
            "--timeout",
            help="HTTP request timeout in seconds.",
        ),
    ] = 10.0,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Simulate serialization and push without sending network requests.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Format output as JSON.",
        ),
    ] = False,
) -> None:
    """Push system metrics to an external telemetry collector."""
    headers_dict: dict[str, str] = {}
    if header:
        for h in header:
            if ":" not in h:
                typer.secho(
                    f"Error: Invalid header format '{h}'. Must be 'Key: Value'.",
                    fg=typer.colors.RED,
                    err=True,
                )
                raise typer.Exit(code=1)
            k, v = h.split(":", 1)
            headers_dict[k.strip()] = v.strip()

    try:
        config = TelemetryPushConfig(
            endpoint_url=endpoint_url,
            protocol=protocol,
            headers=headers_dict,
            timeout_seconds=timeout,
            default_measurement=measurement,
            dry_run=dry_run,
        )
    except Exception as exc:
        typer.secho(f"Configuration error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable for telemetry push: %s", exc)
        service = None

    families = collect_service_metric_families(service)
    adapter = TelemetryPushAdapter()
    result = adapter.push(families, config)

    if json_output:
        typer.echo(json.dumps(result.to_dict(), indent=2))
    else:
        status_color = typer.colors.GREEN if result.success else typer.colors.RED
        status_str = "SUCCESS" if result.success else "FAILURE"
        mode_str = " (DRY-RUN)" if dry_run else ""
        typer.secho(
            f"Telemetry Push: {status_str}{mode_str}", fg=status_color, bold=True
        )
        typer.echo(f"  Endpoint: {result.endpoint_url}")
        typer.echo(f"  Protocol: {result.protocol}")
        typer.echo(f"  Samples pushed: {result.samples_pushed}")
        if result.status_code is not None:
            typer.echo(f"  Status code: {result.status_code}")
        typer.echo(f"  Duration: {result.duration_ms:.2f} ms")
        if result.error:
            typer.secho(f"  Error: {result.error}", fg=typer.colors.RED)

    if not result.success:
        raise typer.Exit(code=1)


@app.command(name="alert-correlate")
def alert_correlate(
    input_file: Annotated[
        Path | None,
        typer.Option(
            "--input-file",
            "-i",
            help="Path to alert events JSON/JSONL. If omitted, uses active history.",
        ),
    ] = None,
    window_seconds: Annotated[
        float,
        typer.Option(
            "--window-seconds",
            "-w",
            help="Maximum causal time window in seconds between parent and child.",
        ),
    ] = 300.0,
    format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output display format: 'table' or 'json'.",
        ),
    ] = "table",
    include_spillover: Annotated[
        bool,
        typer.Option(
            "--include-spillover",
            help="Include persistent disk spillover when reading active history.",
        ),
    ] = False,
) -> None:
    """Analyze alert notifications and attribute root causes and symptoms."""
    normalized_format = format.lower().strip()
    if normalized_format not in ("table", "json"):
        typer.secho("Format must be 'table' or 'json'.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    events: list[Any] = []
    if input_file is not None:
        engine = AlertReplayEngine()
        try:
            events = engine.load_events_from_file(input_file)
        except Exception as exc:
            typer.secho(
                f"Failed to load file '{input_file}': {exc}",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1) from exc
    else:
        service: RecommenderService | None = None
        try:
            service = RecommenderService.from_artifacts()
            events = service.get_alert_history(
                limit=100, include_spillover=include_spillover
            )
        except Exception as exc:
            logger.debug(
                "RecommenderService unavailable for alert correlation: %s", exc
            )
            events = []

    graph = AlertCorrelationGraph()
    report = graph.correlate(events, window_seconds=window_seconds)

    if normalized_format == "json":
        typer.echo(json.dumps(report.to_dict(), indent=2))
        return

    typer.secho("Alert Root-Cause Correlation Report", bold=True)
    typer.echo(f"Active Alerts Analyzed: {report.total_active_alerts}")
    typer.echo(f"Summary: {report.summary}")
    typer.echo("-" * 88)

    if report.root_causes:
        typer.secho("Identified Root Causes:", fg=typer.colors.RED, bold=True)
        for rc in report.root_causes:
            typer.echo(f"  * {rc}")

    if report.symptoms:
        typer.secho("Downstream Symptoms:", fg=typer.colors.YELLOW, bold=True)
        for sym in report.symptoms:
            typer.echo(f"  * {sym}")

    if report.causal_chains:
        typer.secho(
            "Causal Chains (Root -> Symptoms):", fg=typer.colors.CYAN, bold=True
        )
        for idx, chain in enumerate(report.causal_chains, 1):
            typer.echo(f"  {idx}. " + " -> ".join(chain))

    if report.unlinked_alerts:
        typer.secho("Independent / Unlinked Alerts:", fg=typer.colors.MAGENTA)
        for unl in report.unlinked_alerts:
            typer.echo(f"  * {unl}")

    typer.echo("-" * 88)


@app.command("remediation-history")
def remediation_history_cmd(
    limit: Annotated[
        int,
        typer.Option("--limit", "-l", help="Maximum execution entries to return."),
    ] = 50,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output execution history as JSON."),
    ] = False,
) -> None:
    """Inspect history of automated incident self-healing actions."""
    history: list[dict[str, Any]] = []
    try:
        service = RecommenderService.from_artifacts()
        if service is not None:
            history = service.get_remediation_history(limit=limit)
    except Exception as exc:
        logger.debug("RecommenderService unavailable for remediation history: %s", exc)

    if json_output:
        typer.echo(json.dumps(history, indent=2))
        return

    if not history:
        typer.echo("No remediation actions have been recorded yet.")
        return

    typer.secho("=== Automated Remediation Execution History ===", bold=True)
    for entry in history:
        status_val = str(entry.get("status", "unknown"))
        status_color = (
            typer.colors.GREEN if status_val == "executed" else typer.colors.YELLOW
        )
        typer.secho(
            f"[{entry.get('timestamp')}] {entry.get('rule_name')} -> "
            f"{entry.get('action_type')}: {status_val}",
            fg=status_color,
            bold=True,
        )
        if entry.get("message"):
            typer.echo(f"  Message:  {entry.get('message')}")
        dur = entry.get("duration_ms")
        if dur is not None:
            typer.echo(f"  Duration: {float(dur):.2f}ms")


@app.command("trigger-action")
def trigger_action_cmd(
    action_type: Annotated[
        str,
        typer.Argument(
            help=(
                "Remediation action type (e.g. flush_feedback_queue, "
                "rotate_alert_storage, trip_circuit_breaker)."
            ),
        ),
    ],
    rule_name: Annotated[
        str,
        typer.Option(
            "--rule-name", "-r", help="Associated alert rule name or trigger label."
        ),
    ] = "manual",
    parameters: Annotated[
        str,
        typer.Option(
            "--parameters", "-p", help="JSON dictionary of parameters for the action."
        ),
    ] = "{}",
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Simulate action execution without applying side effects."
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output execution result as JSON."),
    ] = False,
) -> None:
    """Trigger an automated self-healing remediation action on demand."""
    try:
        params = json.loads(parameters)
        if not isinstance(params, dict):
            raise ValueError("Parameters must be a JSON object.")
    except Exception as exc:
        typer.secho(f"Invalid JSON parameters: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        result = service.trigger_remediation_action(
            rule_name=rule_name,
            action_type=action_type,
            parameters=params,
            dry_run=dry_run,
        )
    else:
        runner = IncidentRemediationRunner()
        res = runner.execute_action(
            rule_name=rule_name,
            action_type=action_type,
            parameters=params,
            dry_run=dry_run,
        )
        result = res.to_dict()

    if json_output:
        typer.echo(json.dumps(result, indent=2))
        return

    status_val = str(result.get("status", "unknown"))
    status_color = (
        typer.colors.GREEN
        if status_val in ("executed", "dry_run")
        else typer.colors.RED
    )
    typer.secho(
        f"Remediation Action Result: {status_val}",
        fg=status_color,
        bold=True,
    )
    typer.echo(f"Rule:     {result.get('rule_name')}")
    typer.echo(f"Action:   {result.get('action_type')}")
    typer.echo(f"Message:  {result.get('message')}")
    dur = result.get("duration_ms")
    if dur is not None:
        typer.echo(f"Duration: {float(dur):.2f}ms")


@app.command("circuit-stats")
def circuit_stats_cmd(
    reset: Annotated[
        bool,
        typer.Option(
            "--reset",
            help="Reset all outbound circuit breakers back to CLOSED state.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output circuit breaker stats as JSON."),
    ] = False,
) -> None:
    """Inspect or reset outbound webhook and gateway circuit breaker health."""
    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if reset:
        if service is not None:
            service.reset_circuit_breakers()
        if json_output:
            typer.echo(
                json.dumps({"status": "ok", "message": "Circuit breakers reset"})
            )
        else:
            typer.secho(
                "All outbound circuit breakers reset to CLOSED.",
                fg=typer.colors.GREEN,
            )
        return

    stats = service.get_circuit_breaker_stats() if service is not None else {}
    if json_output:
        typer.echo(json.dumps(stats, indent=2))
        return

    if not stats:
        typer.echo("No circuit breakers are currently registered.")
        return

    typer.secho("=== Outbound Circuit Breaker Health ===", bold=True)
    for channel, cb in sorted(stats.items()):
        state = str(cb.get("state", "closed"))
        state_color = (
            typer.colors.GREEN
            if state == "closed"
            else (typer.colors.YELLOW if state == "half_open" else typer.colors.RED)
        )
        typer.secho(
            f"Channel: {channel} | State: {state.upper()}",
            fg=state_color,
            bold=True,
        )
        typer.echo(f"  Failures (consecutive): {cb.get('consecutive_failures', 0)}")
        typer.echo(f"  Successes (consecutive): {cb.get('consecutive_successes', 0)}")
        typer.echo(f"  Total Trips:            {cb.get('total_trips', 0)}")
        typer.echo(f"  Total Rejected:         {cb.get('total_rejected', 0)}")
        typer.echo(f"  Total Calls:            {cb.get('total_calls', 0)}")


_DEFAULT_SILENCING_STORAGE = Path("data/alerts/silences.json")


def _get_silencing_engine_or_service() -> tuple[
    RecommenderService | None, AlertSilencingEngine
]:
    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.alert_silencing_engine
    engine = AlertSilencingEngine(storage_path=_DEFAULT_SILENCING_STORAGE)
    return None, engine


@app.command("silence-alert")
def silence_alert_cmd(
    rule_name: Annotated[
        str,
        typer.Argument(help="Alert rule name to silence (or '*' for all)."),
    ],
    duration: Annotated[
        float,
        typer.Option("--duration", "-d", help="Silence duration in seconds."),
    ] = 3600.0,
    severity: Annotated[
        str | None,
        typer.Option(
            "--severity",
            "-s",
            help="Optional severity to match (critical/warning).",
        ),
    ] = None,
    author: Annotated[
        str,
        typer.Option("--author", "-a", help="Author creating the silence."),
    ] = "operator",
    comment: Annotated[
        str,
        typer.Option("--comment", "-c", help="Reason for the silence."),
    ] = "",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output silence rule as JSON."),
    ] = False,
) -> None:
    """Create a temporary silencing rule to suppress alert notifications."""
    service, engine = _get_silencing_engine_or_service()
    now = time.time()
    matchers: list[SilenceMatcher] = []
    if rule_name != "*":
        matchers.append(SilenceMatcher(name="alertname", value=rule_name))
    if severity:
        matchers.append(SilenceMatcher(name="severity", value=severity.lower()))

    rule = AlertSilenceRule(
        matchers=matchers,
        starts_at=now,
        ends_at=now + duration,
        author=author,
        comment=comment,
    )
    if service is not None:
        service.add_silence_rule(rule)
    else:
        engine.add_silence(rule)

    if json_output:
        typer.echo(json.dumps(rule.to_dict(), indent=2))
        return

    typer.secho(
        f"Alert silence created successfully: ID {rule.silence_id}",
        fg=typer.colors.GREEN,
        bold=True,
    )
    typer.echo(f"Rule:     {rule_name}")
    if severity:
        typer.echo(f"Severity: {severity.lower()}")
    typer.echo(f"Duration: {duration:.0f}s")
    typer.echo(f"Author:   {author}")
    if comment:
        typer.echo(f"Comment:  {comment}")


@app.command("list-silences")
def list_silences_cmd(
    active_only: Annotated[
        bool,
        typer.Option("--active-only", help="List only currently active silences."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output silences as JSON."),
    ] = False,
) -> None:
    """List registered alert silencing rules."""
    service, engine = _get_silencing_engine_or_service()
    if service is not None:
        silences = service.get_silence_rules(active_only=active_only)
    else:
        raw = engine.list_silences(active_only=active_only)
        silences = [r.to_dict() for r in raw]

    if json_output:
        typer.echo(json.dumps(silences, indent=2))
        return

    if not silences:
        typer.echo("No alert silences found.")
        return

    typer.secho("=== Alert Silences ===", bold=True)
    for s in silences:
        matchers_str = (
            ", ".join(f"{m['name']}={m['value']}" for m in s.get("matchers", []))
            or "all"
        )
        active = s.get("enabled", True) and s.get(
            "starts_at", 0
        ) <= time.time() <= s.get("ends_at", 0)
        status_color = typer.colors.GREEN if active else typer.colors.YELLOW
        status_label = "ACTIVE" if active else "EXPIRED/INACTIVE"
        typer.secho(
            f"ID: {s.get('silence_id')} | [{status_label}] | Matchers: {matchers_str}",
            fg=status_color,
            bold=True,
        )
        typer.echo(f"  Author:  {s.get('author')}")
        if s.get("comment"):
            typer.echo(f"  Comment: {s.get('comment')}")


@app.command("expire-silence")
def expire_silence_cmd(
    silence_id: Annotated[
        str,
        typer.Argument(help="Silence identifier to expire or remove."),
    ],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output result as JSON."),
    ] = False,
) -> None:
    """Expire or remove an active alert silence rule."""
    service, engine = _get_silencing_engine_or_service()
    if service is not None:
        removed = service.remove_silence_rule(silence_id)
    else:
        removed = engine.remove_silence(silence_id)

    if json_output:
        typer.echo(json.dumps({"silence_id": silence_id, "removed": removed}))
        return

    if removed:
        typer.secho(
            f"Silence rule '{silence_id}' expired/removed.",
            fg=typer.colors.GREEN,
        )
    else:
        typer.secho(
            f"Silence rule '{silence_id}' not found.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)


@app.command("schedule-maintenance")
def schedule_maintenance_cmd(
    name: Annotated[
        str,
        typer.Option("--name", "-n", help="Name of the maintenance window."),
    ] = "scheduled_maintenance",
    duration: Annotated[
        float,
        typer.Option("--duration", "-d", help="Window duration in seconds."),
    ] = 7200.0,
    rules: Annotated[
        str,
        typer.Option(
            "--rules",
            "-r",
            help="Comma-separated rule names to suppress (empty for all).",
        ),
    ] = "",
    author: Annotated[
        str,
        typer.Option("--author", "-a", help="Author of the maintenance window."),
    ] = "operator",
    description: Annotated[
        str,
        typer.Option("--description", help="Description of maintenance tasks."),
    ] = "",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output maintenance window as JSON."),
    ] = False,
) -> None:
    """Schedule a maintenance window to suppress alert notifications."""
    service, engine = _get_silencing_engine_or_service()
    now = time.time()
    affected = [r.strip() for r in rules.split(",") if r.strip()]
    window = MaintenanceWindow(
        name=name,
        starts_at=now,
        ends_at=now + duration,
        suppress_all=len(affected) == 0,
        affected_rules=affected,
        author=author,
        description=description,
    )
    if service is not None:
        service.schedule_maintenance_window(window)
    else:
        engine.add_maintenance_window(window)

    if json_output:
        typer.echo(json.dumps(window.to_dict(), indent=2))
        return

    typer.secho(
        f"Maintenance window scheduled: ID {window.window_id}",
        fg=typer.colors.GREEN,
        bold=True,
    )
    typer.echo(f"Name:         {name}")
    typer.echo(f"Duration:     {duration:.0f}s")
    typer.echo(f"Suppress All: {window.suppress_all}")
    if affected:
        typer.echo(f"Rules:        {', '.join(affected)}")
    if description:
        typer.echo(f"Description:  {description}")


@app.command("list-maintenance")
def list_maintenance_cmd(
    active_only: Annotated[
        bool,
        typer.Option(
            "--active-only",
            help="List only currently active maintenance windows.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output maintenance windows as JSON."),
    ] = False,
) -> None:
    """List scheduled maintenance windows."""
    service, engine = _get_silencing_engine_or_service()
    if service is not None:
        windows = service.get_maintenance_windows(active_only=active_only)
    else:
        raw = engine.list_maintenance_windows(active_only=active_only)
        windows = [w.to_dict() for w in raw]

    if json_output:
        typer.echo(json.dumps(windows, indent=2))
        return

    if not windows:
        typer.echo("No maintenance windows found.")
        return

    typer.secho("=== Scheduled Maintenance Windows ===", bold=True)
    for w in windows:
        active = w.get("enabled", True) and w.get(
            "starts_at", 0
        ) <= time.time() <= w.get("ends_at", 0)
        status_color = typer.colors.GREEN if active else typer.colors.YELLOW
        status_label = "ACTIVE" if active else "EXPIRED/INACTIVE"
        rules_str = (
            "ALL"
            if w.get("suppress_all", True)
            else ", ".join(w.get("affected_rules", []))
        )
        typer.secho(
            f"ID: {w.get('window_id')} | [{status_label}] | Name: {w.get('name')}",
            fg=status_color,
            bold=True,
        )
        typer.echo(f"  Suppressing: {rules_str}")
        typer.echo(f"  Author:      {w.get('author')}")
        if w.get("description"):
            typer.echo(f"  Description: {w.get('description')}")


_DEFAULT_INCIDENT_STORAGE = Path("data/alerts")


def _get_incident_tracker_or_service() -> tuple[
    RecommenderService | None, AlertIncidentTracker
]:
    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.incident_tracker
    tracker = AlertIncidentTracker(storage_dir=_DEFAULT_INCIDENT_STORAGE)
    return None, tracker


@app.command("alert-analytics")
def alert_analytics_cmd(
    window: Annotated[
        float,
        typer.Option(
            "--window",
            "-w",
            help="Analytics evaluation window in seconds.",
        ),
    ] = 86400.0,
    slo_target: Annotated[
        float,
        typer.Option(
            "--slo-target",
            help="Target SLO availability percentage.",
        ),
    ] = 99.9,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output analytics as JSON."),
    ] = False,
) -> None:
    """Display incident metrics, MTTD, MTTR, MTBF, and SLO compliance."""
    service, tracker = _get_incident_tracker_or_service()
    if service is not None:
        analytics = service.get_incident_analytics(
            window_seconds=window,
            slo_target_pct=slo_target,
        )
    else:
        analytics = tracker.get_analytics(
            window_seconds=window,
            slo_target_pct=slo_target,
        )

    if json_output:
        typer.echo(json.dumps(analytics, indent=2))
        return

    typer.secho("=== Alert Incident Analytics & Reliability Summary ===", bold=True)
    typer.echo(f"Evaluation Window:  {window:.0f}s ({window / 3600:.1f}h)")
    typer.echo(f"Total Incidents:    {analytics.get('total_incidents', 0)}")
    typer.echo(f"Active Incidents:   {analytics.get('active_incidents', 0)}")
    typer.echo(f"Resolved Incidents: {analytics.get('resolved_incidents', 0)}")
    typer.echo(f"Overall MTTD:       {analytics.get('overall_mttd_seconds', 0.0):.2f}s")
    typer.echo(f"Overall MTTR:       {analytics.get('overall_mttr_seconds', 0.0):.2f}s")

    overall_slo = float(analytics.get("overall_slo_compliance_pct", 100.0))
    slo_color = typer.colors.GREEN if overall_slo >= slo_target else typer.colors.RED
    typer.secho(
        f"Overall SLO Availability: {overall_slo:.4f}% (Target: {slo_target}%)",
        fg=slo_color,
        bold=True,
    )

    rules = analytics.get("rules", {})
    if rules:
        typer.echo("\nPer-Rule Incident Breakdown:")
        for rule_name, s in sorted(rules.items()):
            r_slo = float(s.get("slo_compliance_pct", 100.0))
            r_color = typer.colors.GREEN if r_slo >= slo_target else typer.colors.YELLOW
            typer.secho(f"  • {rule_name}:", bold=True)
            tot = s.get("total_incidents", 0)
            act = s.get("active_incidents", 0)
            mttd = s.get("mttd_seconds", 0.0)
            mttr = s.get("mttr_seconds", 0.0)
            typer.echo(
                f"      Total: {tot} | Active: {act} | "
                f"MTTD: {mttd:.1f}s | MTTR: {mttr:.1f}s"
            )
            typer.secho(f"      SLO Availability: {r_slo:.4f}%", fg=r_color)


@app.command("incident-history")
def incident_history_cmd(
    limit: Annotated[
        int,
        typer.Option("--limit", "-l", help="Maximum incident records to display."),
    ] = 20,
    rule: Annotated[
        str | None,
        typer.Option("--rule", "-r", help="Filter by alert rule name."),
    ] = None,
    active_only: Annotated[
        bool,
        typer.Option("--active-only", help="Display only ongoing active incidents."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output incident history as JSON."),
    ] = False,
) -> None:
    """Display historical or active alert incident lifecycle records."""
    service, tracker = _get_incident_tracker_or_service()
    if service is not None:
        incidents = service.get_incident_history(
            limit=limit,
            rule_name=rule,
            active_only=active_only,
        )
    else:
        if active_only:
            recs = tracker.get_active_incidents()
            if rule:
                recs = [r for r in recs if r.rule_name == rule]
            incidents = [r.to_dict() for r in recs[:limit]]
        else:
            recs = tracker.get_history(limit=limit, rule_name=rule)
            incidents = [r.to_dict() for r in recs]

    if json_output:
        typer.echo(json.dumps(incidents, indent=2))
        return

    if not incidents:
        typer.echo("No incidents recorded.")
        return

    typer.secho("=== Alert Incident Lifecycle History ===", bold=True)
    for inc in incidents:
        is_active = inc.get("is_active", False)
        status_color = typer.colors.RED if is_active else typer.colors.GREEN
        status_label = "ACTIVE" if is_active else "RESOLVED"
        dur = float(inc.get("duration_seconds", 0.0))
        rem = inc.get("remediations_triggered", 0)
        inc_id = inc.get("incident_id")
        r_name = inc.get("rule_name")
        sev = inc.get("severity")
        typer.secho(
            f"ID: {inc_id} | [{status_label}] | Rule: {r_name} | Severity: {sev}",
            fg=status_color,
            bold=True,
        )
        sil = inc.get("silenced", False)
        typer.echo(f"  Duration: {dur:.1f}s | Remediations: {rem} | Silenced: {sil}")
        if inc.get("root_causes"):
            typer.echo(f"  Root Causes: {', '.join(inc.get('root_causes', []))}")


def _get_tracer_or_service() -> tuple[Any | None, Any]:
    from music_recommender.tracing import get_global_tracer

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.tracer
    return None, get_global_tracer()


@app.command("list-traces")
def list_traces_command(
    limit: Annotated[
        int,
        typer.Option(
            "--limit",
            "-n",
            help="Maximum number of spans to display.",
            min=1,
            max=1000,
        ),
    ] = 20,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Filter spans by operation name."),
    ] = None,
    status: Annotated[
        str | None,
        typer.Option(
            "--status", "-s", help="Filter by span status (unset, ok, error)."
        ),
    ] = None,
    trace_id: Annotated[
        str | None,
        typer.Option("--trace-id", "-t", help="Filter by 32-hex character trace ID."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output spans as JSON array."),
    ] = False,
) -> None:
    """Display buffered execution spans and distributed trace identifiers."""
    _, tracer = _get_tracer_or_service()
    spans = tracer.get_spans(
        trace_id=trace_id,
        name=name,
        status=status,
        limit=limit,
    )

    if json_output:
        typer.echo(json.dumps([s.to_dict() for s in spans], indent=2))
        return

    if not spans:
        typer.echo("No spans recorded in buffer.")
        return

    typer.secho(f"=== Distributed Trace Spans ({len(spans)} matching) ===", bold=True)
    for s in spans:
        if s.status.value == "error":
            st_color = typer.colors.RED
        elif s.status.value == "ok":
            st_color = typer.colors.GREEN
        else:
            st_color = typer.colors.YELLOW

        dur_ms = s.duration_seconds * 1000.0
        typer.secho(
            f"[{s.status.value.upper()}] {s.name} ({dur_ms:.2f}ms)",
            fg=st_color,
            bold=True,
        )
        typer.echo(f"  Trace:  {s.trace_id}")
        parent_info = f" (Parent: {s.parent_span_id})" if s.parent_span_id else ""
        typer.echo(f"  Span:   {s.span_id}{parent_info}")
        typer.echo(f"  Start:  {s.start_time} | Kind: {s.kind.value}")
        if s.status_message:
            typer.secho(f"  Status: {s.status_message}", fg=typer.colors.RED)
        if s.attributes:
            attrs_preview = ", ".join(
                f"{k}={v}" for k, v in list(s.attributes.items())[:5]
            )
            typer.echo(f"  Attrs:  {attrs_preview}")


@app.command("trace-inspect")
def trace_inspect_command(
    trace_id: Annotated[
        str,
        typer.Argument(help="32-hex character trace identifier to inspect."),
    ],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output trace timeline as JSON array."),
    ] = False,
    otlp: Annotated[
        bool,
        typer.Option(
            "--otlp",
            help="Export trace spans in canonical OpenTelemetry JSON format.",
        ),
    ] = False,
) -> None:
    """Inspect all spans in a distributed trace timeline breakdown."""
    _, tracer = _get_tracer_or_service()
    spans = tracer.get_trace(trace_id.strip())

    if not spans:
        typer.secho(f"Trace '{trace_id}' not found.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    if otlp:
        export_payload = tracer.to_otlp_export(trace_id=trace_id.strip())
        typer.echo(json.dumps(export_payload, indent=2))
        return

    if json_output:
        typer.echo(json.dumps([s.to_dict() for s in spans], indent=2))
        return

    typer.secho(
        f"=== Distributed Trace Timeline: {trace_id} ({len(spans)} spans) ===",
        bold=True,
    )
    for i, s in enumerate(spans, 1):
        if s.status.value == "error":
            st_color = typer.colors.RED
        elif s.status.value == "ok":
            st_color = typer.colors.GREEN
        else:
            st_color = typer.colors.YELLOW

        indent = "  " if s.parent_span_id else ""
        dur_ms = s.duration_seconds * 1000.0
        typer.secho(
            f"{indent}{i}. [{s.status.value.upper()}] {s.name} ({dur_ms:.2f}ms)",
            fg=st_color,
            bold=True,
        )
        typer.echo(f"{indent}   Span ID: {s.span_id} (Kind: {s.kind.value})")
        if s.attributes:
            attrs_str = ", ".join(f"{k}={v}" for k, v in s.attributes.items())
            typer.echo(f"{indent}   Attributes: {attrs_str}")
        if s.events:
            for ev in s.events:
                typer.echo(
                    f"{indent}   Event: {ev.name} @ {ev.timestamp} {ev.attributes}"
                )


def _get_rate_limiter_or_service() -> tuple[Any | None, Any]:
    from music_recommender.ratelimit import get_global_rate_limiter

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.rate_limiter
    return None, get_global_rate_limiter()


@app.command("ratelimit-stats")
def ratelimit_stats_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON rate-limiter statistics."),
    ] = False,
) -> None:
    """Display aggregate distributed rate-limiter telemetry and tenant counts."""
    _service, engine = _get_rate_limiter_or_service()
    stats = engine.get_stats()
    if as_json:
        typer.echo(json.dumps(stats, indent=2))
        return

    typer.secho("=== Distributed Rate Limiter Stats ===", bold=True)
    typer.echo(f"Enabled:          {stats['enabled']}")
    typer.echo(f"Default Tier:     {stats['default_tier']}")
    typer.echo(f"Allowed Total:    {stats['requests_allowed_total']}")
    typer.echo(f"Rejected Total:   {stats['requests_rejected_total']}")
    typer.echo(f"Active Tenants:   {stats['active_tenants']}")
    typer.echo(f"Blocked Tenants:  {stats['blocked_tenants']}")
    for tenant in stats.get("tenants", []):
        status = "BLOCKED" if tenant.get("blocked") else "ACTIVE"
        typer.echo(
            f"  - {tenant['tenant_id']} [{tenant['tier']}] "
            f"daily={tenant['daily_used']}/{tenant['daily_quota']} "
            f"tokens={tenant['tokens_available']}/{tenant['burst_capacity']} "
            f"({status})"
        )


@app.command("tenant-quota")
def tenant_quota_command(
    tenant_id: Annotated[
        str,
        typer.Argument(help="Tenant identifier to inspect or update."),
    ],
    set_tier: Annotated[
        str | None,
        typer.Option(
            "--set-tier",
            help="Assign tier (free, pro, enterprise) to the tenant.",
        ),
    ] = None,
    unblock: Annotated[
        bool,
        typer.Option("--unblock", help="Lift any active quarantine block."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON tenant quota payload."),
    ] = False,
) -> None:
    """Inspect or manage a tenant's rate-limit tier, quota usage, and quarantine."""
    from music_recommender.ratelimit import TenantTier

    _service, engine = _get_rate_limiter_or_service()
    if set_tier is not None:
        try:
            resolved_tier = TenantTier(set_tier.strip().lower())
        except ValueError as exc:
            typer.secho(
                f"Invalid tier '{set_tier}'. Expected: free, pro, enterprise.",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=1) from exc
        engine.set_tenant_tier(tenant_id, resolved_tier)

    if unblock:
        engine.unblock_tenant(tenant_id)

    usage = engine.get_tenant_usage(tenant_id)
    if as_json:
        typer.echo(json.dumps(usage, indent=2))
        return

    typer.secho(f"=== Tenant Quota: {usage['tenant_id']} ===", bold=True)
    typer.echo(f"Tier:             {usage['tier']}")
    typer.echo(f"Algorithm:        {usage['algorithm']}")
    typer.echo(
        f"Token Bucket:     {usage['tokens_available']}/{usage['burst_capacity']} "
        f"(+{usage['requests_per_second']}/s)"
    )
    typer.echo(
        f"Sliding Window:   {usage['window_used']}/{usage['max_requests_per_window']} "
        f"per {usage['window_seconds']}s"
    )
    typer.echo(
        f"Daily Quota:      {usage['daily_used']}/{usage['daily_quota']} "
        f"(remaining={usage['daily_remaining']})"
    )
    typer.echo(f"Blocked:          {usage['blocked']}")


def _get_canary_router_or_service() -> tuple[Any | None, Any]:
    from music_recommender.canary import get_global_canary_router

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.canary_router
    return None, get_global_canary_router()


@app.command("canary-status")
def canary_status_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON shadow/canary deployment status."),
    ] = False,
) -> None:
    """Display active shadow/canary deployment policy, arm health, and A/B status."""
    _service, router = _get_canary_router_or_service()
    status = router.get_status()
    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return

    pol = status["policy"]
    champ = status["arms"]["champion"]
    cand = status["arms"]["canary"]
    typer.secho("=== Shadow & Canary Deployment Status ===", bold=True)
    typer.echo(f"Mode:             {pol['mode']}")
    typer.echo(f"Canary Weight:    {pol['canary_weight']:.2f}")
    typer.echo(
        f"Shadow Mirroring: {pol['shadow_enabled']} "
        f"(sample={pol['shadow_sample_rate']:.2f})"
    )
    typer.echo(f"Champion Arm:     req={champ['requests']} err={champ['errors']}")
    typer.echo(f"Canary Arm:       req={cand['requests']} err={cand['errors']}")


@app.command("canary-configure")
def canary_configure_command(
    weight: Annotated[
        float | None,
        typer.Option("--weight", min=0.0, max=1.0, help="Canary traffic weight 0..1."),
    ] = None,
    shadow: Annotated[
        bool | None,
        typer.Option(
            "--shadow/--no-shadow", help="Enable or disable shadow mirroring."
        ),
    ] = None,
    shadow_rate: Annotated[
        float | None,
        typer.Option(
            "--shadow-rate", min=0.0, max=1.0, help="Shadow sampling rate 0..1."
        ),
    ] = None,
    candidate_version: Annotated[
        str | None,
        typer.Option("--candidate-version", help="Candidate model version tag."),
    ] = None,
    rollback: Annotated[
        bool,
        typer.Option("--rollback", help="Immediately roll back canary to champion."),
    ] = False,
    promote: Annotated[
        bool,
        typer.Option("--promote", help="Promote canary candidate to 100% traffic."),
    ] = False,
    evaluate: Annotated[
        bool,
        typer.Option("--evaluate", help="Run A/B guardrail evaluation."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON output."),
    ] = False,
) -> None:
    """Configure shadow/canary traffic splitting, rollback, promote, or evaluate."""
    _service, router = _get_canary_router_or_service()

    if rollback and promote:
        typer.secho("Cannot pass both --rollback and --promote.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    if rollback:
        router.rollback(reason="cli_rollback")
    elif promote:
        router.promote()
    elif any(x is not None for x in (weight, shadow, shadow_rate, candidate_version)):
        router.update_policy(
            canary_weight=weight,
            shadow_enabled=shadow,
            shadow_sample_rate=shadow_rate,
            candidate_version=candidate_version,
        )

    evaluation = router.evaluate_guardrails() if evaluate else None
    payload: dict[str, Any] = router.get_status()
    if evaluation is not None:
        payload["evaluation"] = evaluation.to_dict()

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return

    pol = payload["policy"]
    typer.secho("=== Canary Policy Updated ===", bold=True)
    typer.echo(f"Mode:             {pol['mode']}")
    typer.echo(f"Canary Weight:    {pol['canary_weight']:.2f}")
    typer.echo(f"Candidate:        {pol['candidate_version']}")
    if evaluation is not None:
        typer.echo(f"Guardrail Status: {evaluation.status}")


def _get_drift_monitor_or_service() -> tuple[Any | None, Any]:
    from music_recommender.feature_drift import get_global_drift_monitor

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.drift_monitor
    return None, get_global_drift_monitor()


@app.command("drift-status")
def drift_status_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON feature drift status."),
    ] = False,
) -> None:
    """Display registered feature baselines, observation counts, and embedding age."""
    _service, monitor = _get_drift_monitor_or_service()
    status = monitor.get_status()
    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return

    emb = status["embedding"]
    typer.secho("=== Feature Drift & Embedding Status ===", bold=True)
    typer.echo(f"Baselines:        {status['baseline_count']}")
    typer.echo(
        f"Embedding Age:    {emb['age_hours']:.1f}h / {emb['max_age_hours']:.1f}h "
        f"(stale={emb['stale']})"
    )
    typer.echo(f"Retrain Triggers: {status['retrain_trigger_count']}")


@app.command("drift-evaluate")
def drift_evaluate_command(
    acknowledge_retrain: Annotated[
        bool,
        typer.Option(
            "--acknowledge-retrain",
            help="Acknowledge retraining completion and start cooldown.",
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON evaluation output."),
    ] = False,
) -> None:
    """Evaluate feature drift and embedding staleness or acknowledge retraining."""
    _service, monitor = _get_drift_monitor_or_service()
    if acknowledge_retrain:
        ack = monitor.acknowledge_retrain()
        if as_json:
            typer.echo(json.dumps(ack, indent=2))
            return
        typer.echo(
            f"Retraining acknowledged (triggers={ack['retrain_trigger_count']})."
        )
        return

    result = monitor.evaluate_drift()
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return

    dec = result["decision"]
    typer.secho("=== Feature Drift Evaluation ===", bold=True)
    typer.echo(f"Severity:         {dec['severity']}")
    typer.echo(f"Max PSI:          {result['max_psi']:.4f}")
    typer.echo(f"Should Retrain:   {dec['should_retrain']}")
    typer.echo(f"Cooldown Active:  {dec['cooldown_active']}")


def _get_replicator_or_service() -> tuple[Any | None, Any]:
    from music_recommender.replication import get_global_replicator

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.replicator
    return None, get_global_replicator()


@app.command("replication-status")
def replication_status_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON multi-region replication status."),
    ] = False,
) -> None:
    """Display active artifact manifest, regional health, and edge sync counts."""
    _service, rep = _get_replicator_or_service()
    status = rep.get_status()
    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return

    manifest = status.get("active_manifest")
    ver = manifest["model_version"] if manifest else "none"
    typer.secho("=== Multi-Region Replication Status ===", bold=True)
    typer.echo(f"Manifest Version: {ver}")
    typer.echo(
        f"Regions:          {status['regions_total']} total | "
        f"{status['regions_healthy']} healthy | {status['regions_synced']} synced"
    )
    typer.echo(f"Failover Events:  {status['failover_events_total']}")
    for r in status.get("regions", []):
        typer.echo(
            f"  - {r['region_id']} [{r['health']}] "
            f"synced={r['synced']} score={r['health_score']}"
        )


@app.command("replication-sync")
def replication_sync_command(
    region: Annotated[
        str | None,
        typer.Option("--region", help="Sync a single region ID (default: all)."),
    ] = None,
    publish_version: Annotated[
        str | None,
        typer.Option("--publish-version", help="Publish a new manifest version first."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON sync result."),
    ] = False,
) -> None:
    """Publish optional model manifest and sync regional edge artifact caches."""
    _service, rep = _get_replicator_or_service()
    if publish_version is not None:
        rep.publish_manifest(publish_version)

    try:
        if region is not None:
            result = rep.sync_region(region).to_dict(rep._manifest)
        else:
            result = rep.sync_all_regions()
    except (ValueError, KeyError) as exc:
        typer.secho(f"Sync failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return

    if region is not None:
        typer.echo(
            f"Synced region '{result['region_id']}' to {result['cached_version']}."
        )
    else:
        typer.echo(
            f"Synced {len(result['synced_regions'])} region(s) to "
            f"{result['model_version']}."
        )


def _get_explainability_or_service() -> tuple[Any | None, Any]:
    from music_recommender.explainability import get_global_explainability_engine

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.explainability_engine
    return None, get_global_explainability_engine()


@app.command("explain-graph")
def explain_graph_command(
    user_id: Annotated[
        str,
        typer.Argument(help="User ID to generate an explanation graph for."),
    ],
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=1, max=50, help="Number of recs."),
    ] = 5,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON explanation graph."),
    ] = False,
) -> None:
    """Generate an interactive user-to-factor-to-artist explanation graph."""
    svc, engine = _get_explainability_or_service()
    if svc is not None:
        graph = svc.explain_recommendation_graph(user_id, top_k=top_k)
    else:
        graph = engine.build_explanation_graph(user_id, [])

    if as_json:
        typer.echo(json.dumps(graph, indent=2))
        return

    typer.secho(f"=== Explanation Graph: {graph['user_id']} ===", bold=True)
    typer.echo(f"Nodes: {graph['node_count']} | Edges: {graph['edge_count']}")
    for edge in graph.get("edges", [])[:15]:
        typer.echo(
            f"  {edge['source']} --[{edge['relation']}:{edge['weight']}]--> "
            f"{edge['target']}"
        )


@app.command("user-preferences")
def user_preferences_command(
    user_id: Annotated[
        str,
        typer.Argument(help="User ID to inspect or update preference overrides."),
    ],
    boost_genre: Annotated[
        str | None,
        typer.Option("--boost-genre", help="Genre to boost (e.g. pop:0.4 or pop)."),
    ] = None,
    mute_genre: Annotated[
        str | None,
        typer.Option("--mute-genre", help="Genre to mute."),
    ] = None,
    block_artist: Annotated[
        str | None,
        typer.Option("--block-artist", help="Artist ID to block."),
    ] = None,
    clear: Annotated[
        bool,
        typer.Option("--clear", help="Clear stored preference overrides."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON preference profile."),
    ] = False,
) -> None:
    """Inspect or manage user preference overrides (boosts, mutes, blocks)."""
    _svc, engine = _get_explainability_or_service()

    if clear:
        engine.clear_user_preferences(user_id)
    else:
        current = engine.get_user_preferences(user_id)
        boosted = dict(current.boosted_genres)
        muted = set(current.muted_genres)
        blocked = set(current.blocked_artists)
        changed = False

        if boost_genre is not None:
            if ":" in boost_genre:
                g_name, g_val = boost_genre.split(":", 1)
                boosted[g_name.strip().lower()] = float(g_val)
            else:
                boosted[boost_genre.strip().lower()] = 0.35
            changed = True
        if mute_genre is not None:
            muted.add(mute_genre.strip().lower())
            changed = True
        if block_artist is not None:
            blocked.add(block_artist.strip())
            changed = True

        if changed:
            engine.set_user_preferences(
                user_id,
                boosted_genres=boosted,
                muted_genres=sorted(muted),
                blocked_artists=sorted(blocked),
            )

    profile = engine.get_user_preferences(user_id).to_dict()
    if as_json:
        typer.echo(json.dumps(profile, indent=2))
        return

    typer.secho(f"=== User Preferences: {profile['user_id']} ===", bold=True)
    typer.echo(f"Boosted Genres:   {profile['boosted_genres']}")
    typer.echo(f"Muted Genres:     {profile['muted_genres']}")
    typer.echo(f"Blocked Artists:  {profile['blocked_artists']}")


def _get_privacy_or_service() -> tuple[Any | None, Any]:
    from music_recommender.privacy import get_global_privacy_manager

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.privacy_manager
    return None, get_global_privacy_manager()


@app.command("privacy-status")
def privacy_status_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON privacy and DP budget status."),
    ] = False,
) -> None:
    """Display consent ledger counts, DP noise config, and epsilon expenditure."""
    _service, mgr = _get_privacy_or_service()
    status = mgr.get_status()
    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return

    cfg = status["config"]
    typer.secho("=== Federated Privacy & DP Budget Status ===", bold=True)
    typer.echo(f"Consent Records:  {status['consent_records_count']}")
    typer.echo(f"Tracked Budgets:  {status['tracked_budgets_count']}")
    typer.echo(f"Exhausted Users:  {status['exhausted_budgets_count']}")
    typer.echo(
        f"Epsilon Spent:    {status['total_epsilon_spent']:.4f} "
        f"(max/user={cfg['max_epsilon']})"
    )
    typer.echo(f"Federated Rounds: {status['federated_rounds_total']}")


@app.command("privacy-consent")
def privacy_consent_command(
    user_id: Annotated[
        str,
        typer.Argument(help="User ID to inspect or update consent scopes for."),
    ],
    grant: Annotated[
        str | None,
        typer.Option(
            "--grant",
            help=(
                "Comma-separated consent scopes "
                "(personalization,federated_updates,analytics)."
            ),
        ),
    ] = None,
    revoke: Annotated[
        bool,
        typer.Option("--revoke", help="Revoke all consent scopes for this user."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON consent and budget payload."),
    ] = False,
) -> None:
    """Inspect or manage a user's privacy consent scopes and DP budget."""
    _service, mgr = _get_privacy_or_service()

    if revoke and grant is not None:
        typer.secho("Cannot pass both --grant and --revoke.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    if revoke:
        mgr.revoke_consent(user_id)
    elif grant is not None:
        scopes = [s.strip() for s in grant.split(",") if s.strip()]
        try:
            mgr.set_consent(user_id, scopes)
        except ValueError as exc:
            typer.secho(f"Invalid consent scope: {exc}", fg=typer.colors.RED)
            raise typer.Exit(code=1) from exc

    consent = mgr.get_consent(user_id).to_dict()
    budget = mgr.get_budget(user_id).to_dict()
    payload = {"consent": consent, "budget": budget}

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return

    typer.secho(f"=== User Privacy: {user_id} ===", bold=True)
    typer.echo(f"Granted Scopes:   {consent['granted_scopes']}")
    typer.echo(
        f"DP Budget:        {budget['epsilon_spent']}/{budget['max_epsilon']} "
        f"(remaining={budget['remaining_epsilon']})"
    )


def _get_postmortem_or_service() -> tuple[Any | None, Any]:
    from music_recommender.postmortem import get_global_postmortem_engine

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.postmortem_engine
    return None, get_global_postmortem_engine()


@app.command("postmortem-generate")
def postmortem_generate_command(
    incident_id: Annotated[
        str,
        typer.Argument(help="Unique incident identifier (e.g. inc-2026-01)."),
    ],
    title: Annotated[
        str,
        typer.Option("--title", help="Human-readable incident title."),
    ] = "Production Incident",
    severity: Annotated[
        str,
        typer.Option("--severity", help="Incident severity (sev1, sev2, sev3, sev4)."),
    ] = "sev2",
    duration: Annotated[
        float,
        typer.Option("--duration", help="Total incident duration in minutes."),
    ] = 10.0,
    symptoms: Annotated[
        str,
        typer.Option("--symptoms", help="Comma-separated symptom tags."),
    ] = "latency,p99",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON postmortem payload."),
    ] = False,
) -> None:
    """Generate a structured incident postmortem and match root-cause runbooks."""
    _service, engine = _get_postmortem_or_service()
    symptom_list = [s.strip() for s in symptoms.split(",") if s.strip()]
    try:
        pm = engine.generate_postmortem(
            incident_id=incident_id,
            title=title,
            severity=severity,
            duration_minutes=duration,
            symptoms=symptom_list,
        )
    except ValueError as exc:
        typer.secho(f"Invalid postmortem parameters: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(pm.to_dict(), indent=2))
        return

    typer.echo(pm.to_markdown())


@app.command("sla-report")
def sla_report_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON SLA compliance report."),
    ] = False,
) -> None:
    """Display rolling SLA availability and error-budget burn status."""
    _service, engine = _get_postmortem_or_service()
    report = engine.compute_sla_report().to_dict()
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return

    typer.secho("=== Rolling SLA Compliance Report ===", bold=True)
    typer.echo(f"Service:          {report['service_name']}")
    typer.echo(
        f"Availability:     {report['achieved_availability_pct']:.4f}% "
        f"(target={report['target_availability_pct']}%)"
    )
    typer.echo(
        f"Downtime:         {report['total_downtime_minutes']:.2f}m / "
        f"{report['allowed_downtime_minutes']:.2f}m allowed"
    )
    typer.echo(
        f"Error Budget Rem: {report['error_budget_remaining_pct']:.2f}% "
        f"(breached={report['sla_breached']})"
    )
    typer.echo(f"Incidents:        {report['incident_count']}")


def _get_transfer_engine_or_service() -> tuple[Any | None, Any]:
    from music_recommender.cold_start_transfer import get_global_transfer_engine

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.transfer_engine
    return None, get_global_transfer_engine()


@app.command("onboarding-status")
def onboarding_status_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON cold-start onboarding status."),
    ] = False,
) -> None:
    """Display catalog anchor count and cold-start artist onboarding metrics."""
    _service, engine = _get_transfer_engine_or_service()
    status = engine.get_status()
    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return

    typer.secho("=== Cold-Start Metadata Transfer Status ===", bold=True)
    typer.echo(f"Catalog Anchors:   {status['anchors_registered']}")
    typer.echo(f"Embedding Dim:     {status['embedding_dim']}")
    typer.echo(
        f"Onboarded Artists: {status['onboarded_count']} "
        f"(active={status['active_onboarded_count']})"
    )
    typer.echo(f"Mean Confidence:   {status['mean_confidence']:.4f}")


@app.command("onboard-artist")
def onboard_artist_command(
    artist_id: Annotated[
        str,
        typer.Argument(help="External artist ID to onboard."),
    ],
    name: Annotated[
        str,
        typer.Option("--name", help="Artist display name."),
    ] = "New Artist",
    platform: Annotated[
        str,
        typer.Option("--platform", help="Source platform (spotify, bandcamp, etc.)."),
    ] = "spotify",
    genres: Annotated[
        str,
        typer.Option("--genres", help="Comma-separated genre tags."),
    ] = "pop",
    moods: Annotated[
        str,
        typer.Option("--moods", help="Comma-separated mood tags."),
    ] = "",
    country: Annotated[
        str,
        typer.Option("--country", help="Artist country code."),
    ] = "",
    era: Annotated[
        str,
        typer.Option("--era", help="Artist era tag (e.g. 2020s)."),
    ] = "",
    popularity: Annotated[
        float,
        typer.Option("--popularity", help="External popularity score in [0, 1]."),
    ] = 0.0,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON onboarded artist record."),
    ] = False,
) -> None:
    """Project and onboard a zero-interaction external artist via metadata transfer."""
    from music_recommender.cold_start_transfer import ExternalArtistProfile

    _service, engine = _get_transfer_engine_or_service()
    genre_tuple = tuple(g.strip() for g in genres.split(",") if g.strip())
    mood_tuple = tuple(m.strip() for m in moods.split(",") if m.strip())
    try:
        profile = ExternalArtistProfile(
            artist_id=artist_id,
            artist_name=name,
            source_platform=platform,
            genres=genre_tuple,
            mood_tags=mood_tuple,
            country=country,
            era=era,
            external_popularity=popularity,
        )
        record = engine.onboard_artist(profile).to_dict()
    except ValueError as exc:
        typer.secho(f"Invalid onboarding profile: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(record, indent=2))
        return

    typer.secho(f"=== Onboarded Artist: {name} ({artist_id}) ===", bold=True)
    typer.echo(f"Status:          {record['status']}")
    typer.echo(f"Confidence:      {record['confidence_score']:.4f}")
    typer.echo(f"Embedding Dim:   {record['embedding_dim']}")
    anchors = [n["anchor_artist_id"] for n in record["nearest_anchors"]]
    typer.echo(f"Nearest Anchors: {anchors}")


def _get_trajectory_engine_or_service() -> tuple[Any | None, Any]:
    from music_recommender.mood_trajectory import get_global_trajectory_engine

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.trajectory_engine
    return None, get_global_trajectory_engine()


@app.command("trajectory-status")
def trajectory_status_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON mood trajectory status."),
    ] = False,
) -> None:
    """Display active mood trajectory sessions and smoothness telemetry."""
    _service, engine = _get_trajectory_engine_or_service()
    status = engine.get_status()
    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return

    typer.secho("=== Real-Time Mood Trajectory Status ===", bold=True)
    typer.echo(f"Active Sessions:     {status['active_sessions']}")
    typer.echo(f"Playlists Sequenced: {status['playlists_sequenced_total']}")
    typer.echo(f"Mean Smoothness:     {status['mean_smoothness']:.4f}")
    typer.echo(f"Mean Arc Adherence:  {status['mean_arc_adherence']:.4f}")


@app.command("trajectory-sequence")
def trajectory_sequence_command(
    session_id: Annotated[
        str,
        typer.Argument(help="Listening session identifier."),
    ],
    arc: Annotated[
        str,
        typer.Option(
            "--arc",
            help="Mood arc (warm_up, cool_down, peak_arc, steady_vibe, mood_lift).",
        ),
    ] = "warm_up",
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="Maximum number of items to sequence."),
    ] = 5,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON sequenced playlist."),
    ] = False,
) -> None:
    """Adaptively sequence a session playlist along a target mood trajectory."""
    from music_recommender.mood_trajectory import MoodPoint

    service, engine = _get_trajectory_engine_or_service()
    try:
        if service is not None:
            playlist = service.sequence_session_playlist(
                session_id=session_id,
                arc=arc,
                max_items=top_k,
            )
        else:
            default_pool = [
                MoodPoint("sample_1", "Ambient Dawn", energy=0.22, valence=0.55),
                MoodPoint("sample_2", "Warm Groove", energy=0.52, valence=0.68),
                MoodPoint("sample_3", "Peak Synth", energy=0.88, valence=0.82),
            ]
            playlist = engine.sequence_playlist(
                session_id=session_id,
                candidates=default_pool,
                arc=arc,
                max_items=top_k,
            ).to_dict()
    except ValueError as exc:
        typer.secho(f"Invalid trajectory request: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(playlist, indent=2))
        return

    typer.secho(
        f"=== Sequenced Playlist: {session_id} ({playlist['arc']}) ===", bold=True
    )
    typer.echo(
        f"Smoothness: {playlist['smoothness_score']:.4f} | "
        f"Adherence: {playlist['arc_adherence_score']:.4f}"
    )
    for idx, item in enumerate(playlist["items"], start=1):
        typer.echo(
            f"  {idx}. {item['title']} "
            f"(E={item['energy']:.2f}, V={item['valence']:.2f})"
        )


def _get_cost_engine_or_service() -> tuple[Any | None, Any]:
    from music_recommender.cost_attribution import get_global_cost_engine

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.cost_engine
    return None, get_global_cost_engine()


@app.command("cost-status")
def cost_status_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON multi-tenant cost status."),
    ] = False,
) -> None:
    """Display multi-tenant cost attribution spend and budget alert counts."""
    _service, engine = _get_cost_engine_or_service()
    status = engine.get_status()
    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return

    typer.secho("=== Multi-Tenant Cost Attribution Status ===", bold=True)
    typer.echo(f"Tracked Tenants:     {status['tenants_tracked']}")
    typer.echo(f"Total Requests:      {status['total_requests']}")
    typer.echo(f"Total Cost (USD):    ${status['total_cost_usd']:.4f}")
    typer.echo(f"Over-Budget Tenants: {status['tenants_over_budget']}")


@app.command("capacity-forecast")
def capacity_forecast_command(
    samples: Annotated[
        str | None,
        typer.Option(
            "--samples",
            help="Comma-separated daily request counts for linear trend extrapolation.",
        ),
    ] = None,
    horizon_days: Annotated[
        int,
        typer.Option("--horizon-days", help="Forecast horizon in days."),
    ] = 30,
    current_replicas: Annotated[
        int,
        typer.Option("--current-replicas", help="Current serving replica count."),
    ] = 2,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON capacity forecast."),
    ] = False,
) -> None:
    """Forecast serving request growth, recommended replicas, and monthly spend."""
    _service, engine = _get_cost_engine_or_service()
    parsed_samples: list[float] | None = None
    if samples is not None and samples.strip():
        try:
            parsed_samples = [
                float(part.strip()) for part in samples.split(",") if part.strip()
            ]
        except ValueError as exc:
            typer.secho(f"Invalid --samples value: {exc}", fg=typer.colors.RED)
            raise typer.Exit(code=1) from exc
    try:
        report = engine.forecast_capacity(
            daily_request_samples=parsed_samples,
            horizon_days=horizon_days,
            current_replicas=current_replicas,
        ).to_dict()
    except ValueError as exc:
        typer.secho(f"Invalid forecast parameters: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return

    typer.secho(
        f"=== Capacity Forecast ({report['horizon_days']}d Horizon) ===", bold=True
    )
    typer.echo(
        f"Daily Requests: {report['current_daily_requests']:.0f} -> "
        f"{report['projected_daily_requests']:.0f} "
        f"({report['growth_rate_daily_pct']:+.2f}%/day)"
    )
    typer.echo(
        f"Replicas:       {report['current_replicas']} current -> "
        f"{report['recommended_replicas']} recommended "
        f"(headroom={report['headroom_pct']:.1f}%)"
    )
    typer.echo(f"Est. Monthly:   ${report['projected_monthly_cost_usd']:.2f}")


def _get_model_card_engine_or_service() -> tuple[Any | None, Any]:
    from music_recommender.model_card import get_global_model_card_engine

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.model_card_engine
    return None, get_global_model_card_engine()


@app.command("fairness-audit")
def fairness_audit_command(
    sample_users: Annotated[
        int,
        typer.Option("--sample-users", help="Number of users to sample for audit."),
    ] = 5,
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="Top-K recommendations per user to audit."),
    ] = 5,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON fairness audit report."),
    ] = False,
) -> None:
    """Run a popularity and exposure fairness audit across recommendations."""
    service, engine = _get_model_card_engine_or_service()
    if service is not None:
        report = service.run_fairness_audit(sample_users=sample_users, top_k=top_k)
    else:
        report = engine.run_fairness_audit(
            {"u1": ["a1", "a2", "a3"], "u2": ["a2", "a3", "a4"]},
            catalog_item_ids=["a1", "a2", "a3", "a4"],
        ).to_dict()

    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return

    typer.secho("=== Bias & Fairness Audit Report ===", bold=True)
    typer.echo(f"Audit ID:         {report['audit_id']}")
    typer.echo(f"Verdict:          {report['status']}")
    typer.echo(f"Exposure Gini:    {report['exposure_gini']:.4f}")
    typer.echo(f"Long-Tail Share:  {report['long_tail_share']:.4f}")
    typer.echo(f"Catalog Coverage: {report['catalog_coverage']:.4f}")
    typer.echo(f"Group Disparity:  {report['group_disparity']:.4f}")


@app.command("model-card")
def model_card_command(
    model_name: Annotated[
        str,
        typer.Option("--model-name", help="Model name for the compliance card."),
    ] = "hybrid-als-music-recommender",
    model_version: Annotated[
        str,
        typer.Option("--model-version", help="Model version string."),
    ] = "0.53.0",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON compliance model card."),
    ] = False,
) -> None:
    """Generate and export a structured Markdown/JSON compliance model card."""
    service, engine = _get_model_card_engine_or_service()
    if service is not None:
        card = service.generate_model_card(
            model_name=model_name, model_version=model_version
        )
    else:
        card = engine.generate_model_card(
            model_name=model_name, model_version=model_version
        ).to_dict()

    if as_json:
        typer.echo(json.dumps(card, indent=2))
        return

    typer.echo(card["markdown"])


def _get_vector_index_or_service() -> tuple[Any | None, Any]:
    from music_recommender.multimodal_index import get_global_vector_index

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.vector_index
    return None, get_global_vector_index()


@app.command("vector-index-status")
def vector_index_status_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON multi-modal vector index status."),
    ] = False,
) -> None:
    """Display multi-modal vector index size, LSH buckets, and ANN recall."""
    _service, idx = _get_vector_index_or_service()
    status = idx.get_status()
    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return

    typer.secho("=== Multi-Modal Vector Index & ANN Status ===", bold=True)
    typer.echo(f"Indexed Items:   {status['items_indexed']}")
    typer.echo(
        f"LSH Buckets:     {status['bucket_count']} (planes={status['num_planes']})"
    )
    typer.echo(f"Queries Total:   {status['queries_total']}")
    typer.echo(f"Latest Recall@K: {status['latest_recall_at_k']:.4f}")


@app.command("vector-index-benchmark")
def vector_index_benchmark_command(
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="Top-K neighbors to evaluate Recall@K on."),
    ] = 5,
    max_queries: Annotated[
        int,
        typer.Option(
            "--max-queries", help="Maximum number of query items to benchmark."
        ),
    ] = 20,
    max_probe_buckets: Annotated[
        int,
        typer.Option("--max-probe-buckets", help="LSH buckets probed per ANN query."),
    ] = 6,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON ANN Recall@K benchmark report."),
    ] = False,
) -> None:
    """Benchmark LSH-ANN Recall@K and latency speedup against exact cosine search."""
    _service, idx = _get_vector_index_or_service()
    try:
        report = idx.evaluate_ann_recall(
            top_k=top_k,
            max_queries=max_queries,
            max_probe_buckets=max_probe_buckets,
        ).to_dict()
    except ValueError as exc:
        typer.secho(f"Benchmark unavailable: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return

    typer.secho(f"=== Hybrid ANN Recall@{report['top_k']} Benchmark ===", bold=True)
    typer.echo(f"Queries:       {report['num_queries']}")
    typer.echo(f"Recall@K:      {report['recall_at_k']:.4f}")
    typer.echo(
        f"Latency (ms):  exact={report['mean_exact_latency_ms']:.4f} | "
        f"ann={report['mean_ann_latency_ms']:.4f} "
        f"(speedup={report['speedup_factor']:.2f}x)"
    )


def _get_chaos_controller_or_service() -> tuple[Any | None, Any]:
    from music_recommender.chaos_rollback import get_chaos_controller

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.chaos_controller
    return None, get_chaos_controller()


@app.command("chaos-status")
def chaos_status_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON chaos and rollback status."),
    ] = False,
) -> None:
    """Display chaos fault-injection rules and canary rollback playbook status."""
    _service, controller = _get_chaos_controller_or_service()
    status = controller.get_status()
    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return

    typer.secho("=== Chaos Fault-Injection & Rollback Status ===", bold=True)
    typer.echo(
        f"Fault Rules:     {status['active_rules']} active / "
        f"{status['total_rules']} total"
    )
    typer.echo(f"Injections:      {status['injections_total']}")
    typer.echo(f"Playbooks:       {status['playbooks_registered']}")
    typer.echo(f"Rollbacks Run:   {status['rollbacks_executed_total']}")


@app.command("chaos-simulate")
def chaos_simulate_command(
    fault_type: Annotated[
        str,
        typer.Option("--fault-type", help="Fault type to simulate."),
    ] = "latency_spike",
    probability: Annotated[
        float,
        typer.Option("--probability", help="Fault injection probability (0.0-1.0)."),
    ] = 0.5,
    latency_ms: Annotated[
        float,
        typer.Option("--latency-ms", help="Added latency in milliseconds."),
    ] = 350.0,
    error_rate_boost: Annotated[
        float,
        typer.Option("--error-rate-boost", help="Additional error rate (0.0-1.0)."),
    ] = 0.0,
    blast_radius_pct: Annotated[
        float,
        typer.Option("--blast-radius-pct", help="Blast radius percentage (0-100)."),
    ] = 50.0,
    sample_size: Annotated[
        int,
        typer.Option("--sample-size", help="Number of synthetic requests to simulate."),
    ] = 200,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON blast-radius simulation report."),
    ] = False,
) -> None:
    """Simulate latency and error-rate blast radius for a chaos fault scenario."""
    from music_recommender.chaos_rollback import ChaosFaultRule, FaultType

    _service, controller = _get_chaos_controller_or_service()
    try:
        rule = ChaosFaultRule(
            rule_id="cli-simulation",
            fault_type=FaultType(fault_type),
            probability=probability,
            latency_ms=latency_ms,
            error_rate_boost=error_rate_boost,
            blast_radius_pct=blast_radius_pct,
        )
        report = controller.simulate_blast_radius(
            rule, sample_size=sample_size
        ).to_dict()
    except ValueError as exc:
        typer.secho(f"Simulation failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return

    typer.secho("=== Chaos Blast-Radius Simulation ===", bold=True)
    typer.echo(
        f"Affected:       {report['affected_requests']}/{report['simulated_requests']} "
        f"({report['affected_pct']:.1f}%)"
    )
    typer.echo(
        f"Error Rate:     {report['baseline_error_rate']:.4f} -> "
        f"{report['projected_error_rate']:.4f}"
    )
    typer.echo(
        f"P95 Latency:    {report['baseline_p95_ms']:.1f}ms -> "
        f"{report['projected_p95_ms']:.1f}ms"
    )
    typer.echo(f"Rollback Rec.:  {report['recommended_rollback']}")


@app.command("chaos-rollback")
def chaos_rollback_command(
    playbook_id: Annotated[
        str,
        typer.Option("--playbook-id", help="Rollback playbook identifier to execute."),
    ] = "default-latency-rollback",
    reason: Annotated[
        str,
        typer.Option("--reason", help="Reason for triggering the rollback playbook."),
    ] = "manual operator trigger",
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Simulate playbook without rolling back."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON rollback execution record."),
    ] = False,
) -> None:
    """Execute a canary rollback playbook via the chaos controller."""
    from music_recommender.canary import get_global_canary_router

    service, controller = _get_chaos_controller_or_service()
    router = (
        service.canary_router if service is not None else get_global_canary_router()
    )
    try:
        record = controller.trigger_rollback(
            playbook_id,
            reason=reason,
            canary_router=router,
            dry_run=dry_run,
        ).to_dict()
    except KeyError as exc:
        typer.secho(f"Rollback failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(record, indent=2))
        return

    typer.secho("=== Canary Rollback Playbook Execution ===", bold=True)
    typer.echo(f"Execution ID:   {record['execution_id']}")
    typer.echo(f"Playbook:       {record['playbook_id']}")
    typer.echo(f"Status:         {record['status']}")
    typer.echo(f"Canary Rolled:  {record['canary_rolled_back']}")


def _get_graph_engine_or_service() -> tuple[Any | None, Any]:
    from music_recommender.graph_community import get_graph_community_engine

    service: RecommenderService | None = None
    try:
        service = RecommenderService.from_artifacts()
    except Exception as exc:
        logger.debug("RecommenderService unavailable: %s", exc)

    if service is not None:
        return service, service.graph_engine
    return None, get_graph_community_engine()


@app.command("graph-status")
def graph_status_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON listening graph status."),
    ] = False,
) -> None:
    """Display listening graph community detection and playlist co-authoring status."""
    _service, engine = _get_graph_engine_or_service()
    status = engine.get_status()
    if as_json:
        typer.echo(json.dumps(status, indent=2))
        return

    typer.secho("=== Listening Graph & Collaborative Playlist Status ===", bold=True)
    typer.echo(
        f"Graph Nodes:     {status['users_tracked']} users / "
        f"{status['artists_tracked']} artists"
    )
    typer.echo(f"Edges:           {status['edges_total']}")
    typer.echo(
        f"Communities:     {status['communities_detected']} "
        f"(modularity={status['last_modularity']:.4f})"
    )
    typer.echo(f"Playlists Made:  {status['playlists_generated']}")


@app.command("graph-communities")
def graph_communities_command(
    max_iterations: Annotated[
        int,
        typer.Option("--max-iterations", help="Max Label Propagation iterations."),
    ] = 20,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON detected communities."),
    ] = False,
) -> None:
    """Detect user-artist listening communities via bipartite Label Propagation."""
    _service, engine = _get_graph_engine_or_service()
    try:
        communities = [
            c.to_dict()
            for c in engine.detect_communities(max_iterations=max_iterations)
        ]
    except ValueError as exc:
        typer.secho(f"Community detection failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(
            json.dumps(
                {"communities": communities, "count": len(communities)}, indent=2
            )
        )
        return

    typer.secho("=== Listening Graph Communities ===", bold=True)
    typer.echo(f"Detected: {len(communities)} communities")
    for comm in communities:
        typer.echo(
            f"- {comm['community_id']}: {comm['member_count']} users, "
            f"cohesion={comm['cohesion_score']:.3f}, "
            f"top_artists={', '.join(comm['top_artists'][:3])}"
        )


@app.command("co-author-playlist")
def co_author_playlist_command(
    users: Annotated[
        str,
        typer.Option(
            "--users",
            help="Comma-separated co-author user IDs (at least 2).",
        ),
    ],
    title: Annotated[
        str,
        typer.Option("--title", help="Collaborative playlist title."),
    ] = "Collaborative Mix",
    strategy: Annotated[
        str,
        typer.Option(
            "--strategy",
            help="Consensus strategy (borda, weighted_mean, least_misery, "
            "most_pleasure, fair_round_robin).",
        ),
    ] = "borda",
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="Maximum playlist entries to include."),
    ] = 10,
    exclude_single_listener: Annotated[
        bool,
        typer.Option(
            "--exclude-single-listener",
            help="Only include artists listened to by at least 2 co-authors.",
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON collaborative playlist."),
    ] = False,
) -> None:
    """Co-author a consensus collaborative playlist for a group of listeners."""
    from music_recommender.graph_community import ConsensusStrategy

    _service, engine = _get_graph_engine_or_service()
    co_authors = [u.strip() for u in users.split(",") if u.strip()]
    try:
        playlist = engine.co_author_playlist(
            co_authors,
            title=title,
            strategy=ConsensusStrategy(strategy),
            top_k=top_k,
            exclude_single_listener=exclude_single_listener,
        ).to_dict()
    except (KeyError, ValueError) as exc:
        typer.secho(f"Playlist co-authoring failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(playlist, indent=2))
        return

    typer.secho(
        f"=== Collaborative Playlist: {playlist['title']} ===",
        bold=True,
    )
    typer.echo(f"Strategy:       {playlist['strategy']}")
    typer.echo(f"Co-Authors:     {', '.join(playlist['co_authors'])}")
    typer.echo(
        f"Harmony / Min:  {playlist['group_harmony_score']:.4f} / "
        f"{playlist['fairness_min_satisfaction']:.4f}"
    )
    for idx, entry in enumerate(playlist["entries"], start=1):
        typer.echo(
            f"  {idx}. {entry['artist_name']} ({entry['artist_id']}) "
            f"— score={entry['consensus_score']:.3f}, "
            f"supporters={entry['supporter_count']}"
        )


if __name__ == "__main__":
    app()  # pragma: no cover - CLI entry point invoked by `python -m`
