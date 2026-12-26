import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import music_recommender.service as service_module
from music_recommender.alerting import (
    AlertEvaluator,
    AlertRule,
    AlertSilenceRule,
    AlertTransition,
    MaintenanceWindow,
    SilenceMatcher,
    WebhookDispatcher,
)
from music_recommender.artifacts import (
    build_artist_stats,
    build_recommender_artifact,
    load_artifact,
    save_artifact,
)
from music_recommender.bandit import (
    DEFAULT_COLD_START_ARMS,
    DEFAULT_CONTEXT_FEATURES,
    BanditMaintenanceWorker,
    DriftSafetyThresholds,
    LinUCBContextualBandit,
    StreamingFeedbackQueue,
    append_bandit_feedback,
    append_bandit_feedback_batch,
    load_bandit_feedback,
    save_bandit_context_features,
    snapshot_bandit_state,
    write_bandit_state,
)
from music_recommender.config import (
    ALERT_WEBHOOK_URL_ENV_VAR,
    BANDIT_AUTO_ROLLBACK_ON_DRIFT_ENV_VAR,
    BANDIT_DRIFT_MAX_L2_ENV_VAR,
    BANDIT_DRIFT_MAX_REWARD_DROP_ENV_VAR,
    BANDIT_DRIFT_MIN_COSINE_ENV_VAR,
    BANDIT_ENABLE_DRIFT_GUARDRAILS_ENV_VAR,
    BANDIT_ENABLE_MAINTENANCE_ENV_VAR,
    BANDIT_MAINTENANCE_INTERVAL_ENV_VAR,
    CONTEXT_FEATURES_ENV_VAR,
)
from music_recommender.content import build_content_artifacts
from music_recommender.ltr import train_ltr_ranker
from music_recommender.model import train_als_model
from music_recommender.preprocessing import build_user_item_matrix, create_id_mappings
from music_recommender.service import RecommenderService


def service_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["user_1", "user_1", "user_2", "user_2", "user_3", "user_3"],
            "artist_id": [
                "artist_1",
                "artist_2",
                "artist_2",
                "artist_3",
                "artist_3",
                "artist_4",
            ],
            "artist_name": ["A", "B", "B", "C", "C", "D"],
            "play_count": [10, 8, 9, 7, 8, 6],
        }
    )


def service_metadata_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "artist_id": ["artist_1", "artist_2", "artist_3", "artist_4"],
            "artist_name": ["A", "B", "C", "D"],
            "genres": ["pop", "pop;dance", "rock", "soul"],
            "mood_tags": ["bright", "bright;fun", "raw", "warm"],
            "country": ["United States", "United States", "United Kingdom", "Canada"],
            "era": ["2020s", "2020s", "2000s", "2010s"],
        }
    )


def create_service(
    tmp_path: Path,
    ranking_config: dict[str, object] | None = None,
    ltr_model: object | None = None,
    auto_sweep_threshold: int | None = None,
    bandit_policy_type: str | None = None,
    bandit_alpha_decay: float | None = None,
    bandit_gamma: float | None = None,
    feedback_queue: StreamingFeedbackQueue | None = None,
    enable_streaming_feedback: bool = False,
    maintenance_worker: BanditMaintenanceWorker | None = None,
    enable_maintenance: bool = False,
    maintenance_interval_seconds: float | None = None,
    snapshot_on_sweep: bool | None = None,
    auto_update_policy: bool | None = None,
    drift_guardrails_enabled: bool | None = None,
    drift_max_l2: float | None = None,
    drift_min_cosine: float | None = None,
    drift_max_reward_drop: float | None = None,
    auto_rollback_on_drift: bool | None = None,
    drift_thresholds: DriftSafetyThresholds | None = None,
) -> RecommenderService:
    df = service_dataframe()
    mappings = create_id_mappings(df)
    matrix = build_user_item_matrix(
        df,
        mappings["user_id_to_index"],
        mappings["artist_id_to_index"],
    )
    model = train_als_model(matrix, 4, 0.01, 1, 10.0, use_gpu=False)
    content_artifacts = build_content_artifacts(
        service_metadata_df(),
        ["artist_1", "artist_2", "artist_3", "artist_4"],
    )
    artifact = build_recommender_artifact(
        model=model,
        mappings=mappings,
        user_item_matrix=matrix,
        filtered_df=df,
        content_artifacts=content_artifacts,
        raw_data_path=tmp_path / "missing.csv",
        metadata_path=tmp_path / "metadata.csv",
        training_config={
            "raw_data_path": str(tmp_path / "missing.csv"),
            "metadata_path": str(tmp_path / "metadata.csv"),
            "min_user_interactions": 1,
            "min_artist_interactions": 1,
            "factors": 4,
            "regularization": 0.01,
            "iterations": 1,
            "alpha": 10.0,
            "use_gpu": False,
            "content_weight": 0.25,
        },
        hybrid_config={"default_content_weight": 0.25},
        ranking_config=ranking_config
        or {
            "include_listened": False,
            "popularity_penalty": 0.0,
            "diversity": 0.0,
        },
        ltr_model=ltr_model,
    )
    artifact_path = tmp_path / "artifact.joblib"
    save_artifact(artifact, artifact_path)
    return RecommenderService.from_artifacts(
        artifact_path,
        cold_start_policy_path=None,
        auto_sweep_threshold=auto_sweep_threshold,
        bandit_policy_type=bandit_policy_type,
        bandit_alpha_decay=bandit_alpha_decay,
        bandit_gamma=bandit_gamma,
        feedback_queue=feedback_queue,
        enable_streaming_feedback=enable_streaming_feedback,
        maintenance_worker=maintenance_worker,
        enable_maintenance=enable_maintenance,
        maintenance_interval_seconds=maintenance_interval_seconds,
        snapshot_on_sweep=snapshot_on_sweep,
        auto_update_policy=auto_update_policy,
        drift_guardrails_enabled=drift_guardrails_enabled,
        drift_max_l2=drift_max_l2,
        drift_min_cosine=drift_min_cosine,
        drift_max_reward_drop=drift_max_reward_drop,
        auto_rollback_on_drift=auto_rollback_on_drift,
        drift_thresholds=drift_thresholds,
    )


def test_known_user_returns_hybrid_strategy(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    response = service.recommend_user("user_1", top_k=2, explain=True)

    assert response["strategy"] == "hybrid_personalized"
    assert response["content_weight"] == 0.25
    assert response["recommendations"]
    assert "score_components" in response["recommendations"][0]
    assert "reasons" in response["recommendations"][0]


def test_service_metadata_exposes_ranking_config(tmp_path: Path) -> None:
    service = create_service(
        tmp_path,
        ranking_config={
            "include_listened": True,
            "popularity_penalty": 0.2,
            "diversity": 0.4,
        },
    )

    metadata = service.metadata()

    assert metadata["ranking_config"] == {
        "include_listened": True,
        "popularity_penalty": 0.2,
        "diversity": 0.4,
    }


def test_ranking_overrides_fall_back_to_champion_settings(tmp_path: Path) -> None:
    service = create_service(
        tmp_path,
        ranking_config={
            "include_listened": True,
            "popularity_penalty": 0.3,
            "diversity": 0.5,
            "novelty_weight": 0.2,
        },
    )

    assert service._ranking_config() == {
        "include_listened": True,
        "popularity_penalty": 0.3,
        "diversity": 0.5,
        "novelty_weight": 0.2,
    }
    assert service._ranking_overrides(None, None, None) == (True, 0.3, 0.5, 0.2)
    assert service._ranking_overrides(False, None, 0.1, 0.4) == (
        False,
        0.3,
        0.1,
        0.4,
    )


def test_recommend_user_als_applies_champion_settings(tmp_path: Path) -> None:
    service = create_service(
        tmp_path,
        ranking_config={
            "include_listened": True,
            "popularity_penalty": 0.3,
            "diversity": 0.5,
        },
    )

    response = service.recommend_user_als("user_1", top_k=2)

    assert response["strategy"] == "als_personalized"
    assert response["recommendations"]


def test_recommend_user_ltr_reranks_with_bundled_model(tmp_path: Path) -> None:
    df = service_dataframe()
    mappings = create_id_mappings(df)
    matrix = build_user_item_matrix(
        df,
        mappings["user_id_to_index"],
        mappings["artist_id_to_index"],
    )
    model = train_als_model(matrix, 4, 0.01, 1, 10.0, use_gpu=False)
    stats = build_artist_stats(df)
    ranker = train_ltr_ranker(
        train_df=df,
        mappings=mappings,
        user_item_matrix=matrix,
        model=model,
        artist_stats=stats,
        random_state=9,
    )
    service = create_service(tmp_path, ltr_model=ranker)

    response = service.recommend_user_ltr("user_1", top_k=2)

    assert response["strategy"] == "ltr_personalized"
    assert response["recommendations"]
    assert service.metadata()["ltr"]["available"] is True
    assert service.health()["ltr_available"] is True


def test_recommend_user_ltr_falls_back_when_no_ranker_bundled(
    tmp_path: Path,
) -> None:
    service = create_service(tmp_path)

    response = service.recommend_user_ltr("user_1", top_k=2)

    assert response["strategy"] == "ltr_personalized"
    assert response["recommendations"]
    assert service.metadata()["ltr"]["available"] is False
    assert service.health()["ltr_available"] is False


def test_recommend_user_ltr_forwards_champion_ranking_settings(tmp_path: Path) -> None:
    service = create_service(
        tmp_path,
        ranking_config={
            "include_listened": True,
            "popularity_penalty": 0.3,
            "diversity": 0.5,
        },
    )

    response = service.recommend_user_ltr("user_1", top_k=2)

    assert response["strategy"] == "ltr_personalized"
    assert response["recommendations"]


def test_recommendations_without_diversity_do_not_densify_content_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = create_service(tmp_path)

    def fail_if_densified(*args, **kwargs) -> None:
        raise AssertionError("content matrix should remain sparse")

    monkeypatch.setattr("scipy.sparse.csr_matrix.toarray", fail_if_densified)

    response = service.recommend_user("user_1", top_k=1)

    assert response["recommendations"]


def test_unknown_user_returns_popular_fallback(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    response = service.recommend_user("missing_user", top_k=2)

    assert response["strategy"] == "popular_fallback"
    assert "Unknown user_id" in response["message"]
    assert response["recommendations"][0]["popularity_rank"] == 1


def test_profile_recommendations_return_content_strategy(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    response = service.recommend_profile(
        artist_ids=["artist_1"],
        genres=["pop"],
        top_k=2,
        explain=True,
    )

    assert response["strategy"] == "content_profile"
    assert response["recommendations"]
    assert response["recommendations"][0]["artist_id"] != "artist_1"
    assert response["recommendations"][0]["reasons"]


def test_session_recommendations_blend_user_and_session_preferences(
    tmp_path: Path,
) -> None:
    service = create_service(tmp_path)

    response = service.recommend_session(
        user_id="user_1",
        artist_ids=["artist_1"],
        genres=["pop"],
        top_k=2,
        explain=True,
    )

    assert response["strategy"] == "session_hybrid"
    assert response["seed_artist_ids"] == ["artist_1"]
    assert response["recommendations"]
    assert all(
        recommendation["artist_id"] not in {"artist_1", "artist_2"}
        for recommendation in response["recommendations"]
    )
    score_components = response["recommendations"][0]["score_components"]
    assert "collaborative_score" in score_components
    assert "session_content_score" in score_components
    assert response["recommendations"][0]["reasons"]


def test_session_recommendations_fall_back_for_unknown_user(
    tmp_path: Path,
) -> None:
    service = create_service(tmp_path)

    response = service.recommend_session(
        user_id="missing_user",
        artist_ids=["artist_1"],
        exclude_artist_ids=["artist_2"],
        top_k=2,
    )

    assert response["strategy"] == "session_content"
    assert "Unknown user_id" in response["message"]
    assert "artist_2" in response["excluded_artist_ids"]
    assert all(
        recommendation["artist_id"] != "artist_2"
        for recommendation in response["recommendations"]
    )


def test_content_similar_artists_return_content_strategy(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    response = service.content_similar_artists("artist_1", top_k=2, explain=True)

    assert response["strategy"] == "content_similarity"
    assert response["similar_artists"]
    assert response["similar_artists"][0]["artist_id"] != "artist_1"


def test_service_health_reports_counts_and_status(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    health = service.health()

    assert health["status"] == "ok"
    assert health["artifact_version"] == "4.0"
    assert health["num_users"] == 3
    assert health["num_artists"] == 4
    assert health["num_interactions"] == 6


def test_recommend_user_als_returns_als_strategy(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    response = service.recommend_user_als("user_1", top_k=2)

    assert response["strategy"] == "als_personalized"
    assert response["user_id"] == "user_1"
    assert response["recommendations"]


def test_recommend_user_als_raises_for_unknown_user(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    with pytest.raises(ValueError, match="Unknown user_id"):
        service.recommend_user_als("missing_user", top_k=2)


@pytest.mark.parametrize(
    ("method", "strategy"),
    [
        ("als", "als_similarity"),
        ("content", "content_similarity"),
        ("hybrid", "hybrid_similarity"),
    ],
)
def test_similar_artists_supports_all_methods(
    tmp_path: Path,
    method: str,
    strategy: str,
) -> None:
    service = create_service(tmp_path)

    response = service.similar_artists("artist_1", top_k=2, method=method)

    assert response["strategy"] == strategy
    assert response["similar_artists"]
    assert response["similar_artists"][0]["artist_id"] != "artist_1"


def test_similar_artists_rejects_unknown_method(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    with pytest.raises(ValueError, match="method"):
        service.similar_artists("artist_1", top_k=2, method="hybrd")  # type: ignore[arg-type]


def test_hybrid_similar_artists_rejects_unknown_artist(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    with pytest.raises(ValueError, match="Unknown artist_id"):
        service.similar_artists("missing_artist", top_k=2, method="hybrid")


def test_popular_artists_returns_baseline_strategy(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    response = service.popular_artists(top_k=2)

    assert response["strategy"] == "popular_baseline"
    assert [artist["popularity_rank"] for artist in response["recommendations"]] == [
        1,
        2,
    ]


def test_hybrid_similar_artists_zero_norm_returns_zero_scores(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.artifact.model.user_factors = np.zeros_like(
        service.artifact.model.user_factors
    )

    response = service.similar_artists("artist_1", top_k=2, method="hybrid")

    assert response["strategy"] == "hybrid_similarity"


def test_recommend_user_reports_adjusted_score_with_penalty(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    response = service.recommend_user(
        "user_1",
        top_k=2,
        popularity_penalty=0.5,
        explain=True,
    )

    score_components = response["recommendations"][0]["score_components"]
    assert "adjusted_score" in score_components


def test_artist_catalog_excludes_country_and_era_mismatches(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    result = service.browse_artists(country="Canada", era="2020s")

    assert result["total"] == 0
    assert result["artists"] == []


def test_service_metadata_is_available(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    metadata = service.metadata()

    assert metadata["version"] == "4.0"
    assert metadata["metadata"]["num_users"] == 3
    assert metadata["training_config"]["factors"] == 4


def test_artist_catalog_is_popularity_sorted_and_paginated(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    first_page = service.browse_artists(limit=2)
    second_page = service.browse_artists(offset=2, limit=2)

    assert first_page["total"] == 4
    assert first_page["has_more"] is True
    assert [artist["popularity_rank"] for artist in first_page["artists"]] == [1, 2]
    assert second_page["has_more"] is False
    assert [artist["popularity_rank"] for artist in second_page["artists"]] == [3, 4]
    assert first_page["artists"][0]["genres"]
    assert first_page["artists"][0]["mood_tags"]


def test_artist_catalog_searches_and_filters_metadata(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    search_result = service.browse_artists(query="CANADA")
    filtered_result = service.browse_artists(genre="POP", mood_tag="fun")

    assert [artist["artist_id"] for artist in search_result["artists"]] == ["artist_4"]
    assert [artist["artist_id"] for artist in filtered_result["artists"]] == [
        "artist_2"
    ]


def test_artist_catalog_all_filters_narrow_results(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    result = service.browse_artists(
        genre="pop",
        mood_tag="fun",
        country="United States",
        era="2020s",
    )

    assert result["total"] == 1
    assert result["artists"][0]["artist_id"] == "artist_2"


def test_artist_catalog_prefers_curated_metadata_names(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.artifact.artist_stats["artist_1"]["artist_name"] = "Stale interaction name"

    result = service.browse_artists(query="artist_1")

    assert result["artists"][0]["artist_name"] == "A"


@pytest.mark.parametrize(
    ("offset", "limit", "message"),
    [
        (-1, 10, "offset must be a non-negative integer"),
        (0, 0, "limit must be a positive integer"),
    ],
)
def test_artist_catalog_rejects_invalid_pagination(
    tmp_path: Path,
    offset: int,
    limit: int,
    message: str,
) -> None:
    service = create_service(tmp_path)

    with pytest.raises(ValueError, match=message):
        service.browse_artists(offset=offset, limit=limit)


def test_recommend_tracks_returns_enriched_recommendations(
    tmp_path: Path,
) -> None:
    service = create_service(tmp_path)

    result = service.recommend_tracks(user_id="user_1", top_k=3)

    assert result["strategy"] == "track_similarity"
    assert result["user_id"] == "user_1"
    assert len(result["recommendations"]) == 3
    first = result["recommendations"][0]
    assert first["track_name"]
    assert first["artist_name"]


def test_recommend_tracks_rejects_unknown_user_and_top_k(
    tmp_path: Path,
) -> None:
    service = create_service(tmp_path)

    with pytest.raises(ValueError, match="Unknown user_id"):
        service.recommend_tracks(user_id="ghost", top_k=5)
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        service.recommend_tracks(user_id="user_1", top_k=0)


def test_recommend_tracks_accepts_ranking_knobs(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    result = service.recommend_tracks(
        user_id="user_1",
        top_k=3,
        popularity_penalty=0.4,
        diversity=0.6,
    )

    assert result["strategy"] == "track_similarity"
    assert len(result["recommendations"]) == 3


def test_recommend_tracks_rejects_invalid_ranking_knobs(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    with pytest.raises(ValueError, match="popularity_penalty"):
        service.recommend_tracks(user_id="user_1", top_k=3, popularity_penalty=1.2)
    with pytest.raises(ValueError, match="diversity"):
        service.recommend_tracks(user_id="user_1", top_k=3, diversity=-0.5)


def test_recommend_tracks_explains_reasons(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    result = service.recommend_tracks(user_id="user_1", top_k=3, explain=True)

    assert result["strategy"] == "track_similarity"
    first = result["recommendations"][0]
    assert first["reasons"]
    assert first["reasons"][0].startswith("Because you listened to")

    plain = service.recommend_tracks(user_id="user_1", top_k=3)
    assert "reasons" not in plain["recommendations"][0]

    with pytest.raises(ValueError, match="explain"):
        service.recommend_tracks(user_id="user_1", top_k=3, explain=1)


def test_recommend_tracks_cold_start_falls_back_to_popular(tmp_path: Path) -> None:
    from music_recommender.tracks import build_track_serving_resources

    service = create_service(tmp_path)
    track_df = pd.DataFrame(
        {
            "user_id": ["user_9", "user_9"],
            "track_id": ["track_9", "track_10"],
            "track_name": ["Rare Song", "Common Song"],
            "artist_id": ["artist_9", "artist_9"],
            "artist_name": ["Rare Artist", "Rare Artist"],
            "play_count": [1, 20],
        }
    )
    meta_df = pd.DataFrame(
        {
            "track_id": ["track_9", "track_10"],
            "track_name": ["Rare Song", "Common Song"],
            "artist_id": ["artist_9", "artist_9"],
            "artist_name": ["Rare Artist", "Rare Artist"],
            "album_id": ["album_9", "album_10"],
            "album_name": ["Rare Album", "Common Album"],
            "duration_ms": [200000, 200000],
            "popularity": [10, 70],
            "explicit": [False, False],
            "danceability": [0.5, 0.5],
            "energy": [0.5, 0.5],
            "key": [0, 0],
            "loudness": [-6.0, -6.0],
            "mode": [1, 1],
            "speechiness": [0.05, 0.05],
            "acousticness": [0.1, 0.1],
            "instrumentalness": [0.0, 0.0],
            "liveness": [0.1, 0.1],
            "valence": [0.5, 0.5],
            "tempo": [110.0, 110.0],
            "time_signature": [4, 4],
        }
    )
    resources = build_track_serving_resources(track_df, meta_df)
    zero_row = pd.DataFrame(
        [[0.0, 0.0]],
        index=["user_8"],
        columns=resources.user_track_matrix.columns,
    )
    resources.user_track_matrix = pd.concat(
        [resources.user_track_matrix, zero_row], axis=0
    )
    service.artifact.track_bundle = resources

    fallback = service.recommend_tracks(user_id="user_8", top_k=1)

    assert fallback["strategy"] == "popular_fallback"
    assert fallback["recommendations"][0]["track_id"] == "track_10"

    ranked = service.recommend_tracks(user_id="user_9", top_k=1)
    assert ranked["strategy"] == "track_similarity"


def test_similar_tracks_returns_enriched_similarity(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    result = service.similar_tracks(track_id="track_1", top_k=3)

    assert result["strategy"] == "track_similarity"
    assert result["track_id"] == "track_1"
    assert len(result["similar_tracks"]) == 3
    assert all(item["track_id"] != "track_1" for item in result["similar_tracks"])


def test_popular_tracks_returns_ranked_hits(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    result = service.popular_tracks(top_k=2)

    assert result["strategy"] == "popular_baseline"
    assert len(result["recommendations"]) == 2
    assert {item["popularity_rank"] for item in result["recommendations"]} == {1, 2}

    with pytest.raises(ValueError, match="top_k"):
        service.popular_tracks(top_k=0)


def test_similar_tracks_rejects_unknown_track(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    with pytest.raises(ValueError, match="Unknown track_id"):
        service.similar_tracks(track_id="track_missing", top_k=5)


def test_track_resources_falls_back_to_csv_when_unbundled(
    tmp_path: Path,
) -> None:
    service = create_service(tmp_path)
    service.artifact.track_bundle = None

    resources = service._track_resources()

    assert resources.track_ids
    assert "track_1" in resources.track_id_to_index


def test_browse_tracks_searches_filters_and_paginates(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    result = service.browse_tracks(query="song", limit=2)

    assert result["total"] > 2
    assert len(result["tracks"]) == 2
    assert result["has_more"] is True
    assert result["tracks"][0]["popularity_rank"] == 1

    filtered = service.browse_tracks(artist="Drake")
    assert filtered["total"] >= 1
    assert all(track["artist_name"] == "Drake" for track in filtered["tracks"])

    page = service.browse_tracks(offset=1000, limit=10)
    assert page["tracks"] == []
    assert page["has_more"] is False


def test_browse_tracks_rejects_invalid_pagination(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    with pytest.raises(ValueError, match="offset must be a non-negative integer"):
        service.browse_tracks(offset=-1)
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        service.browse_tracks(limit=0)


def test_track_resources_reports_missing_csv_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import music_recommender.service as service_module

    service = create_service(tmp_path)
    service.artifact.track_bundle = None
    monkeypatch.setattr(
        service_module,
        "load_track_serving_resources",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            FileNotFoundError("no such file")
        ),
    )

    with pytest.raises(ValueError, match="Track data not found"):
        service._track_resources()


def test_recommend_tracks_honors_champion_ranking_config(tmp_path: Path) -> None:
    from music_recommender.tracks import build_track_serving_resources

    champion = {
        "include_listened": False,
        "popularity_penalty": 1.0,
        "diversity": 0.0,
    }
    service = create_service(tmp_path, ranking_config=champion)
    track_df = pd.DataFrame(
        {
            "user_id": ["user_9", "user_a", "user_a"],
            "track_id": ["track_9", "track_10", "track_11"],
            "track_name": ["Rare Song", "Popular Song", "Obscure Song"],
            "artist_id": ["artist_9"] * 3,
            "artist_name": ["Rare Artist"] * 3,
            "play_count": [5, 100, 2],
        }
    )
    meta_df = pd.DataFrame(
        {
            "track_id": ["track_9", "track_10", "track_11"],
            "track_name": ["Rare Song", "Popular Song", "Obscure Song"],
            "artist_id": ["artist_9"] * 3,
            "artist_name": ["Rare Artist"] * 3,
            "album_id": ["album_9", "album_10", "album_11"],
            "album_name": ["Rare Album"] * 3,
            "duration_ms": [200000] * 3,
            "popularity": [10, 90, 5],
            "explicit": [False] * 3,
            "danceability": [0.5, 0.5, 0.5],
            "energy": [0.5, 0.5, 0.5],
            "key": [0, 0, 0],
            "loudness": [-6.0, -6.0, -6.0],
            "mode": [1, 1, 1],
            "speechiness": [0.05, 0.05, 0.05],
            "acousticness": [0.1, 0.1, 0.1],
            "instrumentalness": [0.0, 0.0, 0.0],
            "liveness": [0.1, 0.1, 0.1],
            "valence": [0.5, 0.5, 0.5],
            "tempo": [110.0, 110.0, 110.0],
            "time_signature": [4, 4, 4],
        }
    )
    resources = build_track_serving_resources(track_df, meta_df)
    # track_10 is most similar to the listened track_9 but also the most
    # popular; the champion penalty should demote it below track_11.
    resources.similarity_matrix = np.array(
        [
            [1.0, 0.99, 0.2],
            [0.99, 1.0, 0.1],
            [0.2, 0.1, 1.0],
        ]
    )
    service.artifact.track_bundle = resources

    result = service.recommend_tracks(user_id="user_9", top_k=2)

    assert result["strategy"] == "track_similarity"
    assert result["recommendations"][0]["track_id"] == "track_11"


def test_recommend_tracks_prefers_bundled_resources(tmp_path: Path) -> None:
    from music_recommender.tracks import build_track_serving_resources

    service = create_service(tmp_path)
    track_df = pd.DataFrame(
        {
            "user_id": ["user_9"],
            "track_id": ["track_9"],
            "track_name": ["Rare Song"],
            "artist_id": ["artist_9"],
            "artist_name": ["Rare Artist"],
            "play_count": [12],
        }
    )
    meta_df = pd.DataFrame(
        {
            "track_id": ["track_9"],
            "track_name": ["Rare Song"],
            "artist_id": ["artist_9"],
            "artist_name": ["Rare Artist"],
            "album_id": ["album_9"],
            "album_name": ["Rare Album"],
            "duration_ms": [200000],
            "popularity": [10],
            "explicit": [False],
            "danceability": [0.5],
            "energy": [0.5],
            "key": [0],
            "loudness": [-6.0],
            "mode": [1],
            "speechiness": [0.05],
            "acousticness": [0.1],
            "instrumentalness": [0.0],
            "liveness": [0.1],
            "valence": [0.5],
            "tempo": [110.0],
            "time_signature": [4],
        }
    )
    service.artifact.track_bundle = build_track_serving_resources(track_df, meta_df)

    result = service.recommend_tracks(user_id="user_9", top_k=5)

    assert result["strategy"] == "track_similarity"
    assert result["recommendations"] == []


def test_recommend_tracks_hybrid_method(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    result = service.recommend_tracks(
        user_id="user_1", top_k=3, method="hybrid", content_weight=0.5
    )

    assert result["method"] == "hybrid"
    assert result["strategy"] == "track_hybrid"
    assert len(result["recommendations"]) == 3
    first = result["recommendations"][0]
    assert "score_components" in first
    assert set(first["score_components"]) == {
        "content_score",
        "collaborative_score",
        "hybrid_score",
    }


def test_recommend_tracks_hybrid_explains_artist_affinity(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    result = service.recommend_tracks(
        user_id="user_1",
        top_k=3,
        method="hybrid",
        content_weight=0.5,
        explain=True,
    )

    assert result["strategy"] == "track_hybrid"
    artist_reasons = [
        reason
        for rec in result["recommendations"]
        for reason in rec.get("reasons") or []
        if reason.startswith("Artist affinity:")
    ]
    assert artist_reasons


def test_recommend_tracks_hybrid_rejects_user_absent_from_taste_model(
    tmp_path: Path,
) -> None:
    service = create_service(tmp_path)
    del service.artifact.mappings["user_id_to_index"]["user_1"]

    with pytest.raises(ValueError, match="Unknown user_id for hybrid"):
        service.recommend_tracks(user_id="user_1", top_k=3, method="hybrid")


def test_recommend_tracks_rejects_invalid_method_and_weight(tmp_path: Path) -> None:
    service = create_service(tmp_path)

    with pytest.raises(ValueError, match="method must be one of"):
        service.recommend_tracks(user_id="user_1", top_k=3, method="bogus")
    with pytest.raises(ValueError, match="content_weight must be a finite number"):
        service.recommend_tracks(
            user_id="user_1", top_k=3, method="hybrid", content_weight=1.5
        )


def test_service_metadata_and_health_reports_track_ltr(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    assert service.metadata()["track_ltr"]["available"] is False
    assert service.health()["track_ltr_available"] is False

    service.artifact.track_ltr_model = "mock_track_ranker"
    assert service.metadata()["track_ltr"]["available"] is True
    assert service.health()["track_ltr_available"] is True


def test_recommend_tracks_rejects_non_bool_ltr(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    with pytest.raises(ValueError, match="ltr must be a boolean"):
        service.recommend_tracks(user_id="user_1", top_k=3, ltr="yes")  # type: ignore[arg-type]


def test_recommend_tracks_ltr_with_bundled_ranker(tmp_path: Path) -> None:
    from music_recommender.ltr import train_track_ltr_ranker

    service = create_service(tmp_path)
    resources = service._track_resources()
    ranker = train_track_ltr_ranker(
        train_df=resources.interactions,
        resources=resources,
    )
    service.artifact.track_ltr_model = ranker

    result = service.recommend_tracks(user_id="user_1", top_k=3, ltr=True)
    assert result["strategy"] == "track_ltr"
    assert len(result["recommendations"]) == 3

    hybrid_result = service.recommend_tracks(
        user_id="user_1", top_k=3, method="hybrid", ltr=True
    )
    assert hybrid_result["strategy"] == "track_hybrid_ltr"
    assert len(hybrid_result["recommendations"]) == 3

    helper_result = service.recommend_tracks_ltr(user_id="user_1", top_k=3)
    assert helper_result["strategy"] == "track_ltr"
    assert len(helper_result["recommendations"]) == 3


def test_recommend_tracks_ltr_without_ranker_falls_back(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.artifact.track_ltr_model = None

    result = service.recommend_tracks_ltr(user_id="user_1", top_k=3)
    assert result["strategy"] == "track_ltr"
    assert len(result["recommendations"]) == 3


def test_recommend_user_with_novelty_weight(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    result = service.recommend_user(
        user_id="user_1",
        top_k=3,
        include_listened=True,
        novelty_weight=0.5,
        diversity=0.2,
    )
    assert result["strategy"] == "hybrid_personalized"
    assert len(result["recommendations"]) == 3


def test_recommend_tracks_with_novelty_weight(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    result = service.recommend_tracks(
        user_id="user_1",
        top_k=3,
        novelty_weight=0.4,
        diversity=0.3,
    )
    assert result["strategy"] == "track_similarity"
    assert len(result["recommendations"]) == 3


def test_unknown_user_served_by_bandit_policy(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.cold_start_policy = {"long_tail": 1.0}

    response = service.recommend_user("missing_user", top_k=2)

    assert response["strategy"] == "bandit_fallback"
    assert "cold-start bandit policy" in response["message"]
    assert len(response["recommendations"]) == 2


def test_bandit_policy_blend_differs_from_popular(tmp_path: Path) -> None:
    bandit_service = create_service(tmp_path)
    bandit_service.cold_start_policy = {"long_tail": 1.0}
    popular_service = create_service(tmp_path)

    bandit_response = bandit_service.recommend_user("missing_user", top_k=4)
    popular_response = popular_service.recommend_user("other_missing", top_k=4)

    assert bandit_response["strategy"] == "bandit_fallback"
    assert popular_response["strategy"] == "popular_fallback"
    assert [r["artist_id"] for r in bandit_response["recommendations"]] != [
        r["artist_id"] for r in popular_response["recommendations"]
    ]


def test_metadata_reports_cold_start_strategy(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    assert service.metadata()["cold_start"] == {
        "strategy": "popular",
        "policy": None,
        "context_features": list(DEFAULT_CONTEXT_FEATURES),
        "supported_policies": ["linucb", "thompson_sampling", "epsilon_greedy"],
    }

    service.cold_start_policy = {"popular": 0.5, "long_tail": 0.5}
    assert service.metadata()["cold_start"]["strategy"] == "bandit"


def test_from_artifacts_loads_policy_when_present(tmp_path: Path) -> None:
    import json

    create_service(tmp_path)
    artifact_path = tmp_path / "artifact.joblib"

    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        json.dumps({"popular": 0.5, "long_tail": 0.5}), encoding="utf-8"
    )

    loaded = RecommenderService.from_artifacts(
        artifact_path, cold_start_policy_path=policy_path
    )
    assert loaded.cold_start_policy == {"popular": 0.5, "long_tail": 0.5}


def test_from_artifacts_ignores_missing_policy(tmp_path: Path) -> None:
    create_service(tmp_path)
    artifact_path = tmp_path / "artifact.joblib"

    loaded = RecommenderService.from_artifacts(
        artifact_path,
        cold_start_policy_path=tmp_path / "does_not_exist.json",
    )
    assert loaded.cold_start_policy is None


def test_from_artifacts_rejects_invalid_policy(tmp_path: Path) -> None:
    create_service(tmp_path)
    artifact_path = tmp_path / "artifact.joblib"

    bad_policy = tmp_path / "bad_policy.json"
    bad_policy.write_text('{"fake": 1.0}', encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown arm"):
        RecommenderService.from_artifacts(
            artifact_path, cold_start_policy_path=bad_policy
        )


def test_bandit_serve_records_feedback_when_asked(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.cold_start_policy = {"popular": 1.0}
    journal = tmp_path / "bandit_feedback.json"

    response = service.recommend_user(
        "new_user",
        top_k=3,
        record_feedback=True,
        feedback_journal_path=journal,
    )

    assert response["strategy"] == "bandit_fallback"
    assert response["feedback"]["recorded"] is True
    assert response["feedback"]["arm"] == "popular"
    assert response["feedback"]["reward"] == pytest.approx(1.0)
    assert response["feedback"]["journal_path"] == str(journal)
    assert load_bandit_feedback(journal)[0]["reward"] == pytest.approx(1.0)


def test_bandit_serve_does_not_record_by_default(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.cold_start_policy = {"popular": 1.0}
    journal = tmp_path / "bandit_feedback.json"

    response = service.recommend_user(
        "new_user",
        top_k=3,
        feedback_journal_path=journal,
    )

    assert response["strategy"] == "bandit_fallback"
    assert "feedback" not in response
    assert not journal.exists()


def test_known_user_never_records_serve_feedback(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.cold_start_policy = {"popular": 1.0}
    journal = tmp_path / "bandit_feedback.json"

    response = service.recommend_user(
        "user_1",
        top_k=2,
        record_feedback=True,
        feedback_journal_path=journal,
    )

    assert response["strategy"] == "hybrid_personalized"
    assert not journal.exists()


def test_bandit_serve_records_per_arm_batch(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.cold_start_policy = {"popular": 0.6, "balanced": 0.4}
    journal = tmp_path / "bandit_feedback.json"

    response = service.recommend_user(
        "new_user",
        top_k=3,
        record_feedback=True,
        feedback_journal_path=journal,
    )

    assert response["strategy"] == "bandit_fallback"
    assert response["feedback"]["recorded"] is True
    assert response["feedback"]["arm"] == "popular"
    assert response["feedback"]["arms"] == ["balanced", "popular"]
    assert len(load_bandit_feedback(journal)) == 2


def test_bandit_serve_records_caller_context(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.cold_start_policy = {"popular": 1.0}
    journal = tmp_path / "bandit_feedback.json"

    response = service.recommend_user(
        "new_user",
        top_k=3,
        record_feedback=True,
        feedback_journal_path=journal,
        context=[1.0, 0.5, 2.0],
    )

    assert response["feedback"]["context"] == [1.0, 0.5, 2.0]
    assert load_bandit_feedback(journal)[0]["context"] == [1.0, 0.5, 2.0]


def test_bandit_serve_rejects_invalid_context(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.cold_start_policy = {"popular": 1.0}
    journal = tmp_path / "bandit_feedback.json"

    with pytest.raises(ValueError, match="expected 3"):
        service.recommend_user(
            "new_user",
            top_k=3,
            record_feedback=True,
            feedback_journal_path=journal,
            context=[0.0, 0.0],
        )


def test_service_resolves_default_context_features(tmp_path: Path) -> None:
    create_service(tmp_path)
    service = RecommenderService.from_artifacts(
        tmp_path / "artifact.joblib", cold_start_policy_path=None
    )
    assert service.context_features == DEFAULT_CONTEXT_FEATURES


def test_service_resolves_explicit_context_features(tmp_path: Path) -> None:
    create_service(tmp_path)
    service = RecommenderService(
        load_artifact(tmp_path / "artifact.joblib"),
        context_features=("log_plays", "mean_popularity_rank"),
    )
    assert service.context_features == ("log_plays", "mean_popularity_rank")
    assert service.metadata()["cold_start"]["context_features"] == [
        "log_plays",
        "mean_popularity_rank",
    ]
    service.cold_start_policy = {"popular": 1.0}
    journal = tmp_path / "bandit_feedback.json"
    response = service.recommend_user(
        "new_user",
        top_k=3,
        record_feedback=True,
        feedback_journal_path=journal,
        context=[1.0, 0.5],
    )
    assert response["feedback"]["context"] == [1.0, 0.5]
    with pytest.raises(ValueError, match="expected 2"):
        service.recommend_user(
            "new_user",
            top_k=3,
            record_feedback=True,
            feedback_journal_path=journal,
            context=[1.0, 0.5, 0.2],
        )


def test_service_reads_env_context_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CONTEXT_FEATURES_ENV_VAR, "log_plays")
    create_service(tmp_path)
    service = RecommenderService.from_artifacts(
        tmp_path / "artifact.joblib", cold_start_policy_path=None
    )
    assert service.context_features == ("log_plays",)


def test_service_reads_persisted_context_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features_path = tmp_path / "bandit_context_features.json"
    save_bandit_context_features(("mean_popularity_rank",), features_path)
    monkeypatch.setattr(service_module, "BANDIT_CONTEXT_FEATURES_PATH", features_path)
    create_service(tmp_path)
    service = RecommenderService.from_artifacts(
        tmp_path / "artifact.joblib", cold_start_policy_path=None
    )
    assert service.context_features == ("mean_popularity_rank",)


def _write_test_state(tmp_path: Path) -> Path:
    state_path = tmp_path / "bandit_state.json"
    write_bandit_state(
        snapshot_bandit_state(
            LinUCBContextualBandit(
                DEFAULT_COLD_START_ARMS,
                len(DEFAULT_CONTEXT_FEATURES),
                alpha=0.5,
            )
        ),
        tmp_path,
        state_name="bandit_state",
    )
    return state_path


def _append_test_feedback(journal: Path, count: int = 1) -> None:
    for _ in range(count):
        append_bandit_feedback(
            {"context": [1.0, 0.5, 0.2], "arm": "popular", "reward": 0.7},
            journal,
        )


def test_bandit_status_reports_absence_cleanly(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    status = service.bandit_status(
        state_path=tmp_path / "missing_state.json",
        feedback_journal_path=tmp_path / "missing_journal.json",
    )
    assert status["available"] is False
    assert status["state"] is None
    assert status["policy"] is None
    assert status["journal"] == {"length": 0, "pending": 0}
    assert status["last_fold"] is None


def test_bandit_status_reports_state_policy_and_pending(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.cold_start_policy = {"popular": 0.7, "long_tail": 0.3}
    state_path = _write_test_state(tmp_path)
    journal = tmp_path / "bandit_feedback.json"
    _append_test_feedback(journal, count=2)

    status = service.bandit_status(
        state_path=state_path,
        feedback_journal_path=journal,
    )
    assert status["available"] is True
    assert status["policy"] == {"popular": 0.7, "long_tail": 0.3}
    assert status["journal"] == {"length": 2, "pending": 2}
    assert status["state"]["context_dim"] == len(DEFAULT_CONTEXT_FEATURES)
    assert status["state"]["arms"]["popular"]["selections"] == 0
    assert status["last_fold"] is None


def test_bandit_status_pending_uses_fold_watermark(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.cold_start_policy = {"popular": 1.0}
    state_path = _write_test_state(tmp_path)
    journal = tmp_path / "bandit_feedback.json"
    _append_test_feedback(journal, count=2)

    service.sweep_bandit_feedback(
        state_path=state_path,
        feedback_journal_path=journal,
    )
    _append_test_feedback(journal, count=1)

    status = service.bandit_status(
        state_path=state_path,
        feedback_journal_path=journal,
    )
    assert status["journal"] == {"length": 3, "pending": 1}
    assert status["last_fold"]["offset"] == 2


def test_sweep_bandit_feedback_folds_and_persists(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    state_path = _write_test_state(tmp_path)
    journal = tmp_path / "bandit_feedback.json"
    _append_test_feedback(journal, count=3)

    status = service.sweep_bandit_feedback(
        state_path=state_path,
        feedback_journal_path=journal,
    )
    loaded = service.bandit_status(
        state_path=state_path,
        feedback_journal_path=journal,
    )
    assert status["journal"] == {"length": 3, "pending": 0}
    assert loaded["state"]["arms"]["popular"]["selections"] == 3
    assert loaded["last_fold"]["offset"] == 3


def test_sweep_bandit_feedback_is_idempotent(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    state_path = _write_test_state(tmp_path)
    journal = tmp_path / "bandit_feedback.json"
    _append_test_feedback(journal, count=2)

    first = service.sweep_bandit_feedback(
        state_path=state_path,
        feedback_journal_path=journal,
    )
    second = service.sweep_bandit_feedback(
        state_path=state_path,
        feedback_journal_path=journal,
    )
    assert first["state"]["arms"]["popular"]["selections"] == 2
    assert second["state"]["arms"]["popular"]["selections"] == 2
    assert second["journal"]["pending"] == 0


def test_sweep_bandit_feedback_requires_existing_state(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    with pytest.raises(FileNotFoundError, match="not found"):
        service.sweep_bandit_feedback(
            state_path=tmp_path / "missing_state.json",
            feedback_journal_path=tmp_path / "missing_journal.json",
        )


def test_metadata_exposes_bandit_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = create_service(tmp_path)
    state_path = _write_test_state(tmp_path)
    journal = tmp_path / "bandit_feedback.json"
    _append_test_feedback(journal, count=1)
    monkeypatch.setattr("music_recommender.service.BANDIT_STATE_PATH", state_path)
    monkeypatch.setattr("music_recommender.service.BANDIT_FEEDBACK_PATH", journal)
    service.sweep_bandit_feedback()

    service.cold_start_policy = {"popular": 1.0}
    metadata = service.metadata()
    assert metadata["bandit"]["available"] is True
    assert metadata["bandit"]["policy"] == {"popular": 1.0}
    assert metadata["bandit"]["journal"] == {"length": 1, "pending": 0}
    assert metadata["cold_start"]["strategy"] == "bandit"


def test_metadata_tolerates_corrupt_bandit_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = create_service(tmp_path)
    corrupt = tmp_path / "bandit_state.json"
    corrupt.write_text("{nope", encoding="utf-8")
    monkeypatch.setattr("music_recommender.service.BANDIT_STATE_PATH", corrupt)

    metadata = service.metadata()
    assert "error" in metadata["bandit"]
    assert metadata["bandit"]["available"] is False


def test_service_auto_sweep_threshold_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = create_service(tmp_path)
    assert service.auto_sweep_threshold == 0

    custom = create_service(tmp_path, auto_sweep_threshold=5)
    assert custom.auto_sweep_threshold == 5

    with pytest.raises(
        ValueError, match="auto_sweep_threshold must be a non-negative integer"
    ):
        create_service(tmp_path, auto_sweep_threshold=-1)

    monkeypatch.setenv("MUSIC_RECOMMENDER_BANDIT_AUTO_SWEEP_THRESHOLD", "10")
    env_service = create_service(tmp_path)
    assert env_service.auto_sweep_threshold == 10

    monkeypatch.setenv("MUSIC_RECOMMENDER_BANDIT_AUTO_SWEEP_THRESHOLD", "invalid")
    with pytest.raises(ValueError, match="must be a non-negative integer"):
        create_service(tmp_path)


def test_service_auto_sweep_on_recommend_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_path = _write_test_state(tmp_path)
    journal_path = tmp_path / "bandit_feedback.json"
    monkeypatch.setattr("music_recommender.service.BANDIT_STATE_PATH", state_path)
    monkeypatch.setattr("music_recommender.service.BANDIT_FEEDBACK_PATH", journal_path)

    service = create_service(tmp_path, auto_sweep_threshold=2)
    service.cold_start_policy = {"popular": 0.5, "balanced": 0.5}

    result = service.recommend_user(
        user_id="unknown_auto_sweep",
        top_k=2,
        record_feedback=True,
        feedback_journal_path=journal_path,
    )

    assert result["strategy"] == "bandit_fallback"
    assert "feedback" in result
    assert result["feedback"]["recorded"] is True
    assert result["feedback"]["auto_swept"] is True

    status = service.bandit_status(
        state_path=state_path,
        feedback_journal_path=journal_path,
    )
    assert status["journal"]["pending"] == 0
    assert status["auto_sweep_threshold"] == 2


def test_service_bandit_snapshots_and_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_path = _write_test_state(tmp_path)
    snapshots_dir = tmp_path / "snapshots"
    monkeypatch.setattr("music_recommender.service.BANDIT_STATE_PATH", state_path)
    monkeypatch.setattr("music_recommender.service.BANDIT_SNAPSHOTS_DIR", snapshots_dir)

    service = create_service(tmp_path)
    snapshot_path = service.create_bandit_snapshot(
        label="v1", snapshot_dir=snapshots_dir
    )
    assert snapshot_path.exists()

    snapshots = service.list_bandit_snapshots(snapshot_dir=snapshots_dir)
    assert len(snapshots) == 1
    assert snapshots[0]["label"] == "v1"

    # sweep some feedback into state to introduce drift
    journal = tmp_path / "feedback.json"
    _append_test_feedback(journal, count=3)
    service.sweep_bandit_feedback(
        state_path=state_path,
        feedback_journal_path=journal,
    )

    # compute drift against snapshot
    drift = service.compute_bandit_drift(
        reference_path=snapshot_path,
        state_path=state_path,
    )
    assert drift["summary"]["has_drift"] is True
    assert drift["arms"]["popular"]["delta_selections"] == 3

    # prune snapshots
    pruned = service.prune_bandit_snapshots(max_keep=1, snapshot_dir=snapshots_dir)
    assert len(pruned) == 0  # only 1 snapshot existed, none pruned


def test_service_bandit_policy_params_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = create_service(tmp_path)
    assert service.bandit_policy_type == "linucb"
    assert service.bandit_alpha_decay == 0.0
    assert service.bandit_gamma == 1.0

    custom = create_service(
        tmp_path,
        bandit_policy_type="thompson_sampling",
        bandit_alpha_decay=0.05,
        bandit_gamma=0.9,
    )
    assert custom.bandit_policy_type == "thompson_sampling"
    assert custom.bandit_alpha_decay == 0.05
    assert custom.bandit_gamma == 0.9

    with pytest.raises(ValueError, match="Unknown bandit_policy_type"):
        create_service(tmp_path, bandit_policy_type="unknown")

    with pytest.raises(ValueError, match="bandit_alpha_decay must be a non-negative"):
        create_service(tmp_path, bandit_alpha_decay=-0.1)

    with pytest.raises(ValueError, match="bandit_gamma must be in the range"):
        create_service(tmp_path, bandit_gamma=1.5)

    monkeypatch.setenv("MUSIC_RECOMMENDER_BANDIT_POLICY_TYPE", "thompson_sampling")
    monkeypatch.setenv("MUSIC_RECOMMENDER_BANDIT_ALPHA_DECAY", "0.02")
    monkeypatch.setenv("MUSIC_RECOMMENDER_BANDIT_GAMMA", "0.95")

    env_service = create_service(tmp_path)
    assert env_service.bandit_policy_type == "thompson_sampling"
    assert env_service.bandit_alpha_decay == 0.02
    assert env_service.bandit_gamma == 0.95


def test_service_bandit_status_surfaces_policy_params(tmp_path: Path) -> None:
    state_path = _write_test_state(tmp_path)
    service = create_service(
        tmp_path,
        bandit_policy_type="thompson_sampling",
        bandit_alpha_decay=0.01,
        bandit_gamma=0.9,
    )
    status = service.bandit_status(state_path=state_path)
    assert status["policy_type"] == "thompson_sampling"
    assert status["alpha_decay"] == 0.01
    assert status["gamma"] == 0.9


def test_service_sweep_bandit_feedback_with_gamma(tmp_path: Path) -> None:
    state_path = _write_test_state(tmp_path)
    journal = tmp_path / "feedback.json"
    _append_test_feedback(journal, count=2)

    service = create_service(tmp_path, bandit_gamma=0.85)
    status = service.sweep_bandit_feedback(
        state_path=state_path,
        feedback_journal_path=journal,
    )
    assert status["journal"]["pending"] == 0


def test_service_bandit_policy_type_supports_epsilon_greedy(tmp_path: Path) -> None:
    service = create_service(tmp_path, bandit_policy_type="epsilon_greedy")
    assert service.bandit_policy_type == "epsilon_greedy"
    status = service.bandit_status()
    assert "epsilon_greedy" in status["supported_policies"]
    metadata = service.metadata()
    assert "epsilon_greedy" in metadata["cold_start"]["supported_policies"]


def test_service_evaluate_bandit_off_policy(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.cold_start_policy = {"popular": 0.8, "balanced": 0.2}
    journal = tmp_path / "test_journal.json"
    records = [
        {"context": [1.0, 0.5, 0.0], "arm": "popular", "reward": 0.9},
        {"context": [0.2, 1.0, 0.0], "arm": "balanced", "reward": 0.3},
    ]
    journal.write_text(json.dumps(records), encoding="utf-8")

    result = service.evaluate_bandit_off_policy(feedback_journal_path=journal)
    assert result["summary"]["records_evaluated"] == 2
    assert "ips" in result["metrics"]
    assert "doubly_robust" in result["metrics"]


def test_service_evaluate_bandit_off_policy_missing_or_empty(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    with pytest.raises(FileNotFoundError, match="not found"):
        service.evaluate_bandit_off_policy(
            feedback_journal_path=tmp_path / "nonexistent.json"
        )

    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="no records"):
        service.evaluate_bandit_off_policy(feedback_journal_path=empty)


def test_service_compare_bandit_policies(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    comparison = service.compare_bandit_policies(
        policies=["linucb", "epsilon_greedy"],
        rounds=6,
    )
    assert set(comparison["policies"].keys()) == {"linucb", "epsilon_greedy"}
    assert "champion" in comparison["summary"]


def test_service_derive_cold_start_policy_from_state(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    state_path = _write_test_state(tmp_path)
    persist_path = tmp_path / "new_derived_policy.json"

    policy = service.derive_cold_start_policy_from_state(
        state_path=state_path,
        temperature=0.8,
        temperature_decay=0.01,
        persist_path=persist_path,
        update_active_policy=True,
    )
    assert set(policy.keys()) == {"popular", "balanced", "long_tail"}
    assert persist_path.exists()
    assert service.cold_start_policy == policy


def test_service_streaming_feedback_queue_init(tmp_path: Path) -> None:
    service = create_service(tmp_path, enable_streaming_feedback=True)
    assert service.feedback_queue is not None
    assert isinstance(service.feedback_queue, StreamingFeedbackQueue)
    assert service.feedback_queue.is_running

    status = service.bandit_status()
    assert "streaming_queue" in status
    assert status["streaming_queue"]["is_running"] is True
    assert status["streaming_queue"]["queue_depth"] == 0

    meta = service.metadata()
    assert "streaming_queue" in meta["bandit"]

    service.close()
    assert not service.feedback_queue.is_running
    assert service.feedback_queue.is_closed


def test_service_recommend_user_with_streaming_queue(tmp_path: Path) -> None:
    journal = tmp_path / "streaming_journal.json"
    queue = StreamingFeedbackQueue(journal, max_queue_size=100, auto_start=False)
    service = create_service(tmp_path, feedback_queue=queue)
    service.cold_start_policy = {"popular": 0.6, "balanced": 0.4}

    queue.start()
    assert queue.is_running

    response = service.recommend_user(
        "unknown_stream_user",
        top_k=2,
        record_feedback=True,
        context=[1.0, 0.0, 0.5],
    )
    assert response["strategy"] == "bandit_fallback"
    assert "feedback" in response
    fb = response["feedback"]
    assert fb["recorded"] is True
    assert fb["queued"] is True
    assert fb["queue_depth"] > 0
    assert fb["auto_swept"] is False
    assert fb["journal_path"] == str(journal)

    # Flush through service method
    service.flush_feedback()
    assert queue.queue_depth == 0
    assert journal.exists()
    records = load_bandit_feedback(journal)
    assert len(records) == 2  # popular and balanced arms credited

    status = service.bandit_status()
    assert status["streaming_queue"]["flushed_count"] == 2

    service.close()
    assert queue.is_closed


def test_service_streaming_feedback_context_manager(tmp_path: Path) -> None:
    with create_service(tmp_path, enable_streaming_feedback=True) as service:
        assert service.feedback_queue is not None
        assert service.feedback_queue.is_running

    assert service.feedback_queue.is_closed


def test_service_maintenance_worker_init(tmp_path: Path) -> None:
    service = create_service(tmp_path, enable_maintenance=True)
    assert service.maintenance_worker is not None
    assert isinstance(service.maintenance_worker, BanditMaintenanceWorker)
    assert service.maintenance_worker.is_running

    status = service.bandit_status()
    assert "maintenance_worker" in status
    assert status["maintenance_worker"]["is_running"] is True

    meta = service.metadata()
    assert "maintenance_worker" in meta["bandit"]

    m_status = service.maintenance_status()
    assert m_status is not None
    assert m_status["is_running"] is True

    service.close()
    assert not service.maintenance_worker.is_running
    assert service.maintenance_worker.is_closed


def test_service_maintenance_env_var_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(BANDIT_ENABLE_MAINTENANCE_ENV_VAR, "1")
    monkeypatch.setenv(BANDIT_MAINTENANCE_INTERVAL_ENV_VAR, "15.0")
    service = create_service(tmp_path)
    assert service.maintenance_worker is not None
    assert service.maintenance_interval_seconds == 15.0
    service.close()


def test_service_trigger_maintenance_sweep(tmp_path: Path) -> None:
    bandit = LinUCBContextualBandit(
        DEFAULT_COLD_START_ARMS,
        len(DEFAULT_CONTEXT_FEATURES),
        context_features=DEFAULT_CONTEXT_FEATURES,
    )
    state = snapshot_bandit_state(bandit)
    st_p = tmp_path / "bandit_state.json"
    st_p.write_text(json.dumps(state) + "\n", encoding="utf-8")
    j_p = tmp_path / "bandit_feedback.json"
    records = [
        {"context": [1.0, 0.0, 0.5], "arm": "popular", "reward": 0.8},
        {"context": [0.0, 1.0, 0.5], "arm": "balanced", "reward": 0.4},
    ]
    append_bandit_feedback_batch(records, j_p)

    worker = BanditMaintenanceWorker(
        state_path=st_p,
        journal_path=j_p,
        min_pending_records=1,
        auto_start=False,
    )
    service = create_service(tmp_path, maintenance_worker=worker)
    res = service.trigger_maintenance_sweep()
    assert res["swept"] is True
    assert res["records_folded"] == 2

    status = service.bandit_status(state_path=st_p, feedback_journal_path=j_p)
    assert status["maintenance_worker"]["sweeps_count"] == 1
    assert status["maintenance_worker"]["records_folded_count"] == 2

    service.close()
    assert worker.is_closed


def test_service_maintenance_policy_hot_reloading(tmp_path: Path) -> None:
    bandit = LinUCBContextualBandit(
        DEFAULT_COLD_START_ARMS,
        len(DEFAULT_CONTEXT_FEATURES),
        context_features=DEFAULT_CONTEXT_FEATURES,
    )
    state = snapshot_bandit_state(bandit)
    st_p = tmp_path / "bandit_state.json"
    st_p.write_text(json.dumps(state) + "\n", encoding="utf-8")
    j_p = tmp_path / "bandit_feedback.json"
    records = [
        {"context": [0.0, 0.0, 1.0], "arm": "long_tail", "reward": 1.0},
        {"context": [0.0, 0.0, 1.0], "arm": "long_tail", "reward": 1.0},
    ]
    append_bandit_feedback_batch(records, j_p)

    service = create_service(tmp_path)
    service.cold_start_policy = {"popular": 1.0, "balanced": 0.0, "long_tail": 0.0}

    worker = BanditMaintenanceWorker(
        state_path=st_p,
        journal_path=j_p,
        min_pending_records=1,
        auto_update_policy=True,
        on_policy_updated=service._on_maintenance_policy_updated,
        auto_start=False,
    )
    service.maintenance_worker = worker

    res = service.trigger_maintenance_sweep()
    assert res["swept"] is True
    assert res["policy_updated"] is True
    # The serving policy was dynamically refreshed in-memory
    assert service.cold_start_policy != {
        "popular": 1.0,
        "balanced": 0.0,
        "long_tail": 0.0,
    }
    assert "long_tail" in service.cold_start_policy
    assert service.cold_start_policy["long_tail"] > 0.0

    # Serving unknown user utilizes the hot-reloaded policy
    rec = service.recommend_user("unknown_user", top_k=2)
    assert rec["strategy"] == "bandit_fallback"

    service.close()


def test_service_maintenance_context_manager_teardown(tmp_path: Path) -> None:
    with create_service(tmp_path, enable_maintenance=True) as service:
        assert service.maintenance_worker is not None
        assert service.maintenance_worker.is_running

    assert not service.maintenance_worker.is_running
    assert service.maintenance_worker.is_closed


def test_service_maintenance_fallback_without_worker(tmp_path: Path) -> None:
    service = create_service(tmp_path, enable_maintenance=False)
    assert service.maintenance_worker is None
    assert service.maintenance_status() is None
    service.close()


def test_service_drift_guardrails_init_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Direct arguments
    service = create_service(
        tmp_path,
        drift_guardrails_enabled=True,
        drift_max_l2=0.4,
        drift_min_cosine=0.9,
        drift_max_reward_drop=0.15,
        auto_rollback_on_drift=True,
    )
    assert service.drift_guardrails_enabled is True
    assert service.auto_rollback_on_drift is True
    assert service.drift_thresholds.max_l2_drift == 0.4
    assert service.drift_thresholds.min_cosine_similarity == 0.9
    assert service.drift_thresholds.max_reward_drop == 0.15

    status = service.bandit_status()
    assert "drift_guardrails" in status
    assert status["drift_guardrails"]["enabled"] is True
    assert status["drift_guardrails"]["auto_rollback"] is True
    assert status["drift_guardrails"]["thresholds"]["max_l2_drift"] == 0.4
    service.close()

    # 2. Environment variables fallback
    monkeypatch.setenv(BANDIT_ENABLE_DRIFT_GUARDRAILS_ENV_VAR, "true")
    monkeypatch.setenv(BANDIT_DRIFT_MAX_L2_ENV_VAR, "0.35")
    monkeypatch.setenv(BANDIT_DRIFT_MIN_COSINE_ENV_VAR, "0.85")
    monkeypatch.setenv(BANDIT_DRIFT_MAX_REWARD_DROP_ENV_VAR, "0.25")
    monkeypatch.setenv(BANDIT_AUTO_ROLLBACK_ON_DRIFT_ENV_VAR, "1")

    service_env = create_service(tmp_path / "env_test")
    assert service_env.drift_guardrails_enabled is True
    assert service_env.auto_rollback_on_drift is True
    assert service_env.drift_thresholds.max_l2_drift == 0.35
    assert service_env.drift_thresholds.min_cosine_similarity == 0.85
    assert service_env.drift_thresholds.max_reward_drop == 0.25
    service_env.close()


def test_service_tag_champion_and_get_champion(tmp_path: Path) -> None:
    st_p = tmp_path / "bandit_state.json"
    sn_dir = tmp_path / "snapshots"
    bandit = LinUCBContextualBandit(
        arms=DEFAULT_COLD_START_ARMS, context_dim=3, alpha=1.0
    )
    st_p.write_text(json.dumps(snapshot_bandit_state(bandit)) + "\n", encoding="utf-8")

    service = create_service(tmp_path)
    assert service.get_champion_snapshot(snapshot_dir=sn_dir) is None

    snap1 = service.create_bandit_snapshot(
        label="initial_champion",
        state_path=st_p,
        snapshot_dir=sn_dir,
    )
    champ_before = service.get_champion_snapshot(snapshot_dir=sn_dir)
    assert champ_before is not None
    assert champ_before["is_champion"] is False
    assert champ_before["filename"] == snap1.name

    tagged = service.tag_champion_snapshot(snap1, snapshot_dir=sn_dir)
    assert tagged["tagged"] is True
    assert tagged["is_champion"] is True
    assert tagged["label"] == "initial_champion"
    assert tagged["filename"] == snap1.name

    champ = service.get_champion_snapshot(snapshot_dir=sn_dir)
    assert champ is not None
    assert champ["filename"] == snap1.name
    assert champ["is_champion"] is True
    assert champ["label"] == "initial_champion"

    status = service.bandit_status(state_path=st_p, snapshot_dir=sn_dir)
    assert status["champion_snapshot"] is not None
    assert status["champion_snapshot"]["filename"] == snap1.name
    service.close()


def test_service_rollback_bandit_state(tmp_path: Path) -> None:
    st_p = tmp_path / "bandit_state.json"
    sn_dir = tmp_path / "snapshots"
    bandit = LinUCBContextualBandit(
        arms=DEFAULT_COLD_START_ARMS, context_dim=3, alpha=1.0
    )
    # Give "popular" initial weight
    bandit.update("popular", np.array([1.0, 0.0, 0.0]), 1.0)
    st_p.write_text(json.dumps(snapshot_bandit_state(bandit)) + "\n", encoding="utf-8")

    service = create_service(tmp_path)
    snap1 = service.create_bandit_snapshot(
        label="champ_v1",
        state_path=st_p,
        snapshot_dir=sn_dir,
    )
    service.tag_champion_snapshot(snap1, snapshot_dir=sn_dir)

    # Mutate state heavily on disk and service policy
    bandit.update("long_tail", np.array([0.0, 0.0, 1.0]), 100.0)
    st_p.write_text(json.dumps(snapshot_bandit_state(bandit)) + "\n", encoding="utf-8")
    service.cold_start_policy = {"popular": 0.0, "balanced": 0.0, "long_tail": 1.0}

    # Perform rollback to champion snapshot
    res = service.rollback_bandit_state(
        target_state_path=st_p,
        snapshot_dir=sn_dir,
        update_active_policy=True,
    )
    assert res["restored"] is True
    assert res["policy_updated"] is True
    assert res["is_champion"] is True
    assert Path(str(res["restored_from"])).name == snap1.name
    # Serving policy must have hot-reloaded to champion state
    assert service.cold_start_policy["popular"] > service.cold_start_policy["long_tail"]
    service.close()


def test_service_evaluate_bandit_drift_safety(tmp_path: Path) -> None:
    st_p = tmp_path / "bandit_state.json"
    sn_dir = tmp_path / "snapshots"
    bandit = LinUCBContextualBandit(
        arms=DEFAULT_COLD_START_ARMS, context_dim=3, alpha=1.0
    )
    st_p.write_text(json.dumps(snapshot_bandit_state(bandit)) + "\n", encoding="utf-8")

    service = create_service(
        tmp_path,
        drift_guardrails_enabled=True,
        drift_max_l2=0.5,
    )
    snap = service.create_bandit_snapshot(
        label="ref_snap",
        state_path=st_p,
        snapshot_dir=sn_dir,
    )
    service.tag_champion_snapshot(snap, snapshot_dir=sn_dir)

    # State is identical -> drift safe
    eval_safe = service.evaluate_bandit_drift_safety(
        state_path=st_p,
        snapshot_dir=sn_dir,
    )
    assert eval_safe["is_safe"] is True
    assert eval_safe["violations"] == []

    # Induce massive drift on active state
    for _ in range(50):
        bandit.update("popular", np.array([10.0, 10.0, 10.0]), 50.0)
    st_p.write_text(json.dumps(snapshot_bandit_state(bandit)) + "\n", encoding="utf-8")

    eval_unsafe = service.evaluate_bandit_drift_safety(
        state_path=st_p,
        snapshot_dir=sn_dir,
    )
    assert eval_unsafe["is_safe"] is False
    assert len(eval_unsafe["violations"]) > 0
    service.close()


def test_service_sweep_bandit_feedback_drift_guardrail(tmp_path: Path) -> None:
    st_p = tmp_path / "bandit_state.json"
    j_p = tmp_path / "feedback_journal.jsonl"
    sn_dir = tmp_path / "snapshots"

    bandit = LinUCBContextualBandit(
        arms=DEFAULT_COLD_START_ARMS, context_dim=3, alpha=1.0
    )
    st_p.write_text(json.dumps(snapshot_bandit_state(bandit)) + "\n", encoding="utf-8")

    service = create_service(
        tmp_path,
        drift_guardrails_enabled=True,
        auto_rollback_on_drift=True,
        drift_thresholds=DriftSafetyThresholds(max_l2_drift=0.01),
    )

    # Establish champion
    snap = service.create_bandit_snapshot(
        label="champ_base",
        state_path=st_p,
        snapshot_dir=sn_dir,
    )
    service.tag_champion_snapshot(snap, snapshot_dir=sn_dir)

    # Append feedback that causes drift beyond max_l2_drift=0.01
    feedback = [
        {"context": [1.0, 1.0, 1.0], "arm": "popular", "reward": 5.0} for _ in range(10)
    ]
    append_bandit_feedback_batch(feedback, j_p)

    sweep_res = service.sweep_bandit_feedback(
        state_path=st_p,
        feedback_journal_path=j_p,
        snapshot_dir=sn_dir,
    )

    assert sweep_res["drift_safe"] is False
    assert sweep_res["rolled_back"] is True
    assert sweep_res["drift_safety"]["is_safe"] is False
    assert len(sweep_res["drift_safety"]["violations"]) > 0
    service.close()


def test_service_streaming_health_disabled(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    health = service.streaming_health()
    assert health["status"] == "disabled"
    assert health["healthy"] is True
    assert health["queue_enabled"] is False
    assert health["maintenance_enabled"] is False
    assert len(health["warnings"]) == 0

    base_health = service.health()
    assert base_health["streaming_status"] == "disabled"
    service.close()


def test_service_streaming_health_healthy(tmp_path: Path) -> None:
    journal_p = tmp_path / "feedback.json"
    queue = StreamingFeedbackQueue(journal_path=journal_p, auto_start=False)
    service = create_service(tmp_path, feedback_queue=queue)

    health = service.streaming_health()
    assert health["queue_enabled"] is True
    assert health["maintenance_enabled"] is False
    # Since queue wasn't started, it reports unhealthy for stopped worker
    assert health["status"] == "unhealthy"
    assert any("not running" in w for w in health["warnings"])

    queue.start()
    health_running = service.streaming_health()
    assert health_running["status"] == "healthy"
    assert health_running["healthy"] is True
    assert health_running["queue"]["max_queue_size"] == queue.max_queue_size
    assert health_running["queue"]["utilization_pct"] == 0.0

    service.close()


def test_service_bandit_observability_report(tmp_path: Path) -> None:
    st_p = tmp_path / "bandit_state.json"
    j_p = tmp_path / "bandit_feedback.json"
    sn_d = tmp_path / "snapshots"
    sn_d.mkdir(parents=True, exist_ok=True)

    bandit = LinUCBContextualBandit(
        arms=DEFAULT_COLD_START_ARMS, context_dim=3, alpha=1.0
    )
    st_p.write_text(json.dumps(snapshot_bandit_state(bandit)) + "\n", encoding="utf-8")

    queue = StreamingFeedbackQueue(journal_path=j_p, max_queue_size=100)
    worker = BanditMaintenanceWorker(
        state_path=st_p,
        journal_path=j_p,
        snapshot_dir=sn_d,
        min_pending_records=1,
        auto_start=False,
    )

    service = create_service(
        tmp_path,
        feedback_queue=queue,
        maintenance_worker=worker,
    )
    worker.start()

    # Enqueue and flush feedback
    records = [
        {"context": [1.0, 0.0, 0.0], "arm": "popular", "reward": 0.9},
        {"context": [0.0, 1.0, 0.0], "arm": "balanced", "reward": 0.4},
        {"context": [0.0, 0.0, 1.0], "arm": "long_tail", "reward": 0.2},
    ]
    queue.enqueue_batch(records)
    queue.flush()

    # Trigger worker sweep
    worker.trigger_sweep()

    # Create champion snapshot
    snap_p = service.create_bandit_snapshot(
        label="v1", state_path=st_p, snapshot_dir=sn_d
    )
    service.tag_champion_snapshot(snap_p, snapshot_dir=sn_d)

    obs = service.bandit_observability(
        include_ope=True,
        feedback_journal_path=j_p,
        snapshot_dir=sn_d,
    )

    assert "health" in obs
    assert obs["health"]["status"] == "healthy"
    assert obs["streaming_queue"]["total_flushed_batches"] >= 1
    assert obs["maintenance_worker"]["sweeps_count"] == 1
    assert obs["sweep_timings"]["total_sweep_duration_seconds"] > 0.0
    assert obs["sweep_timings"]["avg_sweep_duration_seconds"] is not None
    assert obs["guardrails"]["enabled"] is False
    assert obs["snapshots"]["total_count"] == 1
    assert obs["snapshots"]["champion"] is not None

    service.close()


def test_service_export_prometheus_metrics(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    metrics_text = service.export_prometheus_metrics(
        custom_labels={"environment": "test"}
    )
    assert metrics_text.endswith("\n")
    assert "# HELP music_recommender_info" in metrics_text
    assert 'music_recommender_info{environment="test"' in metrics_text
    assert "music_recommender_up 1" in metrics_text
    assert "music_recommender_artifact_users_count" in metrics_text
    assert "music_recommender_bandit_arms_count" in metrics_text
    assert "music_recommender_streaming_queue_enabled" in metrics_text
    assert "music_recommender_maintenance_enabled" in metrics_text


def test_service_record_request(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.record_request(
        endpoint="/recommend/user",
        method="GET",
        status_code=200,
        duration_seconds=0.015,
    )
    metrics_text = service.export_prometheus_metrics()
    assert (
        'music_recommender_http_requests_total{endpoint="/recommend/user",'
        'method="GET",status="200"}' in metrics_text
    )


def _always_firing_rule() -> AlertRule:
    return AlertRule(
        name="HasUsers",
        metric="music_recommender_artifact_users_count",
        comparator=">",
        threshold=0,
        severity="warning",
        summary="Artifacts are loaded.",
    )


def test_service_evaluate_alerts_dispatches_transitions(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.alert_evaluator = AlertEvaluator([_always_firing_rule()])
    sent: list[dict[str, object]] = []
    service.alert_dispatcher = WebhookDispatcher(
        "http://hook", sender=lambda url, body, timeout: sent.append(json.loads(body))
    )

    result = service.evaluate_alerts()

    assert result["firing_count"] == 1
    assert result["webhook_configured"] is True
    assert result["notifications_delivered"] == 1
    assert [t["alert"] for t in result["transitions"]] == ["HasUsers"]
    assert sent[0]["event"] == "firing"
    assert sent[0]["source"] == "music-recommender"

    again = service.evaluate_alerts()
    assert again["firing_count"] == 1
    assert again["transitions"] == []
    assert len(sent) == 1  # no duplicate notification while still firing


def test_service_evaluate_alerts_without_webhook_or_dispatch(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    service.alert_evaluator = AlertEvaluator([_always_firing_rule()])
    assert service.alert_dispatcher is None
    result = service.evaluate_alerts()
    assert result["webhook_configured"] is False
    assert result["notifications_delivered"] == 0
    assert len(result["transitions"]) == 1

    service.alert_evaluator = AlertEvaluator([_always_firing_rule()])
    service.alert_dispatcher = WebhookDispatcher("http://hook", sender=_unreachable)
    result = service.evaluate_alerts(dispatch=False)
    assert result["notifications_delivered"] == 0
    assert len(result["transitions"]) == 1


def _unreachable(url: str, body: bytes, timeout: float) -> None:
    raise AssertionError("webhook must not be called")


def test_service_alert_webhook_from_env_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ALERT_WEBHOOK_URL_ENV_VAR, "https://hooks.example/alerts")
    service = create_service(tmp_path)
    assert service.alert_dispatcher is not None
    assert service.alert_dispatcher.url == "https://hooks.example/alerts"

    monkeypatch.setenv(ALERT_WEBHOOK_URL_ENV_VAR, "ftp://nope")
    with pytest.raises(ValueError, match=ALERT_WEBHOOK_URL_ENV_VAR):
        create_service(tmp_path)

    monkeypatch.delenv(ALERT_WEBHOOK_URL_ENV_VAR)
    assert create_service(tmp_path).alert_dispatcher is None


def test_service_export_influxdb_metrics(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    exported = service.export_influxdb_metrics(
        custom_labels={"cluster": "test_cluster"},
        default_measurement="test_recommender",
    )
    assert "test_recommender," in exported
    assert "cluster=test_cluster" in exported
    assert "music_recommender_up=" in exported


def test_service_push_telemetry_dry_run(tmp_path: Path) -> None:
    from music_recommender.telemetry import TelemetryPushConfig, TelemetryPushProtocol

    service = create_service(tmp_path)
    cfg = TelemetryPushConfig(
        endpoint_url="http://collector.example.com/write",
        protocol=TelemetryPushProtocol.INFLUXDB,
        dry_run=True,
    )
    res = service.push_telemetry(cfg)
    assert res.success is True
    assert res.samples_pushed > 0
    assert res.status_code == 200


def test_service_correlate_alert_history(tmp_path: Path) -> None:
    from music_recommender.alerting import AlertSeverity, ReceivedAlertEvent

    service = create_service(tmp_path)
    service.alert_history.record(
        ReceivedAlertEvent(
            alertname="StreamingQueueHighUtilization",
            status="firing",
            severity=AlertSeverity.WARNING,
            summary="Queue utilization is high",
        )
    )
    service.alert_history.record(
        ReceivedAlertEvent(
            alertname="StreamingRecordsDropped",
            status="firing",
            severity=AlertSeverity.CRITICAL,
            summary="Records dropped due to backpressure",
        )
    )
    report = service.correlate_alert_history(limit=10, window_seconds=300.0)
    assert report.total_active_alerts == 2
    assert "StreamingQueueHighUtilization" in report.root_causes
    assert "StreamingRecordsDropped" in report.symptoms


def test_service_alert_storage_rotation_and_retention(tmp_path: Path) -> None:
    from music_recommender.alerting import AlertSpilloverStorage

    service = create_service(tmp_path)
    service.alert_spillover_storage = AlertSpilloverStorage(tmp_path / "alerts")
    assert service.alert_spillover_storage is not None

    service.record_dead_letter({"reason": "bad_json", "raw_payload": "{malformed"})
    stats = service.get_alert_storage_stats()
    assert stats["dlq_count"] == 1

    rot = service.rotate_alert_storage(max_backups=2)
    assert rot["dlq_rotated"] is True

    ret = service.enforce_alert_retention(max_age_days=30.0, max_backups=2)
    assert "pruned_files" in ret


def test_service_alert_storage_retry_and_archive(tmp_path: Path) -> None:
    from music_recommender.alerting import AlertSpilloverStorage

    service = create_service(tmp_path)
    service.alert_spillover_storage = AlertSpilloverStorage(tmp_path / "alerts")
    service.record_dead_letter(
        {"reason": "retry_me", "raw_payload": '{"alert": "test"}', "channel": "test"}
    )

    report = service.retry_dead_letters(dry_run=True)
    assert report.dry_run is True
    assert report.total_scanned == 1
    assert report.succeeded == 1

    archive_path = tmp_path / "service_bundle.tar.gz"
    res = service.archive_alert_storage(archive_path, format="tar.gz")
    assert res.exists()
    assert res.stat().st_size > 0


def test_service_alert_throttling_and_multichannel(tmp_path: Path) -> None:
    from music_recommender.alerting import AlertRule, AlertTransition

    service = create_service(tmp_path)
    stats = service.get_alert_throttling_stats()
    assert stats["total_evaluated"] == 0
    assert stats["allowed_count"] == 0

    rule = AlertRule(
        name="ServiceHighLatency",
        metric="latency_p95",
        comparator=">",
        threshold=200.0,
        severity="critical",
        summary="Latency is above 200ms",
    )
    t = AlertTransition(
        rule=rule,
        event="firing",
        value=250.0,
        timestamp="2026-11-09T10:00:00Z",
    )

    received: list[str] = []
    service.alert_multichannel_dispatcher.register_channel(
        "slack_ops",
        lambda tr: (received.append(tr.rule.name) or True, 200, "Delivered"),
    )

    results = service.dispatch_multichannel_alerts(t, channels=["slack_ops"])
    assert "slack_ops" in results
    assert results["slack_ops"][0] is True
    assert received == ["ServiceHighLatency"]

    stats_after = service.get_alert_throttling_stats()
    assert stats_after["total_evaluated"] == 1
    assert stats_after["allowed_count"] == 1

    service.reset_alert_throttling()
    assert service.get_alert_throttling_stats()["total_evaluated"] == 0


def test_service_remediation_default_rules_and_manual_trigger(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    rules = service.get_remediation_rules()
    rule_names = {r["rule_name"] for r in rules}
    assert "StreamingQueueHighUtilization" in rule_names
    assert "StreamingHealthDegraded" in rule_names
    assert "DeadLetterSpilloverHigh" in rule_names
    assert "AlertDeliveryFailureRateHigh" in rule_names

    res = service.trigger_remediation_action(
        rule_name="manual-flush",
        action_type="flush_feedback_queue",
    )
    assert res["rule_name"] == "manual-flush"
    assert res["action_type"] == "flush_feedback_queue"
    assert res["status"] == "executed"

    history = service.get_remediation_history()
    assert len(history) == 1
    assert history[0]["action_type"] == "flush_feedback_queue"


def test_service_remediation_circuit_breaker_stats_and_reset(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    res = service.trigger_remediation_action(
        rule_name="trip-breaker",
        action_type="trip_circuit_breaker",
        parameters={"channel": "webhook", "reason": "simulated overload"},
    )
    assert res["status"] == "executed"

    stats = service.get_circuit_breaker_stats()
    assert "webhook" in stats
    assert stats["webhook"]["state"] == "open"

    service.reset_circuit_breakers()
    stats_after = service.get_circuit_breaker_stats()
    assert stats_after["webhook"]["state"] == "closed"


def test_service_evaluate_alerts_triggers_remediation(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    # Manually pass a transition directly to alert_remediation_runner
    rule = AlertRule(
        name="StreamingQueueHighUtilization",
        metric="streaming_queue_utilization",
        comparator=">",
        threshold=0.8,
        severity="warning",
        summary="Queue above 80%",
    )
    t = AlertTransition(
        rule=rule,
        event="firing",
        value=0.9,
        timestamp="2026-11-09T10:00:00Z",
    )
    results = service.alert_remediation_runner.handle_transition(t)
    assert len(results) == 1
    assert results[0].status == "executed"
    assert results[0].action_type == "flush_feedback_queue"


def test_service_silence_rules_management(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    assert service.get_silence_rules() == []

    silence = AlertSilenceRule(
        silence_id="sil-svc-1",
        matchers=[SilenceMatcher(name="alertname", value="StreamingRecordsDropped")],
        starts_at=100.0,
        ends_at=500.0,
        author="ops",
        comment="Maintenance testing",
    )
    added = service.add_silence_rule(silence)
    assert added.silence_id == "sil-svc-1"

    rules = service.get_silence_rules()
    assert len(rules) == 1
    assert rules[0]["silence_id"] == "sil-svc-1"
    assert rules[0]["author"] == "ops"

    # Active only filtering
    active_rules = service.get_silence_rules(active_only=True, now=200.0)
    assert len(active_rules) == 1
    inactive_rules = service.get_silence_rules(active_only=True, now=600.0)
    assert len(inactive_rules) == 0

    # Verification in multichannel dispatcher
    rule = AlertRule(
        name="StreamingRecordsDropped",
        metric="dropped_records",
        comparator=">",
        threshold=0,
        severity="critical",
        summary="Records dropped",
    )
    t = AlertTransition(rule, "firing", 10.0, "2026-11-11T12:00:00Z")
    res = service.alert_multichannel_dispatcher.dispatch(t, now=200.0)
    assert "silenced" in res

    # Remove silence rule
    assert service.remove_silence_rule("sil-svc-1") is True
    assert len(service.get_silence_rules()) == 0


def test_service_maintenance_windows_management(tmp_path: Path) -> None:
    service = create_service(tmp_path)
    assert service.get_maintenance_windows() == []

    mw = MaintenanceWindow(
        window_id="mw-svc-1",
        name="Weekly Maintenance",
        starts_at=100.0,
        ends_at=500.0,
        suppress_all=True,
        author="sre",
    )
    scheduled = service.schedule_maintenance_window(mw)
    assert scheduled.window_id == "mw-svc-1"

    windows = service.get_maintenance_windows()
    assert len(windows) == 1
    assert windows[0]["window_id"] == "mw-svc-1"
    assert windows[0]["name"] == "Weekly Maintenance"

    active_windows = service.get_maintenance_windows(active_only=True, now=300.0)
    assert len(active_windows) == 1
    inactive_windows = service.get_maintenance_windows(active_only=True, now=700.0)
    assert len(inactive_windows) == 0

    # Cancel maintenance window
    assert service.cancel_maintenance_window("mw-svc-1") is True
    assert len(service.get_maintenance_windows()) == 0


def test_service_incident_analytics_integration(tmp_path: Path) -> None:
    from music_recommender.alerting import (
        AlertRule,
        AlertSeverity,
        AlertTransition,
    )

    service = create_service(tmp_path)
    service.incident_tracker.clear()

    # Initially no incidents
    assert service.get_incident_history() == []
    analytics = service.get_incident_analytics(window_seconds=1000.0)
    assert analytics["total_incidents"] == 0
    assert analytics["overall_slo_compliance_pct"] == 100.0

    # Inject alert transition
    rule = AlertRule(
        name="FeedbackQueueFull",
        metric="queue_size",
        comparator=">",
        threshold=100.0,
        severity=AlertSeverity.CRITICAL,
        summary="Queue full",
    )
    t_fire = AlertTransition(rule, "firing", 150.0, "2026-11-12T10:00:00Z")
    service.incident_tracker.record_transition(t_fire, now=100.0)

    # Active incidents query
    active = service.get_incident_history(active_only=True)
    assert len(active) == 1
    assert active[0]["rule_name"] == "FeedbackQueueFull"
    assert active[0]["is_active"] is True

    # Resolve incident
    t_res = AlertTransition(rule, "resolved", 50.0, "2026-11-12T10:02:00Z")
    service.incident_tracker.record_transition(t_res, now=180.0)

    # History query
    history = service.get_incident_history(active_only=False)
    assert len(history) == 1
    assert history[0]["duration_seconds"] == 80.0
    assert history[0]["is_active"] is False

    # Analytics query
    summary = service.get_incident_analytics(window_seconds=1000.0, now=200.0)
    assert summary["total_incidents"] == 1
    assert summary["resolved_incidents"] == 1
    assert summary["rules"]["FeedbackQueueFull"]["mttr_seconds"] == 80.0

    # SLO report
    slo = service.get_slo_compliance_report(window_seconds=1000.0, now=200.0)
    assert "FeedbackQueueFull" in slo["rules"]
    assert slo["rules"]["FeedbackQueueFull"]["slo_compliance_pct"] == 92.0

    # Prometheus export includes alert telemetry
    metrics_text = service.export_prometheus_metrics()
    assert "music_recommender_alert_mttd_seconds" in metrics_text
    assert "music_recommender_alert_mttr_seconds" in metrics_text
    assert "music_recommender_alert_silences_active" in metrics_text
    service.incident_tracker.clear()


def test_service_distributed_tracing_integration(tmp_path: Path) -> None:
    from music_recommender.tracing import DistributedTracer

    service = create_service(tmp_path)
    tracer = DistributedTracer()
    service.tracer = tracer
    service.trace_correlator.tracer = tracer
    tracer.clear()

    # 1. Traced recommendation call
    res_rec = service.recommend_user("unknown_u_999", top_k=3)
    assert res_rec["strategy"] == "popular_fallback"

    user_spans = service.search_spans(name="service.recommend_user")
    assert len(user_spans) == 1
    span_rec = user_spans[0]
    assert span_rec.attributes["user_id"] == "unknown_u_999"
    assert span_rec.attributes["top_k"] == 3
    assert span_rec.attributes["recommendation.strategy"] == "popular_fallback"
    assert span_rec.duration_seconds >= 0.0

    # 2. Traced similar_artists call
    first_artist = next(iter(service.artifact.artist_stats.keys()))
    service.similar_artists(first_artist, top_k=2)

    sim_spans = service.search_spans(name="service.similar_artists")
    assert len(sim_spans) == 1
    assert sim_spans[0].attributes["artist_id"] == first_artist

    # 3. Trace lookup by trace_id
    trace_id = span_rec.trace_id
    trace_spans = service.get_trace(trace_id)
    assert len(trace_spans) >= 1
    assert trace_spans[0].span_id == span_rec.span_id

    # 4. Alert correlation with candidate traces
    corr = service.correlate_alert_traces(
        alert_name="RecommendationStall",
        window_seconds=300.0,
    )
    assert corr.alert_name == "RecommendationStall"
    assert corr.matched_spans_count >= 2
    assert corr.matched_traces_count >= 1

    # 5. OTLP traces export
    otlp = service.export_otlp_traces(trace_id=trace_id)
    assert "resourceSpans" in otlp
    assert len(otlp["resourceSpans"]) == 1
    spans = otlp["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) >= 1
    assert spans[0]["name"] == "service.recommend_user"

    tracer.clear()


def test_service_rate_limiting_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.ratelimit import RateLimiterEngine, TenantTier
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.rate_limiter = RateLimiterEngine(enabled=True)

    # Upgrade tenant tier and consume a couple of requests
    tier_res = service.set_tenant_tier("acme", TenantTier.PRO)
    assert tier_res["policy"]["tier"] == "pro"
    assert service.rate_limiter.check_and_consume("acme").allowed is True
    assert service.rate_limiter.check_and_consume("acme").allowed is True

    usage = service.get_tenant_quota("acme")
    assert usage["daily_used"] == 2
    assert usage["tier"] == "pro"

    # Block and unblock tenant
    blk = service.block_tenant("spammer", duration_seconds=60.0, reason="abuse")
    assert blk["blocked"] is True
    assert service.rate_limiter.check_and_consume("spammer").allowed is False

    stats = service.get_rate_limit_stats()
    assert stats["requests_allowed_total"] == 2
    assert stats["requests_rejected_total"] == 1
    assert stats["blocked_tenants"] == 1

    # Prometheus exposition includes rate-limiter metrics
    prom_text = export_prometheus_metrics(service)
    assert "music_recommender_ratelimit_requests_allowed_total 2" in prom_text
    assert "music_recommender_ratelimit_requests_rejected_total 1" in prom_text
    assert "music_recommender_ratelimit_blocked_tenants 1" in prom_text

    unblk = service.unblock_tenant("spammer")
    assert unblk["unblocked"] is True
    assert unblk["was_blocked"] is True
    assert service.get_rate_limit_stats()["blocked_tenants"] == 0


def test_service_canary_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.canary import ShadowCanaryRouter
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.canary_router = ShadowCanaryRouter()

    cfg = service.configure_canary(
        canary_weight=0.25,
        shadow_enabled=True,
        shadow_sample_rate=0.5,
        candidate_version="v2-cand",
    )
    assert cfg["policy"]["canary_weight"] == 0.25
    assert cfg["policy"]["mode"] == "canary"

    service.canary_router.record_outcome(
        "champion", latency_ms=15.0, success=True, converted=True
    )
    service.canary_router.record_outcome(
        "canary", latency_ms=20.0, success=False, converted=False
    )

    prom_text = export_prometheus_metrics(service)
    assert "music_recommender_canary_weight 0.25" in prom_text
    assert 'music_recommender_canary_requests_total{arm="champion"} 1' in prom_text
    assert 'music_recommender_canary_requests_total{arm="canary"} 1' in prom_text
    assert 'music_recommender_canary_errors_total{arm="canary"} 1' in prom_text

    eval_res = service.evaluate_canary_guardrails(auto_rollback=False)
    assert eval_res["evaluation"]["status"] == "insufficient_data"

    rb_res = service.rollback_canary(reason="ops_halt")
    assert rb_res["rolled_back"] is True
    assert rb_res["policy"]["canary_weight"] == 0.0

    prom_res = service.promote_canary()
    assert prom_res["promoted"] is True
    assert prom_res["policy"]["canary_weight"] == 1.0


def test_service_feature_drift_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.feature_drift import (
        DriftMonitorConfig,
        FeatureDriftMonitor,
    )
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.drift_monitor = FeatureDriftMonitor(
        config=DriftMonitorConfig(min_samples=10)
    )

    base = service.register_feature_baseline(
        "log_plays", [float(i % 5) for i in range(50)], bins=5
    )
    assert base["name"] == "log_plays"

    obs = service.record_feature_observations("log_plays", [20.0] * 20)
    assert obs["observation_count"] == 20

    eval_res = service.evaluate_feature_drift()
    assert eval_res["decision"]["should_retrain"] is True
    assert eval_res["max_psi"] > 0.25

    prom_text = export_prometheus_metrics(service)
    assert "music_recommender_feature_drift_psi_max" in prom_text
    assert "music_recommender_embedding_age_hours" in prom_text
    assert "music_recommender_retrain_recommended 1" in prom_text

    ack = service.acknowledge_retrain()
    assert ack["acknowledged"] is True
    assert service.get_feature_drift_status()["observation_counts"]["log_plays"] == 0


def test_service_replication_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.replication import MultiRegionReplicator
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.replicator = MultiRegionReplicator()
    service.replicator.publish_manifest("v2.0.0", size_bytes=1024)

    reg1 = service.register_replication_region(
        "us-east-1", "https://us-east.example.com", priority=1
    )
    assert reg1["region_id"] == "us-east-1"
    service.register_replication_region(
        "eu-west-1", "https://eu-west.example.com", priority=2
    )

    sync_res = service.sync_replication_regions()
    assert len(sync_res["synced_regions"]) == 2

    route_res = service.route_geo_request(preferred_region="us-east-1")
    assert route_res["target_region"] == "us-east-1"
    assert route_res["cache_hit"] is True

    prom_text = export_prometheus_metrics(service)
    assert "music_recommender_replication_regions_total 2" in prom_text
    assert "music_recommender_replication_regions_healthy 2" in prom_text
    assert "music_recommender_replication_regions_synced 2" in prom_text


def test_service_explainability_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.explainability import ExplainabilityEngine
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.explainability_engine = ExplainabilityEngine()

    pref = service.set_user_preferences(
        "user_1",
        boosted_genres={"pop": 0.4},
        muted_genres=["metal"],
    )
    assert pref["user_id"] == "user_1"
    assert service.get_user_preferences("user_1")["boosted_genres"] == {"pop": 0.4}

    graph = service.explain_recommendation_graph("user_1", top_k=3)
    assert graph["user_id"] == "user_1"
    assert graph["node_count"] >= 2

    first_artist = next(iter(service.artifact.artist_stats.keys()))
    cf = service.generate_counterfactual_recourse("user_1", first_artist, top_k=3)
    assert cf["artist_id"] == first_artist
    assert len(cf["suggestions"]) >= 1

    prom_text = export_prometheus_metrics(service)
    assert "music_recommender_explainability_preference_profiles 1" in prom_text
    assert "music_recommender_explainability_graphs_generated_total 1" in prom_text


def test_service_privacy_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.privacy import ConsentScope, FederatedPrivacyManager
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.privacy_manager = FederatedPrivacyManager()

    rec = service.set_user_consent(
        "user_1", [ConsentScope.PERSONALIZATION, ConsentScope.FEDERATED_UPDATES]
    )
    assert "federated_updates" in rec["granted_scopes"]

    agg = service.aggregate_federated_updates(
        [("user_1", [0.4, 0.3]), ("user_2", [0.9, 0.1])],
        epsilon_per_user=0.5,
        seed=12,
    )
    assert agg["accepted_users"] == ["user_1"]
    assert agg["rejected_users"]["user_2"] == "missing_federated_updates_consent"

    budget = service.get_user_privacy_budget("user_1")
    assert budget["epsilon_spent"] == pytest.approx(0.5)

    prom_text = export_prometheus_metrics(service)
    assert "music_recommender_privacy_consent_records 1" in prom_text
    assert "music_recommender_privacy_epsilon_spent_total 0.5" in prom_text
    assert "music_recommender_privacy_federated_rounds_total 1" in prom_text

    revoked = service.revoke_user_consent("user_1")
    assert revoked["granted_scopes"] == []


def test_service_postmortem_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.postmortem import IncidentSeverity, PostmortemEngine
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.postmortem_engine = PostmortemEngine()

    runbooks = service.match_incident_runbooks(["latency", "p99"])
    assert runbooks
    assert runbooks[0]["runbook_id"] == "rb-latency-spike"

    pm = service.generate_incident_postmortem(
        incident_id="inc-svc-01",
        title="Serving Latency Regression",
        severity=IncidentSeverity.SEV2,
        duration_minutes=10.0,
        symptoms=["latency", "p99"],
    )
    assert pm["incident_id"] == "inc-svc-01"
    assert "rb-latency-spike" in pm["matched_runbook_ids"]

    sla = service.get_sla_compliance_report()
    assert sla["total_downtime_minutes"] == pytest.approx(10.0)
    assert sla["sla_breached"] is False

    status = service.get_postmortem_status()
    assert status["postmortem_count"] == 1

    prom_text = export_prometheus_metrics(service)
    assert "music_recommender_postmortems_generated_total 1" in prom_text
    assert "music_recommender_sla_availability_pct" in prom_text
    assert "music_recommender_sla_error_budget_remaining_pct" in prom_text


def test_service_cold_start_transfer_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.cold_start_transfer import ColdStartTransferEngine
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.transfer_engine = ColdStartTransferEngine()
    synced = service.transfer_engine.sync_from_artifact(service.artifact)
    assert synced > 0

    record = service.onboard_cold_start_artist(
        artist_id="ext_svc_01",
        artist_name="Service Transfer Artist",
        source_platform="spotify",
        genres=["pop", "rock"],
        mood_tags=["energetic"],
        external_popularity=0.6,
    )
    assert record["profile"]["artist_id"] == "ext_svc_01"
    assert record["embedding_dim"] > 0
    assert service.get_onboarded_artist("ext_svc_01") is not None
    assert len(service.list_onboarded_artists()) == 1

    status = service.get_cold_start_transfer_status()
    assert status["anchors_registered"] == synced
    assert status["onboarded_count"] == 1

    prom_text = export_prometheus_metrics(service)
    assert f"music_recommender_cold_start_anchors_registered {synced}" in prom_text
    assert "music_recommender_cold_start_artists_onboarded_total 1" in prom_text
    assert "music_recommender_cold_start_mean_confidence" in prom_text


def test_service_mood_trajectory_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.mood_trajectory import MoodTrajectoryEngine, TrajectoryArc
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.trajectory_engine = MoodTrajectoryEngine()

    playlist = service.sequence_session_playlist(
        "sess-svc-01",
        arc=TrajectoryArc.PEAK_ARC,
        max_items=5,
    )
    assert playlist["session_id"] == "sess-svc-01"
    assert playlist["arc"] == "peak_arc"
    assert playlist["item_count"] > 0
    assert service.get_session_mood_playlist("sess-svc-01") is not None

    status = service.get_mood_trajectory_status()
    assert status["active_sessions"] == 1
    assert status["playlists_sequenced_total"] == 1

    prom_text = export_prometheus_metrics(service)
    assert "music_recommender_trajectory_playlists_sequenced_total 1" in prom_text
    assert "music_recommender_trajectory_active_sessions 1" in prom_text
    assert "music_recommender_trajectory_mean_smoothness" in prom_text


def test_service_cost_attribution_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.cost_attribution import CostAttributionEngine
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.cost_engine = CostAttributionEngine()

    summary = service.record_tenant_usage(
        "tenant_svc",
        requests=10000,
        cpu_seconds=50.0,
        training_minutes=2.0,
    )
    assert summary["tenant_id"] == "tenant_svc"
    assert summary["total_cost_usd"] > 0.0
    assert service.get_tenant_cost_summary("tenant_svc")["requests_count"] == 10000

    fc = service.forecast_serving_capacity(
        daily_request_samples=[10000, 12000, 14000],
        horizon_days=14,
    )
    assert fc["projected_daily_requests"] > 14000.0
    assert fc["recommended_replicas"] >= 1

    status = service.get_cost_attribution_status()
    assert status["tenants_tracked"] == 1

    prom_text = export_prometheus_metrics(service)
    assert "music_recommender_cost_attributed_usd_total" in prom_text
    assert "music_recommender_cost_tenants_tracked 1" in prom_text
    assert "music_recommender_cost_tenants_over_budget 0" in prom_text


def test_service_model_card_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.model_card import ModelCardFairnessEngine
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.model_card_engine = ModelCardFairnessEngine()

    audit = service.run_fairness_audit(sample_users=3, top_k=3)
    assert "exposure_gini" in audit
    assert 0.0 <= audit["exposure_gini"] <= 1.0

    card = service.generate_model_card(model_version="0.53.0")
    assert card["model_version"] == "0.53.0"
    assert "# Model Card:" in card["markdown"]
    assert card["training_summary"]["num_users"] > 0

    status = service.get_model_card_status()
    assert status["audits_run_total"] == 1
    assert status["cards_generated_total"] == 1

    prom_text = export_prometheus_metrics(service)
    assert "music_recommender_fairness_audits_total 1" in prom_text
    assert "music_recommender_fairness_exposure_gini" in prom_text
    assert "music_recommender_model_cards_generated_total 1" in prom_text


def test_service_vector_index_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.multimodal_index import MultiModalVectorIndex
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.vector_index = MultiModalVectorIndex()
    synced = service.vector_index.sync_from_artifact(service.artifact)
    assert synced > 0

    first_artist = next(iter(service.artifact.mappings["artist_id_to_index"].keys()))
    hits = service.search_multimodal_similar(str(first_artist), top_k=3, use_ann=True)
    assert len(hits) >= 1

    bench = service.evaluate_vector_index_recall(top_k=3, max_queries=5)
    assert bench["num_queries"] >= 1
    assert 0.0 <= bench["recall_at_k"] <= 1.0

    status = service.get_vector_index_status()
    assert status["items_indexed"] == synced
    assert status["benchmarks_total"] == 1

    prom_text = export_prometheus_metrics(service)
    assert f"music_recommender_vector_index_items_total {synced}" in prom_text
    assert "music_recommender_vector_index_queries_total" in prom_text
    assert "music_recommender_vector_index_ann_recall_at_k" in prom_text


def test_service_chaos_rollback_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.canary import DeploymentMode
    from music_recommender.chaos_rollback import ChaosRollbackController
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.chaos_controller = ChaosRollbackController()
    service.canary_router.update_policy(
        canary_weight=0.2,
        mode=DeploymentMode.CANARY,
    )

    registered = service.register_chaos_fault(
        rule_id="svc-lat-1",
        fault_type="latency_spike",
        target_arm="canary",
        probability=1.0,
        latency_ms=450.0,
        blast_radius_pct=100.0,
    )
    assert registered["rule_id"] == "svc-lat-1"

    sim = service.simulate_chaos_blast_radius(rule_id="svc-lat-1", sample_size=50)
    assert sim["guardrail_breached"] is True
    assert sim["recommended_rollback"] is True

    service.chaos_controller.evaluate_fault("user-1", arm="canary")

    rb = service.trigger_canary_rollback_playbook(
        playbook_id="default-latency-rollback",
        reason="blast-radius breach",
    )
    assert rb["canary_rolled_back"] is True
    assert service.canary_router.policy.mode == DeploymentMode.ROLLED_BACK

    playbooks = service.list_chaos_playbooks()
    assert len(playbooks) == 3

    status = service.get_chaos_status()
    assert status["active_rules"] == 1
    assert status["injections_total"] == 1
    assert status["rollbacks_executed_total"] == 1

    prom_text = export_prometheus_metrics(service)
    assert "music_recommender_chaos_active_rules 1" in prom_text
    assert "music_recommender_chaos_injections_total 1" in prom_text
    assert "music_recommender_chaos_rollbacks_executed_total 1" in prom_text


def test_service_graph_community_and_telemetry_integration(tmp_path: Path) -> None:
    from music_recommender.graph_community import ListeningGraphCommunityEngine
    from music_recommender.telemetry import export_prometheus_metrics

    service = create_service(tmp_path)
    service.graph_engine = ListeningGraphCommunityEngine()
    synced = service.graph_engine.sync_from_artifact(service.artifact)
    assert synced > 0

    communities = service.detect_graph_communities(max_iterations=15)
    assert len(communities) >= 1
    assert len(service.list_graph_communities()) == len(communities)

    users = sorted(service.artifact.mappings["user_id_to_index"].keys())
    overlap = service.compute_taste_cluster_overlap(user_a=users[0], user_b=users[1])
    assert overlap["user_a"] == users[0]
    assert overlap["user_b"] == users[1]

    playlist = service.co_author_collaborative_playlist(
        co_authors=users[:2],
        title="Service Collab Mix",
        strategy="borda",
        top_k=5,
    )
    assert playlist["title"] == "Service Collab Mix"
    assert len(playlist["entries"]) >= 1
    assert len(service.list_collaborative_playlists()) == 1

    status = service.get_graph_community_status()
    assert status["edges_total"] == synced
    assert status["communities_detected"] == len(communities)
    assert status["playlists_generated"] == 1

    prom_text = export_prometheus_metrics(service)
    assert f"music_recommender_graph_communities_total {len(communities)}" in prom_text
    assert f"music_recommender_graph_edges_total {synced}" in prom_text
    assert "music_recommender_collaborative_playlists_total 1" in prom_text
