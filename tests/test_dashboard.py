from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
from streamlit.testing.v1 import AppTest

from music_recommender.dashboard import (
    DASHBOARD_ARTIFACT_ENV_VAR,
    _ablation_ranking_rows,
    catalog_frame,
    load_dashboard_service,
    recommendation_frame,
    resolve_dashboard_artifact_path,
    split_metadata_terms,
    track_catalog_frame,
)


class FakeDashboardService:
    def __init__(self) -> None:
        from music_recommender.canary import ShadowCanaryRouter
        from music_recommender.chaos_rollback import ChaosRollbackController
        from music_recommender.cold_start_transfer import ColdStartTransferEngine
        from music_recommender.cost_attribution import CostAttributionEngine
        from music_recommender.explainability import ExplainabilityEngine
        from music_recommender.feature_drift import (
            DriftMonitorConfig,
            FeatureDriftMonitor,
        )
        from music_recommender.graph_community import ListeningGraphCommunityEngine
        from music_recommender.model_card import ModelCardFairnessEngine
        from music_recommender.mood_trajectory import MoodTrajectoryEngine
        from music_recommender.multimodal_index import MultiModalVectorIndex
        from music_recommender.postmortem import PostmortemEngine
        from music_recommender.privacy import FederatedPrivacyManager
        from music_recommender.ratelimit import RateLimiterEngine
        from music_recommender.replication import MultiRegionReplicator
        from music_recommender.tracing import (
            AlertTraceCorrelator,
            DistributedTracer,
        )

        self.tracer = DistributedTracer()
        self.trace_correlator = AlertTraceCorrelator(self.tracer)
        self.rate_limiter = RateLimiterEngine(enabled=True)
        self.canary_router = ShadowCanaryRouter()
        self.drift_monitor = FeatureDriftMonitor(
            config=DriftMonitorConfig(min_samples=5)
        )
        self.replicator = MultiRegionReplicator()
        self.explainability_engine = ExplainabilityEngine()
        self.privacy_manager = FederatedPrivacyManager()
        self.postmortem_engine = PostmortemEngine()
        self.transfer_engine = ColdStartTransferEngine()
        self.trajectory_engine = MoodTrajectoryEngine()
        self.cost_engine = CostAttributionEngine()
        self.model_card_engine = ModelCardFairnessEngine()
        self.vector_index = MultiModalVectorIndex()
        self.chaos_controller = ChaosRollbackController()
        self.graph_engine = ListeningGraphCommunityEngine()
        self.context_features: tuple[str, ...] = (
            "log_plays",
            "log_unique_artists",
            "mean_popularity_rank",
        )
        self.snapshots: list[dict[str, object]] = []
        metadata = pd.DataFrame(
            {
                "artist_id": ["artist_1", "artist_2", "artist_3"],
                "artist_name": ["A", "B", "C"],
                "genres": ["pop", "pop;dance", "rock"],
                "mood_tags": ["bright", "bright;fun", "raw"],
                "country": ["Canada", "United States", "United Kingdom"],
                "era": ["2020s", "2020s", "2000s"],
            }
        )
        artist_stats = {
            "artist_1": {
                "artist_id": "artist_1",
                "artist_name": "A",
                "total_plays": 30,
                "listener_count": 3,
                "interaction_count": 3,
                "popularity_rank": 1,
            },
            "artist_2": {
                "artist_id": "artist_2",
                "artist_name": "B",
                "total_plays": 20,
                "listener_count": 2,
                "interaction_count": 2,
                "popularity_rank": 2,
            },
            "artist_3": {
                "artist_id": "artist_3",
                "artist_name": "C",
                "total_plays": 10,
                "listener_count": 1,
                "interaction_count": 1,
                "popularity_rank": 3,
            },
        }
        self.artifact = SimpleNamespace(
            mappings={
                "user_id_to_index": {"user_1": 0, "user_2": 1},
                "artist_id_to_name": {
                    "artist_1": "A",
                    "artist_2": "B",
                    "artist_3": "C",
                },
            },
            content_artifacts=SimpleNamespace(metadata=metadata),
            artist_stats=artist_stats,
            metadata={"training_device": "cpu"},
            ltr_model=None,
            track_ltr_model=None,
        )

    def health(self) -> dict[str, object]:
        return {
            "status": "ok",
            "artifact_version": "4.0",
            "num_users": 2,
            "num_artists": 3,
            "num_interactions": 6,
            "content_features": 12,
        }

    def bandit_status(self) -> dict[str, object]:
        status: dict[str, object] = {
            "available": True,
            "auto_sweep_threshold": 50,
            "snapshots_count": len(self.snapshots),
            "state": {
                "generated_at": "2026-01-01T00:00:00+00:00",
                "context_dim": 3,
                "alpha": 0.5,
                "total_selections": 2,
                "arms": {
                    "popular": {
                        "selections": 2,
                        "total_reward": 1.4,
                        "mean_reward": 0.7,
                    },
                    "long_tail": {
                        "selections": 1,
                        "total_reward": 0.4,
                        "mean_reward": 0.4,
                    },
                },
            },
            "policy": {"popular": 0.7, "long_tail": 0.3},
            "journal": {"length": 3, "pending": 1},
            "last_fold": {"offset": 2, "at": "2026-01-01T00:00:00+00:00"},
            "champion_snapshot": self.get_champion_snapshot(),
            "drift_guardrails": {
                "enabled": True,
                "auto_rollback": False,
                "thresholds": {
                    "max_l2_drift": 0.5,
                    "min_cosine_similarity": 0.7,
                },
            },
        }
        if getattr(self, "streaming_queue_enabled", False):
            status["streaming_queue"] = {
                "queue_depth": 5,
                "max_queue_size": 1000,
                "utilization_pct": 0.5,
                "backpressure": "drop_oldest",
                "flushed_count": 20,
                "total_flushed_batches": 2,
                "dropped_count": 0,
                "flush_errors": 0,
            }
        if getattr(self, "maintenance_worker_enabled", False):
            status["maintenance_worker"] = {
                "is_running": True,
                "interval_seconds": 60.0,
                "cycles_count": 4,
                "sweeps_count": 2,
                "records_folded_count": 15,
                "last_sweep_duration_seconds": 0.0125,
                "avg_sweep_duration_seconds": 0.015,
                "min_sweep_duration_seconds": 0.01,
                "max_sweep_duration_seconds": 0.02,
            }
        return status

    def flush_feedback(self, timeout: float | None = 5.0) -> None:
        self.last_flush_called = True

    def streaming_health(self) -> dict[str, Any]:
        queue_enabled = getattr(self, "streaming_queue_enabled", False)
        maint_enabled = getattr(self, "maintenance_worker_enabled", False)
        status_val = "healthy" if (queue_enabled or maint_enabled) else "disabled"
        return {
            "status": status_val,
            "healthy": True,
            "queue_enabled": queue_enabled,
            "maintenance_enabled": maint_enabled,
            "warnings": [],
            "timestamp": "2026-10-08T00:00:00Z",
        }

    def trigger_maintenance_sweep(self) -> dict[str, Any]:
        self.last_trigger_sweep_called = True
        return {"swept": True, "records_folded": 5}

    def tag_champion_snapshot(
        self, snapshot_path: str | Path, snapshot_dir: str | Path | None = None
    ) -> dict[str, Any]:
        self.champion_snapshot_filename = Path(snapshot_path).name
        return {
            "tagged": True,
            "filename": self.champion_snapshot_filename,
            "is_champion": True,
            "label": "champion",
            "total_selections": 10,
        }

    def get_champion_snapshot(
        self, snapshot_dir: str | Path | None = None
    ) -> dict[str, Any] | None:
        if getattr(self, "champion_snapshot_filename", None):
            return {
                "filename": self.champion_snapshot_filename,
                "label": "champion",
                "is_champion": True,
                "created_at": "2026-09-27T00:00:00Z",
                "total_selections": 10,
            }
        return None

    def rollback_bandit_state(
        self,
        snapshot_path: str | Path | None = None,
        target_state_path: str | Path | None = None,
        snapshot_dir: str | Path | None = None,
        *,
        update_active_policy: bool = True,
    ) -> dict[str, Any]:
        self.last_rollback_called = True
        self.last_rollback_target = str(snapshot_path) if snapshot_path else "latest"
        return {
            "rolled_back": True,
            "source_snapshot": self.last_rollback_target,
            "policy_updated": True,
            "policy": {"popular": 0.8, "long_tail": 0.2},
        }

    def evaluate_bandit_drift_safety(
        self,
        reference_path: str | Path | None = None,
        state_path: str | Path | None = None,
        snapshot_dir: str | Path | None = None,
        thresholds: Any = None,
    ) -> dict[str, Any]:
        return {
            "is_safe": True,
            "violations": [],
            "warnings": [],
            "reference_snapshot": str(reference_path or "ref.json"),
            "metrics": {"max_l2_drift": 0.05, "min_cosine_similarity": 0.99},
            "thresholds": {"max_l2_drift": 0.5, "min_cosine_similarity": 0.7},
        }

    def bandit_observability(
        self,
        *,
        include_ope: bool = False,
        ope_policy: Any = None,
        feedback_journal_path: Any = None,
        snapshot_dir: Any = None,
    ) -> dict[str, Any]:
        return {
            "timestamp": "2026-10-08T00:00:00Z",
            "health": self.streaming_health(),
            "streaming_queue": self.bandit_status().get("streaming_queue"),
            "maintenance_worker": self.bandit_status().get("maintenance_worker"),
            "sweep_timings": {
                "total_sweep_duration_seconds": 0.03,
                "avg_sweep_duration_seconds": 0.015,
                "min_sweep_duration_seconds": 0.01,
                "max_sweep_duration_seconds": 0.02,
                "last_sweep_duration_seconds": 0.0125,
            },
            "guardrails": {
                "enabled": True,
                "auto_rollback": False,
                "thresholds": {"max_l2_drift": 0.5},
            },
            "snapshots": {"total_count": len(self.snapshots), "champion": None},
            "off_policy_evaluation": (
                self.evaluate_bandit_off_policy() if include_ope else None
            ),
        }

    def list_bandit_snapshots(self) -> list[dict[str, object]]:
        return list(self.snapshots)

    def create_bandit_snapshot(self, label: str | None = None) -> Path:
        suffix = f"_{label}" if label else ""
        filename = f"bandit_state_20260927T000000Z{suffix}.json"
        path = f"reports/bandit_snapshots/{filename}"
        self.snapshots.append(
            {
                "filename": filename,
                "path": path,
                "timestamp": "20260927T000000Z",
                "label": label,
                "size_bytes": 1024,
            }
        )
        return Path(path)

    def compute_bandit_drift(
        self, reference_path: Path | str | None = None
    ) -> dict[str, object]:
        return {
            "current_state_path": "reports/bandit_state.json",
            "reference_state_path": str(
                reference_path or "reports/bandit_snapshots/ref.json"
            ),
            "has_drift": False,
            "max_l2_drift": 0.05,
            "mean_l2_drift": 0.025,
            "arms": {
                "popular": {
                    "theta_l2_drift": 0.05,
                    "theta_cosine_similarity": 0.99,
                    "selections_growth": 5,
                    "total_reward_diff": 3.5,
                    "mean_reward_diff": 0.1,
                },
                "long_tail": {
                    "theta_l2_drift": 0.0,
                    "theta_cosine_similarity": 1.0,
                    "selections_growth": 0,
                    "total_reward_diff": 0.0,
                    "mean_reward_diff": 0.0,
                },
            },
            "dominant_arm_a": "popular",
            "dominant_arm_b": "popular",
            "dominant_arm_changed": False,
        }

    def sweep_bandit_feedback(self, gamma: float | None = None) -> dict[str, object]:
        self.last_sweep_called = True
        self.last_gamma_passed = gamma
        status = self.bandit_status()
        status["journal"]["pending"] = 0
        return status

    def evaluate_bandit_off_policy(
        self,
        *,
        target_policy: Any = None,
        min_propensity: float = 0.01,
        ridge_lambda: float = 1.0,
    ) -> dict[str, Any]:
        return {
            "target_policy": str(target_policy or "linucb"),
            "summary": {
                "records_evaluated": 15,
                "match_rate": 0.85,
                "effective_sample_size": 12.4,
                "logging_mean_reward": 0.62,
            },
            "metrics": {
                "ips": {
                    "value": 0.72,
                    "standard_error": 0.05,
                    "ci_95": [0.62, 0.82],
                },
                "snips": {"value": 0.69},
                "direct_method": {
                    "value": 0.71,
                    "standard_error": 0.04,
                    "ci_95": [0.63, 0.79],
                },
                "doubly_robust": {
                    "value": 0.73,
                    "standard_error": 0.04,
                    "ci_95": [0.65, 0.81],
                },
            },
        }

    def compare_bandit_policies(
        self,
        *,
        policies: Any = None,
        rounds: int = 20,
    ) -> dict[str, Any]:
        return {
            "config": {"rounds": rounds},
            "policies": {
                "linucb": {
                    "cumulative_reward": 10.0,
                    "mean_reward": 0.5,
                    "regret": 2.0,
                },
                "thompson_sampling": {
                    "cumulative_reward": 12.0,
                    "mean_reward": 0.6,
                    "regret": 1.0,
                },
                "epsilon_greedy": {
                    "cumulative_reward": 9.5,
                    "mean_reward": 0.475,
                    "regret": 2.5,
                },
            },
            "summary": {
                "champion": "thompson_sampling",
                "leaderboard": [
                    {
                        "name": "thompson_sampling",
                        "mean_reward": 0.6,
                        "win_rate": 0.55,
                    },
                    {"name": "linucb", "mean_reward": 0.5, "win_rate": 0.30},
                    {
                        "name": "epsilon_greedy",
                        "mean_reward": 0.475,
                        "win_rate": 0.15,
                    },
                ],
            },
        }

    def derive_cold_start_policy_from_state(
        self,
        *,
        temperature: float = 1.0,
        temperature_decay: float = 0.0,
        min_temperature: float = 0.05,
        persist_path: Any = None,
        update_active_policy: bool = True,
    ) -> dict[str, float]:
        return {"popular": 0.65, "long_tail": 0.35}

    def search_spans(
        self,
        trace_id: str | None = None,
        name: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[Any]:
        return self.tracer.get_spans(
            trace_id=trace_id, name=name, status=status, limit=limit
        )

    def get_trace(self, trace_id: str) -> list[Any]:
        return self.tracer.get_trace(trace_id)

    def correlate_alert_traces(
        self,
        alert_name: str,
        timestamp: float | None = None,
        window_seconds: float = 300.0,
        incident_id: str | None = None,
    ) -> Any:
        return self.trace_correlator.correlate(
            alert_name=alert_name,
            timestamp=timestamp,
            window_seconds=window_seconds,
            incident_id=incident_id,
        )

    def get_rate_limit_stats(self) -> dict[str, Any]:
        return self.rate_limiter.get_stats()

    def get_canary_status(self) -> dict[str, Any]:
        return self.canary_router.get_status()

    def get_feature_drift_status(self) -> dict[str, Any]:
        return self.drift_monitor.get_status()

    def get_replication_status(self) -> dict[str, Any]:
        return self.replicator.get_status()

    def get_explainability_status(self) -> dict[str, Any]:
        return self.explainability_engine.get_status()

    def explain_recommendation_graph(
        self,
        user_id: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        sample_recs = [
            {
                "artist_id": "artist_1",
                "artist_name": "A",
                "score": 0.95,
                "genres": "pop",
                "mood_tags": "bright",
            }
        ][:top_k]
        return self.explainability_engine.build_explanation_graph(user_id, sample_recs)

    def get_privacy_status(self) -> dict[str, Any]:
        return self.privacy_manager.get_status()

    def get_postmortem_status(self) -> dict[str, Any]:
        return self.postmortem_engine.get_status()

    def get_cold_start_transfer_status(self) -> dict[str, Any]:
        return self.transfer_engine.get_status()

    def get_mood_trajectory_status(self) -> dict[str, Any]:
        return self.trajectory_engine.get_status()

    def get_cost_attribution_status(self) -> dict[str, Any]:
        return self.cost_engine.get_status()

    def get_model_card_status(self) -> dict[str, Any]:
        return self.model_card_engine.get_status()

    def get_vector_index_status(self) -> dict[str, Any]:
        return self.vector_index.get_status()

    def get_chaos_status(self) -> dict[str, Any]:
        return self.chaos_controller.get_status()

    def get_graph_community_status(self) -> dict[str, Any]:
        return self.graph_engine.get_status()

    def browse_artists(
        self,
        *,
        query: str | None = None,
        limit: int = 100,
    ) -> dict[str, object]:
        artists = []
        for metadata in self.artifact.content_artifacts.metadata.to_dict("records"):
            artist_id = metadata["artist_id"]
            artist = {
                **metadata,
                "genres": metadata["genres"].split(";"),
                "mood_tags": metadata["mood_tags"].split(";"),
                **self.artifact.artist_stats[artist_id],
            }
            if (
                query
                and query.casefold()
                not in " ".join(str(value) for value in artist.values()).casefold()
            ):
                continue
            artists.append(artist)
        page = artists[:limit]
        return {
            "total": len(artists),
            "has_more": len(page) < len(artists),
            "artists": page,
        }

    def recommend_user(self, **_: Any) -> dict[str, object]:
        return self._recommendation_response("hybrid_personalized")

    def recommend_profile(self, **_: Any) -> dict[str, object]:
        return self._recommendation_response("content_profile")

    def recommend_session(self, **_: Any) -> dict[str, object]:
        return self._recommendation_response("session_hybrid")

    def similar_artists(self, **_: Any) -> dict[str, object]:
        response = self._recommendation_response("hybrid_similarity")
        response["similar_artists"] = response.pop("recommendations")
        return response

    def recommend_tracks(self, **kwargs: Any) -> dict[str, object]:
        return {
            "strategy": "track_ltr" if kwargs.get("ltr") else "track_similarity",
            "recommendations": [
                {
                    "track_id": "track_1",
                    "track_name": "Hit",
                    "artist_name": "Test Artist",
                    "score": 0.95,
                }
            ],
        }

    def similar_tracks(self, **_: Any) -> dict[str, object]:
        return {
            "strategy": "track_similarity",
            "similar_tracks": [
                {
                    "track_id": "track_2",
                    "track_name": "Hit 2",
                    "artist_name": "Test Artist",
                    "score": 0.9,
                }
            ],
        }

    def browse_tracks(
        self,
        *,
        query: str | None = None,
        limit: int = 100,
    ) -> dict[str, object]:
        tracks = [
            {
                "track_id": "track_1",
                "track_name": "Hit",
                "artist_id": "artist_1",
                "artist_name": "Test Artist",
                "total_plays": 30,
                "popularity_rank": 1,
            },
            {
                "track_id": "track_2",
                "track_name": "Hit 2",
                "artist_id": "artist_1",
                "artist_name": "Test Artist",
                "total_plays": 20,
                "popularity_rank": 2,
            },
        ]
        if query:
            tracks = [
                track
                for track in tracks
                if query.casefold()
                in " ".join(str(value) for value in track.values()).casefold()
            ]
        page = tracks[:limit]
        return {
            "total": len(tracks),
            "has_more": len(page) < len(tracks),
            "tracks": page,
        }

    @staticmethod
    def _recommendation_response(strategy: str) -> dict[str, object]:
        return {
            "strategy": strategy,
            "recommendations": [
                {
                    "artist_id": "artist_2",
                    "artist_name": "B",
                    "score": 0.81234,
                    "popularity_rank": 2,
                    "reasons": ["Shares pop", "Matches bright"],
                }
            ],
        }

    def alert_states(self) -> list[dict[str, Any]]:
        return getattr(
            self,
            "_fake_alert_states",
            [
                {
                    "alert": "ServiceDown",
                    "status": "inactive",
                    "severity": "critical",
                    "summary": "Recommender service is unavailable.",
                },
                {
                    "alert": "StreamingHealthDegraded",
                    "status": "inactive",
                    "severity": "warning",
                    "summary": "Streaming feedback pipeline health is degraded.",
                },
            ],
        )

    def get_alert_history(
        self,
        *,
        limit: int = 50,
        channel: str | None = None,
        status: str | None = None,
        severity: str | None = None,
    ) -> list[dict[str, Any]]:
        return getattr(self, "_fake_alert_history", [])

    def get_alert_storage_stats(self) -> dict[str, Any]:
        return getattr(
            self,
            "_fake_storage_stats",
            {"dlq_count": 0, "spillover_count": 0, "storage_dir": None},
        )

    def get_alert_throttling_stats(self) -> dict[str, Any]:
        return getattr(
            self,
            "_fake_throttling_stats",
            {
                "total_evaluated": 0,
                "allowed_count": 0,
                "suppressed_duplicate_count": 0,
                "rate_limited_count": 0,
                "repeat_suppressed_count": 0,
            },
        )

    def get_remediation_history(self, **kwargs: Any) -> list[dict[str, Any]]:
        return getattr(
            self,
            "_fake_remediation_history",
            [],
        )

    def get_circuit_breaker_stats(self) -> dict[str, Any]:
        return getattr(
            self,
            "_fake_circuit_breaker_stats",
            {},
        )

    def get_silence_rules(self, active_only: bool = False) -> list[dict[str, Any]]:
        return getattr(self, "_fake_silence_rules", [])

    def get_maintenance_windows(
        self, active_only: bool = False
    ) -> list[dict[str, Any]]:
        return getattr(self, "_fake_maintenance_windows", [])

    def get_incident_analytics(self, **kwargs: Any) -> dict[str, Any]:
        return getattr(
            self,
            "_fake_incident_analytics",
            {
                "total_incidents": 0,
                "active_incidents": 0,
                "resolved_incidents": 0,
                "overall_mttd_seconds": 0.0,
                "overall_mttr_seconds": 0.0,
                "overall_slo_compliance_pct": 100.0,
            },
        )

    def correlate_alert_history(self, **kwargs: Any) -> Any:
        from music_recommender.alerting import AlertCorrelationReport

        return getattr(
            self,
            "_fake_correlation_report",
            AlertCorrelationReport(
                root_causes=[],
                symptoms=[],
                unlinked_alerts=[],
                causal_chains=[],
                total_active_alerts=0,
                summary="No active firing alerts to correlate.",
            ),
        )


def dashboard_script(service) -> None:
    from music_recommender.dashboard import render_dashboard

    render_dashboard(service)


def ablation_summary_script(summary) -> None:
    from music_recommender.dashboard import _render_ablation_summary_body

    _render_ablation_summary_body(summary)


class MessageFakeService(FakeDashboardService):
    def recommend_user(self, **_: Any) -> dict[str, object]:
        response = self._recommendation_response("popular_fallback")
        response["message"] = "Unknown listener, returning popular artists."
        return response


class MoreTracksCatalogService(FakeDashboardService):
    def browse_tracks(
        self,
        *,
        query: str | None = None,
        limit: int = 100,
    ) -> dict[str, object]:
        return {"total": 5, "has_more": True, "tracks": []}


def test_dashboard_tracks_catalog_caption_reports_truncated_results() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(MoreTracksCatalogService(),),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        caption.value.startswith("Showing the first 0 of 5") for caption in app.caption
    )


class EmptyFakeService(FakeDashboardService):
    def recommend_user(self, **_: Any) -> dict[str, object]:
        return {"strategy": "hybrid_personalized", "recommendations": []}


class MoreCatalogService(FakeDashboardService):
    def browse_artists(
        self,
        *,
        query: str | None = None,
        limit: int = 100,
    ) -> dict[str, object]:
        del query, limit
        artist = self.artifact.content_artifacts.metadata.to_dict("records")[0]
        artist["genres"] = artist["genres"].split(";")
        artist["mood_tags"] = artist["mood_tags"].split(";")
        return {
            "total": 5,
            "has_more": True,
            "artists": [artist],
        }


class RaisingFakeService(FakeDashboardService):
    def recommend_user(self, **_: Any) -> dict[str, object]:
        raise ValueError("No artists match those controls.")


def test_split_metadata_terms_normalizes_and_sorts_values() -> None:
    values = ["pop; dance", ["bright", "pop"], None, "dance;rock"]

    assert split_metadata_terms(values) == ["bright", "dance", "pop", "rock"]


def test_recommendation_frame_supports_similarity_responses() -> None:
    frame = recommendation_frame(
        {
            "similar_artists": [
                {
                    "artist_id": "artist_2",
                    "artist_name": "B",
                    "score": 0.81234,
                    "popularity_rank": 2,
                    "reasons": ["Shares pop", "Matches bright"],
                }
            ]
        }
    )

    assert frame.loc[0, "Rank"] == 1
    assert frame.loc[0, "Artist"] == "B"
    assert frame.loc[0, "Score"] == 0.8123
    assert frame.loc[0, "Score components"] == ""


def test_recommendation_frame_renders_hybrid_score_components() -> None:
    frame = recommendation_frame(
        {
            "recommendations": [
                {
                    "track_id": "track_1",
                    "track_name": "Song A",
                    "artist_name": "Artist A",
                    "score": 0.75,
                    "score_components": {
                        "content_score": 0.6,
                        "collaborative_score": 0.9,
                        "hybrid_score": 0.75,
                    },
                    "reasons": ["Because you listened to Song B"],
                }
            ]
        }
    )

    assert frame.loc[0, "Score components"] == "content 0.600 · collab 0.900"
    assert frame.loc[0, "Why"] == "Because you listened to Song B"


def test_catalog_frame_uses_service_search_and_formats_metadata() -> None:
    frame = catalog_frame(FakeDashboardService())
    filtered_frame = catalog_frame(FakeDashboardService(), query="canada")

    assert frame["artist_id"].tolist() == ["artist_1", "artist_2", "artist_3"]
    assert frame["total_plays"].tolist() == [30, 20, 10]
    assert frame.loc[1, "genres"] == "pop; dance"
    assert filtered_frame["artist_id"].tolist() == ["artist_1"]
    assert filtered_frame.attrs["total"] == 1


def test_dashboard_renders_all_product_workflows() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(FakeDashboardService(),),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert app.title[0].value == "Music Recommender Studio"
    assert [tab.label for tab in app.tabs] == [
        "For You",
        "Taste Profile",
        "Session Mix",
        "Similar Artists",
        "Tracks",
        "Catalog",
        "Ablation Summary",
        "Cold-Start Bandit",
        "Distributed Traces",
        "Rate Limits & Quotas",
        "Shadow & Canary",
        "Feature Drift",
        "Multi-Region & Edge",
        "Explainability & Controls",
        "Privacy & DP Budgets",
        "Postmortems & SLA",
        "Cold-Start Onboarding",
        "Mood Trajectory",
        "Cost & Capacity",
        "Model Card & Fairness",
        "Vector Index & ANN",
        "Chaos & Rollback",
        "Graph & Playlists",
    ]
    assert [metric.label for metric in app.metric] == [
        "Listeners",
        "Artists",
        "Interactions",
        "Content features",
        "Arms",
        "Context dim",
        "Alpha",
        "Total selections",
        "Allowed Requests",
        "Rejected Requests",
        "Active Tenants",
        "Blocked Tenants",
        "Deployment Mode",
        "Canary Weight",
        "Champion Requests",
        "Canary Requests",
        "Monitored Features",
        "Max PSI",
        "Embedding Age (h)",
        "Retrain Triggers",
        "Regions Total",
        "Healthy Regions",
        "Synced Edge Caches",
        "Failover Events",
        "Preference Profiles",
        "Graphs Generated",
        "Counterfactuals",
        "Consent Records",
        "Tracked Budgets",
        "Total Epsilon Spent",
        "Federated Rounds",
        "Postmortems Generated",
        "Runbooks Registered",
        "SLA Availability",
        "Error Budget Rem",
        "Catalog Anchors",
        "Onboarded Artists",
        "Active Onboarded",
        "Mean Confidence",
        "Active Sessions",
        "Playlists Sequenced",
        "Mean Smoothness",
        "Mean Arc Adherence",
        "Tracked Tenants",
        "Total Cost (USD)",
        "Over-Budget Tenants",
        "Total Requests",
        "Fairness Audits",
        "Model Cards",
        "Latest Exposure Gini",
        "Compliance Status",
        "Indexed Items",
        "ANN Queries",
        "Latest Recall@K",
        "LSH Buckets",
        "Active Fault Rules",
        "Fault Injections",
        "Rollback Playbooks",
        "Rollbacks Executed",
        "Users Tracked",
        "Graph Edges",
        "Communities",
        "Collab Playlists",
    ]


def test_dashboard_personalized_form_displays_results() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(FakeDashboardService(),),
        default_timeout=10,
    ).run()

    app.button[0].click().run()

    assert not app.exception
    assert any(
        caption.value == "Strategy: Hybrid Personalized" for caption in app.caption
    )
    assert any("Rank" in dataframe.value.columns for dataframe in app.dataframe)


class LtrDashboardService(FakeDashboardService):
    def __init__(self) -> None:
        super().__init__()
        self.artifact.ltr_model = object()

    def recommend_user_ltr(self, **_: Any) -> dict[str, object]:
        return {
            "strategy": "ltr_ranked",
            "recommendations": [
                {
                    "artist_id": "artist_2",
                    "artist_name": "B",
                    "score": 0.9,
                }
            ],
        }


def test_dashboard_personalized_form_uses_ltr_when_enabled() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(LtrDashboardService(),),
        default_timeout=10,
    ).run()

    app.checkbox[2].check().run()
    app.button[0].click().run()

    assert not app.exception
    assert any(caption.value == "Strategy: Ltr Ranked" for caption in app.caption)


def test_dashboard_bandit_tab_renders_lifecycle_and_folds() -> None:
    service = FakeDashboardService()
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        caption.value.startswith("Served feedback is recorded")
        for caption in app.caption
    )
    assert any(metric.label == "Total selections" for metric in app.metric)
    assert any("Context features (3)" in caption.value for caption in app.caption)
    rendered = [
        *[caption.value for caption in app.caption],
        *[markdown.value for markdown in app.markdown],
    ]
    assert any("Journal" in text and "3" in text for text in rendered)

    fold_button = next(
        button for button in app.button if button.label == "Fold pending feedback"
    )
    fold_button.click().run()

    assert service.last_sweep_called is True
    assert any(
        "Online auto-sweep threshold: **50**" in caption.value
        for caption in app.caption
    )
    assert any(info.value.startswith("No snapshots found") for info in app.info)


class SubsetFeatureStateService(FakeDashboardService):
    def bandit_status(self) -> dict[str, object]:
        status = super().bandit_status()
        status["state"]["context_features"] = ["log_plays", "mean_popularity_rank"]
        return status


def test_dashboard_bandit_tab_shows_recorded_feature_subset() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(SubsetFeatureStateService(),),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Context features (2)" in caption.value for caption in app.caption)


class NoBanditService(FakeDashboardService):
    def bandit_status(self) -> dict[str, object]:
        return {
            "available": False,
            "state": None,
            "policy": None,
            "journal": {"length": 0, "pending": 0},
            "last_fold": None,
        }


def test_dashboard_bandit_tab_handles_missing_state() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(NoBanditService(),),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(info.value.startswith("No bandit state yet") for info in app.info)


def test_dashboard_bandit_tab_surfaces_fold_errors() -> None:
    class FailingSweepService(FakeDashboardService):
        def sweep_bandit_feedback(
            self, gamma: float | None = None
        ) -> dict[str, object]:
            raise ValueError("Failed to parse bandit state")

    app = AppTest.from_function(
        dashboard_script,
        args=(FailingSweepService(),),
        default_timeout=10,
    ).run()
    fold_button = next(
        button for button in app.button if button.label == "Fold pending feedback"
    )
    fold_button.click().run()

    assert not app.exception
    assert any(error.value.startswith("Fold failed:") for error in app.error)


def test_dashboard_bandit_tab_creates_snapshot() -> None:
    service = FakeDashboardService()
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    snap_button = next(
        button for button in app.button if button.label == "Create Snapshot"
    )
    snap_button.click().run()

    assert not app.exception
    assert len(service.snapshots) == 1
    assert any("Created snapshot" in success.value for success in app.success)


def test_dashboard_bandit_tab_displays_snapshots_and_drift() -> None:
    service = FakeDashboardService()
    snap_filename = "bandit_state_20260927T000000Z_baseline.json"
    service.snapshots.append(
        {
            "filename": snap_filename,
            "path": f"reports/bandit_snapshots/{snap_filename}",
            "timestamp": "20260927T000000Z",
            "label": "baseline",
            "size_bytes": 1024,
        }
    )
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Persisted snapshots (1)" in caption.value for caption in app.caption)
    assert any(metric.label == "Dominant Arm (Current)" for metric in app.metric)
    assert any(metric.label == "Max L2 Drift" for metric in app.metric)


def test_dashboard_bandit_tab_surfaces_snapshot_errors() -> None:
    class FailingSnapshotService(FakeDashboardService):
        def create_bandit_snapshot(self, label: str | None = None) -> Path:
            raise ValueError("Corrupt bandit state")

    app = AppTest.from_function(
        dashboard_script,
        args=(FailingSnapshotService(),),
        default_timeout=10,
    ).run()
    snap_button = next(
        button for button in app.button if button.label == "Create Snapshot"
    )
    snap_button.click().run()

    assert not app.exception
    assert any(
        error.value.startswith("Snapshot creation failed:") for error in app.error
    )


def test_dashboard_bandit_tab_derivation_ope_and_benchmark() -> None:
    service = FakeDashboardService()
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception

    # 1. Derive policy
    derive_button = next(
        button for button in app.button if button.label == "Derive Policy"
    )
    derive_button.click().run()
    assert not app.exception
    assert any(
        "Derived cold-start serving weights successfully." in s.value
        for s in app.success
    )

    # 2. Run OPE
    ope_button = next(
        button for button in app.button if button.label == "Run Off-Policy Evaluation"
    )
    ope_button.click().run()
    assert not app.exception
    assert any(metric.label == "Records Evaluated" for metric in app.metric)
    assert any(metric.label == "Match Rate" for metric in app.metric)

    # 3. Run Benchmark
    bench_button = next(
        button for button in app.button if button.label == "Run Policy Benchmark"
    )
    bench_button.click().run()
    assert not app.exception
    assert any("Benchmark completed! Champion:" in s.value for s in app.success)


def test_ablation_ranking_rows_shapes_summary_data() -> None:
    summary = {
        "reports_loaded": 2,
        "ranking": [
            {"knob": "diversity", "mean_impact": 0.12345},
            {"knob": "popularity_penalty", "mean_impact": -0.05},
        ],
        "knobs": {
            "diversity": {"std_impact": 0.02, "count": 2},
            "popularity_penalty": {},
        },
    }

    frame = _ablation_ranking_rows(summary)

    assert frame.loc[0, "Knob"] == "diversity"
    assert frame.loc[0, "Mean Impact"] == 0.1235
    assert frame.loc[0, "Std Impact"] == 0.02
    assert frame.loc[0, "Runs"] == 2
    assert frame.loc[1, "Std Impact"] == 0.0
    assert frame.loc[1, "Runs"] == 0


def test_ablation_ranking_rows_returns_empty_frame_for_no_data() -> None:
    frame = _ablation_ranking_rows({"ranking": [], "knobs": {}})

    assert frame.empty


def test_ablation_summary_body_renders_ranking_table() -> None:
    summary = {
        "reports_loaded": 2,
        "ranking": [{"knob": "diversity", "mean_impact": 0.12345}],
        "knobs": {"diversity": {"std_impact": 0.02, "count": 2}},
    }
    app = AppTest.from_function(
        ablation_summary_script,
        args=(summary,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert app.subheader[0].value == "Knob Importance by Mean Total Impact"
    assert app.dataframe[0].value.loc[0, "Knob"] == "diversity"
    assert any(
        "Aggregated from 2 ablation report(s)" in caption.value
        for caption in app.caption
    )


def test_ablation_summary_body_reports_empty_ranking() -> None:
    app = AppTest.from_function(
        ablation_summary_script,
        args=({"ranking": [], "knobs": {}, "reports_loaded": 0},),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        info.value == "No knob importance data in the summary." for info in app.info
    )


def test_dashboard_entrypoint_explains_missing_artifact(
    monkeypatch,
    tmp_path: Path,
) -> None:
    missing_artifact = tmp_path / "missing.joblib"
    monkeypatch.setenv(DASHBOARD_ARTIFACT_ENV_VAR, str(missing_artifact))
    load_dashboard_service.clear()
    entrypoint = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    app = AppTest.from_file(entrypoint, default_timeout=10).run()

    assert not app.exception
    assert app.error
    assert (
        app.error[0].value == "Recommender artifact not found. Train the model first."
    )
    assert app.code[0].value.endswith("train --no-use-gpu")


def test_dashboard_artifact_path_accepts_environment_override(
    monkeypatch,
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "custom.joblib"
    monkeypatch.setenv(DASHBOARD_ARTIFACT_ENV_VAR, str(artifact_path))

    assert resolve_dashboard_artifact_path() == artifact_path.resolve()


def test_dashboard_artifact_path_defaults_to_bundle_path(
    monkeypatch,
) -> None:
    from music_recommender.config import ARTIFACT_BUNDLE_PATH

    monkeypatch.delenv(DASHBOARD_ARTIFACT_ENV_VAR, raising=False)

    assert resolve_dashboard_artifact_path() == ARTIFACT_BUNDLE_PATH


def test_dashboard_profile_tab_submits_preferences() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(FakeDashboardService(),),
        default_timeout=10,
    ).run()

    app.button[1].click().run()

    assert not app.exception
    assert any(caption.value == "Strategy: Content Profile" for caption in app.caption)


def test_dashboard_session_tab_submits_mix() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(FakeDashboardService(),),
        default_timeout=10,
    ).run()

    app.button[2].click().run()

    assert not app.exception
    assert any(caption.value == "Strategy: Session Hybrid" for caption in app.caption)


def test_dashboard_similarity_tab_submits() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(FakeDashboardService(),),
        default_timeout=10,
    ).run()

    app.button[3].click().run()

    assert not app.exception
    assert any(
        caption.value == "Strategy: Hybrid Similarity" for caption in app.caption
    )


def test_dashboard_tracks_tab_recommends_tracks() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(FakeDashboardService(),),
        default_timeout=10,
    ).run()

    app.button[4].click().run()

    assert not app.exception
    assert any(caption.value == "Strategy: Track Similarity" for caption in app.caption)


def test_dashboard_tracks_tab_supports_ltr() -> None:
    service = FakeDashboardService()
    service.artifact.track_ltr_model = "mock_track_ltr"
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    ltr_box = next((cb for cb in app.checkbox if cb.key == "tracks_use_ltr"), None)
    assert ltr_box is not None
    assert not ltr_box.disabled
    ltr_box.check().run()
    app.button[4].click().run()

    assert not app.exception
    assert any(caption.value == "Strategy: Track Ltr" for caption in app.caption)


def test_dashboard_tracks_tab_finds_similar_tracks() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(FakeDashboardService(),),
        default_timeout=10,
    ).run()

    app.button[5].click().run()

    assert not app.exception
    assert any(caption.value == "Strategy: Track Similarity" for caption in app.caption)


def test_dashboard_tracks_tab_search_filters_tracks() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(FakeDashboardService(),),
        default_timeout=10,
    ).run()

    app.text_input[0].set_value("track_1").run()

    assert not app.exception
    assert any(
        caption.value == "Showing 1 matching track(s)." for caption in app.caption
    )


def test_dashboard_tracks_tab_search_warns_without_matches() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(FakeDashboardService(),),
        default_timeout=10,
    ).run()

    app.text_input[0].set_value("zzz-no-such-track").run()

    assert not app.exception
    assert any(
        warning.value == "No tracks match the current search."
        for warning in app.warning
    )


def test_track_catalog_frame_uses_service_search() -> None:
    frame = track_catalog_frame(FakeDashboardService())
    filtered_frame = track_catalog_frame(FakeDashboardService(), query="hit 2")

    assert frame["track_id"].tolist() == ["track_1", "track_2"]
    assert frame["total_plays"].tolist() == [30, 20]
    assert filtered_frame["track_id"].tolist() == ["track_2"]
    assert filtered_frame.attrs["total"] == 1


def test_dashboard_tracks_tab_renders_catalog_caption() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(FakeDashboardService(),),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(caption.value == "Showing 2 matching tracks." for caption in app.caption)


def test_recommendation_frame_supports_track_responses() -> None:
    frame = recommendation_frame(
        {
            "similar_tracks": [
                {
                    "track_id": "track_2",
                    "track_name": "Hit 2",
                    "artist_name": "Test Artist",
                    "score": 0.9,
                }
            ]
        }
    )

    assert frame.loc[0, "Artist"] == "Hit 2 by Test Artist"
    assert frame.loc[0, "Artist ID"] == "track_2"


def test_dashboard_renders_fallback_message_in_results() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(MessageFakeService(),),
        default_timeout=10,
    ).run()

    app.button[0].click().run()

    assert not app.exception
    assert any(caption.value == "Strategy: Popular Fallback" for caption in app.caption)
    assert any(info.value.startswith("Unknown listener") for info in app.info)


def test_dashboard_warns_when_no_recommendations_match() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(EmptyFakeService(),),
        default_timeout=10,
    ).run()

    app.button[0].click().run()

    assert not app.exception
    assert any(
        warning.value == "No recommendations matched the selected controls."
        for warning in app.warning
    )


def test_dashboard_surfaces_service_errors_in_results() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(RaisingFakeService(),),
        default_timeout=10,
    ).run()

    app.button[0].click().run()

    assert not app.exception
    assert any(error.value == "No artists match those controls." for error in app.error)


def test_dashboard_catalog_caption_reports_truncated_results() -> None:
    app = AppTest.from_function(
        dashboard_script,
        args=(MoreCatalogService(),),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        caption.value.startswith("Showing the first 1 of 5") for caption in app.caption
    )


def test_dashboard_entrypoint_renders_with_valid_artifact(
    monkeypatch,
    tmp_path: Path,
) -> None:
    from music_recommender.artifacts import (
        build_recommender_artifact,
        save_artifact,
    )
    from music_recommender.content import build_content_artifacts
    from music_recommender.model import train_als_model
    from music_recommender.preprocessing import (
        build_user_item_matrix,
        create_id_mappings,
    )

    df = pd.DataFrame(
        {
            "user_id": ["user_1", "user_1", "user_2"],
            "artist_id": ["artist_1", "artist_2", "artist_2"],
            "artist_name": ["A", "B", "B"],
            "play_count": [10, 5, 7],
        }
    )
    mappings = create_id_mappings(df)
    matrix = build_user_item_matrix(
        df,
        mappings["user_id_to_index"],
        mappings["artist_id_to_index"],
    )
    model = train_als_model(matrix, 4, 0.01, 1, 10.0, use_gpu=False)
    content = build_content_artifacts(
        pd.DataFrame(
            {
                "artist_id": ["artist_1", "artist_2"],
                "artist_name": ["A", "B"],
                "genres": ["pop", "rock"],
                "mood_tags": ["bright", "raw"],
                "country": ["Canada", "Canada"],
                "era": ["2020s", "2020s"],
            }
        ),
        ["artist_1", "artist_2"],
    )
    artifact = build_recommender_artifact(
        model=model,
        mappings=mappings,
        user_item_matrix=matrix,
        filtered_df=df,
        content_artifacts=content,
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
        ranking_config={
            "include_listened": False,
            "popularity_penalty": 0.0,
            "diversity": 0.0,
        },
    )
    artifact_path = tmp_path / "artifact.joblib"
    save_artifact(artifact, artifact_path)
    monkeypatch.setenv(DASHBOARD_ARTIFACT_ENV_VAR, str(artifact_path))
    load_dashboard_service.clear()
    entrypoint = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    app = AppTest.from_file(entrypoint, default_timeout=10).run()

    assert not app.exception
    assert app.title[0].value == "Music Recommender Studio"
    assert [tab.label for tab in app.tabs] == [
        "For You",
        "Taste Profile",
        "Session Mix",
        "Similar Artists",
        "Tracks",
        "Catalog",
        "Ablation Summary",
        "Cold-Start Bandit",
        "Distributed Traces",
        "Rate Limits & Quotas",
        "Shadow & Canary",
        "Feature Drift",
        "Multi-Region & Edge",
        "Explainability & Controls",
        "Privacy & DP Budgets",
        "Postmortems & SLA",
        "Cold-Start Onboarding",
        "Mood Trajectory",
        "Cost & Capacity",
        "Model Card & Fairness",
        "Vector Index & ANN",
        "Chaos & Rollback",
        "Graph & Playlists",
    ]


def test_dashboard_bandit_tab_streaming_queue_metrics_and_flush() -> None:
    service = FakeDashboardService()
    service.streaming_queue_enabled = True
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Streaming Feedback Ingestion Queue" in m.value for m in app.markdown)
    assert any(metric.label == "Queue Depth" for metric in app.metric)
    assert any(metric.label == "Utilization" for metric in app.metric)
    assert any(metric.label == "Backpressure" for metric in app.metric)
    assert any(metric.label == "Flushed Batches" for metric in app.metric)

    flush_button = next(
        button for button in app.button if button.label == "Flush Feedback Queue"
    )
    flush_button.click().run()

    assert not app.exception
    assert service.last_flush_called is True
    assert any(
        "Streaming feedback queue flushed successfully." in s.value for s in app.success
    )


def test_dashboard_bandit_tab_maintenance_daemon_and_sweep() -> None:
    service = FakeDashboardService()
    service.maintenance_worker_enabled = True
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Asynchronous Maintenance Daemon" in m.value for m in app.markdown)
    assert any(
        caption.value.startswith("Maintenance daemon: **running**")
        for caption in app.caption
    )
    assert any(
        "4 cycle(s), 2 sweep(s) folding 15 record(s), 0 error(s)." in caption.value
        for caption in app.caption
    )
    assert any(metric.label == "Daemon Status" for metric in app.metric)
    assert any(metric.label == "Sweep Interval" for metric in app.metric)
    assert any(metric.label == "Cycles Executed" for metric in app.metric)
    assert any(metric.label == "Sweeps / Folded" for metric in app.metric)
    assert any(metric.label == "Last Sweep" for metric in app.metric)
    assert any(metric.label == "Avg Sweep" for metric in app.metric)

    trigger_button = next(
        button for button in app.button if button.label == "Trigger Maintenance Sweep"
    )
    trigger_button.click().run()

    assert not app.exception
    assert service.last_trigger_sweep_called is True
    assert any(
        "Maintenance sweep triggered:" in s.value and "record(s) folded." in s.value
        for s in app.success
    )


def test_dashboard_bandit_tab_champion_tagging_and_rollback() -> None:
    service = FakeDashboardService()
    snap_filename = "bandit_state_20260927T000000Z_baseline.json"
    service.snapshots.append(
        {
            "filename": snap_filename,
            "path": f"reports/bandit_snapshots/{snap_filename}",
            "timestamp": "20260927T000000Z",
            "label": "baseline",
            "size_bytes": 1024,
        }
    )
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Champion Snapshot Management & State Rollback" in m.value for m in app.markdown
    )

    tag_button = next(
        button for button in app.button if button.label == "Tag as Champion"
    )
    tag_button.click().run()

    assert not app.exception
    assert service.champion_snapshot_filename == snap_filename
    assert any(
        f"Snapshot `{snap_filename}` tagged as champion." in s.value
        for s in app.success
    )

    rollback_button = next(
        button for button in app.button if button.label == "Roll Back State"
    )
    rollback_button.click().run()

    assert not app.exception
    assert service.last_rollback_called is True
    assert any(
        f"Rolled back active state to `{snap_filename}`." in s.value
        for s in app.success
    )


def test_dashboard_bandit_tab_drift_safety_evaluation_pass_and_breach() -> None:
    service = FakeDashboardService()
    snap_filename = "bandit_state_20260927T000000Z_baseline.json"
    service.snapshots.append(
        {
            "filename": snap_filename,
            "path": f"reports/bandit_snapshots/{snap_filename}",
            "timestamp": "20260927T000000Z",
            "label": "baseline",
            "size_bytes": 1024,
        }
    )
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    verify_button = next(
        button for button in app.button if button.label == "Verify Drift Safety"
    )
    verify_button.click().run()

    assert not app.exception
    assert any("Drift Safety Check: **PASSED**" in s.value for s in app.success)

    class BreachSafetyService(FakeDashboardService):
        def evaluate_bandit_drift_safety(
            self,
            reference_path: str | Path | None = None,
            state_path: str | Path | None = None,
            snapshot_dir: str | Path | None = None,
            thresholds: Any = None,
        ) -> dict[str, Any]:
            return {
                "is_safe": False,
                "violations": ["L2 drift 0.85 exceeds threshold 0.50"],
                "warnings": [],
                "reference_snapshot": str(reference_path or "ref.json"),
                "metrics": {"max_l2_drift": 0.85},
                "thresholds": {"max_l2_drift": 0.50},
            }

    breach_service = BreachSafetyService()
    breach_service.snapshots.append(
        {
            "filename": snap_filename,
            "path": f"reports/bandit_snapshots/{snap_filename}",
            "timestamp": "20260927T000000Z",
            "label": "baseline",
            "size_bytes": 1024,
        }
    )
    breach_app = AppTest.from_function(
        dashboard_script,
        args=(breach_service,),
        default_timeout=10,
    ).run()

    verify_button_breach = next(
        button for button in breach_app.button if button.label == "Verify Drift Safety"
    )
    verify_button_breach.click().run()

    assert not breach_app.exception
    assert any(
        "Drift Safety Check: **BREACH DETECTED**" in err.value
        for err in breach_app.error
    )
    assert any(
        "Violation: L2 drift 0.85 exceeds threshold 0.50" in w.value
        for w in breach_app.warning
    )


def test_dashboard_bandit_tab_streaming_health_banners() -> None:
    service_healthy = FakeDashboardService()
    service_healthy.streaming_queue_enabled = True
    app_healthy = AppTest.from_function(
        dashboard_script,
        args=(service_healthy,),
        default_timeout=10,
    ).run()

    assert not app_healthy.exception
    assert any(
        "Streaming & Maintenance Health: **HEALTHY**" in s.value
        for s in app_healthy.success
    )

    class DegradedHealthService(FakeDashboardService):
        def streaming_health(self) -> dict[str, Any]:
            return {
                "status": "degraded",
                "healthy": True,
                "queue_enabled": True,
                "maintenance_enabled": True,
                "warnings": ["Queue utilization exceeds 80%."],
                "timestamp": "2026-10-08T00:00:00Z",
            }

    app_degraded = AppTest.from_function(
        dashboard_script,
        args=(DegradedHealthService(),),
        default_timeout=10,
    ).run()

    assert not app_degraded.exception
    assert any(
        "Streaming & Maintenance Health: **DEGRADED**" in w.value
        for w in app_degraded.warning
    )
    assert any(
        "Queue utilization exceeds 80%." in w.value for w in app_degraded.warning
    )

    class UnhealthyHealthService(FakeDashboardService):
        def streaming_health(self) -> dict[str, Any]:
            return {
                "status": "unhealthy",
                "healthy": False,
                "queue_enabled": True,
                "maintenance_enabled": False,
                "warnings": ["Worker daemon stopped unexpectedly."],
                "timestamp": "2026-10-08T00:00:00Z",
            }

    app_unhealthy = AppTest.from_function(
        dashboard_script,
        args=(UnhealthyHealthService(),),
        default_timeout=10,
    ).run()

    assert not app_unhealthy.exception
    assert any(
        "Streaming & Maintenance Health: **UNHEALTHY**" in e.value
        for e in app_unhealthy.error
    )
    assert any(
        "Worker daemon stopped unexpectedly." in w.value for w in app_unhealthy.warning
    )


def test_dashboard_bandit_tab_observability_expander() -> None:
    service = FakeDashboardService()
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    load_obs_btn = next(
        button
        for button in app.button
        if button.label == "Load Observability Telemetry"
    )
    load_obs_btn.click().run()

    assert not app.exception
    assert any("Observability diagnostics loaded." in s.value for s in app.success)
    assert len(app.json) > 0


def test_dashboard_bandit_tab_ope_confidence_intervals() -> None:
    service = FakeDashboardService()
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    ope_button = next(
        button for button in app.button if button.label == "Run Off-Policy Evaluation"
    )
    ope_button.click().run()

    assert not app.exception
    ope_df = next(df.value for df in app.dataframe if "Estimator" in df.value.columns)
    assert "95% CI" in ope_df.columns
    ips_row = ope_df[ope_df["Estimator"] == "Inverse Propensity (IPS)"].iloc[0]
    assert ips_row["95% CI"] == "[0.6200, 0.8200]"
    dm_row = ope_df[ope_df["Estimator"] == "Direct Method (DM)"].iloc[0]
    assert dm_row["95% CI"] == "[0.6300, 0.7900]"
    dr_row = ope_df[ope_df["Estimator"] == "Doubly Robust (DR)"].iloc[0]
    assert dr_row["95% CI"] == "[0.6500, 0.8100]"
    snips_row = ope_df[ope_df["Estimator"] == "Self-Normalized (SnIPS)"].iloc[0]
    assert snips_row["95% CI"] == "-"


def test_dashboard_sidebar_alert_health_normal() -> None:
    service = FakeDashboardService()
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("All alert rules normal (0 firing)" in s.value for s in app.success)
    assert any("ServiceDown" in m.value for m in app.markdown)


def test_dashboard_sidebar_alert_health_firing() -> None:
    service = FakeDashboardService()
    service._fake_alert_states = [
        {
            "alert": "ServiceDown",
            "status": "firing",
            "severity": "critical",
            "summary": "Service is unavailable.",
        },
        {
            "alert": "MaintenanceWorkerStopped",
            "status": "firing",
            "severity": "warning",
            "summary": "Maintenance worker stopped.",
        },
    ]
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("2 alert(s) firing (1 critical)" in e.value for e in app.error)
    assert any("ServiceDown" in m.value for m in app.markdown)


def test_dashboard_sidebar_alert_history_rendering() -> None:
    service = FakeDashboardService()
    service._fake_alert_history = [
        {
            "alertname": "LatencyP99High",
            "status": "firing",
            "severity": "critical",
            "channel": "alertmanager",
            "summary": "P99 latency exceeded 500ms.",
        }
    ]
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Recent Notifications" in m.value for m in app.markdown)
    assert any("LatencyP99High" in m.value for m in app.markdown)


def test_dashboard_sidebar_dlq_rendering() -> None:
    service = FakeDashboardService()
    service._fake_storage_stats = {
        "dlq_count": 3,
        "spillover_count": 12,
        "storage_dir": "data/alerts",
    }
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Storage & Audit" in m.value for m in app.markdown)
    assert any("Dead-Letter Queue" in w.value for w in app.warning)


def test_dashboard_sidebar_alert_correlation_rendering() -> None:
    from music_recommender.alerting import AlertCorrelationReport

    service = FakeDashboardService()
    service._fake_correlation_report = AlertCorrelationReport(
        root_causes=["StreamingQueueHighUtilization"],
        symptoms=["StreamingRecordsDropped"],
        unlinked_alerts=[],
        causal_chains=[["StreamingQueueHighUtilization", "StreamingRecordsDropped"]],
        total_active_alerts=2,
        summary="Queue saturation causing dropped records",
    )
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Incident Root Cause" in m.value for m in app.markdown)
    assert any("Root Cause:" in e.value for e in app.error)
    assert any("StreamingQueueHighUtilization" in e.value for e in app.error)


def test_dashboard_sidebar_rotation_rendering() -> None:
    service = FakeDashboardService()
    service._fake_storage_stats = {
        "dlq_count": 0,
        "spillover_count": 0,
        "spillover_rotations": 2,
        "dlq_rotations": 1,
        "storage_dir": "data/alerts",
    }
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Storage & Audit" in m.value for m in app.markdown)
    assert any("rotated backup generation(s)" in c.value for c in app.caption)


def test_dashboard_sidebar_throttling_rendering() -> None:
    service = FakeDashboardService()
    service._fake_throttling_stats = {
        "total_evaluated": 10,
        "allowed_count": 4,
        "suppressed_duplicate_count": 3,
        "rate_limited_count": 2,
        "repeat_suppressed_count": 1,
    }
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Notification Throttling" in m.value for m in app.markdown)
    assert any("notification(s) throttled" in c.value for c in app.caption)
    assert any("3 duplicate" in c.value for c in app.caption)


def test_dashboard_sidebar_remediation_and_circuit_breaker_rendering() -> None:
    service = FakeDashboardService()
    service._fake_remediation_history = [
        {
            "action_type": "flush_feedback_queue",
            "status": "executed",
            "message": "Flushed 25 records",
        }
    ]
    service._fake_circuit_breaker_stats = {
        "webhook": {
            "name": "webhook",
            "state": "open",
            "total_trips": 1,
            "total_rejected": 5,
        }
    }
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Automated Self-Healing" in m.value for m in app.markdown)
    assert any("flush_feedback_queue" in m.value for m in app.markdown)
    assert any("Outbound Circuit Breakers" in m.value for m in app.markdown)
    assert any("webhook" in m.value for m in app.markdown)
    assert any("Trips: 1" in c.value for c in app.caption)


def test_dashboard_sidebar_silences_and_maintenance_rendering() -> None:
    service = FakeDashboardService()
    service._fake_silence_rules = [
        {
            "silence_id": "sil-dash-1",
            "matchers": [{"name": "alertname", "value": "HighLatency"}],
            "comment": "Silenced during deployment",
        }
    ]
    service._fake_maintenance_windows = [
        {
            "window_id": "mw-dash-1",
            "name": "Database Reindex",
            "suppress_all": True,
            "description": "Routine database maintenance",
        }
    ]
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Active Alert Silences" in m.value for m in app.markdown)
    assert any("sil-dash-1" in m.value for m in app.markdown)
    assert any("Silenced during deployment" in c.value for c in app.caption)
    assert any("Active Maintenance Windows" in m.value for m in app.markdown)
    assert any("Database Reindex" in m.value for m in app.markdown)
    assert any("Routine database maintenance" in c.value for c in app.caption)


def test_dashboard_sidebar_incident_analytics_rendering() -> None:
    service = FakeDashboardService()
    service._fake_incident_analytics = {
        "total_incidents": 2,
        "active_incidents": 0,
        "resolved_incidents": 2,
        "overall_mttd_seconds": 12.5,
        "overall_mttr_seconds": 55.0,
        "overall_slo_compliance_pct": 99.95,
    }
    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Incident Analytics & Reliability" in m.value for m in app.markdown)
    metric_values = [metric.value for metric in app.metric]
    assert any("12.5s" in str(v) for v in metric_values)
    assert any("55.0s" in str(v) for v in metric_values)
    assert any("99.95%" in str(v) for v in metric_values)


def test_dashboard_traces_tab_rendering() -> None:
    service = FakeDashboardService()
    with service.tracer.span("dash.test_operation", attributes={"user": "u1"}):
        pass

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Distributed Tracing & OpenTelemetry Explorer" in h.value for h in app.header
    )
    assert any("Distributed Traces" in str(tab.label) for tab in app.tabs)
    assert len(app.dataframe) >= 1


def test_dashboard_ratelimit_tab_rendering() -> None:
    service = FakeDashboardService()
    service.rate_limiter.check_and_consume("dash-tenant")

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Distributed Rate Limits & Tenant Quotas" in s.value for s in app.subheader
    )
    assert any("Rate Limits & Quotas" in str(tab.label) for tab in app.tabs)
    assert len(app.dataframe) >= 1


def test_dashboard_canary_tab_rendering() -> None:
    service = FakeDashboardService()
    service.canary_router.update_policy(
        canary_weight=0.25,
        shadow_enabled=True,
        shadow_sample_rate=0.5,
    )
    service.canary_router.record_outcome(
        "champion", latency_ms=10.0, success=True, converted=True
    )
    service.canary_router.record_shadow_comparison(
        entity_id="u1",
        champion_items=["a1", "a2"],
        candidate_items=["a2", "a3"],
        champion_latency_ms=10.0,
        candidate_latency_ms=12.0,
    )

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Model Shadow & Canary Deployment" in s.value for s in app.subheader)
    assert any("Shadow & Canary" in str(tab.label) for tab in app.tabs)
    assert len(app.dataframe) >= 1


def test_dashboard_drift_tab_rendering() -> None:
    service = FakeDashboardService()
    service.drift_monitor.register_baseline(
        "log_plays", [1.0, 2.0, 3.0, 4.0, 5.0], bins=5
    )
    service.drift_monitor.record_observations("log_plays", [20.0] * 10)
    service.drift_monitor.evaluate_drift()

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Feature Drift & Embedding Staleness" in s.value for s in app.subheader)
    assert any("Feature Drift" in str(tab.label) for tab in app.tabs)
    assert len(app.dataframe) >= 1


def test_dashboard_replication_tab_rendering() -> None:
    service = FakeDashboardService()
    service.replicator.publish_manifest("v2.0.0")
    service.replicator.register_region("us-east-1", "https://us-east.example.com")
    service.replicator.sync_all_regions()

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Multi-Region Replication & Geo-Failover" in s.value for s in app.subheader
    )
    assert any("Multi-Region & Edge" in str(tab.label) for tab in app.tabs)
    assert len(app.dataframe) >= 1


def test_dashboard_explainability_tab_rendering() -> None:
    service = FakeDashboardService()
    service.explainability_engine.set_user_preferences(
        "user_1", boosted_genres={"pop": 0.4}
    )

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Explainability Graph & User Preference Controls" in s.value
        for s in app.subheader
    )
    assert any("Explainability & Controls" in str(tab.label) for tab in app.tabs)
    assert len(app.dataframe) >= 1


def test_dashboard_privacy_tab_rendering() -> None:
    from music_recommender.privacy import ConsentScope

    service = FakeDashboardService()
    service.privacy_manager.set_consent(
        "user_1", [ConsentScope.PERSONALIZATION, ConsentScope.FEDERATED_UPDATES]
    )
    service.privacy_manager.consume_privacy_budget("user_1", epsilon=0.5)

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Federated Privacy & DP Noise Budgets" in s.value for s in app.subheader)
    assert any("Privacy & DP Budgets" in str(tab.label) for tab in app.tabs)


def test_dashboard_postmortem_tab_rendering() -> None:
    from music_recommender.postmortem import IncidentSeverity

    service = FakeDashboardService()
    service.postmortem_engine.generate_postmortem(
        incident_id="inc-dash-01",
        title="Dashboard Latency Spike",
        severity=IncidentSeverity.SEV2,
        duration_minutes=5.0,
        symptoms=["latency", "p99"],
    )

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Incident Postmortems & SLA Compliance" in s.value for s in app.subheader
    )
    assert any("Postmortems & SLA" in str(tab.label) for tab in app.tabs)


def test_dashboard_onboarding_tab_rendering() -> None:
    from music_recommender.cold_start_transfer import (
        AnchorArtist,
        ExternalArtistProfile,
    )

    service = FakeDashboardService()
    service.transfer_engine.register_anchor(
        AnchorArtist(
            artist_id="anchor_d",
            artist_name="Anchor D",
            embedding=(1.0, 0.0),
            genres=("pop",),
        )
    )
    service.transfer_engine.onboard_artist(
        ExternalArtistProfile(
            artist_id="ext_d",
            artist_name="Dash Newcomer",
            genres=("pop",),
        )
    )

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Cold-Start Metadata Transfer & Artist Onboarding" in s.value
        for s in app.subheader
    )
    assert any("Cold-Start Onboarding" in str(tab.label) for tab in app.tabs)


def test_dashboard_trajectory_tab_rendering() -> None:
    from music_recommender.mood_trajectory import MoodPoint, TrajectoryArc

    service = FakeDashboardService()
    service.trajectory_engine.sequence_playlist(
        "sess-dash-01",
        [
            MoodPoint("t1", "Low", energy=0.3, valence=0.5),
            MoodPoint("t2", "High", energy=0.85, valence=0.8),
        ],
        arc=TrajectoryArc.WARM_UP,
    )

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Listening Session Mood Trajectory & Sequencing" in s.value
        for s in app.subheader
    )
    assert any("Mood Trajectory" in str(tab.label) for tab in app.tabs)


def test_dashboard_cost_tab_rendering() -> None:
    service = FakeDashboardService()
    service.cost_engine.record_usage(
        "tenant_dash", requests=10000, training_minutes=2.0
    )

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Multi-Tenant Cost Attribution & Capacity" in s.value for s in app.subheader
    )
    assert any("Cost & Capacity" in str(tab.label) for tab in app.tabs)


def test_dashboard_model_card_tab_rendering() -> None:
    service = FakeDashboardService()
    service.model_card_engine.run_fairness_audit(
        {"u1": ["a1", "a2"], "u2": ["a2", "a3"]},
        catalog_item_ids=["a1", "a2", "a3"],
    )
    service.model_card_engine.generate_model_card(model_version="0.53.0")

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any("Model Card & Fairness Governance" in s.value for s in app.subheader)
    assert any("Model Card & Fairness" in str(tab.label) for tab in app.tabs)


def test_dashboard_vector_index_tab_rendering() -> None:
    from music_recommender.multimodal_index import MultiModalItem

    service = FakeDashboardService()
    service.vector_index.upsert_item(MultiModalItem("d1", "A", (1.0, 0.0), (1.0, 0.0)))
    service.vector_index.upsert_item(MultiModalItem("d2", "B", (0.9, 0.1), (0.9, 0.1)))
    service.vector_index.evaluate_ann_recall(top_k=1, max_queries=2)

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Multi-Modal Semantic Vector Index & ANN" in s.value for s in app.subheader
    )
    assert any("Vector Index & ANN" in str(tab.label) for tab in app.tabs)


def test_dashboard_chaos_rollback_tab_rendering() -> None:
    from music_recommender.chaos_rollback import ChaosFaultRule, FaultType

    service = FakeDashboardService()
    service.chaos_controller.register_fault_rule(
        ChaosFaultRule(
            rule_id="dash-lat",
            fault_type=FaultType.LATENCY_SPIKE,
            probability=1.0,
            latency_ms=300.0,
            blast_radius_pct=100.0,
        )
    )
    service.chaos_controller.evaluate_fault("u1", arm="canary")

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Chaos Fault-Injection & Rollback Playbooks" in s.value for s in app.subheader
    )
    assert any("Chaos & Rollback" in str(tab.label) for tab in app.tabs)


def test_dashboard_graph_playlists_tab_rendering() -> None:
    service = FakeDashboardService()
    service.graph_engine.record_interaction("u1", "a1", 5.0, "Alpha")
    service.graph_engine.record_interaction("u2", "a1", 4.0, "Alpha")
    service.graph_engine.detect_communities()
    service.graph_engine.co_author_playlist(["u1", "u2"], title="Dash Collab")

    app = AppTest.from_function(
        dashboard_script,
        args=(service,),
        default_timeout=10,
    ).run()

    assert not app.exception
    assert any(
        "Listening Graph Communities & Collaborative Playlists" in s.value
        for s in app.subheader
    )
    assert any("Graph & Playlists" in str(tab.label) for tab in app.tabs)
