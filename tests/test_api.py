import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.types import Message, Receive, Scope, Send

import api.main as api_main
from api.middleware import RequestSafetyMiddleware
from music_recommender.alerting import (
    AlertEvaluator,
    AlertHistoryBuffer,
    AlertIncidentTracker,
    AlertSilenceRule,
    AlertSilencingEngine,
    MaintenanceWindow,
)


class FakeService:
    def __init__(self) -> None:
        self.context_features: list[str] = [
            "log_plays",
            "log_unique_artists",
            "mean_popularity_rank",
        ]
        self.cold_start_policy: dict[str, float] = {"popular": 1.0}
        self.alert_history = AlertHistoryBuffer()
        self.alert_silencing_engine = AlertSilencingEngine()
        self.incident_tracker = AlertIncidentTracker()
        self.closed: bool = False

    def close(self, timeout: float | None = 5.0) -> None:
        self.closed = True

    def health(self) -> dict[str, object]:
        return {
            "status": "ok",
            "artifact_version": "4.0",
            "streaming_status": "healthy",
        }

    def streaming_health(self) -> dict[str, object]:
        return {
            "status": "healthy",
            "reasons": [],
            "queue": {
                "running": True,
                "buffered_events": 0,
                "max_queue_size": 1000,
                "utilization_pct": 0.0,
                "backpressure": False,
                "total_enqueued": 10,
                "total_flushed_batches": 2,
                "total_flushed_records": 10,
                "flush_errors": 0,
            },
            "maintenance": {
                "running": True,
                "total_sweeps": 1,
                "total_records_swept": 10,
                "failed_sweeps": 0,
                "last_sweep_at": "2026-10-06T00:00:00Z",
                "avg_sweep_duration_seconds": 0.02,
                "min_sweep_duration_seconds": 0.02,
                "max_sweep_duration_seconds": 0.02,
            },
            "drift": {
                "is_safe": True,
                "violations": [],
                "warnings": [],
            },
        }

    def bandit_observability(self, *, include_ope: bool = False) -> dict[str, object]:
        obs: dict[str, object] = {
            "timestamp": "2026-10-06T00:00:00Z",
            "health": self.streaming_health(),
            "state": {
                "available": True,
                "policy_type": "linucb",
                "alpha": 0.5,
                "total_selections": 10,
            },
            "journal": {
                "path": "reports/bandit_feedback.json",
                "total_records": 10,
                "pending_records": 0,
            },
            "snapshots": {
                "total_count": 1,
                "champion": "bandit_state_champ.json",
                "latest": "bandit_state_champ.json",
            },
            "off_policy_evaluation": None,
        }
        if include_ope:
            obs["off_policy_evaluation"] = {
                "available": True,
                "target_policy": "popular",
                "summary": {"records_evaluated": 10, "effective_sample_size": 8.5},
                "metrics": {
                    "ips": {"value": 0.6, "ci_95": [0.5, 0.7]},
                },
            }
        return obs

    def metadata(self) -> dict[str, object]:
        return {"version": "4.0", "hybrid_config": {"default_content_weight": 0.25}}

    def bandit_status(self) -> dict[str, object]:
        return {
            "available": True,
            "auto_sweep_threshold": 50,
            "snapshots_count": 1,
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
                },
            },
            "policy": {"popular": 1.0},
            "journal": {"length": 2, "pending": 0},
            "last_fold": {"offset": 2, "at": "2026-01-01T00:00:00+00:00"},
        }

    def list_bandit_snapshots(self) -> list[dict[str, object]]:
        return [
            {
                "filename": "bandit_state_20260927T000000Z.json",
                "path": "reports/bandit_snapshots/bandit_state_20260927T000000Z.json",
                "timestamp": "20260927T000000Z",
                "label": "baseline",
                "size_bytes": 1024,
            }
        ]

    def create_bandit_snapshot(self, label: str | None = None) -> Path:
        suffix = f"_{label}" if label else ""
        filename = f"bandit_state_20260927T000000Z{suffix}.json"
        return Path(f"reports/bandit_snapshots/{filename}")

    def compute_bandit_drift(
        self, reference_path: Path | str | None = None
    ) -> dict[str, object]:
        return {
            "current_state_path": "reports/bandit_state.json",
            "reference_state_path": str(
                reference_path
                or "reports/bandit_snapshots/bandit_state_20260927T000000Z.json"
            ),
            "has_drift": False,
            "max_l2_drift": 0.0,
            "mean_l2_drift": 0.0,
            "arms": {
                "popular": {
                    "theta_l2_drift": 0.0,
                    "theta_cosine_similarity": 1.0,
                    "selections_growth": 0,
                    "total_reward_diff": 0.0,
                    "mean_reward_diff": 0.0,
                }
            },
            "dominant_arm_a": "popular",
            "dominant_arm_b": "popular",
            "dominant_arm_changed": False,
        }

    def evaluate_bandit_drift_safety(
        self,
        reference_path: Path | str | None = None,
        state_path: Path | str | None = None,
        snapshot_dir: Path | str | None = None,
        thresholds: object = None,
    ) -> dict[str, object]:
        return {
            "is_safe": True,
            "violations": [],
            "warnings": [],
            "metrics": {
                "max_l2_drift": 0.05,
                "mean_l2_drift": 0.02,
                "min_cosine_similarity": 0.95,
                "max_reward_drop": 0.01,
                "dominant_arm_a": "popular",
                "dominant_arm_b": "popular",
                "dominant_arm_changed": False,
            },
            "reference_snapshot": str(reference_path or "champ.json"),
            "evaluated_at": "2026-10-06T00:00:00Z",
        }

    def rollback_bandit_state(
        self,
        snapshot_path: Path | str | None = None,
        target_state_path: Path | str | None = None,
        snapshot_dir: Path | str | None = None,
        *,
        update_active_policy: bool = True,
    ) -> dict[str, object]:
        self.cold_start_policy = {"popular": 1.0}
        return {
            "restored": True,
            "target_state_path": "reports/bandit_state.json",
            "restored_from": str(snapshot_path or "reports/champ.json"),
            "restored_at": "2026-10-06T00:00:00Z",
            "label": "champion",
            "is_champion": True,
            "policy_updated": update_active_policy,
            "policy": self.cold_start_policy,
        }

    def tag_champion_snapshot(
        self,
        snapshot_path: Path | str,
        snapshot_dir: Path | str | None = None,
    ) -> dict[str, object]:
        return {
            "tagged": True,
            "path": str(snapshot_path),
            "filename": Path(str(snapshot_path)).name,
            "is_champion": True,
            "label": "champion_v1",
            "total_selections": 10,
        }

    def get_champion_snapshot(
        self,
        snapshot_dir: Path | str | None = None,
    ) -> dict[str, object] | None:
        return {
            "path": "reports/bandit_snapshots/bandit_state_champ.json",
            "filename": "bandit_state_champ.json",
            "label": "champion_v1",
            "is_champion": True,
            "created_at": "2026-10-06T00:00:00Z",
            "total_selections": 10,
        }

    def sweep_bandit_feedback(
        self,
        *,
        context_features: list[str] | None = None,
        gamma: float | None = None,
    ) -> dict[str, object]:
        self.last_sweep_called = True
        self.last_gamma_passed = gamma
        if context_features is not None and context_features != self.context_features:
            raise ValueError(
                f"Requested context features {context_features} do not match "
                f"the state's recorded feature set {self.context_features}"
            )
        if gamma is not None and (gamma <= 0.0 or gamma > 1.0):
            raise ValueError(f"gamma must be in the range (0, 1], got {gamma}.")
        status = self.bandit_status()
        if gamma is not None:
            status["gamma"] = gamma
        return status

    def maintenance_status(self) -> dict[str, object] | None:
        return {
            "is_running": True,
            "is_closed": False,
            "cycles_count": 5,
            "sweeps_count": 3,
            "errors_count": 0,
            "records_folded_count": 10,
            "interval_seconds": 3600.0,
            "last_sweep_at": "2026-01-01T00:00:00+00:00",
            "last_sweep_duration_seconds": 0.05,
            "avg_sweep_duration_seconds": 0.04,
            "min_sweep_duration_seconds": 0.02,
            "max_sweep_duration_seconds": 0.08,
        }

    def trigger_maintenance_sweep(self) -> dict[str, object]:
        self.last_sweep_called = True
        return {
            "records_folded_count": 2,
            "errors_count": 0,
        }

    def evaluate_bandit_off_policy(
        self,
        *,
        target_policy: object = None,
        feedback_journal_path: object = None,
        behavior_propensities: object = None,
        min_propensity: float = 0.01,
        ridge_lambda: float = 1.0,
    ) -> dict[str, object]:
        return {
            "target_policy": str(target_policy or "linucb_bandit"),
            "summary": {
                "records_evaluated": 10,
                "logging_mean_reward": 0.5,
                "match_rate": 0.8,
                "effective_sample_size": 8.5,
            },
            "metrics": {
                "ips": {"value": 0.6, "standard_error": 0.05},
                "snips": {"value": 0.58},
                "direct_method": {"value": 0.62, "standard_error": 0.04},
                "doubly_robust": {
                    "value": 0.61,
                    "standard_error": 0.04,
                    "lift_over_logging": 0.11,
                },
            },
            "arms": {"popular": {"target_selection_ratio": 0.5}},
        }

    def compare_bandit_policies(
        self,
        interactions_path: object = None,
        *,
        policies: object = None,
        top_k: int = 5,
        rounds: int = 20,
        seed: int = 42,
        holdout_seed: int = 42,
        holdout_ratio: float = 0.5,
        bootstrap_ratio: float = 0.5,
    ) -> dict[str, object]:
        return {
            "config": {"top_k": top_k, "rounds": rounds, "seed": seed},
            "policies": {
                "linucb": {
                    "cumulative_reward": 10.0,
                    "mean_reward": 0.5,
                    "regret": 2.0,
                },
                "thompson_sampling": {
                    "cumulative_reward": 11.0,
                    "mean_reward": 0.55,
                    "regret": 1.0,
                },
            },
            "summary": {
                "champion": "thompson_sampling",
                "leaderboard": [
                    {
                        "name": "thompson_sampling",
                        "mean_reward": 0.55,
                        "win_rate": 0.6,
                    },
                    {"name": "linucb", "mean_reward": 0.5, "win_rate": 0.4},
                ],
            },
        }

    def derive_cold_start_policy_from_state(
        self,
        *,
        state_path: object = None,
        temperature: float = 1.0,
        temperature_decay: float = 0.0,
        min_temperature: float = 0.01,
        persist_path: object = None,
        update_active_policy: bool = True,
    ) -> dict[str, float]:
        policy = {"popular": 0.6, "balanced": 0.25, "long_tail": 0.15}
        if update_active_policy:
            self.cold_start_policy = policy
        return policy

    def popular_artists(self, top_k: int) -> dict[str, object]:
        return {
            "strategy": "popular_baseline",
            "recommendations": [
                {"artist_id": "artist_1", "artist_name": "A", "score": 10.0}
            ][:top_k],
        }

    def popular_tracks(self, top_k: int) -> dict[str, object]:
        return {
            "strategy": "popular_baseline",
            "recommendations": [
                {
                    "track_id": "track_1",
                    "track_name": "Hit",
                    "artist_name": "Test Artist",
                    "score": 10.0,
                }
            ][:top_k],
        }

    def browse_artists(
        self,
        *,
        query: str | None,
        genre: str | None,
        mood_tag: str | None,
        country: str | None,
        era: str | None,
        offset: int,
        limit: int,
    ) -> dict[str, object]:
        return {
            "total": 1,
            "offset": offset,
            "limit": limit,
            "has_more": False,
            "filters": {
                "query": query,
                "genre": genre,
                "mood_tag": mood_tag,
                "country": country,
                "era": era,
            },
            "artists": [
                {
                    "artist_id": "artist_1",
                    "artist_name": "A",
                    "genres": ["pop"],
                    "mood_tags": ["bright"],
                    "country": "Canada",
                    "era": "2020s",
                    "popularity_rank": 1,
                }
            ][:limit],
        }

    def recommend_user(
        self,
        user_id: str,
        top_k: int,
        include_listened: bool,
        diversity: float,
        popularity_penalty: float,
        content_weight: float,
        explain: bool,
        novelty_weight: float = 0.0,
        record_feedback: bool = False,
        context: list[float] | None = None,
    ) -> dict[str, object]:
        self.last_record_feedback = record_feedback
        self.last_context = context
        if record_feedback:
            return {
                "user_id": user_id,
                "strategy": "bandit_fallback",
                "feedback": {
                    "recorded": True,
                    "arm": "popular",
                    "reward": 1.0,
                    "context": (
                        list(context) if context is not None else [0.0, 0.0, 0.0]
                    ),
                },
                "recommendations": [
                    {
                        "artist_id": "artist_2",
                        "artist_name": "B",
                        "score": 0.9,
                    }
                ][:top_k],
            }
        return {
            "user_id": user_id,
            "strategy": "hybrid_personalized",
            "content_weight": content_weight,
            "recommendations": [
                {
                    "artist_id": "artist_2",
                    "artist_name": "B",
                    "score": 0.9,
                    "score_components": {"hybrid_score": 0.9},
                    "reasons": ["Matches your selected preferences: pop"]
                    if explain
                    else [],
                }
            ][:top_k],
            "include_listened": include_listened,
            "diversity": diversity,
            "popularity_penalty": popularity_penalty,
            "novelty_weight": novelty_weight,
        }

    def recommend_profile(
        self,
        artist_ids: list[str],
        genres: list[str],
        mood_tags: list[str],
        top_k: int,
        explain: bool,
    ) -> dict[str, object]:
        return {
            "strategy": "content_profile",
            "recommendations": [
                {
                    "artist_id": "artist_3",
                    "artist_name": "C",
                    "score": 0.8,
                    "reasons": [f"Seed artists: {', '.join(artist_ids)}"]
                    if explain
                    else [],
                    "genres": genres,
                    "mood_tags": mood_tags,
                }
            ][:top_k],
        }

    def recommend_user_ltr(
        self,
        user_id: str,
        top_k: int,
        include_listened: bool,
        diversity: float,
        popularity_penalty: float,
        novelty_weight: float = 0.0,
    ) -> dict[str, object]:
        return {
            "user_id": user_id,
            "strategy": "ltr_ranked",
            "recommendations": [
                {
                    "artist_id": "artist_4",
                    "artist_name": "D",
                    "score": 0.85,
                }
            ][:top_k],
            "include_listened": include_listened,
            "diversity": diversity,
            "popularity_penalty": popularity_penalty,
            "novelty_weight": novelty_weight,
        }

    def recommend_session(
        self,
        artist_ids: list[str],
        genres: list[str],
        mood_tags: list[str],
        user_id: str | None,
        top_k: int,
        exclude_artist_ids: list[str],
        include_listened: bool,
        diversity: float,
        popularity_penalty: float,
        content_weight: float,
        explain: bool,
        novelty_weight: float = 0.0,
    ) -> dict[str, object]:
        return {
            "user_id": user_id,
            "strategy": "session_hybrid" if user_id else "session_content",
            "content_weight": content_weight,
            "seed_artist_ids": artist_ids,
            "genres": genres,
            "mood_tags": mood_tags,
            "excluded_artist_ids": exclude_artist_ids,
            "include_listened": include_listened,
            "diversity": diversity,
            "popularity_penalty": popularity_penalty,
            "novelty_weight": novelty_weight,
            "recommendations": [
                {
                    "artist_id": "artist_6",
                    "artist_name": "F",
                    "score": 0.75,
                    "reasons": ["Shares pop"] if explain else [],
                }
            ][:top_k],
        }

    def similar_artists(
        self,
        artist_id: str,
        top_k: int,
        method: str,
        content_weight: float,
        explain: bool,
    ) -> dict[str, object]:
        return {
            "artist_id": artist_id,
            "strategy": f"{method}_similarity",
            "content_weight": content_weight,
            "similar_artists": [
                {
                    "artist_id": "artist_4",
                    "artist_name": "D",
                    "score": 0.7,
                    "reasons": ["Shares pop"] if explain else [],
                }
            ][:top_k],
        }

    def content_similar_artists(
        self,
        artist_id: str,
        top_k: int,
        explain: bool,
    ) -> dict[str, object]:
        return {
            "artist_id": artist_id,
            "strategy": "content_similarity",
            "similar_artists": [
                {
                    "artist_id": "artist_5",
                    "artist_name": "E",
                    "score": 0.6,
                    "reasons": ["Shares bright"] if explain else [],
                }
            ][:top_k],
        }

    def recommend_tracks(
        self,
        user_id: str,
        top_k: int,
        include_listened: bool,
        popularity_penalty: float = 0.0,
        diversity: float = 0.0,
        novelty_weight: float = 0.0,
        explain: bool = False,
        method: str = "similarity",
        content_weight: float | None = None,
        ltr: bool = False,
    ) -> dict[str, object]:
        if user_id == "ghost":
            raise ValueError(f"Unknown user_id: {user_id}")
        if ltr:
            strategy = "track_hybrid_ltr" if method == "hybrid" else "track_ltr"
        else:
            strategy = "track_hybrid" if method == "hybrid" else "track_similarity"
        return {
            "user_id": user_id,
            "strategy": strategy,
            "method": method,
            "recommendations": [
                {
                    "track_id": "track_1",
                    "track_name": "Hit",
                    "artist_name": "Test Artist",
                    "score": 0.95,
                    "reasons": ["Because you listened to Hit"] if explain else [],
                }
            ][:top_k],
            "include_listened": include_listened,
            "popularity_penalty": popularity_penalty,
            "diversity": diversity,
            "novelty_weight": novelty_weight,
        }

    def recommend_tracks_ltr(
        self,
        user_id: str,
        top_k: int,
        include_listened: bool,
        popularity_penalty: float = 0.0,
        diversity: float = 0.0,
        novelty_weight: float = 0.0,
        explain: bool = False,
        method: str = "similarity",
        content_weight: float | None = None,
    ) -> dict[str, object]:
        return self.recommend_tracks(
            user_id=user_id,
            top_k=top_k,
            include_listened=include_listened,
            popularity_penalty=popularity_penalty,
            diversity=diversity,
            novelty_weight=novelty_weight,
            explain=explain,
            method=method,
            content_weight=content_weight,
            ltr=True,
        )

    def similar_tracks(
        self,
        track_id: str,
        top_k: int,
    ) -> dict[str, object]:
        if track_id == "track_missing":
            raise ValueError(f"Unknown track_id: {track_id}")
        return {
            "track_id": track_id,
            "strategy": "track_similarity",
            "similar_tracks": [
                {
                    "track_id": "track_2",
                    "track_name": "Hit 2",
                    "artist_name": "Test Artist",
                    "score": 0.9,
                }
            ][:top_k],
        }

    def browse_tracks(
        self,
        *,
        query: str | None,
        artist: str | None,
        offset: int,
        limit: int,
    ) -> dict[str, object]:
        if offset < 0:
            raise ValueError("offset must be a non-negative integer.")
        if limit < 1:
            raise ValueError("limit must be a positive integer.")
        tracks = [
            {
                "track_id": "track_1",
                "track_name": "Hit",
                "artist_id": "artist_1",
                "artist_name": "Test Artist",
                "popularity_rank": 1,
            },
            {
                "track_id": "track_2",
                "track_name": "Hit 2",
                "artist_id": "artist_1",
                "artist_name": "Test Artist",
                "popularity_rank": 2,
            },
        ]
        if query:
            tracks = [
                track
                for track in tracks
                if query.casefold() in track["track_name"].casefold()
            ]
        if artist:
            tracks = [
                t
                for t in tracks
                if artist.casefold()
                in {t["artist_id"].casefold(), t["artist_name"].casefold()}
            ]
        page = tracks[offset : offset + limit]
        return {
            "total": len(tracks),
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < len(tracks),
            "tracks": page,
        }

    def get_remediation_rules(self) -> list[dict[str, object]]:
        return [
            {
                "rule_name": "StreamingQueueHighUtilization",
                "action_type": "flush_feedback_queue",
                "cooldown_seconds": 60.0,
                "max_attempts": 3,
                "enabled": True,
            }
        ]

    def get_remediation_history(self, limit: int = 50) -> list[dict[str, object]]:
        return [
            {
                "rule_name": "StreamingQueueHighUtilization",
                "action_type": "flush_feedback_queue",
                "status": "executed",
                "message": "Flushed",
                "timestamp": "2026-11-10T12:00:00Z",
                "duration_ms": 1.5,
                "details": {"flushed": True},
            }
        ][:limit]

    def trigger_remediation_action(
        self,
        rule_name: str,
        action_type: str,
        parameters: dict[str, object] | None = None,
        dry_run: bool = False,
    ) -> dict[str, object]:
        return {
            "rule_name": rule_name,
            "action_type": action_type,
            "status": "dry_run" if dry_run else "executed",
            "message": "Triggered via fake service",
            "timestamp": "2026-11-10T12:00:00Z",
            "duration_ms": 1.2,
            "details": parameters or {},
        }

    def get_circuit_breaker_stats(self) -> dict[str, object]:
        return {
            "webhook": {
                "name": "webhook",
                "state": "closed",
                "consecutive_failures": 0,
                "consecutive_successes": 0,
                "total_trips": 0,
                "total_rejected": 0,
                "total_calls": 0,
            }
        }

    def reset_circuit_breakers(self) -> None:
        pass

    def add_silence_rule(self, rule: AlertSilenceRule) -> AlertSilenceRule:
        return self.alert_silencing_engine.add_silence(rule)

    def remove_silence_rule(self, silence_id: str) -> bool:
        return self.alert_silencing_engine.remove_silence(silence_id)

    def get_silence_rules(
        self, active_only: bool = False, now: float | None = None
    ) -> list[dict[str, object]]:
        return [
            r.to_dict()
            for r in self.alert_silencing_engine.list_silences(
                active_only=active_only, now=now
            )
        ]

    def schedule_maintenance_window(
        self, window: MaintenanceWindow
    ) -> MaintenanceWindow:
        return self.alert_silencing_engine.add_maintenance_window(window)

    def cancel_maintenance_window(self, window_id: str) -> bool:
        return self.alert_silencing_engine.remove_maintenance_window(window_id)

    def get_maintenance_windows(
        self, active_only: bool = False, now: float | None = None
    ) -> list[dict[str, object]]:
        return [
            w.to_dict()
            for w in self.alert_silencing_engine.list_maintenance_windows(
                active_only=active_only, now=now
            )
        ]

    def get_incident_analytics(
        self,
        window_seconds: float = 86400.0,
        slo_target_pct: float = 99.9,
        now: float | None = None,
    ) -> dict[str, object]:
        return self.incident_tracker.get_analytics(
            window_seconds=window_seconds,
            slo_target_pct=slo_target_pct,
            now=now,
        )

    def get_incident_history(
        self,
        limit: int = 100,
        rule_name: str | None = None,
        active_only: bool = False,
    ) -> list[dict[str, object]]:
        if active_only:
            recs = self.incident_tracker.get_active_incidents()
            if rule_name:
                recs = [r for r in recs if r.rule_name == rule_name]
            return [r.to_dict() for r in recs[:limit]]
        recs = self.incident_tracker.get_history(limit=limit, rule_name=rule_name)
        return [r.to_dict() for r in recs]

    def get_slo_compliance_report(
        self,
        window_seconds: float = 86400.0,
        slo_target_pct: float = 99.9,
        now: float | None = None,
    ) -> dict[str, object]:
        stats = self.incident_tracker.get_all_rule_stats(
            window_seconds=window_seconds,
            slo_target_pct=slo_target_pct,
            now=now,
        )
        return {
            "window_seconds": window_seconds,
            "slo_target_pct": slo_target_pct,
            "rules": {name: s.to_dict() for name, s in stats.items()},
        }


def test_health_route_uses_loaded_service() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["artifact_version"] == "4.0"


def test_request_logging_emits_method_path_and_status(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    with (
        TestClient(api_main.app) as client,
        caplog.at_level(logging.INFO, logger="music_recommender.api"),
    ):
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/health")

    assert response.status_code == 200
    request_logs = [
        record
        for record in caplog.records
        if "request method=GET path=/health" in record.getMessage()
    ]
    assert request_logs
    assert " status=200 " in request_logs[0].getMessage()


def test_openapi_document_exposes_project_metadata() -> None:
    with TestClient(api_main.app) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    document = response.json()
    assert document["info"]["version"] == api_main.__version__
    assert document["info"]["license"]["name"] == "MIT"
    assert "Hybrid ALS" in document["info"]["description"]


def test_cors_exposes_request_context_headers() -> None:
    with TestClient(api_main.app) as client:
        response = client.get("/", headers={"Origin": "http://localhost:3000"})

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"
    assert "X-Request-ID" in response.headers["access-control-expose-headers"]
    assert "X-Process-Time" in response.headers["access-control-expose-headers"]


def test_path_identifiers_reject_oversized_values() -> None:
    oversized_id = "a" * 101

    with TestClient(api_main.app) as client:
        user_response = client.get(f"/recommend/user/{oversized_id}")
        artist_response = client.get(f"/similar-artists/{oversized_id}")

    assert user_response.status_code == 422
    assert artist_response.status_code == 422


def test_responses_echo_valid_request_id_and_report_process_time() -> None:
    with TestClient(api_main.app) as client:
        response = client.get("/", headers={"X-Request-ID": "client-request_123"})

    assert response.headers["x-request-id"] == "client-request_123"
    assert float(response.headers["x-process-time"]) >= 0.0


def test_invalid_request_id_is_replaced() -> None:
    with TestClient(api_main.app) as client:
        response = client.get("/", headers={"X-Request-ID": "not valid"})

    request_id = response.headers["x-request-id"]
    assert request_id != "not valid"
    assert len(request_id) == 32


def test_declared_oversized_request_body_is_rejected() -> None:
    with TestClient(api_main.app) as client:
        response = client.post(
            "/recommend/profile",
            content=b"x" * (api_main.MAX_REQUEST_BODY_BYTES + 1),
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        f"Request body exceeds the {api_main.MAX_REQUEST_BODY_BYTES}-byte limit."
    )
    assert response.headers["x-request-id"]
    assert float(response.headers["x-process-time"]) >= 0.0


def test_streamed_oversized_request_body_is_rejected() -> None:
    async def consume_body(
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        del scope, send
        while True:
            message = await receive()
            if not message.get("more_body", False):
                return

    middleware = RequestSafetyMiddleware(consume_body, max_body_bytes=4)
    messages = iter(
        [
            {"type": "http.request", "body": b"123", "more_body": True},
            {"type": "http.request", "body": b"45", "more_body": False},
        ]
    )
    sent_messages: list[Message] = []

    async def receive() -> Message:
        return next(messages)  # type: ignore[return-value]

    async def send(message: Message) -> None:
        sent_messages.append(message)

    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/recommend/profile",
        "raw_path": b"/recommend/profile",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": ("testclient", 50000),
        "server": ("testserver", 80),
        "state": {},
    }

    asyncio.run(middleware(scope, receive, send))

    response_start = sent_messages[0]
    assert response_start["type"] == "http.response.start"
    assert response_start["status"] == 413


def http_scope_with_headers(headers: list[tuple[bytes, bytes]]) -> Scope:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/recommend/profile",
        "raw_path": b"/recommend/profile",
        "query_string": b"",
        "root_path": "",
        "headers": headers,
        "client": ("testclient", 50000),
        "server": ("testserver", 80),
        "state": {},
    }


def test_middleware_rejects_non_positive_body_limit() -> None:
    with pytest.raises(ValueError, match="max_body_bytes"):
        RequestSafetyMiddleware(lambda *_: None, max_body_bytes=0)


@pytest.mark.parametrize("content_length", [b"not-a-number", b"-5"])
def test_middleware_rejects_invalid_content_length(content_length: bytes) -> None:
    middleware = RequestSafetyMiddleware(
        lambda *_: None,
        max_body_bytes=100,
    )
    sent_messages: list[Message] = []

    async def send(message: Message) -> None:
        sent_messages.append(message)

    asyncio.run(
        middleware(
            http_scope_with_headers([(b"content-length", content_length)]),
            lambda: {},  # type: ignore[arg-type,return-value]
            send,
        )
    )

    assert sent_messages[0]["status"] == 400


def test_body_limit_after_response_start_does_not_reject() -> None:
    async def app_sends_head_then_reads(
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        del scope
        await send({"type": "http.response.start", "status": 200, "headers": []})
        while True:
            message = await receive()
            if not message.get("more_body", False):
                return

    middleware = RequestSafetyMiddleware(app_sends_head_then_reads, max_body_bytes=4)
    messages = iter(
        [
            {"type": "http.request", "body": b"123", "more_body": True},
            {"type": "http.request", "body": b"45", "more_body": False},
        ]
    )
    sent_messages: list[Message] = []

    async def receive() -> Message:
        return next(messages)  # type: ignore[return-value]

    async def send(message: Message) -> None:
        sent_messages.append(message)

    asyncio.run(
        middleware(
            http_scope_with_headers([]),
            receive,
            send,
        )
    )

    assert len(sent_messages) == 1
    assert sent_messages[0]["type"] == "http.response.start"
    assert sent_messages[0]["status"] == 200


def test_recommend_user_route_accepts_hybrid_params() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/recommend/user/user_1",
            params={"content_weight": 0.4, "explain": True, "top_k": 1},
        )

    body = response.json()
    assert response.status_code == 200
    assert body["strategy"] == "hybrid_personalized"
    assert body["content_weight"] == 0.4
    assert body["recommendations"][0]["reasons"]


def test_recommend_user_ltr_route_returns_ltr_ranked_hits() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/recommend/user/user_1/ltr",
            params={"top_k": 1, "diversity": 0.2, "popularity_penalty": 0.1},
        )

    body = response.json()
    assert response.status_code == 200
    assert body["strategy"] == "ltr_ranked"
    assert body["recommendations"][0]["artist_id"] == "artist_4"
    assert body["diversity"] == 0.2
    assert body["popularity_penalty"] == 0.1


def test_recommend_user_route_records_bandit_feedback_when_asked() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/recommend/user/new_user",
            params={"record_feedback": True, "top_k": 2},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "bandit_fallback"
    assert body["feedback"] == {
        "recorded": True,
        "arm": "popular",
        "reward": 1.0,
        "context": [0.0, 0.0, 0.0],
    }


def test_recommend_user_route_forwards_context_to_service() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/recommend/user/new_user",
            params={"record_feedback": True, "context": "0.1,0.2,0.3"},
        )

    assert response.status_code == 200
    assert api_main.service.last_context == [0.1, 0.2, 0.3]
    assert response.json()["feedback"]["context"] == [0.1, 0.2, 0.3]


def test_bandit_status_route_reports_lifecycle() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/bandit/status")

    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert body["auto_sweep_threshold"] == 50
    assert body["snapshots_count"] == 1
    assert body["journal"] == {"length": 2, "pending": 0}
    assert body["state"]["arms"]["popular"]["selections"] == 2
    assert body["context_features"] == [
        "log_plays",
        "log_unique_artists",
        "mean_popularity_rank",
    ]


def test_bandit_update_route_folds_pending_feedback() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.post("/bandit/update")

    assert response.status_code == 200
    assert api_main.service.last_sweep_called is True
    assert response.json()["available"] is True


def test_bandit_update_route_matching_context_features() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.post(
            "/bandit/update",
            json={
                "context_features": [
                    "log_plays",
                    "log_unique_artists",
                    "mean_popularity_rank",
                ]
            },
        )

    assert response.status_code == 200
    assert api_main.service.last_sweep_called is True


def test_bandit_update_route_mismatched_context_features_is_unprocessable() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.post(
            "/bandit/update",
            json={"context_features": ["log_plays", "mean_popularity_rank"]},
        )

    assert response.status_code == 422
    assert "do not match the state's recorded feature set" in response.json()["detail"]


def test_bandit_update_route_missing_state_is_not_found() -> None:
    class NoStateService(FakeService):
        def sweep_bandit_feedback(
            self,
            *,
            context_features: list[str] | None = None,
            gamma: float | None = None,
        ) -> dict[str, object]:
            raise FileNotFoundError("bandit_state.json")

    with TestClient(api_main.app) as client:
        api_main.service = NoStateService()
        api_main.service_load_error = None

        response = client.post("/bandit/update")

    assert response.status_code == 404
    assert "Bandit state not found" in response.json()["detail"]


def test_bandit_update_route_corrupt_state_is_unprocessable() -> None:
    class CorruptStateService(FakeService):
        def sweep_bandit_feedback(
            self,
            *,
            context_features: list[str] | None = None,
            gamma: float | None = None,
        ) -> dict[str, object]:
            raise ValueError("Failed to parse bandit state")

    with TestClient(api_main.app) as client:
        api_main.service = CorruptStateService()
        api_main.service_load_error = None

        response = client.post("/bandit/update")

    assert response.status_code == 422
    assert "Failed to parse bandit state" in response.json()["detail"]


def test_maintenance_status_route() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/maintenance/status")

    assert response.status_code == 200
    body = response.json()
    assert body["active"] is True
    assert body["is_running"] is True
    assert body["sweeps_count"] == 3
    assert body["records_folded_count"] == 10


def test_trigger_fold_route() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.post("/maintenance/trigger")

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["records_folded_count"] == 2
    assert api_main.service.last_sweep_called is True


def test_bandit_snapshots_list_route() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/bandit/snapshots")

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert len(body["snapshots"]) == 1
    assert body["snapshots"][0]["label"] == "baseline"


def test_bandit_snapshots_create_route() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.post("/bandit/snapshots", json={"label": "baseline"})

    assert response.status_code == 201
    body = response.json()
    assert body["created"] is True
    assert "baseline" in body["filename"]


def test_bandit_snapshots_create_route_without_body() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.post("/bandit/snapshots")

    assert response.status_code == 201
    assert response.json()["created"] is True


def test_bandit_snapshots_create_route_missing_state_is_not_found() -> None:
    class NoStateSnapshotService(FakeService):
        def create_bandit_snapshot(self, label: str | None = None) -> Path:
            raise FileNotFoundError("reports/bandit_state.json not found")

    with TestClient(api_main.app) as client:
        api_main.service = NoStateSnapshotService()
        api_main.service_load_error = None

        response = client.post("/bandit/snapshots")

    assert response.status_code == 404
    assert "Bandit state not found" in response.json()["detail"]


def test_bandit_snapshots_create_route_corrupt_state_is_unprocessable() -> None:
    class CorruptSnapshotService(FakeService):
        def create_bandit_snapshot(self, label: str | None = None) -> Path:
            raise ValueError("Corrupt bandit state")

    with TestClient(api_main.app) as client:
        api_main.service = CorruptSnapshotService()
        api_main.service_load_error = None

        response = client.post("/bandit/snapshots")

    assert response.status_code == 422
    assert "Corrupt bandit state" in response.json()["detail"]


def test_bandit_drift_route_defaults_to_latest() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/bandit/drift")

    assert response.status_code == 200
    body = response.json()
    assert body["has_drift"] is False
    assert body["dominant_arm_a"] == "popular"
    assert "popular" in body["arms"]


def test_bandit_drift_route_with_reference() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/bandit/drift",
            params={"reference": "bandit_state_20260927T000000Z.json"},
        )

    assert response.status_code == 200
    assert response.json()["has_drift"] is False


def test_bandit_drift_route_missing_state_or_reference_is_not_found() -> None:
    class MissingReferenceService(FakeService):
        def compute_bandit_drift(
            self, reference_path: Path | str | None = None
        ) -> dict[str, object]:
            raise FileNotFoundError("Snapshot not found")

    with TestClient(api_main.app) as client:
        api_main.service = MissingReferenceService()
        api_main.service_load_error = None

        response = client.get("/bandit/drift?reference=nonexistent.json")

    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


def test_bandit_drift_route_corrupt_reference_is_unprocessable() -> None:
    class CorruptReferenceService(FakeService):
        def compute_bandit_drift(
            self, reference_path: Path | str | None = None
        ) -> dict[str, object]:
            raise ValueError("Invalid snapshot format")

    with TestClient(api_main.app) as client:
        api_main.service = CorruptReferenceService()
        api_main.service_load_error = None

        response = client.get("/bandit/drift")

    assert response.status_code == 422
    assert "Invalid snapshot format" in response.json()["detail"]


def test_recommend_user_route_rejects_malformed_context() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/recommend/user/new_user",
            params={"record_feedback": True, "context": "0.1,abc"},
        )

    assert response.status_code == 422


def test_recommend_user_route_no_feedback_by_default() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/recommend/user/user_1")

    assert response.status_code == 200
    assert response.json()["strategy"] == "hybrid_personalized"


def test_recommend_user_ltr_route_turns_value_errors_into_422() -> None:
    class FailingLtrService(FakeService):
        def recommend_user_ltr(
            self,
            user_id: str,
            top_k: int,
            include_listened: bool,
            diversity: float,
            popularity_penalty: float,
            novelty_weight: float = 0.0,
        ) -> dict[str, object]:
            raise ValueError("The LTR model is not available for this user.")

    with TestClient(api_main.app) as client:
        api_main.service = FailingLtrService()
        api_main.service_load_error = None

        response = client.get("/recommend/user/user_1/ltr")

    assert response.status_code == 422
    assert "LTR model is not available" in response.json()["detail"]


def test_artist_catalog_route_accepts_search_filters_and_pagination() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/catalog/artists",
            params={
                "query": "week",
                "genre": "pop",
                "country": "Canada",
                "offset": 0,
                "limit": 10,
            },
        )

    body = response.json()
    assert response.status_code == 200
    assert body["total"] == 1
    assert body["limit"] == 10
    assert body["filters"]["query"] == "week"
    assert body["filters"]["genre"] == "pop"
    assert body["artists"][0]["artist_id"] == "artist_1"


def test_recommend_profile_route_returns_content_profile() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.post(
            "/recommend/profile",
            json={
                "artist_ids": ["artist_1"],
                "genres": ["pop"],
                "top_k": 1,
                "explain": True,
            },
        )

    body = response.json()
    assert response.status_code == 200
    assert body["strategy"] == "content_profile"
    assert body["recommendations"][0]["reasons"]


def test_recommend_session_route_returns_session_recommendations() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.post(
            "/recommend/session",
            json={
                "user_id": "user_1",
                "artist_ids": ["artist_1"],
                "genres": ["pop"],
                "exclude_artist_ids": ["artist_2"],
                "top_k": 1,
                "content_weight": 0.35,
                "explain": True,
            },
        )

    body = response.json()
    assert response.status_code == 200
    assert body["strategy"] == "session_hybrid"
    assert body["content_weight"] == 0.35
    assert body["seed_artist_ids"] == ["artist_1"]
    assert body["excluded_artist_ids"] == ["artist_2"]
    assert body["recommendations"][0]["reasons"]


def test_recommendation_payload_text_is_trimmed() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.post(
            "/recommend/session",
            json={
                "user_id": " user_1 ",
                "artist_ids": [" artist_1 "],
                "genres": [" pop "],
                "exclude_artist_ids": [" artist_2 "],
            },
        )

    body = response.json()
    assert response.status_code == 200
    assert body["user_id"] == "user_1"
    assert body["seed_artist_ids"] == ["artist_1"]
    assert body["genres"] == ["pop"]
    assert body["excluded_artist_ids"] == ["artist_2"]


def test_content_similar_route_returns_content_similarity() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/content-similar-artists/artist_1",
            params={"top_k": 1, "explain": True},
        )

    body = response.json()
    assert response.status_code == 200
    assert body["strategy"] == "content_similarity"
    assert body["similar_artists"][0]["reasons"]


def test_missing_service_returns_training_error() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = None
        api_main.service_load_error = "Retrain the model."

        response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["detail"] == "Retrain the model."


def test_invalid_artifact_keeps_api_alive_but_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_to_load(_: type[api_main.RecommenderService]) -> None:
        raise ValueError("Artifact structure is invalid. Retrain the model.")

    monkeypatch.setattr(
        api_main.RecommenderService,
        "from_artifacts",
        classmethod(fail_to_load),
    )

    with TestClient(api_main.app) as client:
        liveness_response = client.get("/")
        readiness_response = client.get("/health")

    assert liveness_response.status_code == 200
    assert readiness_response.status_code == 503
    assert "Artifact structure is invalid" in readiness_response.json()["detail"]


@pytest.mark.parametrize(
    ("method", "path", "request_kwargs"),
    [
        ("get", "/popular-artists?top_k=0", {}),
        ("get", "/popular-artists?top_k=101", {}),
        ("get", "/catalog/artists?offset=-1", {}),
        ("get", "/catalog/artists?limit=101", {}),
        ("get", "/tracks/catalog?offset=-1", {}),
        ("get", "/tracks/catalog?limit=101", {}),
        ("get", "/recommend/user/user_1?diversity=1.1", {}),
        ("get", "/tracks/recommend/user_1?diversity=1.1", {}),
        ("get", "/tracks/recommend/user_1?popularity_penalty=-0.1", {}),
        ("get", "/similar-artists/artist_1?method=unknown", {}),
        (
            "post",
            "/recommend/profile",
            {"json": {"artist_ids": ["artist_1"], "top_k": 0}},
        ),
        (
            "post",
            "/recommend/profile",
            {"json": {"artist_ids": ["artist_1"], "top_k": 101}},
        ),
        (
            "post",
            "/recommend/session",
            {"json": {"genres": ["pop"], "popularity_penalty": -0.1}},
        ),
    ],
)
def test_routes_reject_invalid_ranking_parameters(
    method: str,
    path: str,
    request_kwargs: dict[str, object],
) -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.request(method, path, **request_kwargs)

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/recommend/profile", {"genres": [""]}),
        ("/recommend/profile", {"mood_tags": [" "]}),
        ("/recommend/profile", {"artist_ids": ["a" * 101]}),
        (
            "/recommend/profile",
            {"genres": ["pop"] * (api_main.MAX_REQUEST_VALUES + 1)},
        ),
        ("/recommend/session", {"user_id": " "}),
        (
            "/recommend/session",
            {"exclude_artist_ids": ["artist_1"] * (api_main.MAX_REQUEST_VALUES + 1)},
        ),
    ],
)
def test_recommendation_routes_reject_invalid_payload_text(
    path: str,
    payload: dict[str, object],
) -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.post(path, json=payload)

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            "/recommend/profile",
            {"artist_ids": ["artist_1"], "top_k": True},
        ),
        (
            "/recommend/profile",
            {"artist_ids": ["artist_1"], "explain": 1},
        ),
        (
            "/recommend/session",
            {"genres": ["pop"], "content_weight": True},
        ),
        (
            "/recommend/session",
            {"genres": ["pop"], "include_listened": "yes"},
        ),
        (
            "/recommend/session",
            {"genres": ["pop"], "content_weigth": 0.5},
        ),
    ],
)
def test_recommendation_routes_reject_coerced_or_unknown_fields(
    path: str,
    payload: dict[str, object],
) -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.post(path, json=payload)

    assert response.status_code == 422


class RaisingService:
    def close(self, timeout: float | None = 5.0) -> None:
        pass

    def __getattr__(self, _name: str) -> object:
        def raise_value_error(*_args: object, **_kwargs: object) -> None:
            raise ValueError("service operation failed")

        return raise_value_error


def test_metadata_route_returns_artifact_metadata() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/metadata")

    assert response.status_code == 200
    assert response.json()["version"] == "4.0"


def test_popular_artists_route_returns_recommendations() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/popular-artists", params={"top_k": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "popular_baseline"
    assert body["recommendations"][0]["artist_name"] == "A"


def test_similar_artists_route_returns_similar_artists() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/similar-artists/artist_1",
            params={"method": "hybrid", "top_k": 1, "explain": True},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "hybrid_similarity"
    assert body["similar_artists"][0]["reasons"]


def test_similar_artists_route_returns_404_for_unknown_artist() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = RaisingService()
        api_main.service_load_error = None

        response = client.get("/similar-artists/missing_artist")

    assert response.status_code == 404
    assert response.json()["detail"] == "service operation failed"


def test_content_similar_route_returns_404_for_unknown_artist() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = RaisingService()
        api_main.service_load_error = None

        response = client.get("/content-similar-artists/missing_artist")

    assert response.status_code == 404
    assert response.json()["detail"] == "service operation failed"


def test_track_recommend_route_returns_track_recommendations() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/tracks/recommend/user_1", params={"top_k": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "track_similarity"
    assert body["recommendations"][0]["track_id"] == "track_1"


def test_track_recommend_route_explains_reasons() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/tracks/recommend/user_1", params={"top_k": 1, "explain": True}
        )

    assert response.status_code == 200
    body = response.json()
    assert body["recommendations"][0]["reasons"] == ["Because you listened to Hit"]


def test_track_recommend_route_returns_422_for_unknown_user() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/tracks/recommend/ghost")

    assert response.status_code == 422
    assert "Unknown user_id" in response.json()["detail"]


def test_track_recommend_route_supports_hybrid_method() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/tracks/recommend/user_1",
            params={"top_k": 1, "method": "hybrid", "content_weight": 0.5},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["method"] == "hybrid"
    assert body["strategy"] == "track_hybrid"


def test_track_recommend_route_supports_ltr() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/tracks/recommend/user_1",
            params={"top_k": 1, "ltr": True},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "track_ltr"
    assert len(body["recommendations"]) == 1


def test_track_recommend_ltr_route() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/tracks/recommend/user_1/ltr", params={"top_k": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "track_ltr"
    assert len(body["recommendations"]) == 1


def test_track_recommend_route_rejects_invalid_method() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/tracks/recommend/user_1", params={"method": "bogus"})

    assert response.status_code == 422
    assert (
        "Input should be 'similarity' or 'hybrid'"
        in response.json()["detail"][0]["msg"]
    )


def test_similar_tracks_route_returns_similar_tracks() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/tracks/similar/track_1", params={"top_k": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "track_similarity"
    assert body["similar_tracks"][0]["track_id"] == "track_2"


def test_similar_tracks_route_returns_404_for_unknown_track() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/tracks/similar/track_missing")

    assert response.status_code == 404
    assert "Unknown track_id" in response.json()["detail"]


def test_track_catalog_route_accepts_search_filters_and_pagination() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get(
            "/tracks/catalog",
            params={"query": "hit 2", "artist": "Test Artist", "limit": 10},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["tracks"][0]["track_id"] == "track_2"
    assert body["has_more"] is False


def test_track_catalog_route_rejects_invalid_pagination() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/tracks/catalog", params={"offset": -1})

    assert response.status_code == 422


def test_popular_tracks_route_returns_hits() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/tracks/popular", params={"top_k": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "popular_baseline"
    assert body["recommendations"][0]["track_id"] == "track_1"


@pytest.mark.parametrize(
    ("method", "path", "request_kwargs"),
    [
        ("get", "/popular-artists", {}),
        ("get", "/catalog/artists", {}),
        ("get", "/recommend/user/user_1", {}),
        ("get", "/tracks/recommend/user_1", {}),
        ("get", "/tracks/recommend/user_1/ltr", {}),
        ("get", "/tracks/catalog", {}),
        ("post", "/recommend/profile", {"json": {}}),
        ("post", "/recommend/session", {"json": {}}),
    ],
)
def test_service_value_errors_become_http_422(
    method: str,
    path: str,
    request_kwargs: dict[str, object],
) -> None:
    with TestClient(api_main.app) as client:
        api_main.service = RaisingService()
        api_main.service_load_error = None

        response = client.request(method, path, **request_kwargs)

    assert response.status_code == 422
    assert response.json()["detail"] == "service operation failed"


def test_ablation_summary_route_returns_persisted_summary(
    tmp_path, monkeypatch
) -> None:
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "reports_loaded": 2,
                "ranking": [{"knob": "diversity", "mean_impact": 0.2}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(api_main, "ABLATION_SUMMARY_PATH", summary_path)

    with TestClient(api_main.app) as client:
        response = client.get("/evaluation/ablation-summary")

    assert response.status_code == 200
    assert response.json()["reports_loaded"] == 2
    assert response.json()["ranking"] == [{"knob": "diversity", "mean_impact": 0.2}]


def test_ablation_summary_route_returns_404_when_missing(tmp_path, monkeypatch) -> None:
    missing = tmp_path / "absent.json"
    monkeypatch.setattr(api_main, "ABLATION_SUMMARY_PATH", missing)

    with TestClient(api_main.app) as client:
        response = client.get("/evaluation/ablation-summary")

    assert response.status_code == 404
    assert "No aggregated ablation summary found" in response.json()["detail"]


def test_ablation_summary_route_returns_422_on_invalid_summary(
    tmp_path, monkeypatch
) -> None:
    summary_path = tmp_path / "summary.json"
    summary_path.write_text("not json", encoding="utf-8")
    monkeypatch.setattr(api_main, "ABLATION_SUMMARY_PATH", summary_path)

    with TestClient(api_main.app) as client:
        response = client.get("/evaluation/ablation-summary")

    assert response.status_code == 422
    assert "Failed to parse ablation summary" in response.json()["detail"]


def test_recommend_user_novelty_weight() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None
        response = client.get("/recommend/user/user_1?novelty_weight=0.35")

    assert response.status_code == 200
    assert response.json()["novelty_weight"] == 0.35


def test_recommend_tracks_novelty_weight() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None
        response = client.get("/tracks/recommend/user_1?novelty_weight=0.45")

    assert response.status_code == 200
    assert response.json()["novelty_weight"] == 0.45


def test_bandit_update_route_supports_gamma() -> None:
    fake_service = FakeService()
    with TestClient(api_main.app) as client:
        api_main.service = fake_service
        api_main.service_load_error = None
        response = client.post("/bandit/update", json={"gamma": 0.85})

    assert response.status_code == 200
    assert fake_service.last_gamma_passed == 0.85
    assert response.json()["gamma"] == 0.85


def test_bandit_update_route_rejects_out_of_range_gamma() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None
        response = client.post("/bandit/update", json={"gamma": 1.5})

    assert response.status_code == 422


def test_bandit_evaluate_off_policy_route_success() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None
        response = client.post(
            "/bandit/evaluate/off-policy",
            json={
                "target_policy": "epsilon_greedy",
                "min_propensity": 0.05,
                "ridge_lambda": 0.5,
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["target_policy"] == "epsilon_greedy"
    assert "metrics" in body
    assert body["summary"]["records_evaluated"] == 10


def test_bandit_evaluate_off_policy_route_not_found() -> None:
    class MissingJournalService(FakeService):
        def evaluate_bandit_off_policy(self, **kwargs: object) -> dict[str, object]:
            raise FileNotFoundError("Feedback journal not found: missing.jsonl")

    with TestClient(api_main.app) as client:
        api_main.service = MissingJournalService()
        api_main.service_load_error = None
        response = client.post("/bandit/evaluate/off-policy")
    assert response.status_code == 404
    assert "Feedback journal or policy not found" in response.json()["detail"]


def test_bandit_evaluate_off_policy_route_invalid_propensity() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None
        response = client.post(
            "/bandit/evaluate/off-policy",
            json={"min_propensity": -0.1},
        )
    assert response.status_code == 422


def test_bandit_evaluate_compare_route_success() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None
        response = client.post(
            "/bandit/evaluate/compare",
            json={
                "policies": ["linucb", "thompson_sampling"],
                "rounds": 10,
                "top_k": 3,
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["config"]["rounds"] == 10
    assert body["summary"]["champion"] == "thompson_sampling"


def test_bandit_evaluate_compare_route_not_found() -> None:
    class MissingInteractionsService(FakeService):
        def compare_bandit_policies(self, **kwargs: object) -> dict[str, object]:
            raise FileNotFoundError("Interactions data not found: missing.csv")

    with TestClient(api_main.app) as client:
        api_main.service = MissingInteractionsService()
        api_main.service_load_error = None
        response = client.post("/bandit/evaluate/compare")
    assert response.status_code == 404
    assert "Interactions data not found" in response.json()["detail"]


def test_bandit_evaluate_compare_route_invalid_rounds() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None
        response = client.post(
            "/bandit/evaluate/compare",
            json={"rounds": 0},
        )
    assert response.status_code == 422


def test_bandit_policy_derive_route_from_state_success() -> None:
    fake_service = FakeService()
    with TestClient(api_main.app) as client:
        api_main.service = fake_service
        api_main.service_load_error = None
        response = client.post(
            "/bandit/policy/derive",
            json={
                "temperature": 1.5,
                "temperature_decay": 0.02,
                "min_temperature": 0.05,
                "persist": False,
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["temperature"] == 1.5
    assert body["persisted"] is False
    assert "policy" in body
    assert body["policy"]["popular"] == 0.6


def test_bandit_policy_derive_route_with_persist() -> None:
    fake_service = FakeService()
    with TestClient(api_main.app) as client:
        api_main.service = fake_service
        api_main.service_load_error = None
        response = client.post(
            "/bandit/policy/derive",
            json={"persist": True},
        )
    assert response.status_code == 200
    assert response.json()["persisted"] is True
    assert fake_service.cold_start_policy["popular"] == 0.6


def test_bandit_policy_derive_route_not_found() -> None:
    class MissingStateService(FakeService):
        def derive_cold_start_policy_from_state(
            self, **kwargs: object
        ) -> dict[str, float]:
            raise FileNotFoundError("State file not found")

    with TestClient(api_main.app) as client:
        api_main.service = MissingStateService()
        api_main.service_load_error = None
        response = client.post(
            "/bandit/policy/derive",
            json={"from_state": "nonexistent_state.json"},
        )
    assert response.status_code == 404
    assert "Source state or report not found" in response.json()["detail"]


def test_bandit_policy_derive_route_invalid_temperature() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None
        response = client.post(
            "/bandit/policy/derive",
            json={"temperature": -1.0},
        )
    assert response.status_code == 422


def test_api_lifespan_closes_service(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_service = FakeService()

    def mock_load_service() -> None:
        api_main.service = fake_service
        api_main.service_load_error = None

    monkeypatch.setattr(api_main, "load_service", mock_load_service)
    with TestClient(api_main.app):
        assert fake_service.closed is False
    assert fake_service.closed is True


def test_bandit_snapshots_champion_tag_and_get() -> None:
    fake_service = FakeService()
    with TestClient(api_main.app) as client:
        api_main.service = fake_service
        api_main.service_load_error = None

        # Tag champion
        res_post = client.post(
            "/bandit/snapshots/champion",
            json={"snapshot_path": "reports/bandit_snapshots/snap_1.json"},
        )
        assert res_post.status_code == 200
        assert res_post.json()["tagged"] is True
        assert res_post.json()["is_champion"] is True

        # Get champion
        res_get = client.get("/bandit/snapshots/champion")
        assert res_get.status_code == 200
        assert res_get.json()["is_champion"] is True
        assert res_get.json()["filename"] == "bandit_state_champ.json"


def test_bandit_snapshots_champion_get_404_when_none() -> None:
    class NoChampionService(FakeService):
        def get_champion_snapshot(
            self, snapshot_dir: object = None
        ) -> dict[str, object] | None:
            return None

    with TestClient(api_main.app) as client:
        api_main.service = NoChampionService()
        api_main.service_load_error = None

        res = client.get("/bandit/snapshots/champion")
        assert res.status_code == 404
        assert "No champion snapshot found" in res.json()["detail"]


def test_bandit_drift_safety_route() -> None:
    fake_service = FakeService()
    with TestClient(api_main.app) as client:
        api_main.service = fake_service
        api_main.service_load_error = None

        # 1. Default payload
        res = client.post("/bandit/drift/safety")
        assert res.status_code == 200
        assert res.json()["is_safe"] is True
        assert "metrics" in res.json()

        # 2. Overridden thresholds
        res_override = client.post(
            "/bandit/drift/safety",
            json={
                "reference_snapshot": "ref.json",
                "max_l2_drift": 0.4,
                "min_cosine_similarity": 0.9,
                "max_reward_drop": 0.1,
                "allow_dominant_arm_change": False,
            },
        )
        assert res_override.status_code == 200
        assert res_override.json()["is_safe"] is True


def test_bandit_drift_safety_route_not_found() -> None:
    class MissingRefService(FakeService):
        def evaluate_bandit_drift_safety(
            self, *args: object, **kwargs: object
        ) -> dict[str, object]:
            raise FileNotFoundError("Reference snapshot missing")

    with TestClient(api_main.app) as client:
        api_main.service = MissingRefService()
        api_main.service_load_error = None

        res = client.post(
            "/bandit/drift/safety",
            json={"reference_snapshot": "missing.json"},
        )
        assert res.status_code == 404
        assert "Reference snapshot missing" in res.json()["detail"]


def test_bandit_rollback_route() -> None:
    fake_service = FakeService()
    with TestClient(api_main.app) as client:
        api_main.service = fake_service
        api_main.service_load_error = None

        res = client.post(
            "/bandit/rollback",
            json={
                "snapshot_path": "reports/champ.json",
                "update_active_policy": True,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["restored"] is True
        assert body["is_champion"] is True
        assert body["policy_updated"] is True


def test_bandit_rollback_route_not_found() -> None:
    class MissingSnapshotService(FakeService):
        def rollback_bandit_state(
            self, *args: object, **kwargs: object
        ) -> dict[str, object]:
            raise FileNotFoundError("Snapshot not found for rollback")

    with TestClient(api_main.app) as client:
        api_main.service = MissingSnapshotService()
        api_main.service_load_error = None

        res = client.post("/bandit/rollback")
        assert res.status_code == 404
        assert "Snapshot not found for rollback" in res.json()["detail"]


def test_health_route_includes_streaming_status() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["streaming_status"] == "healthy"


def test_health_streaming_route_healthy() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/health/streaming")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "healthy"
        assert body["reasons"] == []
        assert body["queue"]["running"] is True
        assert body["maintenance"]["total_sweeps"] == 1


def test_health_streaming_route_degraded() -> None:
    class DegradedService(FakeService):
        def streaming_health(self) -> dict[str, object]:
            return {
                "status": "degraded",
                "reasons": ["Queue saturation high: 85.0%"],
                "queue": {"running": True, "utilization_pct": 85.0},
                "maintenance": {"running": True},
                "drift": {"is_safe": True},
            }

    with TestClient(api_main.app) as client:
        api_main.service = DegradedService()
        api_main.service_load_error = None

        response = client.get("/health/streaming")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "degraded"
        assert len(body["reasons"]) == 1


def test_health_streaming_route_unhealthy_returns_503() -> None:
    class UnhealthyService(FakeService):
        def streaming_health(self) -> dict[str, object]:
            return {
                "status": "unhealthy",
                "reasons": ["Queue backpressure saturation (100.0%)"],
                "queue": {"running": False, "backpressure": True},
                "maintenance": {"running": False},
                "drift": {"is_safe": False},
            }

    with TestClient(api_main.app) as client:
        api_main.service = UnhealthyService()
        api_main.service_load_error = None

        response = client.get("/health/streaming")
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "unhealthy"
        assert "Queue backpressure saturation" in body["reasons"][0]


def test_health_streaming_route_service_unavailable() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = None
        api_main.service_load_error = "Model artifacts not found."

        response = client.get("/health/streaming")
        assert response.status_code == 503
        assert "Model artifacts not found" in response.json()["detail"]


def test_bandit_observability_route() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/bandit/observability")
        assert response.status_code == 200
        body = response.json()
        assert body["health"]["status"] == "healthy"
        assert body["state"]["available"] is True
        assert body["journal"]["total_records"] == 10
        assert body["snapshots"]["total_count"] == 1
        assert body["off_policy_evaluation"] is None


def test_bandit_observability_route_include_ope() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/bandit/observability?include_ope=true")
        assert response.status_code == 200
        body = response.json()
        assert body["off_policy_evaluation"] is not None
        assert body["off_policy_evaluation"]["available"] is True
        assert "ci_95" in body["off_policy_evaluation"]["metrics"]["ips"]


def test_bandit_observability_route_service_unavailable() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = None
        api_main.service_load_error = "Model artifacts not found."

        response = client.get("/bandit/observability")
        assert response.status_code == 503


def test_bandit_observability_route_not_found() -> None:
    class MissingStateService(FakeService):
        def bandit_observability(
            self, *, include_ope: bool = False
        ) -> dict[str, object]:
            raise FileNotFoundError("State file not found")

    with TestClient(api_main.app) as client:
        api_main.service = MissingStateService()
        api_main.service_load_error = None

        response = client.get("/bandit/observability")
        assert response.status_code == 404
        assert "State file not found" in response.json()["detail"]


def test_metrics_route_returns_prometheus_exposition() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
        assert "version=0.0.4" in response.headers["content-type"]

        content = response.text
        assert content.endswith("\n")
        assert "# HELP music_recommender_info" in content
        assert "music_recommender_up 1" in content
        assert "music_recommender_streaming_health" in content


def test_metrics_route_when_service_is_none() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = None
        api_main.service_load_error = "Model not trained."

        response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]

        content = response.text
        assert "# HELP music_recommender_info" in content
        assert "music_recommender_up 0" in content


def test_metrics_route_tracks_request_counts_and_latency() -> None:
    with TestClient(api_main.app) as client:
        api_main.service = FakeService()
        api_main.service_load_error = None

        # Issue several requests to populate telemetry
        client.get("/")
        client.get("/health")

        response = client.get("/metrics")
        assert response.status_code == 200
        content = response.text

        assert "# HELP music_recommender_http_requests_total" in content
        assert "music_recommender_http_requests_total" in content
        assert "# HELP music_recommender_http_request_duration_seconds" in content
        assert "music_recommender_http_request_duration_seconds_count" in content


def test_alerts_route_reports_service_down_when_service_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_main, "_fallback_alert_evaluator", AlertEvaluator())
    with TestClient(api_main.app) as client:
        api_main.service = None
        api_main.service_load_error = "Model not trained."

        first = client.get("/alerts")
        assert first.status_code == 200
        body = first.json()
        assert body["firing_count"] == 1
        firing = [a for a in body["alerts"] if a["status"] == "firing"]
        assert [a["alert"] for a in firing] == ["ServiceDown"]
        assert [t["event"] for t in body["transitions"]] == ["firing"]
        assert body["webhook_configured"] is False

        second = client.get("/alerts")
        assert second.json()["transitions"] == []


def test_alerts_route_delegates_to_service_and_honors_dispatch_flag() -> None:
    calls: list[bool] = []

    class AlertingService(FakeService):
        def evaluate_alerts(self, *, dispatch: bool = True) -> dict[str, object]:
            calls.append(dispatch)
            return {
                "alerts": [],
                "firing_count": 0,
                "transitions": [],
                "webhook_configured": True,
                "notifications_delivered": 0,
            }

    with TestClient(api_main.app) as client:
        api_main.service = AlertingService()
        assert client.get("/alerts").json()["webhook_configured"] is True
        assert client.get("/alerts?dispatch=false").status_code == 200
        assert calls == [True, False]


def test_alerts_webhook_and_history_alertmanager_payload() -> None:
    api_main._fallback_alert_history.clear()
    payload = {
        "version": "4",
        "status": "firing",
        "commonLabels": {"cluster": "prod-1"},
        "alerts": [
            {
                "status": "firing",
                "labels": {
                    "alertname": "ServiceDown",
                    "severity": "critical",
                },
                "annotations": {"summary": "API service unreachable."},
                "startsAt": "2026-10-24T10:00:00Z",
            },
            {
                "status": "firing",
                "labels": {
                    "alertname": "StreamingHealthUnhealthy",
                    "severity": "critical",
                },
                "annotations": {"summary": "Streaming pipeline unhealthy."},
                "startsAt": "2026-10-24T10:01:00Z",
            },
        ],
    }

    with TestClient(api_main.app) as client:
        orig = api_main.service
        try:
            api_main.service = None
            res = client.post("/alerts/webhook?channel=critical", json=payload)
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "received"
            assert data["count"] == 2
            assert data["channel"] == "critical"
            assert "ServiceDown" in data["alerts"]

            # Query history
            hist_res = client.get("/alerts/history")
            assert hist_res.status_code == 200
            hist = hist_res.json()
            assert hist["total"] == 2
            assert hist["events"][0]["alertname"] == "StreamingHealthUnhealthy"
            assert hist["events"][1]["alertname"] == "ServiceDown"

            # Filter by limit
            lim_res = client.get("/alerts/history?limit=1")
            assert lim_res.status_code == 200
            assert lim_res.json()["total"] == 1

            # Filter by channel
            ch_res = client.get("/alerts/history?channel=critical")
            assert ch_res.status_code == 200
            assert ch_res.json()["total"] == 2

            # Filter by non-existent channel
            none_res = client.get("/alerts/history?channel=warning")
            assert none_res.status_code == 200
            assert none_res.json()["total"] == 0
        finally:
            api_main.service = orig


def test_alerts_webhook_single_transition() -> None:
    api_main._fallback_alert_history.clear()
    payload = {
        "alert": "MaintenanceWorkerStopped",
        "event": "firing",
        "severity": "warning",
        "summary": "Worker stopped.",
        "metric": "music_recommender_maintenance_running",
        "labels": {"role": "worker"},
        "value": 0.0,
        "timestamp": "2026-10-24T10:05:00Z",
    }

    with TestClient(api_main.app) as client:
        orig = api_main.service
        try:
            api_main.service = None
            res = client.post("/alerts/webhook", json=payload)
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "received"
            assert data["count"] == 1
            assert data["alerts"] == ["MaintenanceWorkerStopped"]

            hist_res = client.get("/alerts/history?status=firing")
            assert hist_res.status_code == 200
            assert hist_res.json()["total"] == 1
            assert (
                hist_res.json()["events"][0]["alertname"] == "MaintenanceWorkerStopped"
            )
        finally:
            api_main.service = orig


def test_alerts_webhook_invalid_payload() -> None:
    with TestClient(api_main.app) as client:
        # Invalid JSON
        bad_json = client.post(
            "/alerts/webhook",
            content=b"not-json",
            headers={"Content-Type": "application/json"},
        )
        assert bad_json.status_code == 400

        # Non-dict JSON (e.g. list or string)
        bad_type = client.post("/alerts/webhook", json=["not", "a", "dict"])
        assert bad_type.status_code == 400


def test_alerts_dlq_capture_and_purge(tmp_path: Path) -> None:
    from music_recommender.alerting import AlertSpilloverStorage

    storage = AlertSpilloverStorage(storage_dir=tmp_path / "alerts")
    with TestClient(api_main.app) as client:
        orig_storage = api_main._fallback_storage
        try:
            api_main._fallback_storage = storage

            # 1. Post malformed JSON -> captured in DLQ
            res1 = client.post(
                "/alerts/webhook?channel=critical",
                content=b"malformed {json",
                headers={"Content-Type": "application/json"},
            )
            assert res1.status_code == 400

            # 2. Post non-dict payload -> captured in DLQ
            res2 = client.post("/alerts/webhook", json=["not", "a", "dict"])
            assert res2.status_code == 400

            # 3. GET /alerts/dlq
            res_dlq = client.get("/alerts/dlq")
            assert res_dlq.status_code == 200
            dlq_data = res_dlq.json()
            assert dlq_data["total"] == 2
            reasons = [r["reason"] for r in dlq_data["records"]]
            assert "malformed_json" in reasons
            assert "invalid_payload_type" in reasons

            # 4. DELETE /alerts/dlq
            res_purge = client.delete("/alerts/dlq")
            assert res_purge.status_code == 200
            assert res_purge.json()["status"] == "purged"
            assert res_purge.json()["purged_count"] == 2

            # 5. Verify empty now
            res_empty = client.get("/alerts/dlq")
            assert res_empty.json()["total"] == 0
        finally:
            api_main._fallback_storage = orig_storage


def test_alerts_history_include_spillover() -> None:
    with TestClient(api_main.app) as client:
        res = client.get("/alerts/history?include_spillover=true")
        assert res.status_code == 200
        data = res.json()
        assert data["spillover_included"] is True
        assert "events" in data


def test_alerts_replay_endpoint() -> None:
    payload = {
        "events": [
            {
                "alert": "SyntheticReplayAlert1",
                "event": "firing",
                "severity": "critical",
            },
            {
                "alert": "SyntheticReplayAlert2",
                "event": "resolved",
                "severity": "warning",
            },
        ]
    }
    with TestClient(api_main.app) as client:
        # Dry-run replay
        res_dry = client.post("/alerts/replay?dry_run=true", json=payload)
        assert res_dry.status_code == 200
        dry_data = res_dry.json()
        assert dry_data["status"] == "dry_run"
        assert dry_data["replayed_count"] == 2
        assert "SyntheticReplayAlert1" in dry_data["alerts"]

        # Real replay
        res_live = client.post("/alerts/replay", json=payload)
        assert res_live.status_code == 200
        live_data = res_live.json()
        assert live_data["status"] == "replayed"
        assert live_data["replayed_count"] == 2

        # Invalid replay payloads
        res_bad1 = client.post("/alerts/replay", json={"no_events": 123})
        assert res_bad1.status_code == 400

        res_bad2 = client.post("/alerts/replay", json={"events": "not-a-list"})
        assert res_bad2.status_code == 400


def test_metrics_influxdb_endpoint() -> None:
    with TestClient(api_main.app) as client:
        res = client.get("/metrics/influxdb?measurement=custom_meas")
        assert res.status_code == 200
        assert "text/plain" in res.headers["content-type"]
        body = res.text
        assert "custom_meas," in body or "custom_meas " in body
        assert "music_recommender_up=" in body


def test_metrics_push_endpoint() -> None:
    with TestClient(api_main.app) as client:
        # Dry-run push
        res = client.post(
            "/metrics/push",
            json={
                "endpoint_url": "http://collector.example.com/api/v2/write",
                "protocol": "influxdb",
                "dry_run": True,
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert data["samples_pushed"] > 0
        assert data["protocol"] == "influxdb"

        # Missing endpoint_url
        res_missing = client.post("/metrics/push", json={"protocol": "influxdb"})
        assert res_missing.status_code == 400

        # Invalid URL scheme
        res_bad_url = client.post(
            "/metrics/push",
            json={"endpoint_url": "ftp://collector.example.com"},
        )
        assert res_bad_url.status_code == 400


def test_alerts_correlation_get_and_post_endpoints() -> None:
    with TestClient(api_main.app) as client:
        # 1. GET /alerts/correlation
        res_get = client.get("/alerts/correlation?limit=20&window_seconds=300")
        assert res_get.status_code == 200
        get_data = res_get.json()
        assert "root_causes" in get_data
        assert "symptoms" in get_data
        assert "causal_chains" in get_data
        assert "summary" in get_data

        # 2. POST /alerts/correlate
        batch = {
            "alerts": [
                {"alertname": "MaintenanceWorkerStopped", "status": "firing"},
                {"alertname": "StreamingQueueHighUtilization", "status": "firing"},
                {"alertname": "StreamingRecordsDropped", "status": "firing"},
            ]
        }
        res_post = client.post("/alerts/correlate?window_seconds=300", json=batch)
        assert res_post.status_code == 200
        post_data = res_post.json()
        assert "MaintenanceWorkerStopped" in post_data["root_causes"]
        assert "StreamingQueueHighUtilization" in post_data["symptoms"]
        assert "StreamingRecordsDropped" in post_data["symptoms"]
        assert post_data["total_active_alerts"] == 3

        # 3. Invalid POST /alerts/correlate payload
        res_bad = client.post("/alerts/correlate", json={"no_alerts": True})
        assert res_bad.status_code == 400

        res_bad2 = client.post("/alerts/correlate", json={"alerts": "not-a-list"})
        assert res_bad2.status_code == 400


def test_alerts_storage_stats_and_rotation_endpoints() -> None:
    with TestClient(api_main.app) as client:
        # GET /alerts/storage/stats
        res_stats = client.get("/alerts/storage/stats")
        assert res_stats.status_code == 200
        stats = res_stats.json()
        assert "spillover_count" in stats
        assert "dlq_count" in stats
        assert "spillover_rotations" in stats
        assert "dlq_rotations" in stats

        # POST /alerts/rotate
        res_rot = client.post("/alerts/rotate?max_backups=3&max_age_days=10")
        assert res_rot.status_code == 200
        data_rot = res_rot.json()
        assert "status" in data_rot
        assert "pruned_files" in data_rot


def test_alerts_dlq_retry_and_archive_endpoints() -> None:
    with TestClient(api_main.app) as client:
        # POST /alerts/dlq/retry with dry_run
        res_retry = client.post("/alerts/dlq/retry?dry_run=true&max_retries=2")
        assert res_retry.status_code == 200
        retry_data = res_retry.json()
        assert retry_data["dry_run"] is True
        assert "total_scanned" in retry_data

        # GET /alerts/archive
        res_arch_tar = client.get("/alerts/archive?format=tar.gz")
        assert res_arch_tar.status_code == 200
        assert len(res_arch_tar.content) > 0
        assert "gzip" in res_arch_tar.headers.get("content-type", "")

        res_arch_zip = client.get("/alerts/archive?format=zip")
        assert res_arch_zip.status_code == 200
        assert len(res_arch_zip.content) > 0
        assert "zip" in res_arch_zip.headers.get("content-type", "")

        # Invalid format
        res_arch_bad = client.get("/alerts/archive?format=rar")
        assert res_arch_bad.status_code == 422


def test_alerts_throttling_stats_and_reset_endpoints() -> None:
    with TestClient(api_main.app) as client:
        res_stats = client.get("/alerts/throttling/stats")
        assert res_stats.status_code == 200
        stats = res_stats.json()
        assert "total_evaluated" in stats
        assert "allowed_count" in stats
        assert "config" in stats

        res_reset = client.post("/alerts/throttling/reset")
        assert res_reset.status_code == 200
        assert res_reset.json()["status"] == "ok"


def test_alerts_gateway_test_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from music_recommender import alerting

    # Mock _send_http_request
    def mock_send(
        url: str,
        body: bytes,
        headers: dict[str, str],
        timeout: float,
        method: str = "POST",
    ) -> tuple[int, str]:
        return 202, '{"status": "success"}'

    monkeypatch.setattr(alerting, "_send_http_request", mock_send)

    with TestClient(api_main.app) as client:
        # Invalid gateway
        res_invalid = client.post(
            "/alerts/gateway/test",
            json={"gateway": "invalid_gw"},
        )
        assert res_invalid.status_code == 400

        # PagerDuty without routing key
        res_pd_nokey = client.post(
            "/alerts/gateway/test",
            json={"gateway": "pagerduty"},
        )
        assert res_pd_nokey.status_code == 400

        # PagerDuty with routing key
        res_pd = client.post(
            "/alerts/gateway/test",
            json={
                "gateway": "pagerduty",
                "routing_key": "pd-test-key",
                "alertname": "TestHighLatency",
                "severity": "critical",
            },
        )
        assert res_pd.status_code == 200
        data_pd = res_pd.json()
        assert data_pd["gateway"] == "pagerduty"
        assert data_pd["success"] is True

        # Opsgenie without api key
        res_og_nokey = client.post(
            "/alerts/gateway/test",
            json={"gateway": "opsgenie"},
        )
        assert res_og_nokey.status_code == 400

        # Opsgenie with api key
        res_og = client.post(
            "/alerts/gateway/test",
            json={
                "gateway": "opsgenie",
                "api_key": "genie-key-123",
                "alertname": "TestCpuSpike",
            },
        )
        assert res_og.status_code == 200
        data_og = res_og.json()
        assert data_og["gateway"] == "opsgenie"
        assert data_og["success"] is True


def test_alerts_remediation_and_circuit_breaker_routes() -> None:
    with TestClient(api_main.app) as client:
        # 1. Test with FakeService loaded
        api_main.service = FakeService()
        api_main.service_load_error = None

        # GET /alerts/remediation/rules
        res_rules = client.get("/alerts/remediation/rules")
        assert res_rules.status_code == 200
        data_rules = res_rules.json()
        assert data_rules["count"] >= 1
        assert any(
            r["rule_name"] == "StreamingQueueHighUtilization"
            for r in data_rules["rules"]
        )

        # GET /alerts/remediation/history
        res_hist = client.get("/alerts/remediation/history?limit=10")
        assert res_hist.status_code == 200
        data_hist = res_hist.json()
        assert data_hist["count"] >= 1
        assert data_hist["history"][0]["action_type"] == "flush_feedback_queue"

        # POST /alerts/remediation/trigger (dry run)
        res_trig_dry = client.post(
            "/alerts/remediation/trigger",
            json={
                "rule_name": "test-manual",
                "action_type": "flush_feedback_queue",
                "parameters": {"timeout": 2.5},
                "dry_run": True,
            },
        )
        assert res_trig_dry.status_code == 200
        assert res_trig_dry.json()["result"]["status"] == "dry_run"

        # POST /alerts/remediation/trigger (executed)
        res_trig = client.post(
            "/alerts/remediation/trigger",
            json={
                "rule_name": "test-manual",
                "action_type": "rotate_alert_storage",
            },
        )
        assert res_trig.status_code == 200
        assert res_trig.json()["result"]["status"] == "executed"

        # GET /alerts/circuit-breaker/stats
        res_cb = client.get("/alerts/circuit-breaker/stats")
        assert res_cb.status_code == 200
        assert "circuit_breakers" in res_cb.json()
        assert "webhook" in res_cb.json()["circuit_breakers"]

        # POST /alerts/circuit-breaker/reset
        res_cb_reset = client.post("/alerts/circuit-breaker/reset")
        assert res_cb_reset.status_code == 200
        assert res_cb_reset.json()["status"] == "ok"

        # 2. Test fallback mode when service is None
        api_main.service = None
        api_main.service_load_error = "Service offline"

        res_rules_fallback = client.get("/alerts/remediation/rules")
        assert res_rules_fallback.status_code == 200
        assert res_rules_fallback.json()["count"] >= 1

        res_hist_fallback = client.get("/alerts/remediation/history")
        assert res_hist_fallback.status_code == 200

        res_trig_fallback = client.post(
            "/alerts/remediation/trigger",
            json={
                "rule_name": "fallback-test",
                "action_type": "flush_feedback_queue",
            },
        )
        assert res_trig_fallback.status_code == 200

        res_cb_fallback = client.get("/alerts/circuit-breaker/stats")
        assert res_cb_fallback.status_code == 200

        res_reset_fallback = client.post("/alerts/circuit-breaker/reset")
        assert res_reset_fallback.status_code == 200


def test_api_alert_silences_and_maintenance_endpoints() -> None:
    service = FakeService()
    with TestClient(api_main.app) as client:
        api_main.service = service
        api_main.service_load_error = None

        # 1. Silences with service
        res_list = client.get("/alerts/silences")
        assert res_list.status_code == 200
        assert res_list.json()["count"] == 0

        res_create = client.post(
            "/alerts/silences",
            json={
                "silence_id": "sil-api-1",
                "matchers": [{"name": "alertname", "value": "HighLatency"}],
                "duration_seconds": 3600.0,
                "author": "api-tester",
                "comment": "Testing silences API",
            },
        )
        assert res_create.status_code == 200
        assert res_create.json()["status"] == "ok"
        assert res_create.json()["silence"]["silence_id"] == "sil-api-1"

        res_list_active = client.get("/alerts/silences?active_only=true")
        assert res_list_active.status_code == 200
        assert res_list_active.json()["count"] == 1

        res_del = client.delete("/alerts/silences/sil-api-1")
        assert res_del.status_code == 200
        assert res_del.json()["removed"] is True

        res_del_404 = client.delete("/alerts/silences/sil-api-1")
        assert res_del_404.status_code == 404

        # 2. Maintenance windows with service
        res_mw_list = client.get("/alerts/maintenance")
        assert res_mw_list.status_code == 200
        assert res_mw_list.json()["count"] == 0

        res_mw_create = client.post(
            "/alerts/maintenance",
            json={
                "window_id": "mw-api-1",
                "name": "DB Migration",
                "duration_seconds": 7200.0,
                "suppress_all": True,
                "author": "sre",
                "description": "Database schema migration",
            },
        )
        assert res_mw_create.status_code == 200
        assert res_mw_create.json()["status"] == "ok"
        assert res_mw_create.json()["maintenance_window"]["window_id"] == "mw-api-1"

        res_mw_list_active = client.get("/alerts/maintenance?active_only=true")
        assert res_mw_list_active.status_code == 200
        assert res_mw_list_active.json()["count"] == 1

        res_mw_del = client.delete("/alerts/maintenance/mw-api-1")
        assert res_mw_del.status_code == 200
        assert res_mw_del.json()["cancelled"] is True

        res_mw_del_404 = client.delete("/alerts/maintenance/mw-api-1")
        assert res_mw_del_404.status_code == 404

        # 3. Fallback mode tests (when service is None)
        api_main.service = None
        api_main.service_load_error = "Service offline"

        res_fallback_create = client.post(
            "/alerts/silences",
            json={
                "silence_id": "sil-fb-1",
                "matchers": [{"name": "severity", "value": "warning"}],
                "duration_seconds": 600.0,
            },
        )
        assert res_fallback_create.status_code == 200
        assert client.get("/alerts/silences").json()["count"] >= 1
        assert client.delete("/alerts/silences/sil-fb-1").status_code == 200

        res_mw_fb = client.post(
            "/alerts/maintenance",
            json={
                "window_id": "mw-fb-1",
                "name": "Fallback Maintenance",
                "duration_seconds": 1800.0,
            },
        )
        assert res_mw_fb.status_code == 200
        assert client.get("/alerts/maintenance").json()["count"] >= 1
        assert client.delete("/alerts/maintenance/mw-fb-1").status_code == 200


def test_alerts_analytics_routes() -> None:
    from music_recommender.alerting import (
        AlertRule,
        AlertSeverity,
        AlertTransition,
    )

    fake = FakeService()
    rule = AlertRule(
        name="LatencyHigh",
        metric="http_latency",
        comparator=">",
        threshold=0.5,
        severity=AlertSeverity.WARNING,
        summary="Latency high",
    )
    t_fire = AlertTransition(rule, "firing", 0.8, "T1")
    t_res = AlertTransition(rule, "resolved", 0.2, "T2")
    fake.incident_tracker.record_transition(t_fire, now=100.0)
    fake.incident_tracker.record_transition(t_res, now=160.0)

    with TestClient(api_main.app) as client:
        # 1. With active service
        api_main.service = fake
        api_main.service_load_error = None

        res_analytics = client.get("/alerts/analytics")
        assert res_analytics.status_code == 200
        data_a = res_analytics.json()
        assert data_a["total_incidents"] == 1
        assert data_a["resolved_incidents"] == 1
        assert "LatencyHigh" in data_a["rules"]
        assert data_a["rules"]["LatencyHigh"]["mttr_seconds"] == 60.0

        res_incidents = client.get("/alerts/analytics/incidents")
        assert res_incidents.status_code == 200
        data_i = res_incidents.json()
        assert data_i["count"] == 1
        assert data_i["incidents"][0]["rule_name"] == "LatencyHigh"

        res_active_i = client.get("/alerts/analytics/incidents?active_only=true")
        assert res_active_i.status_code == 200
        assert res_active_i.json()["count"] == 0

        res_slo = client.get("/alerts/analytics/slo")
        assert res_slo.status_code == 200
        data_slo = res_slo.json()
        assert "LatencyHigh" in data_slo["rules"]
        assert data_slo["rules"]["LatencyHigh"]["slo_target_pct"] == 99.9

        # 2. In fallback mode (service is None)
        api_main.service = None
        api_main.service_load_error = "Offline"

        res_fb_analytics = client.get("/alerts/analytics")
        assert res_fb_analytics.status_code == 200

        res_fb_incidents = client.get("/alerts/analytics/incidents")
        assert res_fb_incidents.status_code == 200

        res_fb_slo = client.get("/alerts/analytics/slo")
        assert res_fb_slo.status_code == 200


def test_trace_context_middleware_lifecycle() -> None:
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from api.middleware import TraceContextMiddleware
    from music_recommender.tracing import DistributedTracer, SpanStatus

    tracer = DistributedTracer()

    async def hello(request):
        return JSONResponse({"message": "hello"})

    async def fail(request):
        return JSONResponse({"error": "server exploded"}, status_code=500)

    app = Starlette(
        routes=[
            Route("/hello", hello),
            Route("/fail", fail),
        ]
    )
    app.add_middleware(TraceContextMiddleware, tracer=tracer)
    client = TestClient(app)

    # 1. Request without headers creates root trace
    res1 = client.get("/hello")
    assert res1.status_code == 200
    assert "traceparent" in res1.headers
    assert "x-trace-id" in res1.headers
    assert "x-span-id" in res1.headers
    trace_id_1 = res1.headers["x-trace-id"]
    spans_1 = tracer.get_trace(trace_id_1)
    assert len(spans_1) == 1
    assert spans_1[0].name == "GET /hello"
    assert spans_1[0].status == SpanStatus.OK

    # 2. Request with W3C traceparent header propagates context
    parent_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    parent_span_id = "00f067aa0ba902b7"
    header_val = f"00-{parent_trace_id}-{parent_span_id}-01"

    res2 = client.get(
        "/hello",
        headers={"traceparent": header_val, "tracestate": "congo=test"},
    )
    assert res2.status_code == 200
    assert res2.headers["x-trace-id"] == parent_trace_id
    assert res2.headers["tracestate"] == "congo=test"
    spans_2 = tracer.get_trace(parent_trace_id)
    assert len(spans_2) == 1
    assert spans_2[0].parent_span_id == parent_span_id

    # 3. Request resulting in 500 records error status on span
    res3 = client.get("/fail")
    assert res3.status_code == 500
    trace_id_3 = res3.headers["x-trace-id"]
    spans_3 = tracer.get_trace(trace_id_3)
    assert len(spans_3) == 1
    assert spans_3[0].status == SpanStatus.ERROR
    assert "HTTP 500" in (spans_3[0].status_message or "")


def test_traces_api_endpoints() -> None:
    client = TestClient(api_main.app)

    # 1. Trigger request that generates a trace
    res_root = client.get("/")
    assert res_root.status_code == 200
    assert "x-trace-id" in res_root.headers
    trace_id = res_root.headers["x-trace-id"]
    assert len(trace_id) == 32

    # 2. Search traces
    res_list = client.get("/traces")
    assert res_list.status_code == 200
    data_list = res_list.json()
    assert data_list["count"] >= 1
    assert any(s["trace_id"] == trace_id for s in data_list["spans"])

    # 3. Retrieve specific trace
    res_detail = client.get(f"/traces/{trace_id}")
    assert res_detail.status_code == 200
    data_detail = res_detail.json()
    assert data_detail["trace_id"] == trace_id
    assert data_detail["span_count"] >= 1

    # 4. Non-existent trace returns 404
    res_404 = client.get("/traces/00000000000000000000000000000000")
    assert res_404.status_code == 404

    # 5. OTLP traces export
    res_otlp = client.get(f"/traces/export/otlp?trace_id={trace_id}")
    assert res_otlp.status_code == 200
    otlp_data = res_otlp.json()
    assert "resourceSpans" in otlp_data
    assert len(otlp_data["resourceSpans"]) >= 1

    # 6. Correlate alert with traces
    res_corr = client.post(
        "/traces/correlate/alert",
        json={"alert_name": "HealthCheckAnomaly", "window_seconds": 180.0},
    )
    assert res_corr.status_code == 200
    corr_data = res_corr.json()
    assert corr_data["alert_name"] == "HealthCheckAnomaly"
    assert corr_data["matched_spans_count"] >= 1

    # 7. Invalid correlation payload fails validation
    res_bad = client.post(
        "/traces/correlate/alert",
        json={"alert_name": "", "window_seconds": -5.0},
    )
    assert res_bad.status_code == 422


def test_rate_limit_middleware_enforcement() -> None:
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from api.middleware import RateLimitMiddleware
    from music_recommender.ratelimit import (
        DEFAULT_TIER_POLICIES,
        QuotaPolicy,
        RateLimiterEngine,
        TenantTier,
    )

    now = [1000.0]
    policies = {
        TenantTier.FREE: QuotaPolicy(
            tier=TenantTier.FREE,
            requests_per_second=1.0,
            burst_capacity=2,
            window_seconds=60,
            max_requests_per_window=50,
            daily_quota=500,
        ),
        TenantTier.PRO: DEFAULT_TIER_POLICIES[TenantTier.PRO],
        TenantTier.ENTERPRISE: DEFAULT_TIER_POLICIES[TenantTier.ENTERPRISE],
    }
    engine = RateLimiterEngine(
        policies=policies,
        enabled=True,
        time_fn=lambda: now[0],
    )

    async def ping(request):
        return JSONResponse({"ok": True})

    async def health(request):
        return JSONResponse({"status": "healthy"})

    app = Starlette(
        routes=[
            Route("/ping", ping),
            Route("/health", health),
        ]
    )
    app.add_middleware(RateLimitMiddleware, rate_limiter=engine, enabled=True)
    client = TestClient(app)

    # Exempt path bypasses rate limiting
    health_res = client.get("/health", headers={"X-Tenant-ID": "t-mw"})
    assert health_res.status_code == 200
    assert "x-ratelimit-limit" not in health_res.headers

    # Burst capacity = 2 -> first two succeed with X-RateLimit-* headers
    r1 = client.get("/ping", headers={"X-Tenant-ID": "t-mw"})
    assert r1.status_code == 200
    assert r1.headers["x-ratelimit-limit"] == "2"
    assert r1.headers["x-ratelimit-remaining"] == "1"

    r2 = client.get("/ping", headers={"X-Tenant-ID": "t-mw"})
    assert r2.status_code == 200
    assert r2.headers["x-ratelimit-remaining"] == "0"

    # 3rd request is rejected with 429 and Retry-After
    r3 = client.get("/ping", headers={"X-Tenant-ID": "t-mw"})
    assert r3.status_code == 429
    assert "retry-after" in r3.headers
    payload = r3.json()
    assert payload["tenant_id"] == "t-mw"
    assert payload["reason"] == "token_bucket_exhausted"


def test_ratelimit_api_endpoints() -> None:
    from music_recommender.ratelimit import RateLimiterEngine, set_global_rate_limiter

    original_service = api_main.service
    engine = RateLimiterEngine(enabled=False)
    set_global_rate_limiter(engine)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. Upgrade tenant tier via API
        tier_res = client.post(
            "/ratelimit/tenants/api-tenant/tier",
            json={"tier": "enterprise"},
        )
        assert tier_res.status_code == 200
        assert tier_res.json()["policy"]["tier"] == "enterprise"

        # 2. Invalid tier fails validation (422)
        bad_res = client.post(
            "/ratelimit/tenants/api-tenant/tier",
            json={"tier": "platinum"},
        )
        assert bad_res.status_code == 422

        # 3. Extra field rejected by ConfigDict(extra="forbid")
        extra_res = client.post(
            "/ratelimit/tenants/api-tenant/tier",
            json={"tier": "pro", "unknown": 1},
        )
        assert extra_res.status_code == 422

        # 4. Block, inspect stats & tenant quota, then unblock
        engine.block_tenant("api-tenant", duration_seconds=60.0, reason="test")
        quota_res = client.get("/ratelimit/tenants/api-tenant")
        assert quota_res.status_code == 200
        assert quota_res.json()["blocked"] is True

        stats_res = client.get("/ratelimit/stats")
        assert stats_res.status_code == 200
        assert stats_res.json()["blocked_tenants"] >= 1

        unblock_res = client.post("/ratelimit/tenants/api-tenant/unblock")
        assert unblock_res.status_code == 200
        assert unblock_res.json()["unblocked"] is True
        assert unblock_res.json()["was_blocked"] is True
    finally:
        api_main.service = original_service


def test_canary_api_endpoints() -> None:
    from music_recommender.canary import ShadowCanaryRouter, set_global_canary_router

    original_service = api_main.service
    router = ShadowCanaryRouter()
    set_global_canary_router(router)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. Configure canary & shadow
        cfg_res = client.post(
            "/canary/configure",
            json={
                "canary_weight": 0.2,
                "shadow_enabled": True,
                "shadow_sample_rate": 0.5,
                "candidate_version": "v2-api",
            },
        )
        assert cfg_res.status_code == 200
        assert cfg_res.json()["policy"]["canary_weight"] == 0.2
        assert cfg_res.json()["policy"]["mode"] == "canary"

        # 2. Invalid weight & mode fail validation (422)
        assert (
            client.post("/canary/configure", json={"canary_weight": 1.5}).status_code
            == 422
        )
        assert (
            client.post("/canary/configure", json={"mode": "unknown"}).status_code
            == 422
        )
        assert (
            client.post("/canary/configure", json={"extra_field": 1}).status_code == 422
        )

        # 3. Inspect status & evaluate guardrails
        status_res = client.get("/canary/status")
        assert status_res.status_code == 200
        assert status_res.json()["policy"]["candidate_version"] == "v2-api"

        eval_res = client.post("/canary/evaluate", json={"auto_rollback": False})
        assert eval_res.status_code == 200
        assert eval_res.json()["evaluation"]["status"] == "insufficient_data"

        # 4. Rollback & promote
        rb_res = client.post("/canary/rollback", json={"reason": "api_test"})
        assert rb_res.status_code == 200
        assert rb_res.json()["rolled_back"] is True
        assert rb_res.json()["policy"]["mode"] == "rolled_back"

        prom_res = client.post("/canary/promote")
        assert prom_res.status_code == 200
        assert prom_res.json()["promoted"] is True
        assert prom_res.json()["policy"]["canary_weight"] == 1.0
    finally:
        api_main.service = original_service


def test_drift_api_endpoints() -> None:
    from music_recommender.feature_drift import (
        DriftMonitorConfig,
        FeatureDriftMonitor,
        set_global_drift_monitor,
    )

    original_service = api_main.service
    monitor = FeatureDriftMonitor(config=DriftMonitorConfig(min_samples=5))
    set_global_drift_monitor(monitor)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. Register baseline & record drifted observations
        base_res = client.post(
            "/drift/baseline",
            json={
                "feature_name": "log_plays",
                "values": [1.0, 2.0, 3.0, 4.0, 5.0],
                "bins": 5,
            },
        )
        assert base_res.status_code == 200
        assert base_res.json()["name"] == "log_plays"

        obs_res = client.post(
            "/drift/observe",
            json={"feature_name": "log_plays", "values": [20.0] * 10},
        )
        assert obs_res.status_code == 200
        assert obs_res.json()["observation_count"] == 10

        # 2. Validation errors (422)
        assert (
            client.post(
                "/drift/baseline",
                json={"feature_name": "", "values": [1.0]},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/drift/observe",
                json={"feature_name": "x", "values": [1.0], "extra": 1},
            ).status_code
            == 422
        )

        # 3. Evaluate, inspect status, and acknowledge retrain
        eval_res = client.post("/drift/evaluate", json={"record_trigger": True})
        assert eval_res.status_code == 200
        assert eval_res.json()["decision"]["should_retrain"] is True

        status_res = client.get("/drift/status")
        assert status_res.status_code == 200
        assert status_res.json()["baseline_count"] == 1

        ack_res = client.post(
            "/drift/acknowledge-retrain",
            json={"clear_observations": True},
        )
        assert ack_res.status_code == 200
        assert ack_res.json()["acknowledged"] is True
    finally:
        api_main.service = original_service


def test_replication_api_endpoints() -> None:
    from music_recommender.replication import (
        MultiRegionReplicator,
        set_global_replicator,
    )

    original_service = api_main.service
    rep = MultiRegionReplicator()
    set_global_replicator(rep)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. Register two regions
        r1 = client.post(
            "/replication/regions",
            json={
                "region_id": "us-east-1",
                "endpoint_url": "https://us-east.example.com",
                "priority": 1,
            },
        )
        assert r1.status_code == 200
        assert r1.json()["region_id"] == "us-east-1"

        r2 = client.post(
            "/replication/regions",
            json={
                "region_id": "eu-west-1",
                "endpoint_url": "https://eu-west.example.com",
                "priority": 2,
            },
        )
        assert r2.status_code == 200

        # 2. Invalid URL / extra field rejected (422)
        assert (
            client.post(
                "/replication/regions",
                json={"region_id": "bad", "endpoint_url": "ftp://invalid"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/replication/regions",
                json={
                    "region_id": "bad",
                    "endpoint_url": "https://x.com",
                    "extra": 1,
                },
            ).status_code
            == 422
        )

        # 3. Publish & sync, inspect status, and geo-route
        sync_res = client.post(
            "/replication/sync",
            json={"model_version": "v2.5.0"},
        )
        assert sync_res.status_code == 200
        assert len(sync_res.json()["synced_regions"]) == 2

        status_res = client.get("/replication/status")
        assert status_res.status_code == 200
        assert status_res.json()["regions_synced"] == 2

        route_res = client.post(
            "/replication/route",
            json={"preferred_region": "us-east-1"},
        )
        assert route_res.status_code == 200
        assert route_res.json()["target_region"] == "us-east-1"
        assert route_res.json()["cache_hit"] is True
    finally:
        api_main.service = original_service


def test_explainability_api_endpoints() -> None:
    from music_recommender.explainability import (
        ExplainabilityEngine,
        set_global_explainability_engine,
    )

    original_service = api_main.service
    engine = ExplainabilityEngine()
    set_global_explainability_engine(engine)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. Update & get user preferences
        upd = client.post(
            "/explain/preferences/u_api",
            json={
                "boosted_genres": {"pop": 0.4},
                "muted_genres": ["metal"],
                "blocked_artists": ["a_bad"],
                "content_weight_override": 0.5,
            },
        )
        assert upd.status_code == 200
        assert upd.json()["boosted_genres"] == {"pop": 0.4}

        get_res = client.get("/explain/preferences/u_api")
        assert get_res.status_code == 200
        assert get_res.json()["blocked_artists"] == ["a_bad"]

        # 2. Validation errors (422)
        assert (
            client.post(
                "/explain/preferences/u_api",
                json={"content_weight_override": 1.5},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/explain/preferences/u_api",
                json={"unknown_field": 1},
            ).status_code
            == 422
        )

        # 3. Explanation graph & counterfactual recourse
        graph_res = client.get("/explain/graph/u_api?top_k=5")
        assert graph_res.status_code == 200
        assert graph_res.json()["user_id"] == "u_api"

        cf_res = client.post(
            "/explain/counterfactual",
            json={
                "user_id": "u_api",
                "artist_id": "a_bad",
                "genres": "metal",
                "score": 0.2,
                "top_cutoff_score": 1.0,
            },
        )
        assert cf_res.status_code == 200
        actions = {s["action"] for s in cf_res.json()["suggestions"]}
        assert "unblock_artist" in actions
        assert "unmute_genre" in actions
    finally:
        api_main.service = original_service


def test_privacy_api_endpoints() -> None:
    from music_recommender.privacy import (
        FederatedPrivacyManager,
        set_global_privacy_manager,
    )

    original_service = api_main.service
    mgr = FederatedPrivacyManager()
    set_global_privacy_manager(mgr)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. Grant consent
        c_res = client.post(
            "/privacy/consent/u_priv",
            json={"scopes": ["personalization", "federated_updates"]},
        )
        assert c_res.status_code == 200
        assert "federated_updates" in c_res.json()["granted_scopes"]

        # 2. Invalid scope & extra field rejected (422)
        assert (
            client.post(
                "/privacy/consent/u_priv",
                json={"scopes": ["unknown_scope"]},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/privacy/consent/u_priv",
                json={"scopes": [], "extra": 1},
            ).status_code
            == 422
        )

        # 3. Federated aggregation & budget check
        agg_res = client.post(
            "/privacy/federated/aggregate",
            json={
                "updates": [
                    {"user_id": "u_priv", "vector": [0.5, 0.5]},
                    {"user_id": "u_unconsented", "vector": [0.2, 0.2]},
                ],
                "epsilon_per_user": 0.8,
                "seed": 42,
            },
        )
        assert agg_res.status_code == 200
        assert agg_res.json()["accepted_users"] == ["u_priv"]
        assert agg_res.json()["rejected_count"] == 1

        b_res = client.get("/privacy/budget/u_priv")
        assert b_res.status_code == 200
        assert b_res.json()["epsilon_spent"] == 0.8

        s_res = client.get("/privacy/status")
        assert s_res.status_code == 200
        assert s_res.json()["federated_rounds_total"] == 1
    finally:
        api_main.service = original_service


def test_postmortem_api_endpoints() -> None:
    from music_recommender.postmortem import (
        PostmortemEngine,
        set_global_postmortem_engine,
    )

    original_service = api_main.service
    engine = PostmortemEngine()
    set_global_postmortem_engine(engine)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. List and match runbooks
        all_rb = client.get("/postmortem/runbooks")
        assert all_rb.status_code == 200
        assert all_rb.json()["count"] >= 5

        matched_rb = client.get("/postmortem/runbooks?symptoms=latency,p99")
        assert matched_rb.status_code == 200
        assert matched_rb.json()["runbooks"][0]["runbook_id"] == "rb-latency-spike"

        # 2. Generate postmortem
        gen_res = client.post(
            "/postmortem/generate",
            json={
                "incident_id": "inc-api-01",
                "title": "API Latency Incident",
                "severity": "sev2",
                "duration_minutes": 12.0,
                "symptoms": ["latency", "p99"],
            },
        )
        assert gen_res.status_code == 200
        body = gen_res.json()
        assert body["incident_id"] == "inc-api-01"
        assert "rb-latency-spike" in body["matched_runbook_ids"]
        assert "# Incident Postmortem:" in body["markdown"]

        # 3. Validation errors (invalid severity, extra field)
        assert (
            client.post(
                "/postmortem/generate",
                json={
                    "incident_id": "inc-bad",
                    "title": "Bad",
                    "severity": "sev99",
                    "duration_minutes": 1.0,
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/postmortem/generate",
                json={
                    "incident_id": "inc-extra",
                    "title": "Extra",
                    "severity": "sev3",
                    "duration_minutes": 1.0,
                    "unexpected": True,
                },
            ).status_code
            == 422
        )

        # 4. SLA report & status
        sla_res = client.get("/postmortem/sla")
        assert sla_res.status_code == 200
        assert sla_res.json()["total_downtime_minutes"] == 12.0
        assert sla_res.json()["sla_breached"] is False

        status_res = client.get("/postmortem/status")
        assert status_res.status_code == 200
        assert status_res.json()["postmortem_count"] == 1
    finally:
        api_main.service = original_service


def test_onboarding_api_endpoints() -> None:
    from music_recommender.cold_start_transfer import (
        AnchorArtist,
        ColdStartTransferEngine,
        set_global_transfer_engine,
    )

    original_service = api_main.service
    engine = ColdStartTransferEngine(default_embedding_dim=4)
    engine.register_anchor(
        AnchorArtist(
            artist_id="anchor_synth",
            artist_name="Synth Anchor",
            embedding=(1.0, 0.0, 0.0, 0.0),
            genres=("synthwave", "electronic"),
            mood_tags=("energetic",),
            country="SE",
        )
    )
    set_global_transfer_engine(engine)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. Onboard external artist
        res_onb = client.post(
            "/onboarding/artists",
            json={
                "artist_id": "ext_api_01",
                "artist_name": "Nordic Pulse",
                "source_platform": "spotify",
                "genres": ["synthwave", "electronic"],
                "mood_tags": ["energetic"],
                "country": "SE",
                "external_popularity": 0.75,
            },
        )
        assert res_onb.status_code == 200
        body = res_onb.json()
        assert body["status"] == "active"
        assert body["nearest_anchors"][0]["anchor_artist_id"] == "anchor_synth"

        # 2. Extra field rejected (422) & unknown artist (404)
        assert (
            client.post(
                "/onboarding/artists",
                json={
                    "artist_id": "ext_bad",
                    "artist_name": "Bad",
                    "unexpected": 1,
                },
            ).status_code
            == 422
        )
        assert client.get("/onboarding/artists/does_not_exist").status_code == 404

        # 3. Get single, list all, and status
        res_get = client.get("/onboarding/artists/ext_api_01")
        assert res_get.status_code == 200
        assert res_get.json()["profile"]["artist_name"] == "Nordic Pulse"

        res_list = client.get("/onboarding/artists")
        assert res_list.status_code == 200
        assert res_list.json()["count"] == 1

        res_status = client.get("/onboarding/status")
        assert res_status.status_code == 200
        assert res_status.json()["onboarded_count"] == 1
        assert res_status.json()["anchors_registered"] == 1
    finally:
        api_main.service = original_service


def test_trajectory_api_endpoints() -> None:
    from music_recommender.mood_trajectory import (
        MoodTrajectoryEngine,
        set_global_trajectory_engine,
    )

    original_service = api_main.service
    engine = MoodTrajectoryEngine()
    set_global_trajectory_engine(engine)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. Sequence playlist along warm_up arc
        res_seq = client.post(
            "/trajectory/sequence",
            json={
                "session_id": "sess-api-01",
                "arc": "warm_up",
                "candidates": [
                    {
                        "item_id": "t_high",
                        "title": "Peak",
                        "energy": 0.9,
                        "valence": 0.85,
                    },
                    {
                        "item_id": "t_low",
                        "title": "Intro",
                        "energy": 0.25,
                        "valence": 0.45,
                    },
                    {
                        "item_id": "t_mid",
                        "title": "Bridge",
                        "energy": 0.55,
                        "valence": 0.65,
                    },
                ],
            },
        )
        assert res_seq.status_code == 200
        body = res_seq.json()
        assert [i["item_id"] for i in body["items"]] == ["t_low", "t_mid", "t_high"]

        # 2. Invalid arc (422), extra field (422), and unknown session (404)
        assert (
            client.post(
                "/trajectory/sequence",
                json={
                    "session_id": "sess-bad",
                    "arc": "unknown_arc",
                    "candidates": [
                        {"item_id": "a", "title": "A", "energy": 0.5, "valence": 0.5}
                    ],
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/trajectory/sequence",
                json={"session_id": "sess-x", "unexpected": True},
            ).status_code
            == 422
        )
        assert client.get("/trajectory/sessions/missing-sess").status_code == 404

        # 3. Get session & status
        res_get = client.get("/trajectory/sessions/sess-api-01")
        assert res_get.status_code == 200
        assert res_get.json()["item_count"] == 3

        res_status = client.get("/trajectory/status")
        assert res_status.status_code == 200
        assert res_status.json()["active_sessions"] == 1
        assert res_status.json()["playlists_sequenced_total"] == 1
    finally:
        api_main.service = original_service


def test_cost_attribution_api_endpoints() -> None:
    from music_recommender.cost_attribution import (
        CostAttributionEngine,
        set_global_cost_engine,
    )

    original_service = api_main.service
    engine = CostAttributionEngine()
    set_global_cost_engine(engine)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. Record tenant usage
        res_use = client.post(
            "/cost/usage",
            json={
                "tenant_id": "acme-api",
                "requests": 20000,
                "cpu_seconds": 100.0,
                "storage_gb": 4.0,
                "egress_gb": 1.5,
                "training_minutes": 3.0,
            },
        )
        assert res_use.status_code == 200
        assert res_use.json()["requests_count"] == 20000
        assert res_use.json()["total_cost_usd"] > 0.0

        # 2. Extra field rejected (422) & negative requests rejected (422)
        assert (
            client.post(
                "/cost/usage",
                json={"tenant_id": "acme-api", "unexpected": True},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/cost/usage",
                json={"tenant_id": "acme-api", "requests": -1},
            ).status_code
            == 422
        )

        # 3. Get tenant cost summary & status
        res_tenant = client.get("/cost/tenants/acme-api")
        assert res_tenant.status_code == 200
        assert res_tenant.json()["tenant_id"] == "acme-api"

        res_status = client.get("/cost/status")
        assert res_status.status_code == 200
        assert res_status.json()["tenants_tracked"] == 1

        # 4. Capacity forecast
        res_fc = client.post(
            "/cost/forecast",
            json={
                "daily_request_samples": [50000, 60000, 70000],
                "horizon_days": 30,
                "current_replicas": 2,
            },
        )
        assert res_fc.status_code == 200
        assert res_fc.json()["projected_daily_requests"] > 70000.0
        assert res_fc.json()["recommended_replicas"] >= 1
    finally:
        api_main.service = original_service


def test_governance_api_endpoints() -> None:
    from music_recommender.model_card import (
        ModelCardFairnessEngine,
        set_global_model_card_engine,
    )

    original_service = api_main.service
    engine = ModelCardFairnessEngine()
    set_global_model_card_engine(engine)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. Latest card before generation -> 404
        assert client.get("/governance/model-card/latest").status_code == 404

        # 2. Run fairness audit
        res_audit = client.post(
            "/governance/fairness/audit",
            json={
                "recommendations_by_user": {
                    "u1": ["a1", "a2"],
                    "u2": ["a3", "a4"],
                },
                "catalog_item_ids": ["a1", "a2", "a3", "a4"],
                "item_groups": {"a1": "pop", "a2": "pop", "a3": "jazz", "a4": "jazz"},
            },
        )
        assert res_audit.status_code == 200
        assert res_audit.json()["status"] == "compliant"
        assert res_audit.json()["exposure_gini"] == 0.0

        # 3. Extra field rejected (422)
        assert (
            client.post(
                "/governance/model-card",
                json={"model_version": "0.53.0", "extra": 1},
            ).status_code
            == 422
        )

        # 4. Generate and retrieve latest model card + status
        res_card = client.post(
            "/governance/model-card",
            json={"model_name": "music-als", "model_version": "0.53.0"},
        )
        assert res_card.status_code == 200
        assert "# Model Card: music-als (v0.53.0)" in res_card.json()["markdown"]

        res_latest = client.get("/governance/model-card/latest")
        assert res_latest.status_code == 200
        assert res_latest.json()["model_name"] == "music-als"

        res_status = client.get("/governance/status")
        assert res_status.status_code == 200
        assert res_status.json()["audits_run_total"] == 1
        assert res_status.json()["cards_generated_total"] == 1
    finally:
        api_main.service = original_service


def test_vector_index_api_endpoints() -> None:
    from music_recommender.multimodal_index import (
        MultiModalItem,
        MultiModalVectorIndex,
        set_global_vector_index,
    )

    original_service = api_main.service
    idx = MultiModalVectorIndex(num_planes=4, seed=11)
    idx.upsert_item(MultiModalItem("v1", "One", (1.0, 0.0), (1.0, 0.0), (1.0, 0.0)))
    idx.upsert_item(MultiModalItem("v2", "Two", (0.9, 0.1), (0.9, 0.1), (0.9, 0.1)))
    idx.upsert_item(MultiModalItem("v3", "Three", (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)))
    set_global_vector_index(idx)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. ANN & exact search
        res_ann = client.post(
            "/vector-index/search",
            json={"item_id": "v1", "top_k": 2, "use_ann": True},
        )
        assert res_ann.status_code == 200
        assert res_ann.json()["hits"][0]["item_id"] == "v2"

        res_exact = client.post(
            "/vector-index/search",
            json={"item_id": "v1", "top_k": 2, "use_ann": False},
        )
        assert res_exact.status_code == 200
        assert res_exact.json()["mode"] == "exact"

        # 2. Validation error (unknown item / extra field)
        assert (
            client.post(
                "/vector-index/search",
                json={"item_id": "does_not_exist"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/vector-index/benchmark",
                json={"top_k": 2, "extra": True},
            ).status_code
            == 422
        )

        # 3. Benchmark & status
        res_bench = client.post(
            "/vector-index/benchmark",
            json={"top_k": 2, "max_queries": 3},
        )
        assert res_bench.status_code == 200
        assert res_bench.json()["num_queries"] == 3
        assert res_bench.json()["recall_at_k"] > 0.0

        res_status = client.get("/vector-index/status")
        assert res_status.status_code == 200
        assert res_status.json()["items_indexed"] == 3
        assert res_status.json()["benchmarks_total"] == 1
    finally:
        api_main.service = original_service


def test_chaos_rollback_api_endpoints() -> None:
    from music_recommender.canary import DeploymentMode, get_global_canary_router
    from music_recommender.chaos_rollback import reset_chaos_controller

    original_service = api_main.service
    reset_chaos_controller()
    router = get_global_canary_router()
    router.update_policy(canary_weight=0.25, mode=DeploymentMode.CANARY)
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. List built-in playbooks
        res_pb = client.get("/chaos/playbooks")
        assert res_pb.status_code == 200
        assert res_pb.json()["count"] == 3

        # 2. Register chaos fault rule
        res_fault = client.post(
            "/chaos/faults",
            json={
                "rule_id": "api-lat-rule",
                "fault_type": "latency_spike",
                "target_arm": "canary",
                "probability": 1.0,
                "latency_ms": 460.0,
                "blast_radius_pct": 100.0,
            },
        )
        assert res_fault.status_code == 200
        assert res_fault.json()["rule_id"] == "api-lat-rule"

        # 3. Validation error (invalid fault_type / extra field)
        assert (
            client.post(
                "/chaos/faults",
                json={"rule_id": "bad", "fault_type": "invalid_type"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/chaos/rollback",
                json={
                    "playbook_id": "default-latency-rollback",
                    "reason": "test",
                    "extra": True,
                },
            ).status_code
            == 422
        )

        # 4. Simulate blast radius
        res_sim = client.post(
            "/chaos/simulate",
            json={"rule_id": "api-lat-rule", "sample_size": 50},
        )
        assert res_sim.status_code == 200
        assert res_sim.json()["guardrail_breached"] is True
        assert res_sim.json()["recommended_rollback"] is True

        # 5. Missing rule/playbook -> 404
        assert (
            client.post(
                "/chaos/simulate",
                json={"rule_id": "missing-rule"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/chaos/rollback",
                json={"playbook_id": "missing-pb", "reason": "test"},
            ).status_code
            == 404
        )

        # 6. Execute rollback playbook
        res_rb = client.post(
            "/chaos/rollback",
            json={
                "playbook_id": "default-latency-rollback",
                "reason": "p95 latency exceeded 500ms",
                "dry_run": False,
            },
        )
        assert res_rb.status_code == 200
        assert res_rb.json()["canary_rolled_back"] is True
        assert router.policy.mode == DeploymentMode.ROLLED_BACK

        # 7. Status check
        res_status = client.get("/chaos/status")
        assert res_status.status_code == 200
        assert res_status.json()["active_rules"] == 1
        assert res_status.json()["rollbacks_executed_total"] == 1
    finally:
        api_main.service = original_service


def test_api_graph_community_and_playlist_endpoints() -> None:
    from fastapi.testclient import TestClient

    from music_recommender.graph_community import (
        get_graph_community_engine,
        reset_graph_community_engine,
    )

    reset_graph_community_engine()
    engine = get_graph_community_engine()
    engine.record_interaction("u1", "a1", 5.0, "Alpha")
    engine.record_interaction("u1", "a2", 3.0, "Beta")
    engine.record_interaction("u2", "a1", 4.0, "Alpha")
    engine.record_interaction("u2", "a3", 2.0, "Gamma")

    original_service = api_main.service
    api_main.service = None
    try:
        client = TestClient(api_main.app)

        # 1. Detect communities
        res_detect = client.post(
            "/graph/communities/detect", json={"max_iterations": 15}
        )
        assert res_detect.status_code == 200
        assert res_detect.json()["count"] >= 1

        # 2. List communities
        res_comms = client.get("/graph/communities")
        assert res_comms.status_code == 200
        assert res_comms.json()["count"] == res_detect.json()["count"]

        # 3. Taste overlap & 404 / 422 validation
        res_overlap = client.post(
            "/graph/overlap", json={"user_a": "u1", "user_b": "u2"}
        )
        assert res_overlap.status_code == 200
        assert res_overlap.json()["shared_artist_count"] == 1
        assert (
            client.post(
                "/graph/overlap", json={"user_a": "u1", "user_b": "missing"}
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/graph/overlap",
                json={"user_a": "u1", "user_b": "u2", "extra": 1},
            ).status_code
            == 422
        )

        # 4. Co-author collaborative playlist
        res_pl = client.post(
            "/graph/playlists/co-author",
            json={
                "co_authors": ["u1", "u2"],
                "title": "API Collab",
                "strategy": "least_misery",
                "top_k": 3,
            },
        )
        assert res_pl.status_code == 200
        assert res_pl.json()["title"] == "API Collab"
        assert res_pl.json()["entry_count"] == 3

        # 5. Invalid strategy / unknown author
        assert (
            client.post(
                "/graph/playlists/co-author",
                json={"co_authors": ["u1", "u2"], "strategy": "invalid"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/graph/playlists/co-author",
                json={"co_authors": ["u1", "ghost"]},
            ).status_code
            == 404
        )

        # 6. List playlists & status
        res_list = client.get("/graph/playlists")
        assert res_list.status_code == 200
        assert res_list.json()["count"] == 1

        res_status = client.get("/graph/status")
        assert res_status.status_code == 200
        assert res_status.json()["playlists_generated"] == 1
    finally:
        api_main.service = original_service
        reset_graph_community_engine()
