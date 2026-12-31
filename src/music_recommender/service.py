"""Service layer for loading and serving recommender artifacts."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from music_recommender.alerting import (
    AlertEscalationEngine,
    AlertEvaluator,
    AlertHistoryBuffer,
    AlertIncidentTracker,
    AlertNotificationThrottler,
    AlertSilenceRule,
    AlertSilencingEngine,
    AlertSpilloverStorage,
    AlertTransition,
    CircuitBreakerConfig,
    DeadLetterAlertRecord,
    DLQRetryPolicy,
    DLQRetryReport,
    IncidentRemediationRunner,
    MaintenanceWindow,
    MultiChannelDispatcher,
    RemediationActionType,
    RemediationRule,
    SilenceDecision,
    WebhookDispatcher,
)
from music_recommender.artifacts import RecommenderArtifact, load_artifact
from music_recommender.bandit import (
    SUPPORTED_BANDIT_POLICIES,
    BanditMaintenanceWorker,
    BaseContextualBandit,
    DriftSafetyResult,
    DriftSafetyThresholds,
    StreamingFeedbackQueue,
    append_bandit_feedback_batch,
    compare_bandit_simulation_policies,
    compute_bandit_drift,
    compute_off_policy_evaluation,
    derive_cold_start_policy,
    dominant_policy_arm,
    evaluate_drift_safety,
    feedback_records_from_bandit_serve,
    get_champion_snapshot,
    list_bandit_snapshots,
    load_bandit_feedback,
    load_bandit_snapshot,
    load_bandit_state,
    load_cold_start_policy,
    pending_feedback_count,
    prune_bandit_snapshots,
    rank_cold_start_bandit,
    resolve_context_features,
    restore_bandit_snapshot,
    rollback_bandit_state,
    save_bandit_snapshot,
    summarize_bandit_lifecycle,
    sweep_bandit_journal,
    tag_champion_snapshot,
    validate_serve_context,
    validate_state_context_features,
    write_cold_start_policy,
)
from music_recommender.baselines import popular_artists
from music_recommender.canary import (
    DeploymentMode,
    ShadowCanaryRouter,
    get_global_canary_router,
)
from music_recommender.chaos_rollback import (
    ChaosFaultRule,
    ChaosRollbackController,
    FaultType,
    get_chaos_controller,
)
from music_recommender.cold_start_transfer import (
    ColdStartTransferEngine,
    ExternalArtistProfile,
    get_global_transfer_engine,
)
from music_recommender.config import (
    ALERT_STORAGE_DIR_ENV_VAR,
    ALERT_WEBHOOK_URL_ENV_VAR,
    ARTIFACT_BUNDLE_PATH,
    BANDIT_ALPHA_DECAY_ENV_VAR,
    BANDIT_AUTO_ROLLBACK_ON_DRIFT_ENV_VAR,
    BANDIT_AUTO_SWEEP_THRESHOLD_ENV_VAR,
    BANDIT_AUTO_UPDATE_POLICY_ENV_VAR,
    BANDIT_CONTEXT_FEATURES_PATH,
    BANDIT_DRIFT_MAX_L2_ENV_VAR,
    BANDIT_DRIFT_MAX_REWARD_DROP_ENV_VAR,
    BANDIT_DRIFT_MIN_COSINE_ENV_VAR,
    BANDIT_ENABLE_DRIFT_GUARDRAILS_ENV_VAR,
    BANDIT_ENABLE_MAINTENANCE_ENV_VAR,
    BANDIT_FEEDBACK_PATH,
    BANDIT_GAMMA_ENV_VAR,
    BANDIT_MAINTENANCE_INTERVAL_ENV_VAR,
    BANDIT_POLICY_TYPE_ENV_VAR,
    BANDIT_SNAPSHOT_ON_SWEEP_ENV_VAR,
    BANDIT_SNAPSHOTS_DIR,
    BANDIT_STATE_PATH,
    COLD_START_POLICY_PATH,
    CONTEXT_FEATURES_ENV_VAR,
    DEFAULT_BANDIT_ALPHA_DECAY,
    DEFAULT_BANDIT_AUTO_ROLLBACK_ON_DRIFT,
    DEFAULT_BANDIT_AUTO_SWEEP_THRESHOLD,
    DEFAULT_BANDIT_DRIFT_MAX_L2,
    DEFAULT_BANDIT_DRIFT_MAX_REWARD_DROP,
    DEFAULT_BANDIT_DRIFT_MIN_COSINE,
    DEFAULT_BANDIT_ENABLE_DRIFT_GUARDRAILS,
    DEFAULT_BANDIT_GAMMA,
    DEFAULT_BANDIT_MAINTENANCE_INTERVAL,
    DEFAULT_BANDIT_POLICY_TYPE,
    DEFAULT_CONTENT_WEIGHT,
    RAW_DATA_PATH,
    RAW_TRACK_DATA_PATH,
    RAW_TRACK_METADATA_PATH,
)
from music_recommender.content import (
    build_content_recommendation,
    content_similar_artists,
    content_similarity_scores,
    hybrid_scores,
    profile_content_scores,
    recommend_from_scores,
    user_content_scores,
    validate_content_weight,
)
from music_recommender.content import (
    listened_artist_ids as content_listened_artist_ids,
)
from music_recommender.cost_attribution import (
    CostAttributionEngine,
    get_global_cost_engine,
)
from music_recommender.data import load_interactions
from music_recommender.explainability import (
    ExplainabilityEngine,
    get_global_explainability_engine,
)
from music_recommender.feature_drift import (
    FeatureDriftMonitor,
    get_global_drift_monitor,
)
from music_recommender.graph_community import (
    ConsensusStrategy,
    ListeningGraphCommunityEngine,
    get_graph_community_engine,
)
from music_recommender.ltr import rank_tracks_with_ltr, rank_with_ltr
from music_recommender.model_card import (
    ModelCardFairnessEngine,
    get_global_model_card_engine,
)
from music_recommender.mood_trajectory import (
    MoodPoint,
    MoodTrajectoryEngine,
    TrajectoryArc,
    get_global_trajectory_engine,
    infer_mood_point,
)
from music_recommender.multimodal_index import (
    MultiModalVectorIndex,
    get_global_vector_index,
)
from music_recommender.postmortem import (
    IncidentSeverity,
    PostmortemEngine,
    get_global_postmortem_engine,
)
from music_recommender.privacy import (
    ConsentScope,
    FederatedPrivacyManager,
    get_global_privacy_manager,
)
from music_recommender.ranking import (
    apply_popularity_penalty,
    rerank_with_diversity,
    validate_ranking_parameters,
)
from music_recommender.ratelimit import (
    RateLimiterEngine,
    TenantTier,
    get_global_rate_limiter,
)
from music_recommender.recommend import (
    get_similar_artists,
    recommend_artists_for_user,
)
from music_recommender.replication import (
    MultiRegionReplicator,
    get_global_replicator,
)
from music_recommender.tracing import (
    AlertTraceCorrelator,
    DistributedTracer,
    SpanKind,
    SpanRecord,
    TraceCorrelationResult,
    get_global_tracer,
)
from music_recommender.tracks import (
    TrackServingResources,
    artist_affinity_to_track_scores,
    get_similar_tracks,
    load_track_serving_resources,
    popular_tracks,
    recommend_tracks_for_user,
)

logger = logging.getLogger(__name__)


class RecommenderService:
    """Thin serving layer around a loaded recommender artifact."""

    def __init__(
        self,
        artifact: RecommenderArtifact,
        cold_start_policy: dict[str, float] | None = None,
        context_features: Sequence[str] | None = None,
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
        champion_snapshot_path: Path | str | None = None,
        drift_thresholds: DriftSafetyThresholds | None = None,
        alert_webhook_url: str | None = None,
        alert_evaluator: AlertEvaluator | None = None,
        alert_history: AlertHistoryBuffer | None = None,
        alert_storage_dir: Path | str | None = None,
        alert_spillover_storage: AlertSpilloverStorage | None = None,
        enable_alert_spillover: bool = True,
        alert_throttler: AlertNotificationThrottler | None = None,
        alert_escalation_engine: AlertEscalationEngine | None = None,
        alert_multichannel_dispatcher: MultiChannelDispatcher | None = None,
        circuit_breaker_config: CircuitBreakerConfig | None = None,
        alert_remediation_runner: IncidentRemediationRunner | None = None,
        alert_silencing_engine: AlertSilencingEngine | None = None,
        incident_tracker: AlertIncidentTracker | None = None,
        tracer: DistributedTracer | None = None,
        rate_limiter: RateLimiterEngine | None = None,
        canary_router: ShadowCanaryRouter | None = None,
        drift_monitor: FeatureDriftMonitor | None = None,
        replicator: MultiRegionReplicator | None = None,
        explainability_engine: ExplainabilityEngine | None = None,
        privacy_manager: FederatedPrivacyManager | None = None,
        postmortem_engine: PostmortemEngine | None = None,
        transfer_engine: ColdStartTransferEngine | None = None,
        trajectory_engine: MoodTrajectoryEngine | None = None,
        cost_engine: CostAttributionEngine | None = None,
        model_card_engine: ModelCardFairnessEngine | None = None,
        vector_index: MultiModalVectorIndex | None = None,
        chaos_controller: ChaosRollbackController | None = None,
        graph_engine: ListeningGraphCommunityEngine | None = None,
    ) -> None:
        self.artifact = artifact
        self.cold_start_policy = cold_start_policy
        self._sweep_lock = threading.RLock()
        if feedback_queue is not None:
            self.feedback_queue: StreamingFeedbackQueue | None = feedback_queue
        elif enable_streaming_feedback:
            self.feedback_queue = StreamingFeedbackQueue(auto_start=True)
        else:
            self.feedback_queue = None
        self.context_features = resolve_context_features(
            features=context_features,
            env=os.getenv(CONTEXT_FEATURES_ENV_VAR),
            config_path=BANDIT_CONTEXT_FEATURES_PATH,
        )
        if auto_sweep_threshold is not None:
            if type(auto_sweep_threshold) is not int or auto_sweep_threshold < 0:
                raise ValueError("auto_sweep_threshold must be a non-negative integer.")
            self.auto_sweep_threshold = auto_sweep_threshold
        else:
            env_val = os.getenv(BANDIT_AUTO_SWEEP_THRESHOLD_ENV_VAR)
            if env_val is not None and env_val.strip():
                try:
                    parsed = int(env_val.strip())
                    if parsed < 0:
                        raise ValueError
                    self.auto_sweep_threshold = parsed
                except ValueError as error:
                    raise ValueError(
                        f"Environment variable {BANDIT_AUTO_SWEEP_THRESHOLD_ENV_VAR} "
                        f"must be a non-negative integer, got '{env_val}'."
                    ) from error
            else:
                self.auto_sweep_threshold = DEFAULT_BANDIT_AUTO_SWEEP_THRESHOLD

        if bandit_policy_type is not None:
            if bandit_policy_type not in SUPPORTED_BANDIT_POLICIES:
                raise ValueError(
                    f"Unknown bandit_policy_type '{bandit_policy_type}'. "
                    f"Expected one of {SUPPORTED_BANDIT_POLICIES}."
                )
            self.bandit_policy_type = bandit_policy_type
        else:
            env_policy = os.getenv(BANDIT_POLICY_TYPE_ENV_VAR)
            if env_policy is not None and env_policy.strip():
                if env_policy.strip() not in SUPPORTED_BANDIT_POLICIES:
                    raise ValueError(
                        f"Environment variable {BANDIT_POLICY_TYPE_ENV_VAR} has "
                        f"unknown value '{env_policy}'. Expected one of "
                        f"{SUPPORTED_BANDIT_POLICIES}."
                    )
                self.bandit_policy_type = env_policy.strip()
            else:
                self.bandit_policy_type = DEFAULT_BANDIT_POLICY_TYPE

        if bandit_alpha_decay is not None:
            if not np.isfinite(bandit_alpha_decay) or bandit_alpha_decay < 0:
                raise ValueError(
                    "bandit_alpha_decay must be a non-negative finite number."
                )
            self.bandit_alpha_decay = float(bandit_alpha_decay)
        else:
            env_decay = os.getenv(BANDIT_ALPHA_DECAY_ENV_VAR)
            if env_decay is not None and env_decay.strip():
                try:
                    parsed_decay = float(env_decay.strip())
                    if not np.isfinite(parsed_decay) or parsed_decay < 0:
                        raise ValueError
                    self.bandit_alpha_decay = parsed_decay
                except ValueError as error:
                    raise ValueError(
                        f"Environment variable {BANDIT_ALPHA_DECAY_ENV_VAR} "
                        f"must be a non-negative finite number, got '{env_decay}'."
                    ) from error
            else:
                self.bandit_alpha_decay = DEFAULT_BANDIT_ALPHA_DECAY

        if bandit_gamma is not None:
            if (
                not np.isfinite(bandit_gamma)
                or bandit_gamma <= 0.0
                or bandit_gamma > 1.0
            ):
                raise ValueError(
                    f"bandit_gamma must be in the range (0, 1], got {bandit_gamma}."
                )
            self.bandit_gamma = float(bandit_gamma)
        else:
            env_gamma = os.getenv(BANDIT_GAMMA_ENV_VAR)
            if env_gamma is not None and env_gamma.strip():
                try:
                    parsed_gamma = float(env_gamma.strip())
                    if (
                        not np.isfinite(parsed_gamma)
                        or parsed_gamma <= 0.0
                        or parsed_gamma > 1.0
                    ):
                        raise ValueError
                    self.bandit_gamma = parsed_gamma
                except ValueError as error:
                    raise ValueError(
                        f"Environment variable {BANDIT_GAMMA_ENV_VAR} "
                        f"must be a number in range (0, 1], got '{env_gamma}'."
                    ) from error
            else:
                self.bandit_gamma = DEFAULT_BANDIT_GAMMA

        if not enable_maintenance:
            env_enable_m = os.getenv(BANDIT_ENABLE_MAINTENANCE_ENV_VAR)
            if env_enable_m is not None and env_enable_m.strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            ):
                enable_maintenance = True

        if maintenance_interval_seconds is not None:
            if (
                not np.isfinite(maintenance_interval_seconds)
                or maintenance_interval_seconds <= 0.0
            ):
                raise ValueError(
                    "maintenance_interval_seconds must be a positive finite number, "
                    f"got {maintenance_interval_seconds}."
                )
            self.maintenance_interval_seconds = float(maintenance_interval_seconds)
        else:
            env_m_interval = os.getenv(BANDIT_MAINTENANCE_INTERVAL_ENV_VAR)
            if env_m_interval is not None and env_m_interval.strip():
                try:
                    parsed_m_int = float(env_m_interval.strip())
                    if not np.isfinite(parsed_m_int) or parsed_m_int <= 0.0:
                        raise ValueError
                    self.maintenance_interval_seconds = parsed_m_int
                except ValueError as error:
                    raise ValueError(
                        f"Environment variable {BANDIT_MAINTENANCE_INTERVAL_ENV_VAR} "
                        "must be a positive finite number, "
                        f"got '{env_m_interval}'."
                    ) from error
            else:
                self.maintenance_interval_seconds = DEFAULT_BANDIT_MAINTENANCE_INTERVAL

        if snapshot_on_sweep is not None:
            self.snapshot_on_sweep = bool(snapshot_on_sweep)
        else:
            env_snap = os.getenv(BANDIT_SNAPSHOT_ON_SWEEP_ENV_VAR)
            if env_snap is not None and env_snap.strip():
                self.snapshot_on_sweep = env_snap.strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
            else:
                self.snapshot_on_sweep = False

        if auto_update_policy is not None:
            self.auto_update_policy = bool(auto_update_policy)
        else:
            env_auto_pol = os.getenv(BANDIT_AUTO_UPDATE_POLICY_ENV_VAR)
            if env_auto_pol is not None and env_auto_pol.strip():
                self.auto_update_policy = env_auto_pol.strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
            else:
                self.auto_update_policy = True

        if drift_guardrails_enabled is not None:
            self.drift_guardrails_enabled = bool(drift_guardrails_enabled)
        else:
            env_g = os.getenv(BANDIT_ENABLE_DRIFT_GUARDRAILS_ENV_VAR)
            if env_g is not None and env_g.strip():
                self.drift_guardrails_enabled = env_g.strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
            else:
                self.drift_guardrails_enabled = DEFAULT_BANDIT_ENABLE_DRIFT_GUARDRAILS

        if drift_max_l2 is not None:
            self.drift_max_l2: float | None = float(drift_max_l2)
        else:
            env_l2 = os.getenv(BANDIT_DRIFT_MAX_L2_ENV_VAR)
            self.drift_max_l2 = (
                float(env_l2.strip())
                if env_l2 is not None and env_l2.strip()
                else DEFAULT_BANDIT_DRIFT_MAX_L2
            )

        if drift_min_cosine is not None:
            self.drift_min_cosine: float | None = float(drift_min_cosine)
        else:
            env_cos = os.getenv(BANDIT_DRIFT_MIN_COSINE_ENV_VAR)
            self.drift_min_cosine = (
                float(env_cos.strip())
                if env_cos is not None and env_cos.strip()
                else DEFAULT_BANDIT_DRIFT_MIN_COSINE
            )

        if drift_max_reward_drop is not None:
            self.drift_max_reward_drop: float | None = float(drift_max_reward_drop)
        else:
            env_drop = os.getenv(BANDIT_DRIFT_MAX_REWARD_DROP_ENV_VAR)
            self.drift_max_reward_drop = (
                float(env_drop.strip())
                if env_drop is not None and env_drop.strip()
                else DEFAULT_BANDIT_DRIFT_MAX_REWARD_DROP
            )

        if auto_rollback_on_drift is not None:
            self.auto_rollback_on_drift = bool(auto_rollback_on_drift)
        else:
            env_rb = os.getenv(BANDIT_AUTO_ROLLBACK_ON_DRIFT_ENV_VAR)
            if env_rb is not None and env_rb.strip():
                self.auto_rollback_on_drift = env_rb.strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
            else:
                self.auto_rollback_on_drift = DEFAULT_BANDIT_AUTO_ROLLBACK_ON_DRIFT

        self.champion_snapshot_path = (
            Path(champion_snapshot_path) if champion_snapshot_path is not None else None
        )
        if drift_thresholds is not None:
            self.drift_thresholds = drift_thresholds
            self.drift_max_l2 = drift_thresholds.max_l2_drift
            self.drift_min_cosine = drift_thresholds.min_cosine_similarity
            self.drift_max_reward_drop = drift_thresholds.max_reward_drop
        else:
            self.drift_thresholds = DriftSafetyThresholds(
                max_l2_drift=self.drift_max_l2,
                min_cosine_similarity=self.drift_min_cosine,
                max_reward_drop=self.drift_max_reward_drop,
            )

        if maintenance_worker is not None:
            self.maintenance_worker: BanditMaintenanceWorker | None = maintenance_worker
        elif enable_maintenance:
            self.maintenance_worker = BanditMaintenanceWorker(
                interval_seconds=self.maintenance_interval_seconds,
                context_features=self.context_features,
                gamma=self.bandit_gamma,
                feedback_queue=self.feedback_queue,
                snapshot_on_sweep=self.snapshot_on_sweep,
                auto_update_policy=self.auto_update_policy,
                drift_guardrails_enabled=self.drift_guardrails_enabled,
                drift_thresholds=self.drift_thresholds,
                auto_rollback_on_drift=self.auto_rollback_on_drift,
                champion_snapshot_path=self.champion_snapshot_path,
                on_policy_updated=self._on_maintenance_policy_updated,
                lock=self._sweep_lock,
                auto_start=True,
            )
        else:
            self.maintenance_worker = None

        self.alert_evaluator = alert_evaluator or AlertEvaluator()
        if alert_spillover_storage is not None:
            self.alert_spillover_storage: AlertSpilloverStorage | None = (
                alert_spillover_storage
            )
        else:
            storage_dir = (
                alert_storage_dir or os.getenv(ALERT_STORAGE_DIR_ENV_VAR) or None
            )
            self.alert_spillover_storage = (
                AlertSpilloverStorage(storage_dir) if storage_dir else None
            )

        self.alert_history = alert_history or AlertHistoryBuffer(
            spillover_storage=self.alert_spillover_storage,
            spill_on_evict=enable_alert_spillover,
        )
        webhook_url = alert_webhook_url
        if webhook_url is None:
            webhook_url = os.getenv(ALERT_WEBHOOK_URL_ENV_VAR) or None
        try:
            self.alert_dispatcher: WebhookDispatcher | None = (
                WebhookDispatcher(webhook_url.strip()) if webhook_url else None
            )
        except ValueError as exc:
            raise ValueError(
                f"Invalid alert webhook URL (check {ALERT_WEBHOOK_URL_ENV_VAR}): {exc}"
            ) from exc

        self.alert_throttler = alert_throttler or AlertNotificationThrottler()
        self.alert_escalation_engine = (
            alert_escalation_engine or AlertEscalationEngine()
        )
        self.circuit_breaker_config = circuit_breaker_config or CircuitBreakerConfig()
        if alert_silencing_engine is not None:
            self.alert_silencing_engine = alert_silencing_engine
        elif alert_storage_dir is not None:
            self.alert_silencing_engine = AlertSilencingEngine(
                storage_path=Path(alert_storage_dir) / "silences.json"
            )
        else:
            self.alert_silencing_engine = AlertSilencingEngine(
                storage_path=Path("data/alerts/silences.json")
            )
        if alert_multichannel_dispatcher is not None:
            self.alert_multichannel_dispatcher = alert_multichannel_dispatcher
            if self.alert_multichannel_dispatcher.silencing_engine is None:
                self.alert_multichannel_dispatcher.silencing_engine = (
                    self.alert_silencing_engine
                )
        else:
            self.alert_multichannel_dispatcher = MultiChannelDispatcher(
                throttler=self.alert_throttler,
                escalation_engine=self.alert_escalation_engine,
                circuit_breaker_config=self.circuit_breaker_config,
                silencing_engine=self.alert_silencing_engine,
            )
            if self.alert_dispatcher is not None:
                dispatcher = self.alert_dispatcher
                self.alert_multichannel_dispatcher.register_channel(
                    "webhook",
                    lambda t: (
                        bool(dispatcher.dispatch([t])),
                        200,
                        "Delivered",
                    ),
                )

        self.alert_remediation_runner = (
            alert_remediation_runner or IncidentRemediationRunner()
        )
        self._register_default_remediation_handlers()

        if incident_tracker is not None:
            self.incident_tracker = incident_tracker
        elif alert_storage_dir is not None:
            self.incident_tracker = AlertIncidentTracker(
                storage_dir=Path(alert_storage_dir)
            )
        else:
            self.incident_tracker = AlertIncidentTracker(
                storage_dir=Path("data/alerts")
            )

        if tracer is not None:
            self.tracer = tracer
        else:
            self.tracer = get_global_tracer()
        self.trace_correlator = AlertTraceCorrelator(self.tracer)
        if rate_limiter is not None:
            self.rate_limiter = rate_limiter
        else:
            self.rate_limiter = get_global_rate_limiter()
        if canary_router is not None:
            self.canary_router = canary_router
        else:
            self.canary_router = get_global_canary_router()
        if drift_monitor is not None:
            self.drift_monitor = drift_monitor
        else:
            self.drift_monitor = get_global_drift_monitor()
        if replicator is not None:
            self.replicator = replicator
        else:
            self.replicator = get_global_replicator()
        if explainability_engine is not None:
            self.explainability_engine = explainability_engine
        else:
            self.explainability_engine = get_global_explainability_engine()
        if privacy_manager is not None:
            self.privacy_manager = privacy_manager
        else:
            self.privacy_manager = get_global_privacy_manager()
        if postmortem_engine is not None:
            self.postmortem_engine = postmortem_engine
        else:
            self.postmortem_engine = get_global_postmortem_engine()
        if transfer_engine is not None:
            self.transfer_engine = transfer_engine
        else:
            self.transfer_engine = get_global_transfer_engine()
        if self.transfer_engine.anchor_count == 0 and self.artifact is not None:
            self.transfer_engine.sync_from_artifact(self.artifact)
        if trajectory_engine is not None:
            self.trajectory_engine = trajectory_engine
        else:
            self.trajectory_engine = get_global_trajectory_engine()
        if cost_engine is not None:
            self.cost_engine = cost_engine
        else:
            self.cost_engine = get_global_cost_engine()
        if model_card_engine is not None:
            self.model_card_engine = model_card_engine
        else:
            self.model_card_engine = get_global_model_card_engine()
        if vector_index is not None:
            self.vector_index = vector_index
        else:
            self.vector_index = get_global_vector_index()
        if self.vector_index.item_count == 0 and self.artifact is not None:
            self.vector_index.sync_from_artifact(self.artifact)
        if chaos_controller is not None:
            self.chaos_controller = chaos_controller
        else:
            self.chaos_controller = get_chaos_controller()
        if graph_engine is not None:
            self.graph_engine = graph_engine
        else:
            self.graph_engine = get_graph_community_engine()
        if self.graph_engine.edge_count == 0 and self.artifact is not None:
            self.graph_engine.sync_from_artifact(self.artifact)

    def _register_default_remediation_handlers(self) -> None:
        """Register built-in self-healing remediation handlers and fallback rules."""

        def _handle_flush_queue(
            transition: AlertTransition | None,
            params: dict[str, Any],
        ) -> tuple[bool, str, dict[str, Any]]:
            if self.feedback_queue is not None and not self.feedback_queue.is_closed:
                timeout = float(params.get("timeout", 2.0))
                self.feedback_queue.flush(timeout=timeout)
                return (
                    True,
                    "Streaming feedback queue flushed successfully",
                    {"flushed": True},
                )
            return (
                True,
                "Streaming feedback queue inactive; flush no-op",
                {"flushed": False},
            )

        def _handle_restart_worker(
            transition: AlertTransition | None,
            params: dict[str, Any],
        ) -> tuple[bool, str, dict[str, Any]]:
            if self.feedback_queue is not None:
                with contextlib.suppress(Exception):
                    self.feedback_queue.close(timeout=1.0)
                self.feedback_queue = StreamingFeedbackQueue(auto_start=True)
                return (
                    True,
                    "Streaming feedback queue worker restarted",
                    {"restarted": True},
                )
            return (
                True,
                "Streaming feedback queue inactive; restart no-op",
                {"restarted": False},
            )

        def _handle_rotate_storage(
            transition: AlertTransition | None,
            params: dict[str, Any],
        ) -> tuple[bool, str, dict[str, Any]]:
            max_backups = params.get("max_backups")
            res = self.rotate_alert_storage(
                max_backups=int(max_backups) if max_backups is not None else None
            )
            return True, "Alert storage rotated successfully", {"storage_result": res}

        def _handle_online_fold(
            transition: AlertTransition | None,
            params: dict[str, Any],
        ) -> tuple[bool, str, dict[str, Any]]:
            gamma = float(params.get("gamma", 1.0))
            res = self.sweep_bandit_feedback(gamma=gamma)
            return (
                True,
                "Online bandit feedback folded into state",
                {"sweep_result": res},
            )

        def _handle_trip_circuit(
            transition: AlertTransition | None,
            params: dict[str, Any],
        ) -> tuple[bool, str, dict[str, Any]]:
            channel = str(params.get("channel", "webhook"))
            reason = str(params.get("reason", "Automated incident remediation trip"))
            cb = self.alert_multichannel_dispatcher.get_circuit_breaker(channel)
            cb.trip(reason)
            return (
                True,
                f"Circuit breaker tripped for channel '{channel}'",
                {"channel": channel, "state": cb.state.value},
            )

        self.alert_remediation_runner.register_handler(
            RemediationActionType.FLUSH_FEEDBACK_QUEUE, _handle_flush_queue
        )
        self.alert_remediation_runner.register_handler(
            RemediationActionType.RESTART_MAINTENANCE_WORKER, _handle_restart_worker
        )
        self.alert_remediation_runner.register_handler(
            RemediationActionType.ROTATE_ALERT_STORAGE, _handle_rotate_storage
        )
        self.alert_remediation_runner.register_handler(
            RemediationActionType.TRIGGER_ONLINE_FOLD, _handle_online_fold
        )
        self.alert_remediation_runner.register_handler(
            RemediationActionType.TRIP_CIRCUIT_BREAKER, _handle_trip_circuit
        )

        if not self.alert_remediation_runner.get_rules():
            self.alert_remediation_runner.register_rule(
                RemediationRule(
                    rule_name="StreamingQueueHighUtilization",
                    action_type=RemediationActionType.FLUSH_FEEDBACK_QUEUE,
                    cooldown_seconds=60.0,
                    max_attempts=3,
                )
            )
            self.alert_remediation_runner.register_rule(
                RemediationRule(
                    rule_name="StreamingHealthDegraded",
                    action_type=RemediationActionType.RESTART_MAINTENANCE_WORKER,
                    cooldown_seconds=120.0,
                    max_attempts=2,
                )
            )
            self.alert_remediation_runner.register_rule(
                RemediationRule(
                    rule_name="DeadLetterSpilloverHigh",
                    action_type=RemediationActionType.ROTATE_ALERT_STORAGE,
                    cooldown_seconds=300.0,
                    max_attempts=2,
                )
            )
            self.alert_remediation_runner.register_rule(
                RemediationRule(
                    rule_name="AlertDeliveryFailureRateHigh",
                    action_type=RemediationActionType.TRIP_CIRCUIT_BREAKER,
                    cooldown_seconds=120.0,
                    max_attempts=1,
                    parameters={"channel": "webhook"},
                )
            )

    def _on_maintenance_policy_updated(self, new_policy: dict[str, float]) -> None:
        """Callback invoked by maintenance worker when a sweep derives a new policy."""
        self.cold_start_policy = new_policy
        logger.info(
            "Cold-start serving policy updated by maintenance worker: %s",
            new_policy,
        )

    def start_maintenance(self) -> None:
        """Start the background maintenance worker thread if configured."""
        if self.maintenance_worker is not None:
            self.maintenance_worker.start()

    def stop_maintenance(self, timeout: float | None = 5.0) -> None:
        """Stop the background maintenance worker thread."""
        if self.maintenance_worker is not None:
            self.maintenance_worker.close(timeout=timeout)

    def trigger_maintenance_sweep(self) -> dict[str, Any]:
        """Trigger an immediate maintenance sweep and return its outcome."""
        if self.maintenance_worker is not None:
            return self.maintenance_worker.trigger_sweep()
        return self.sweep_bandit_feedback(
            context_features=self.context_features,
            gamma=self.bandit_gamma,
        )

    def maintenance_status(self) -> dict[str, Any] | None:
        """Return current metrics of the maintenance worker if active."""
        if self.maintenance_worker is not None:
            return self.maintenance_worker.get_metrics().to_dict()
        return None

    @classmethod
    def from_artifacts(
        cls,
        artifact_path: str | Path = ARTIFACT_BUNDLE_PATH,
        cold_start_policy_path: str | Path | None = COLD_START_POLICY_PATH,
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
        champion_snapshot_path: Path | str | None = None,
        drift_thresholds: DriftSafetyThresholds | None = None,
        tracer: DistributedTracer | None = None,
    ) -> RecommenderService:
        """Load a service from a saved artifact bundle.

        If ``cold_start_policy_path`` points at an existing cold-start bandit
        policy JSON (default: the project report path), it is loaded so unknown
        users are served by the learned bandit blend instead of pure popularity.
        """
        service = cls(
            load_artifact(artifact_path),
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
            champion_snapshot_path=champion_snapshot_path,
            drift_thresholds=drift_thresholds,
            tracer=tracer,
        )
        if cold_start_policy_path is not None and Path(cold_start_policy_path).exists():
            service.cold_start_policy = load_cold_start_policy(cold_start_policy_path)
        return service

    def metadata(self) -> dict[str, Any]:
        """Return artifact and training metadata."""
        try:
            bandit = self.bandit_status()
        except (FileNotFoundError, ValueError) as error:
            bandit = {"available": False, "error": str(error)}
        return {
            "version": self.artifact.version,
            "metadata": self.artifact.metadata,
            "training_config": self.artifact.training_config,
            "hybrid_config": self.artifact.hybrid_config,
            "ranking_config": self.artifact.ranking_config,
            "cold_start": {
                "strategy": ("bandit" if self.cold_start_policy else "popular"),
                "policy": self.cold_start_policy,
                "context_features": list(self.context_features),
                "supported_policies": list(SUPPORTED_BANDIT_POLICIES),
            },
            "bandit": bandit,
            "ltr": {
                "available": self.artifact.ltr_model is not None,
                "track_available": (
                    getattr(self.artifact, "track_ltr_model", None) is not None
                ),
            },
            "track_ltr": {
                "available": (
                    getattr(self.artifact, "track_ltr_model", None) is not None
                ),
            },
            "content": {
                "num_features": len(self.artifact.content_artifacts.feature_names),
                "feature_names": self.artifact.content_artifacts.feature_names,
            },
        }

    def bandit_status(
        self,
        *,
        state_path: str | Path | None = None,
        feedback_journal_path: str | Path | None = None,
        snapshot_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Return a readable snapshot of the cold-start bandit lifecycle.

        Reads the persisted bandit state and feedback journal (defaults to the
        project report paths) together with the active policy and reports
        per-arm statistics, policy weights, journal length/pending count, and
        last fold time. Missing files are reported cleanly; corrupt files
        raise so the operator sees the problem.
        """
        state_path = Path(state_path) if state_path is not None else BANDIT_STATE_PATH
        journal_path = (
            Path(feedback_journal_path)
            if feedback_journal_path is not None
            else BANDIT_FEEDBACK_PATH
        )
        sn_dir = (
            Path(snapshot_dir) if snapshot_dir is not None else BANDIT_SNAPSHOTS_DIR
        )
        state = load_bandit_state(state_path) if state_path.exists() else None
        feedback = load_bandit_feedback(journal_path) if journal_path.exists() else []
        status = summarize_bandit_lifecycle(
            state=state,
            policy=self.cold_start_policy,
            feedback=feedback,
        )
        status["auto_sweep_threshold"] = self.auto_sweep_threshold
        status["policy_type"] = self.bandit_policy_type
        status["alpha_decay"] = self.bandit_alpha_decay
        status["gamma"] = self.bandit_gamma
        status["snapshots_count"] = len(self.list_bandit_snapshots(snapshot_dir=sn_dir))
        status["supported_policies"] = list(SUPPORTED_BANDIT_POLICIES)
        status["champion_snapshot"] = self.get_champion_snapshot(snapshot_dir=sn_dir)
        status["drift_guardrails"] = {
            "enabled": self.drift_guardrails_enabled,
            "auto_rollback": self.auto_rollback_on_drift,
            "thresholds": self.drift_thresholds.to_dict(),
        }
        if self.feedback_queue is not None:
            status["streaming_queue"] = self.feedback_queue.get_metrics().to_dict()
        if self.maintenance_worker is not None:
            status["maintenance_worker"] = (
                self.maintenance_worker.get_metrics().to_dict()
            )
        return status

    def flush_feedback(self, timeout: float | None = 5.0) -> None:
        """Flush any pending records in the streaming feedback queue."""
        if self.feedback_queue is not None:
            self.feedback_queue.flush(timeout=timeout)

    def streaming_health(self) -> dict[str, Any]:
        """Assess real-time health across streaming queue and maintenance daemon."""
        queue_enabled = self.feedback_queue is not None
        maintenance_enabled = self.maintenance_worker is not None

        if not queue_enabled and not maintenance_enabled:
            return {
                "status": "disabled",
                "healthy": True,
                "queue_enabled": False,
                "maintenance_enabled": False,
                "queue": None,
                "maintenance": None,
                "warnings": [],
                "timestamp": datetime.now(UTC).isoformat(),
            }

        warnings: list[str] = []
        is_unhealthy = False
        is_degraded = False

        q_dict: dict[str, Any] | None = None
        if self.feedback_queue is not None:
            q_metrics = self.feedback_queue.get_metrics()
            q_dict = q_metrics.to_dict()
            if not q_metrics.is_running or self.feedback_queue.is_closed:
                warnings.append("Streaming feedback queue worker is not running.")
                is_unhealthy = True
            if q_metrics.flush_errors > 0:
                warnings.append(
                    f"Streaming feedback queue encountered "
                    f"{q_metrics.flush_errors} flush error(s)."
                )
                is_unhealthy = True
            if q_metrics.dropped_count > 0:
                warnings.append(
                    f"Streaming feedback queue dropped "
                    f"{q_metrics.dropped_count} record(s) under backpressure."
                )
                is_degraded = True
            if q_metrics.utilization_pct >= 80.0:
                warnings.append(
                    f"Streaming feedback queue saturation is high "
                    f"({q_metrics.utilization_pct}%)."
                )
                is_degraded = True

        m_dict: dict[str, Any] | None = None
        if self.maintenance_worker is not None:
            w_metrics = self.maintenance_worker.get_metrics()
            m_dict = w_metrics.to_dict()
            if not w_metrics.is_running or w_metrics.is_closed:
                warnings.append("Bandit maintenance daemon is not running.")
                is_unhealthy = True
            if w_metrics.errors_count > 0:
                warnings.append(
                    f"Bandit maintenance worker encountered "
                    f"{w_metrics.errors_count} error(s)."
                )
                is_unhealthy = True
            if w_metrics.drift_violations_count > 0:
                warnings.append(
                    f"Bandit maintenance detected "
                    f"{w_metrics.drift_violations_count} drift violation(s)."
                )
                is_degraded = True

        if is_unhealthy:
            status = "unhealthy"
            healthy = False
        elif is_degraded:
            status = "degraded"
            healthy = True
        else:
            status = "healthy"
            healthy = True

        return {
            "status": status,
            "healthy": healthy,
            "queue_enabled": queue_enabled,
            "maintenance_enabled": maintenance_enabled,
            "queue": q_dict,
            "maintenance": m_dict,
            "warnings": warnings,
            "timestamp": datetime.now(UTC).isoformat(),
        }

    def bandit_observability(
        self,
        *,
        include_ope: bool = False,
        ope_policy: str | dict[str, float] | None = None,
        feedback_journal_path: str | Path | None = None,
        snapshot_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Aggregate diagnostics and telemetry across the bandit subsystem."""
        sn_dir = (
            Path(snapshot_dir) if snapshot_dir is not None else BANDIT_SNAPSHOTS_DIR
        )
        snapshots = self.list_bandit_snapshots(snapshot_dir=sn_dir)
        champion_snap = self.get_champion_snapshot(snapshot_dir=sn_dir)
        health_summary = self.streaming_health()

        q_dict: dict[str, Any] | None = None
        if self.feedback_queue is not None:
            q_dict = self.feedback_queue.get_metrics().to_dict()

        m_dict: dict[str, Any] | None = None
        sweep_timings: dict[str, Any] | None = None
        if self.maintenance_worker is not None:
            w_m = self.maintenance_worker.get_metrics()
            m_dict = w_m.to_dict()
            sweep_timings = {
                "total_sweep_duration_seconds": w_m.total_sweep_duration_seconds,
                "avg_sweep_duration_seconds": w_m.avg_sweep_duration_seconds,
                "min_sweep_duration_seconds": w_m.min_sweep_duration_seconds,
                "max_sweep_duration_seconds": w_m.max_sweep_duration_seconds,
                "last_sweep_duration_seconds": w_m.last_sweep_duration_seconds,
            }

        guardrail_stats = {
            "enabled": self.drift_guardrails_enabled,
            "auto_rollback": self.auto_rollback_on_drift,
            "thresholds": self.drift_thresholds.to_dict(),
            "drift_evaluations_count": (
                m_dict.get("drift_evaluations_count", 0) if m_dict else 0
            ),
            "drift_violations_count": (
                m_dict.get("drift_violations_count", 0) if m_dict else 0
            ),
            "rollbacks_count": (m_dict.get("rollbacks_count", 0) if m_dict else 0),
            "last_drift_result": (m_dict.get("last_drift_result") if m_dict else None),
            "last_rollback_at": (m_dict.get("last_rollback_at") if m_dict else None),
            "last_rollback_reason": (
                m_dict.get("last_rollback_reason") if m_dict else None
            ),
        }

        ope_result: dict[str, Any] | None = None
        if include_ope:
            try:
                ope_result = self.evaluate_bandit_off_policy(
                    feedback_journal_path=feedback_journal_path,
                    target_policy=ope_policy,
                )
            except Exception as ope_err:
                ope_result = {
                    "available": False,
                    "error": str(ope_err),
                }

        return {
            "timestamp": datetime.now(UTC).isoformat(),
            "health": health_summary,
            "streaming_queue": q_dict,
            "maintenance_worker": m_dict,
            "sweep_timings": sweep_timings,
            "guardrails": guardrail_stats,
            "snapshots": {
                "total_count": len(snapshots),
                "champion": champion_snap,
                "latest": snapshots[0]["filename"] if snapshots else None,
            },
            "off_policy_evaluation": ope_result,
        }

    def evaluate_alerts(
        self,
        *,
        dispatch: bool = True,
        remediate: bool = True,
        now: float | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Evaluate alert rules on live metrics and notify on state changes.

        Firing/resolved transitions are POSTed to the configured webhook when
        ``dispatch`` is true; delivery failures are logged, never raised.
        When ``remediate`` is true, matching automated self-healing remediation
        rules are triggered for firing transitions.
        """
        with self.tracer.span(
            "service.evaluate_alerts",
            attributes={
                "dispatch": dispatch,
                "remediate": remediate,
                "dry_run": dry_run,
            },
            kind=SpanKind.INTERNAL,
        ) as span:
            from music_recommender.telemetry import collect_service_metric_families

            transitions = self.alert_evaluator.evaluate(
                collect_service_metric_families(self)
            )
            delivered = 0
            if dispatch and self.alert_dispatcher is not None and transitions:
                delivered = self.alert_dispatcher.dispatch(transitions)

            remediations: list[dict[str, Any]] = []
            if remediate and transitions:
                for t in transitions:
                    action_results = self.alert_remediation_runner.handle_transition(
                        t, now=now, dry_run=dry_run
                    )
                    for r in action_results:
                        remediations.append(r.to_dict())

            # Correlate and track incident lifecycle
            for t in transitions:
                severity_str = (
                    t.rule.severity.value
                    if hasattr(t.rule.severity, "value")
                    else str(t.rule.severity)
                )
                decision, _ = self.alert_silencing_engine.evaluate(
                    rule_name=t.rule.name,
                    severity=severity_str,
                    labels=t.rule.labels,
                    now=now,
                )
                is_silenced = decision is not SilenceDecision.ACTIVE
                t_rem_count = sum(
                    1 for r in remediations if r.get("rule_name") == t.rule.name
                )
                self.incident_tracker.record_transition(
                    t,
                    now=now,
                    remediations=t_rem_count,
                    silenced=is_silenced,
                )

            alerts = self.alert_evaluator.states()
            firing_count = sum(1 for a in alerts if a["status"] == "firing")
            span.set_attribute("alert.transition_count", len(transitions))
            span.set_attribute("alert.firing_count", firing_count)
            return {
                "alerts": alerts,
                "firing_count": firing_count,
                "transitions": [t.to_dict() for t in transitions],
                "webhook_configured": self.alert_dispatcher is not None,
                "notifications_delivered": delivered,
                "remediations_triggered": remediations,
            }

    def alert_states(self) -> list[dict[str, Any]]:
        """Return the current evaluation state for each configured alert rule."""
        return self.alert_evaluator.states()

    def get_alert_history(
        self,
        *,
        limit: int = 50,
        channel: str | None = None,
        status: str | None = None,
        severity: str | None = None,
        include_spillover: bool = False,
    ) -> list[dict[str, Any]]:
        """Return recently received alert notifications matching criteria."""
        if include_spillover:
            return self.alert_history.get_combined_events(
                limit=limit,
                channel=channel,
                status=status,
                severity=severity,
            )
        events = self.alert_history.get_events(
            limit=limit,
            channel=channel,
            status=status,
            severity=severity,
        )
        return [e.to_dict() for e in events]

    def record_dead_letter(
        self,
        record: DeadLetterAlertRecord | dict[str, Any],
    ) -> bool:
        """Record an unparseable or rejected alert notification to the DLQ."""
        if self.alert_spillover_storage is None:
            return False
        if isinstance(record, dict):
            rec = DeadLetterAlertRecord.from_dict(record)
        else:
            rec = record
        return self.alert_spillover_storage.record_dead_letter(rec)

    def get_dead_letter_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return captured dead-letter alert notifications from disk."""
        if self.alert_spillover_storage is None:
            return []
        return self.alert_spillover_storage.read_dead_letters(limit=limit)

    def purge_dead_letters(self) -> int:
        """Clear all captured dead-letter queue records, returning count purged."""
        if self.alert_spillover_storage is None:
            return 0
        return self.alert_spillover_storage.purge_dead_letters()

    def get_alert_storage_stats(self) -> dict[str, Any]:
        """Return current storage statistics for alert spillover and DLQ."""
        if self.alert_spillover_storage is None:
            return {
                "spillover_count": 0,
                "spillover_bytes": 0,
                "dlq_count": 0,
                "dlq_bytes": 0,
                "storage_dir": None,
            }
        return self.alert_spillover_storage.get_stats()

    def rotate_alert_storage(self, max_backups: int | None = None) -> dict[str, Any]:
        """Trigger size-capped rotation of alert storage files."""
        if self.alert_spillover_storage is None:
            return {"spillover_rotated": False, "dlq_rotated": False}
        return self.alert_spillover_storage.rotate_storage(max_backups=max_backups)

    def enforce_alert_retention(
        self,
        max_age_days: float | None = None,
        max_backups: int | None = None,
    ) -> dict[str, int]:
        """Prune outdated rotated files according to retention limits."""
        if self.alert_spillover_storage is None:
            return {"pruned_files": 0}
        return self.alert_spillover_storage.enforce_retention(
            max_age_days=max_age_days, max_backups=max_backups
        )

    def retry_dead_letters(
        self,
        policy: DLQRetryPolicy | None = None,
        target_url: str | None = None,
        channel: str | None = None,
        reason: str | None = None,
        dry_run: bool = False,
    ) -> DLQRetryReport:
        """Retry dead-letter alert queue records with exponential backoff."""
        if self.alert_spillover_storage is None:
            return DLQRetryReport(
                total_scanned=0,
                retried=0,
                succeeded=0,
                failed=0,
                exhausted=0,
                dry_run=dry_run,
            )
        return self.alert_spillover_storage.retry_dead_letters(
            policy=policy,
            target_url=target_url,
            channel=channel,
            reason=reason,
            dry_run=dry_run,
        )

    def archive_alert_storage(
        self,
        output_path: Path | str,
        format: str = "tar.gz",
        include_spillover: bool = True,
        include_dlq: bool = True,
    ) -> Path:
        """Package alert storage files into a compressed disaster recovery archive."""
        if self.alert_spillover_storage is None:
            raise RuntimeError("Alert spillover storage is not configured")
        return self.alert_spillover_storage.create_archive_bundle(
            output_path,
            format=format,
            include_spillover=include_spillover,
            include_dlq=include_dlq,
        )

    def get_alert_throttling_stats(self) -> dict[str, Any]:
        """Return metrics and state of alert notification throttling."""
        return self.alert_throttler.get_stats()

    def reset_alert_throttling(self) -> None:
        """Reset the alert notification throttling state and counters."""
        self.alert_throttler.reset()

    def get_alert_escalation_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return history of triggered escalation tier events."""
        return self.alert_escalation_engine.get_history(limit=limit)

    def dispatch_multichannel_alerts(
        self,
        transition: AlertTransition,
        channels: Sequence[str] | None = None,
    ) -> dict[str, tuple[bool, int, str]]:
        """Dispatch an alert transition across configured notification channels."""
        return self.alert_multichannel_dispatcher.dispatch(
            transition, channels=channels
        )

    def get_remediation_rules(self) -> list[dict[str, Any]]:
        """Return all registered self-healing remediation rules."""
        return self.alert_remediation_runner.get_rules()

    def get_remediation_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recently executed self-healing remediation actions."""
        return self.alert_remediation_runner.get_history(limit=limit)

    def trigger_remediation_action(
        self,
        rule_name: str,
        action_type: str | RemediationActionType,
        parameters: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Trigger a remediation action on demand."""
        res = self.alert_remediation_runner.execute_action(
            rule_name=rule_name,
            action_type=str(action_type),
            parameters=parameters,
            dry_run=dry_run,
        )
        return res.to_dict()

    def get_circuit_breaker_stats(self) -> dict[str, Any]:
        """Return current states and metrics for all outbound circuit breakers."""
        cbs = self.alert_multichannel_dispatcher.get_stats().get("circuit_breakers", {})
        return cast(dict[str, Any], cbs if isinstance(cbs, dict) else {})

    def reset_circuit_breakers(self) -> None:
        """Reset all circuit breakers to CLOSED state."""
        self.alert_multichannel_dispatcher.reset()

    def add_silence_rule(self, rule: AlertSilenceRule) -> AlertSilenceRule:
        """Add an alert silencing rule."""
        return self.alert_silencing_engine.add_silence(rule)

    def remove_silence_rule(self, silence_id: str) -> bool:
        """Remove or expire an alert silencing rule."""
        return self.alert_silencing_engine.remove_silence(silence_id)

    def get_silence_rules(
        self, active_only: bool = False, now: float | None = None
    ) -> list[dict[str, Any]]:
        """Return registered alert silence rules."""
        rules = self.alert_silencing_engine.list_silences(
            active_only=active_only, now=now
        )
        return [r.to_dict() for r in rules]

    def schedule_maintenance_window(
        self, window: MaintenanceWindow
    ) -> MaintenanceWindow:
        """Schedule a maintenance window for alert suppression."""
        return self.alert_silencing_engine.add_maintenance_window(window)

    def cancel_maintenance_window(self, window_id: str) -> bool:
        """Cancel a maintenance window."""
        return self.alert_silencing_engine.remove_maintenance_window(window_id)

    def get_maintenance_windows(
        self, active_only: bool = False, now: float | None = None
    ) -> list[dict[str, Any]]:
        """Return scheduled maintenance windows."""
        windows = self.alert_silencing_engine.list_maintenance_windows(
            active_only=active_only, now=now
        )
        return [w.to_dict() for w in windows]

    @property
    def silencing_engine(self) -> AlertSilencingEngine:
        """Alias for alert silencing engine."""
        return self.alert_silencing_engine

    @property
    def multi_channel_dispatcher(self) -> MultiChannelDispatcher:
        """Alias for multi-channel alert dispatcher."""
        return self.alert_multichannel_dispatcher

    def get_incident_analytics(
        self,
        window_seconds: float = 86400.0,
        slo_target_pct: float = 99.9,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Return aggregated incident analytics (MTTD, MTTR, and SLO summary)."""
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
    ) -> list[dict[str, Any]]:
        """Return historical or active incident lifecycle records."""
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
    ) -> dict[str, Any]:
        """Return SLO availability compliance metrics for all alert rules."""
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

    def export_prometheus_metrics(
        self,
        *,
        custom_labels: dict[str, str] | None = None,
        request_tracker: Any | None = None,
        include_timestamps: bool = False,
    ) -> str:
        """Export service state and telemetry in Prometheus text format (0.0.4)."""
        from music_recommender.telemetry import export_prometheus_metrics

        return export_prometheus_metrics(
            self,
            request_tracker=request_tracker,
            custom_labels=custom_labels,
            include_timestamps=include_timestamps,
        )

    def export_metrics_json(
        self,
        *,
        custom_labels: dict[str, str] | None = None,
        request_tracker: Any | None = None,
        include_timestamps: bool = False,
        indent: int | None = 2,
    ) -> str:
        """Export service state and telemetry in structured JSON format."""
        from music_recommender.telemetry import export_metrics_json

        return export_metrics_json(
            self,
            request_tracker=request_tracker,
            custom_labels=custom_labels,
            include_timestamps=include_timestamps,
            indent=indent,
        )

    def export_influxdb_metrics(
        self,
        *,
        custom_labels: dict[str, str] | None = None,
        request_tracker: Any | None = None,
        default_measurement: str = "music_recommender",
        include_timestamps: bool = True,
    ) -> str:
        """Export service state and telemetry in InfluxDB Line Protocol 2.0 format."""
        from music_recommender.telemetry import export_influxdb_metrics

        return export_influxdb_metrics(
            self,
            request_tracker=request_tracker,
            custom_labels=custom_labels,
            default_measurement=default_measurement,
            include_timestamps=include_timestamps,
        )

    def push_telemetry(
        self,
        config: Any,
        *,
        request_tracker: Any | None = None,
        custom_labels: dict[str, str] | None = None,
    ) -> Any:
        """Push service telemetry to a remote collector endpoint."""
        from music_recommender.telemetry import (
            TelemetryPushAdapter,
            collect_service_metric_families,
            get_global_request_tracker,
        )

        families = collect_service_metric_families(self, custom_labels=custom_labels)
        tracker = request_tracker or get_global_request_tracker()
        families.extend(tracker.to_metric_families())

        adapter = TelemetryPushAdapter()
        return adapter.push(families, config)

    def correlate_alert_history(
        self,
        *,
        limit: int = 50,
        window_seconds: float = 300.0,
        include_spillover: bool = False,
        custom_rules: Any | None = None,
    ) -> Any:
        """Perform root-cause correlation analysis over active/recent alert history."""
        from music_recommender.alerting import (
            DEFAULT_ALERT_CORRELATION_RULES,
            AlertCorrelationGraph,
        )

        history = self.get_alert_history(
            limit=limit,
            include_spillover=include_spillover,
        )
        rules = custom_rules or DEFAULT_ALERT_CORRELATION_RULES
        graph = AlertCorrelationGraph(rules=rules)
        return graph.correlate(history, window_seconds=window_seconds)

    def get_trace(self, trace_id: str) -> list[SpanRecord]:
        """Retrieve all spans belonging to a trace, ordered chronologically."""
        return self.tracer.get_trace(trace_id)

    def search_spans(
        self,
        trace_id: str | None = None,
        name: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[SpanRecord]:
        """Search buffered spans by trace ID, operation name, or status."""
        return self.tracer.get_spans(
            trace_id=trace_id,
            name=name,
            status=status,
            limit=limit,
        )

    def correlate_alert_traces(
        self,
        alert_name: str,
        timestamp: float | str | None = None,
        window_seconds: float = 300.0,
        incident_id: str | None = None,
    ) -> TraceCorrelationResult:
        """Correlate an alert or incident with candidate traces and error spans."""
        return self.trace_correlator.correlate(
            alert_name=alert_name,
            timestamp=timestamp,
            window_seconds=window_seconds,
            incident_id=incident_id,
        )

    def export_otlp_traces(
        self,
        trace_id: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Export traces in standard OpenTelemetry JSON format."""
        return self.tracer.to_otlp_export(trace_id=trace_id, limit=limit)

    def get_rate_limit_stats(self) -> dict[str, Any]:
        """Return aggregate rate-limiter telemetry and active tenant quotas."""
        return self.rate_limiter.get_stats()

    def get_tenant_quota(self, tenant_id: str) -> dict[str, Any]:
        """Return detailed quota and rate-limit usage for a tenant."""
        return self.rate_limiter.get_tenant_usage(tenant_id)

    def set_tenant_tier(
        self,
        tenant_id: str,
        tier: TenantTier | str,
    ) -> dict[str, Any]:
        """Assign a service tier to a tenant and return updated quota snapshot."""
        resolved_tier = tier if isinstance(tier, TenantTier) else TenantTier(tier)
        policy = self.rate_limiter.set_tenant_tier(tenant_id, resolved_tier)
        usage = self.rate_limiter.get_tenant_usage(tenant_id)
        return {"policy": policy.to_dict(), "usage": usage}

    def block_tenant(
        self,
        tenant_id: str,
        duration_seconds: float | None = None,
        reason: str = "manual_block",
    ) -> dict[str, Any]:
        """Quarantine a tenant for a duration and return updated usage."""
        blocked_until = self.rate_limiter.block_tenant(
            tenant_id,
            duration_seconds=duration_seconds,
            reason=reason,
        )
        return {
            "tenant_id": tenant_id,
            "blocked": True,
            "blocked_until": blocked_until,
            "reason": reason,
        }

    def unblock_tenant(self, tenant_id: str) -> dict[str, Any]:
        """Lift a tenant quarantine and clear recent violations."""
        was_blocked = self.rate_limiter.unblock_tenant(tenant_id)
        return {
            "tenant_id": tenant_id,
            "unblocked": True,
            "was_blocked": was_blocked,
            "usage": self.rate_limiter.get_tenant_usage(tenant_id),
        }

    def get_canary_status(self) -> dict[str, Any]:
        """Return shadow/canary deployment policy, arm metrics, and evaluation."""
        return self.canary_router.get_status()

    def configure_canary(
        self,
        *,
        canary_weight: float | None = None,
        shadow_enabled: bool | None = None,
        shadow_sample_rate: float | None = None,
        candidate_version: str | None = None,
        mode: DeploymentMode | str | None = None,
    ) -> dict[str, Any]:
        """Update shadow/canary routing policy and return the active status."""
        self.canary_router.update_policy(
            canary_weight=canary_weight,
            shadow_enabled=shadow_enabled,
            shadow_sample_rate=shadow_sample_rate,
            candidate_version=candidate_version,
            mode=mode,
        )
        return self.canary_router.get_status()

    def evaluate_canary_guardrails(
        self,
        *,
        auto_rollback: bool = True,
    ) -> dict[str, Any]:
        """Evaluate online A/B statistical and reliability guardrails."""
        evaluation = self.canary_router.evaluate_guardrails(auto_rollback=auto_rollback)
        return {
            "evaluation": evaluation.to_dict(),
            "policy": self.canary_router.policy.to_dict(),
        }

    def rollback_canary(self, reason: str = "manual_rollback") -> dict[str, Any]:
        """Immediately roll back canary/shadow traffic to champion."""
        policy = self.canary_router.rollback(reason=reason)
        return {"rolled_back": True, "reason": reason, "policy": policy.to_dict()}

    def promote_canary(self) -> dict[str, Any]:
        """Promote the canary candidate to 100% serving traffic."""
        policy = self.canary_router.promote()
        return {"promoted": True, "policy": policy.to_dict()}

    def get_feature_drift_status(self) -> dict[str, Any]:
        """Return feature drift baselines, observation counts, and staleness."""
        return self.drift_monitor.get_status()

    def register_feature_baseline(
        self,
        name: str,
        values: Sequence[float],
        *,
        bins: int = 10,
    ) -> dict[str, Any]:
        """Register a reference baseline distribution for a feature."""
        baseline = self.drift_monitor.register_baseline(name, values, bins=bins)
        return baseline.to_dict()

    def record_feature_observations(
        self,
        name: str,
        values: Sequence[float],
    ) -> dict[str, Any]:
        """Record recent feature observations for drift monitoring."""
        count = self.drift_monitor.record_observations(name, values)
        return {"feature_name": name, "observation_count": count}

    def evaluate_feature_drift(self) -> dict[str, Any]:
        """Evaluate feature drift, embedding staleness, and retrain trigger."""
        return self.drift_monitor.evaluate_drift()

    def acknowledge_retrain(
        self,
        *,
        clear_observations: bool = True,
    ) -> dict[str, Any]:
        """Acknowledge retraining completion and reset cooldown."""
        return self.drift_monitor.acknowledge_retrain(
            clear_observations=clear_observations
        )

    def get_replication_status(self) -> dict[str, Any]:
        """Return multi-region replication manifest and regional edge status."""
        return self.replicator.get_status()

    def register_replication_region(
        self,
        region_id: str,
        endpoint_url: str,
        *,
        priority: int = 1,
        weight: float = 1.0,
    ) -> dict[str, Any]:
        """Register or update a regional serving endpoint."""
        endpoint = self.replicator.register_region(
            region_id, endpoint_url, priority=priority, weight=weight
        )
        return endpoint.to_dict(self.replicator._manifest)

    def sync_replication_regions(
        self,
        *,
        region_id: str | None = None,
    ) -> dict[str, Any]:
        """Synchronize the active manifest across one or all regions."""
        if region_id is not None:
            endpoint = self.replicator.sync_region(region_id)
            return endpoint.to_dict(self.replicator._manifest)
        return self.replicator.sync_all_regions()

    def route_geo_request(
        self,
        preferred_region: str | None = None,
    ) -> dict[str, Any]:
        """Route a request to the optimal healthy region with geo-failover."""
        return self.replicator.route_request(
            preferred_region=preferred_region
        ).to_dict()

    def get_explainability_status(self) -> dict[str, Any]:
        """Return explainability graph and preference profile telemetry."""
        return self.explainability_engine.get_status()

    def get_user_preferences(self, user_id: str) -> dict[str, Any]:
        """Return stored UserPreferenceProfile for a user."""
        return self.explainability_engine.get_user_preferences(user_id).to_dict()

    def set_user_preferences(
        self,
        user_id: str,
        *,
        boosted_genres: dict[str, float] | None = None,
        muted_genres: Sequence[str] | None = None,
        boosted_moods: dict[str, float] | None = None,
        blocked_artists: Sequence[str] | None = None,
        content_weight_override: float | None = None,
    ) -> dict[str, Any]:
        """Create or update user preference overrides."""
        profile = self.explainability_engine.set_user_preferences(
            user_id,
            boosted_genres=boosted_genres,
            muted_genres=muted_genres,
            boosted_moods=boosted_moods,
            blocked_artists=blocked_artists,
            content_weight_override=content_weight_override,
        )
        return profile.to_dict()

    def explain_recommendation_graph(
        self,
        user_id: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Generate an explanation graph over a user's top recommendations."""
        rec_res = self.recommend_user(user_id, top_k=top_k)
        raw_items = rec_res.get("recommendations", [])
        reranked = self.explainability_engine.apply_preferences(user_id, raw_items)
        return self.explainability_engine.build_explanation_graph(user_id, reranked)

    def generate_counterfactual_recourse(
        self,
        user_id: str,
        artist_id: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Generate counterfactual recourse actions for a target artist."""
        rec_res = self.recommend_user(user_id, top_k=top_k)
        recs = rec_res.get("recommendations", [])
        cutoff = float(recs[-1]["score"]) if recs else 1.0
        target_item: dict[str, Any] = {"artist_id": artist_id, "score": 0.0}
        meta_df = self.artifact.content_artifacts.metadata
        matched = meta_df[meta_df["artist_id"] == artist_id]
        if not matched.empty:
            row = matched.iloc[0]
            target_item["genres"] = row.get("genres")
            target_item["mood_tags"] = row.get("mood_tags")
        suggestions = self.explainability_engine.generate_counterfactuals(
            user_id, target_item, top_cutoff_score=cutoff
        )
        return {
            "user_id": user_id,
            "artist_id": artist_id,
            "top_cutoff_score": round(cutoff, 4),
            "suggestions": [s.to_dict() for s in suggestions],
        }

    def get_privacy_status(self) -> dict[str, Any]:
        """Return federated privacy consent ledger and DP budget telemetry."""
        return self.privacy_manager.get_status()

    def set_user_consent(
        self,
        user_id: str,
        scopes: Sequence[ConsentScope | str],
    ) -> dict[str, Any]:
        """Grant consent scopes for a user."""
        return self.privacy_manager.set_consent(user_id, scopes).to_dict()

    def revoke_user_consent(self, user_id: str) -> dict[str, Any]:
        """Revoke all consent scopes for a user."""
        return self.privacy_manager.revoke_consent(user_id).to_dict()

    def get_user_privacy_budget(self, user_id: str) -> dict[str, Any]:
        """Return differential privacy budget state for a user."""
        return self.privacy_manager.get_budget(user_id).to_dict()

    def aggregate_federated_updates(
        self,
        updates: Sequence[tuple[str, Sequence[float]]],
        *,
        epsilon_per_user: float = 0.5,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Aggregate consented user updates with L2 clipping and DP noise."""
        return self.privacy_manager.aggregate_federated_updates(
            updates, epsilon_per_user=epsilon_per_user, seed=seed
        )

    def get_postmortem_status(self) -> dict[str, Any]:
        """Return incident postmortem engine status and current SLA summary."""
        return self.postmortem_engine.get_status()

    def generate_incident_postmortem(
        self,
        incident_id: str,
        title: str,
        severity: IncidentSeverity | str,
        duration_minutes: float,
        symptoms: Sequence[str],
        *,
        root_cause_summary: str | None = None,
        timeline: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Generate a structured incident postmortem and match root-cause runbooks."""
        pm = self.postmortem_engine.generate_postmortem(
            incident_id=incident_id,
            title=title,
            severity=severity,
            duration_minutes=duration_minutes,
            symptoms=list(symptoms),
            root_cause_summary=root_cause_summary,
            timeline=list(timeline) if timeline is not None else None,
        )
        return pm.to_dict()

    def get_sla_compliance_report(self) -> dict[str, Any]:
        """Return rolling SLA compliance and error-budget burn report."""
        return self.postmortem_engine.compute_sla_report().to_dict()

    def match_incident_runbooks(
        self,
        symptoms: Sequence[str],
        *,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Match root-cause remediation runbooks for the given symptoms."""
        return [
            rb.to_dict()
            for rb in self.postmortem_engine.match_runbooks(list(symptoms), top_k=top_k)
        ]

    def get_cold_start_transfer_status(self) -> dict[str, Any]:
        """Return cold-start metadata transfer and onboarding telemetry."""
        return self.transfer_engine.get_status()

    def onboard_cold_start_artist(
        self,
        artist_id: str,
        artist_name: str,
        *,
        source_platform: str = "spotify",
        genres: Sequence[str] = (),
        mood_tags: Sequence[str] = (),
        country: str = "",
        era: str = "",
        external_popularity: float = 0.0,
        top_k_anchors: int = 5,
        min_confidence: float = 0.25,
    ) -> dict[str, Any]:
        """Project and onboard a zero-interaction artist via metadata transfer."""
        profile = ExternalArtistProfile(
            artist_id=artist_id,
            artist_name=artist_name,
            source_platform=source_platform,
            genres=tuple(genres),
            mood_tags=tuple(mood_tags),
            country=country,
            era=era,
            external_popularity=external_popularity,
        )
        return self.transfer_engine.onboard_artist(
            profile,
            top_k_anchors=top_k_anchors,
            min_confidence=min_confidence,
        ).to_dict()

    def get_onboarded_artist(self, artist_id: str) -> dict[str, Any] | None:
        """Retrieve an onboarded cold-start artist record if present."""
        record = self.transfer_engine.get_onboarded(artist_id)
        return record.to_dict() if record is not None else None

    def list_onboarded_artists(self) -> list[dict[str, Any]]:
        """Return all onboarded cold-start artist records."""
        return [r.to_dict() for r in self.transfer_engine.list_onboarded()]

    def get_mood_trajectory_status(self) -> dict[str, Any]:
        """Return real-time mood trajectory engine telemetry."""
        return self.trajectory_engine.get_status()

    def sequence_session_playlist(
        self,
        session_id: str,
        *,
        arc: TrajectoryArc | str = TrajectoryArc.WARM_UP,
        candidates: Sequence[MoodPoint | dict[str, Any]] | None = None,
        max_items: int | None = 10,
        smoothness_weight: float = 0.4,
    ) -> dict[str, Any]:
        """Adaptively sequence a session playlist along the requested mood arc."""
        points: list[MoodPoint] = []
        if candidates is not None:
            for item in candidates:
                points.append(
                    item
                    if isinstance(item, MoodPoint)
                    else MoodPoint.from_dict(dict(item))
                )
        else:
            metadata = self.artifact.content_artifacts.metadata
            for row in metadata.to_dict("records"):
                tags = _split_catalog_terms(row.get("mood_tags", ""))
                points.append(
                    infer_mood_point(
                        item_id=str(row.get("artist_id", "")),
                        title=str(row.get("artist_name", "")),
                        mood_tags=tags,
                    )
                )
        return self.trajectory_engine.sequence_playlist(
            session_id=session_id,
            candidates=points,
            arc=arc,
            max_items=max_items,
            smoothness_weight=smoothness_weight,
        ).to_dict()

    def get_session_mood_playlist(self, session_id: str) -> dict[str, Any] | None:
        """Retrieve a previously sequenced session playlist if present."""
        playlist = self.trajectory_engine.get_session_playlist(session_id)
        return playlist.to_dict() if playlist is not None else None

    def get_cost_attribution_status(self) -> dict[str, Any]:
        """Return multi-tenant cost attribution and budget telemetry."""
        return self.cost_engine.get_status()

    def record_tenant_usage(
        self,
        tenant_id: str,
        *,
        requests: int = 0,
        cpu_seconds: float = 0.0,
        storage_gb: float = 0.0,
        egress_gb: float = 0.0,
        training_minutes: float = 0.0,
    ) -> dict[str, Any]:
        """Record billable resource usage for a tenant."""
        return self.cost_engine.record_usage(
            tenant_id,
            requests=requests,
            cpu_seconds=cpu_seconds,
            storage_gb=storage_gb,
            egress_gb=egress_gb,
            training_minutes=training_minutes,
        ).to_dict()

    def get_tenant_cost_summary(self, tenant_id: str) -> dict[str, Any]:
        """Return attributed USD cost summary for a tenant."""
        return self.cost_engine.get_tenant_summary(tenant_id).to_dict()

    def forecast_serving_capacity(
        self,
        *,
        daily_request_samples: Sequence[float] | None = None,
        horizon_days: int = 30,
        replica_capacity_rps: float = 50.0,
        current_replicas: int = 2,
        target_utilization: float = 0.7,
    ) -> dict[str, Any]:
        """Project future serving demand, replica sizing, and monthly cost."""
        return self.cost_engine.forecast_capacity(
            daily_request_samples=(
                list(daily_request_samples)
                if daily_request_samples is not None
                else None
            ),
            horizon_days=horizon_days,
            replica_capacity_rps=replica_capacity_rps,
            current_replicas=current_replicas,
            target_utilization=target_utilization,
        ).to_dict()

    def get_model_card_status(self) -> dict[str, Any]:
        """Return fairness auditing and compliance model card telemetry."""
        return self.model_card_engine.get_status()

    def run_fairness_audit(
        self,
        recommendations_by_user: dict[str, list[str]] | None = None,
        *,
        sample_users: int = 5,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Run a popularity/exposure fairness audit on provided or sampled recs."""
        catalog_ids = [
            str(aid) for aid in self.artifact.mappings.get("artist_id_to_index", {})
        ]
        metadata = self.artifact.content_artifacts.metadata
        item_groups: dict[str, str] = {}
        if metadata is not None and hasattr(metadata, "to_dict"):
            for row in metadata.to_dict("records"):
                aid = str(row.get("artist_id", ""))
                genres = _split_catalog_terms(row.get("genres", ""))
                if aid and genres:
                    item_groups[aid] = genres[0].lower()

        if recommendations_by_user is None:
            recs: dict[str, list[str]] = {}
            user_ids = list(self.artifact.mappings.get("user_id_to_index", {}).keys())[
                : max(1, sample_users)
            ]
            for uid in user_ids:
                res = self.recommend_user(user_id=str(uid), top_k=top_k)
                recs[str(uid)] = [
                    str(item["artist_id"]) for item in res.get("recommendations", [])
                ]
        else:
            recs = recommendations_by_user

        return self.model_card_engine.run_fairness_audit(
            recs,
            catalog_item_ids=catalog_ids or None,
            item_groups=item_groups or None,
        ).to_dict()

    def generate_model_card(
        self,
        model_name: str = "hybrid-als-music-recommender",
        model_version: str = "0.53.0",
    ) -> dict[str, Any]:
        """Generate a compliance model card populated with service health metadata."""
        health = self.health()
        training_summary = {
            "artifact_version": health.get("artifact_version"),
            "num_users": health.get("num_users"),
            "num_artists": health.get("num_artists"),
            "num_interactions": health.get("num_interactions"),
            "content_features": health.get("content_features"),
        }
        return self.model_card_engine.generate_model_card(
            model_name=model_name,
            model_version=model_version,
            training_summary=training_summary,
        ).to_dict()

    def get_vector_index_status(self) -> dict[str, Any]:
        """Return multi-modal semantic vector index and ANN benchmark status."""
        return self.vector_index.get_status()

    def search_multimodal_similar(
        self,
        item_id: str,
        *,
        top_k: int = 5,
        use_ann: bool = True,
        max_probe_buckets: int = 6,
    ) -> list[dict[str, Any]]:
        """Retrieve similar items using multi-modal LSH-ANN or exact cosine search."""
        hits = (
            self.vector_index.search_ann(
                item_id, top_k=top_k, max_probe_buckets=max_probe_buckets
            )
            if use_ann
            else self.vector_index.search_exact(item_id, top_k=top_k)
        )
        return [h.to_dict() for h in hits]

    def evaluate_vector_index_recall(
        self,
        *,
        top_k: int = 5,
        max_queries: int = 20,
        max_probe_buckets: int = 6,
    ) -> dict[str, Any]:
        """Evaluate LSH-ANN Recall@K and latency speedup against exact search."""
        return self.vector_index.evaluate_ann_recall(
            top_k=top_k,
            max_queries=max_queries,
            max_probe_buckets=max_probe_buckets,
        ).to_dict()

    def get_chaos_status(self) -> dict[str, Any]:
        """Return chaos fault-injection and canary rollback playbook status."""
        return self.chaos_controller.get_status()

    def list_chaos_playbooks(self) -> list[dict[str, Any]]:
        """Return all registered automated canary rollback playbooks."""
        return [pb.to_dict() for pb in self.chaos_controller.list_playbooks()]

    def register_chaos_fault(
        self,
        *,
        rule_id: str,
        fault_type: str,
        target_arm: str = "canary",
        probability: float = 0.25,
        latency_ms: float = 0.0,
        error_rate_boost: float = 0.0,
        blast_radius_pct: float = 10.0,
        enabled: bool = True,
        description: str = "",
    ) -> dict[str, Any]:
        """Register or update a deterministic chaos fault-injection rule."""
        rule = ChaosFaultRule(
            rule_id=rule_id,
            fault_type=FaultType(fault_type),
            target_arm=target_arm,
            probability=probability,
            latency_ms=latency_ms,
            error_rate_boost=error_rate_boost,
            blast_radius_pct=blast_radius_pct,
            enabled=enabled,
            description=description,
        )
        return self.chaos_controller.register_fault_rule(rule).to_dict()

    def simulate_chaos_blast_radius(
        self,
        *,
        rule_id: str | None = None,
        fault_type: str = "latency_spike",
        target_arm: str = "canary",
        probability: float = 0.25,
        latency_ms: float = 250.0,
        error_rate_boost: float = 0.0,
        blast_radius_pct: float = 20.0,
        sample_size: int = 200,
        baseline_error_rate: float = 0.01,
        baseline_p95_ms: float = 80.0,
        error_threshold: float = 0.05,
        latency_threshold_ms: float = 500.0,
    ) -> dict[str, Any]:
        """Simulate latency and error blast radius for a registered or ad-hoc rule."""
        target: ChaosFaultRule | str
        if rule_id is not None:
            target = rule_id
        else:
            target = ChaosFaultRule(
                rule_id="adhoc-simulation",
                fault_type=FaultType(fault_type),
                target_arm=target_arm,
                probability=probability,
                latency_ms=latency_ms,
                error_rate_boost=error_rate_boost,
                blast_radius_pct=blast_radius_pct,
            )
        return self.chaos_controller.simulate_blast_radius(
            target,
            sample_size=sample_size,
            baseline_error_rate=baseline_error_rate,
            baseline_p95_ms=baseline_p95_ms,
            error_threshold=error_threshold,
            latency_threshold_ms=latency_threshold_ms,
        ).to_dict()

    def trigger_canary_rollback_playbook(
        self,
        *,
        playbook_id: str,
        reason: str,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Execute a canary rollback playbook wired to the service's canary router."""
        return self.chaos_controller.trigger_rollback(
            playbook_id,
            reason=reason,
            canary_router=self.canary_router,
            dry_run=dry_run,
        ).to_dict()

    def evaluate_auto_rollback(
        self,
        *,
        error_rate: float,
        p95_latency_ms: float,
        fault_type: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any] | None:
        """Evaluate metrics against rollback playbooks and trigger canary rollback."""
        ft = FaultType(fault_type) if fault_type is not None else None
        record = self.chaos_controller.evaluate_and_auto_rollback(
            error_rate=error_rate,
            p95_latency_ms=p95_latency_ms,
            fault_type=ft,
            canary_router=self.canary_router,
            dry_run=dry_run,
        )
        return record.to_dict() if record is not None else None

    def get_graph_community_status(self) -> dict[str, Any]:
        """Return listening graph community detection and playlist status."""
        return self.graph_engine.get_status()

    def detect_graph_communities(
        self, *, max_iterations: int = 20
    ) -> list[dict[str, Any]]:
        """Run weighted bipartite Label Propagation community detection."""
        return [
            comm.to_dict()
            for comm in self.graph_engine.detect_communities(
                max_iterations=max_iterations
            )
        ]

    def list_graph_communities(self) -> list[dict[str, Any]]:
        """Return currently detected listening graph communities."""
        return [comm.to_dict() for comm in self.graph_engine.list_communities()]

    def compute_taste_cluster_overlap(
        self, *, user_a: str, user_b: str
    ) -> dict[str, Any]:
        """Compute pairwise taste-cluster overlap between two users."""
        return self.graph_engine.compute_taste_overlap(user_a, user_b).to_dict()

    def co_author_collaborative_playlist(
        self,
        *,
        co_authors: list[str],
        title: str = "Collaborative Mix",
        strategy: str = "borda",
        top_k: int = 10,
        exclude_single_listener: bool = False,
        playlist_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate a consensus collaborative playlist for a group of co-authors."""
        return self.graph_engine.co_author_playlist(
            co_authors,
            title=title,
            strategy=ConsensusStrategy(strategy),
            top_k=top_k,
            exclude_single_listener=exclude_single_listener,
            playlist_id=playlist_id,
        ).to_dict()

    def list_collaborative_playlists(self) -> list[dict[str, Any]]:
        """Return all co-authored collaborative playlists."""
        return [pl.to_dict() for pl in self.graph_engine.list_playlists()]

    def record_request(
        self,
        endpoint: str,
        method: str = "GET",
        status_code: int = 200,
        duration_seconds: float = 0.0,
    ) -> None:
        """Record an executed request in the service telemetry tracker."""
        from music_recommender.telemetry import get_global_request_tracker

        get_global_request_tracker().record_request(
            endpoint=endpoint,
            method=method,
            status_code=status_code,
            duration_seconds=duration_seconds,
        )

    def close(self, timeout: float | None = 5.0) -> None:
        """Release background resources (maintenance worker and feedback queue)."""
        if self.maintenance_worker is not None:
            self.maintenance_worker.close(timeout=timeout)
        if self.feedback_queue is not None:
            self.feedback_queue.close(timeout=timeout)

    def __enter__(self) -> RecommenderService:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.close()

    def sweep_bandit_feedback(
        self,
        *,
        state_path: str | Path | None = None,
        feedback_journal_path: str | Path | None = None,
        snapshot_dir: str | Path | None = None,
        context_features: Sequence[str] | None = None,
        gamma: float | None = None,
    ) -> dict[str, Any]:
        """Fold pending served feedback into the persisted bandit state.

        Applies the idempotent journal sweep (only records not yet folded are
        applied), persists the updated state, and returns the refreshed
        lifecycle status. Requires a state already to have been written (by
        ``simulate-bandit --write-state`` or ``bandit-update``). When
        ``context_features`` is supplied, it is cross-checked against the
        state's recorded feature set before folding.
        """
        with self._sweep_lock:
            if self.feedback_queue is not None and not self.feedback_queue.is_closed:
                self.feedback_queue.flush(timeout=2.0)
            state_path = (
                Path(state_path) if state_path is not None else BANDIT_STATE_PATH
            )
            journal_path = (
                Path(feedback_journal_path)
                if feedback_journal_path is not None
                else BANDIT_FEEDBACK_PATH
            )
            sn_dir = (
                Path(snapshot_dir) if snapshot_dir is not None else BANDIT_SNAPSHOTS_DIR
            )
            state = load_bandit_state(state_path)
            if context_features is not None:
                validate_state_context_features(state, context_features)
            feedback = (
                load_bandit_feedback(journal_path) if journal_path.exists() else []
            )
            effective_gamma = float(gamma) if gamma is not None else self.bandit_gamma
            if (
                not np.isfinite(effective_gamma)
                or effective_gamma <= 0.0
                or effective_gamma > 1.0
            ):
                raise ValueError(
                    f"gamma must be in the range (0, 1], got {effective_gamma}."
                )
            updated, sweep_summary = sweep_bandit_journal(
                state, feedback, gamma=effective_gamma
            )
            folded_count = int(sweep_summary.get("folded_count", 0))

            drift_res: DriftSafetyResult | None = None
            if self.drift_guardrails_enabled and folded_count > 0:
                champ = get_champion_snapshot(sn_dir)
                if champ and champ.is_file():
                    baseline_st = load_bandit_snapshot(champ)
                    ref_label = champ.name
                else:
                    baseline_st = state
                    ref_label = "prior_state"
                drift_res = evaluate_drift_safety(
                    target=updated,
                    baseline=baseline_st,
                    thresholds=self.drift_thresholds,
                    reference_snapshot=ref_label,
                )
                if not drift_res.is_safe and self.auto_rollback_on_drift:
                    logger.warning(
                        "sweep_bandit_feedback: drift violation: %s. "
                        "Reverting to prior state.",
                        drift_res.violations,
                    )
                    status = self.bandit_status(
                        state_path=state_path,
                        feedback_journal_path=journal_path,
                        snapshot_dir=sn_dir,
                    )
                    status["drift_safety"] = drift_res.to_dict()
                    status["drift_safe"] = False
                    status["rolled_back"] = True
                    return status

            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(
                json.dumps(updated, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            status = self.bandit_status(
                state_path=state_path,
                feedback_journal_path=journal_path,
                snapshot_dir=sn_dir,
            )
            if drift_res is not None:
                status["drift_safety"] = drift_res.to_dict()
                status["drift_safe"] = drift_res.is_safe
            return status

    def create_bandit_snapshot(
        self,
        *,
        label: str | None = None,
        state_path: str | Path | None = None,
        snapshot_dir: str | Path | None = None,
    ) -> Path:
        """Create a timestamped snapshot of the current bandit state."""
        with self._sweep_lock:
            st_path = Path(state_path) if state_path is not None else BANDIT_STATE_PATH
            sn_dir = (
                Path(snapshot_dir) if snapshot_dir is not None else BANDIT_SNAPSHOTS_DIR
            )
            state = load_bandit_state(st_path)
            return save_bandit_snapshot(state, snapshot_dir=sn_dir, label=label)

    def list_bandit_snapshots(
        self,
        snapshot_dir: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """List existing bandit state snapshots sorted newest first."""
        sn_dir = (
            Path(snapshot_dir) if snapshot_dir is not None else BANDIT_SNAPSHOTS_DIR
        )
        return list_bandit_snapshots(snapshot_dir=sn_dir)

    def restore_bandit_snapshot(
        self,
        snapshot_path: str | Path,
        target_state_path: str | Path | None = None,
    ) -> Path:
        """Restore a snapshot into the active bandit state."""
        with self._sweep_lock:
            target = (
                Path(target_state_path)
                if target_state_path is not None
                else BANDIT_STATE_PATH
            )
            return restore_bandit_snapshot(snapshot_path, target_state_path=target)

    def prune_bandit_snapshots(
        self,
        max_keep: int = 10,
        snapshot_dir: str | Path | None = None,
    ) -> list[Path]:
        """Prune older snapshots keeping the max_keep newest."""
        sn_dir = (
            Path(snapshot_dir) if snapshot_dir is not None else BANDIT_SNAPSHOTS_DIR
        )
        return prune_bandit_snapshots(snapshot_dir=sn_dir, max_keep=max_keep)

    def compute_bandit_drift(
        self,
        *,
        reference_path: str | Path | None = None,
        state_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Compute drift between a reference state/snapshot and current state."""
        st_path = Path(state_path) if state_path is not None else BANDIT_STATE_PATH
        state_b = load_bandit_state(st_path)
        if reference_path is not None:
            ref_p = Path(reference_path)
        else:
            snapshots = self.list_bandit_snapshots()
            if snapshots:
                ref_p = Path(snapshots[0]["path"])
            else:
                raise FileNotFoundError(
                    "No reference_path provided and no snapshots found to "
                    "compare against."
                )
        state_a = load_bandit_snapshot(ref_p)
        return compute_bandit_drift(state_a, state_b)

    def tag_champion_snapshot(
        self,
        snapshot_path: str | Path,
        snapshot_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Tag a persisted bandit snapshot as the verified champion."""
        with self._sweep_lock:
            sn_dir = (
                Path(snapshot_dir) if snapshot_dir is not None else BANDIT_SNAPSHOTS_DIR
            )
            tagged = tag_champion_snapshot(snapshot_path, snapshot_dir=sn_dir)
            loaded = load_bandit_snapshot(tagged)
            return {
                "tagged": True,
                "path": str(tagged.resolve()),
                "filename": tagged.name,
                "is_champion": True,
                "label": loaded.get("snapshot", {}).get("label"),
                "total_selections": sum(
                    int(arm.get("selections", 0))
                    for arm in loaded.get("arms", {}).values()
                    if isinstance(arm, dict)
                ),
            }

    def get_champion_snapshot(
        self,
        snapshot_dir: str | Path | None = None,
    ) -> dict[str, Any] | None:
        """Resolve and return metadata of the active champion snapshot, if any."""
        sn_dir = (
            Path(snapshot_dir) if snapshot_dir is not None else BANDIT_SNAPSHOTS_DIR
        )
        found = get_champion_snapshot(sn_dir)
        if found is None or not found.is_file():
            return None
        loaded = load_bandit_snapshot(found)
        snap_meta = loaded.get("snapshot", {})
        return {
            "path": str(found.resolve()),
            "filename": found.name,
            "label": snap_meta.get("label"),
            "is_champion": bool(snap_meta.get("is_champion", False)),
            "created_at": (snap_meta.get("created_at") or loaded.get("generated_at")),
            "total_selections": sum(
                int(arm.get("selections", 0))
                for arm in loaded.get("arms", {}).values()
                if isinstance(arm, dict)
            ),
        }

    def rollback_bandit_state(
        self,
        snapshot_path: str | Path | None = None,
        target_state_path: str | Path | None = None,
        snapshot_dir: str | Path | None = None,
        *,
        update_active_policy: bool = True,
    ) -> dict[str, Any]:
        """Roll back active bandit state to a snapshot and refresh serving policy."""
        with self._sweep_lock:
            target = (
                Path(target_state_path)
                if target_state_path is not None
                else BANDIT_STATE_PATH
            )
            sn_dir = (
                Path(snapshot_dir) if snapshot_dir is not None else BANDIT_SNAPSHOTS_DIR
            )
            rollback_meta = rollback_bandit_state(
                target_state_path=target,
                snapshot_path=snapshot_path,
                snapshot_dir=sn_dir,
            )

            policy: dict[str, float] | None = None
            if update_active_policy:
                restored_state = load_bandit_state(target)
                policy = derive_cold_start_policy(restored_state)
                self.cold_start_policy = policy
                logger.info(
                    "Cold-start serving policy updated after rollback: %s",
                    policy,
                )

            rollback_meta["policy_updated"] = policy is not None
            rollback_meta["policy"] = policy
            return rollback_meta

    def evaluate_bandit_drift_safety(
        self,
        reference_path: str | Path | None = None,
        state_path: str | Path | None = None,
        snapshot_dir: str | Path | None = None,
        thresholds: DriftSafetyThresholds | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate drift safety between current state and a reference snapshot."""
        st_path = Path(state_path) if state_path is not None else BANDIT_STATE_PATH
        sn_dir = (
            Path(snapshot_dir) if snapshot_dir is not None else BANDIT_SNAPSHOTS_DIR
        )
        current_state = load_bandit_state(st_path)

        if reference_path is not None:
            ref_p = Path(reference_path)
            if not ref_p.is_file():
                candidate = sn_dir / ref_p.name
                if candidate.is_file():
                    ref_p = candidate
                else:
                    raise FileNotFoundError(
                        f"Reference snapshot not found: {reference_path}"
                    )
        else:
            champ = get_champion_snapshot(sn_dir)
            if champ is not None and champ.is_file():
                ref_p = champ
            else:
                snapshots = self.list_bandit_snapshots(snapshot_dir=sn_dir)
                if snapshots:
                    ref_p = Path(snapshots[0]["path"])
                else:
                    raise FileNotFoundError(
                        "No reference_path provided and no snapshots found to "
                        "evaluate drift safety against."
                    )

        ref_state = load_bandit_snapshot(ref_p)
        effective_thresh = (
            thresholds if thresholds is not None else self.drift_thresholds
        )
        safety_result = evaluate_drift_safety(
            target=current_state,
            baseline=ref_state,
            thresholds=effective_thresh,
            reference_snapshot=ref_p.name,
        )
        return safety_result.to_dict()

    def evaluate_bandit_off_policy(
        self,
        *,
        target_policy: BaseContextualBandit | dict[str, float] | str | None = None,
        feedback_journal_path: str | Path | None = None,
        behavior_propensities: dict[str, float] | None = None,
        min_propensity: float = 0.01,
        ridge_lambda: float = 1.0,
    ) -> dict[str, Any]:
        """Evaluate a candidate policy offline using recorded feedback journal."""
        journal_p = (
            Path(feedback_journal_path)
            if feedback_journal_path is not None
            else BANDIT_FEEDBACK_PATH
        )
        if not journal_p.exists():
            raise FileNotFoundError(f"Feedback journal not found: {journal_p}")
        feedback = load_bandit_feedback(journal_p)
        if not feedback:
            raise ValueError(f"Feedback journal '{journal_p}' contains no records.")

        policy_to_eval: BaseContextualBandit | dict[str, float] | str
        if target_policy is not None:
            policy_to_eval = target_policy
        elif self.cold_start_policy:
            policy_to_eval = self.cold_start_policy
        elif BANDIT_STATE_PATH.exists():
            policy_to_eval = BaseContextualBandit.from_state(
                load_bandit_state(BANDIT_STATE_PATH)
            )
        else:
            policy_to_eval = "popular"

        return compute_off_policy_evaluation(
            feedback,
            policy_to_eval,
            behavior_propensities=behavior_propensities,
            min_propensity=min_propensity,
            ridge_lambda=ridge_lambda,
        )

    def compare_bandit_policies(
        self,
        interactions_path: str | Path | None = None,
        *,
        policies: Sequence[str | dict[str, Any]] | None = None,
        top_k: int = 5,
        rounds: int = 20,
        seed: int = 42,
        holdout_seed: int = 42,
        holdout_ratio: float = 0.5,
        bootstrap_ratio: float = 0.5,
    ) -> dict[str, Any]:
        """Compare multiple contextual bandit policies on interaction data."""
        data_p = (
            Path(interactions_path) if interactions_path is not None else RAW_DATA_PATH
        )
        if not data_p.exists():
            raise FileNotFoundError(f"Interactions data not found: {data_p}")
        df = load_interactions(data_p)
        return compare_bandit_simulation_policies(
            df,
            policies=policies,
            top_k=top_k,
            rounds=rounds,
            seed=seed,
            holdout_seed=holdout_seed,
            holdout_ratio=holdout_ratio,
            bootstrap_ratio=bootstrap_ratio,
            context_features=self.context_features,
        )

    def derive_cold_start_policy_from_state(
        self,
        *,
        state_path: str | Path | None = None,
        temperature: float = 1.0,
        temperature_decay: float = 0.0,
        min_temperature: float = 0.01,
        persist_path: str | Path | None = None,
        update_active_policy: bool = True,
    ) -> dict[str, float]:
        """Derive per-arm cold-start serving weights from a bandit state or snapshot."""
        st_p = Path(state_path) if state_path is not None else BANDIT_STATE_PATH
        state = load_bandit_state(st_p)
        policy = derive_cold_start_policy(
            state,
            temperature=temperature,
            temperature_decay=temperature_decay,
            min_temperature=min_temperature,
        )
        if persist_path is not None:
            target_p = Path(persist_path)
            target_p.parent.mkdir(parents=True, exist_ok=True)
            write_cold_start_policy(
                policy,
                target_p.parent,
                policy_name=target_p.stem,
            )
        if update_active_policy:
            self.cold_start_policy = policy
        return policy

    def health(self) -> dict[str, Any]:
        """Return lightweight service health details."""
        return {
            "status": "ok",
            "artifact_version": self.artifact.version,
            "num_users": self.artifact.metadata["num_users"],
            "num_artists": self.artifact.metadata["num_artists"],
            "num_interactions": self.artifact.metadata["num_interactions"],
            "content_features": len(self.artifact.content_artifacts.feature_names),
            "ltr_available": self.artifact.ltr_model is not None,
            "track_ltr_available": (
                getattr(self.artifact, "track_ltr_model", None) is not None
            ),
            "streaming_status": self.streaming_health()["status"],
        }

    def recommend_user(
        self,
        user_id: str,
        top_k: int,
        include_listened: bool | None = None,
        popularity_penalty: float | None = None,
        diversity: float | None = None,
        novelty_weight: float | None = None,
        content_weight: float | None = None,
        explain: bool = False,
        record_feedback: bool = False,
        feedback_journal_path: str | Path = BANDIT_FEEDBACK_PATH,
        context: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Recommend artists for a user, with a popularity fallback if unknown."""
        with self.tracer.span(
            "service.recommend_user",
            attributes={
                "user_id": str(user_id),
                "top_k": int(top_k),
                "explain": bool(explain),
            },
            kind=SpanKind.INTERNAL,
        ) as span:
            res = self._recommend_user_internal(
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
                context=context,
            )
            span.set_attribute("recommendation.strategy", str(res.get("strategy", "")))
            recs = res.get("recommendations", [])
            span.set_attribute(
                "recommendation.count",
                len(recs) if isinstance(recs, list) else 0,
            )
            return res

    def _recommend_user_internal(
        self,
        user_id: str,
        top_k: int,
        include_listened: bool | None = None,
        popularity_penalty: float | None = None,
        diversity: float | None = None,
        novelty_weight: float | None = None,
        content_weight: float | None = None,
        explain: bool = False,
        record_feedback: bool = False,
        feedback_journal_path: str | Path = BANDIT_FEEDBACK_PATH,
        context: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Internal artist recommendation implementation."""
        content_weight = self._content_weight(content_weight)
        (
            include_listened,
            popularity_penalty,
            diversity,
            novelty_weight,
        ) = self._ranking_overrides(
            include_listened, popularity_penalty, diversity, novelty_weight
        )
        if user_id in self.artifact.mappings["user_id_to_index"]:
            collaborative_scores = self._collaborative_scores_for_user(user_id)
            content_scores, listened_artist_ids = user_content_scores(
                user_id=user_id,
                user_item_matrix=self.artifact.user_item_matrix,
                mappings=self.artifact.mappings,
                content_artifacts=self.artifact.content_artifacts,
            )
            blended_scores = hybrid_scores(
                collaborative_scores=collaborative_scores,
                content_scores=content_scores,
                content_weight=content_weight,
            )
            excluded_artist_ids = (
                set() if include_listened else set(listened_artist_ids)
            )
            recommendations = self._rank_content_scores(
                scores=blended_scores,
                top_k=top_k,
                exclude_artist_ids=excluded_artist_ids,
                reference_artist_ids=listened_artist_ids,
                explain=explain,
                popularity_penalty=popularity_penalty,
                diversity=diversity,
                novelty_weight=novelty_weight,
                score_components={
                    "collaborative_score": collaborative_scores,
                    "content_score": content_scores,
                    "hybrid_score": blended_scores,
                },
            )
            return {
                "user_id": user_id,
                "strategy": "hybrid_personalized",
                "content_weight": content_weight,
                "recommendations": recommendations,
            }

        if self.cold_start_policy:
            recommendations = rank_cold_start_bandit(
                self.cold_start_policy,
                self.artifact.artist_stats,
                top_k,
            )
            response: dict[str, Any] = {
                "user_id": user_id,
                "strategy": "bandit_fallback",
                "message": (
                    f"Unknown user_id '{user_id}'. Returning artists ranked "
                    "by the learned cold-start bandit policy."
                ),
                "recommendations": recommendations,
            }
            if record_feedback:
                if context is not None:
                    validate_serve_context(context, features=self.context_features)
                feedback = feedback_records_from_bandit_serve(
                    self.cold_start_policy,
                    self.artifact.artist_stats,
                    top_k,
                    context=context,
                    user_id=user_id,
                    features=self.context_features,
                )
                dominant_arm = dominant_policy_arm(self.cold_start_policy)
                dominant = next(
                    record for record in feedback if record["arm"] == dominant_arm
                )
                if self.feedback_queue is not None and self.feedback_queue.is_running:
                    self.feedback_queue.enqueue_batch(feedback)
                    response["feedback"] = {
                        "recorded": True,
                        "queued": True,
                        "queue_depth": self.feedback_queue.queue_depth,
                        "journal_path": str(self.feedback_queue.journal_path),
                        "arm": str(dominant["arm"]),
                        "reward": float(dominant["reward"]),
                        "arms": [str(record["arm"]) for record in feedback],
                        "context": list(feedback[0]["context"]),
                        "auto_swept": False,
                    }
                else:
                    append_bandit_feedback_batch(
                        feedback,
                        Path(feedback_journal_path),
                    )
                    auto_swept = False
                    if self.auto_sweep_threshold > 0:
                        journal_p = Path(feedback_journal_path)
                        st_p = BANDIT_STATE_PATH
                        if st_p.exists() and journal_p.exists():
                            current_feedback = load_bandit_feedback(journal_p)
                            current_state = load_bandit_state(st_p)
                            pending = pending_feedback_count(
                                current_state, current_feedback
                            )
                            if pending >= self.auto_sweep_threshold:
                                self.sweep_bandit_feedback(
                                    state_path=st_p,
                                    feedback_journal_path=journal_p,
                                    context_features=self.context_features,
                                )
                                auto_swept = True

                    response["feedback"] = {
                        "recorded": True,
                        "queued": False,
                        "journal_path": str(feedback_journal_path),
                        "arm": str(dominant["arm"]),
                        "reward": float(dominant["reward"]),
                        "arms": [str(record["arm"]) for record in feedback],
                        "context": list(feedback[0]["context"]),
                        "auto_swept": auto_swept,
                    }
            return response

        recommendations = popular_artists(self.artifact.artist_stats, top_k=top_k)
        return {
            "user_id": user_id,
            "strategy": "popular_fallback",
            "message": f"Unknown user_id '{user_id}'. Returning popular artists.",
            "recommendations": recommendations,
        }

    def recommend_user_als(
        self,
        user_id: str,
        top_k: int,
        include_listened: bool | None = None,
        popularity_penalty: float | None = None,
        diversity: float | None = None,
        novelty_weight: float | None = None,
    ) -> dict[str, Any]:
        """Return the v2-style ALS-only recommendation response."""
        (
            include_listened,
            popularity_penalty,
            diversity,
            novelty_weight,
        ) = self._ranking_overrides(
            include_listened, popularity_penalty, diversity, novelty_weight
        )
        recommendations = recommend_artists_for_user(
            model=self.artifact.model,
            user_id=user_id,
            user_item_matrix=self.artifact.user_item_matrix,
            mappings=self.artifact.mappings,
            top_k=top_k,
            include_listened=include_listened,
            artist_stats=self.artifact.artist_stats,
            popularity_penalty=popularity_penalty,
            diversity=diversity,
            novelty_weight=novelty_weight,
        )
        return {
            "user_id": user_id,
            "strategy": "als_personalized",
            "recommendations": recommendations,
        }

    def recommend_user_ltr(
        self,
        user_id: str,
        top_k: int,
        include_listened: bool | None = None,
        popularity_penalty: float | None = None,
        diversity: float | None = None,
        novelty_weight: float | None = None,
    ) -> dict[str, Any]:
        """Recommend artists re-ranked by the learning-to-rank model.

        Requires an artifact trained with an LTR re-ranker. If no ranker is
        bundled, the ALS recommendations are returned unchanged.
        """
        (
            include_listened,
            popularity_penalty,
            diversity,
            novelty_weight,
        ) = self._ranking_overrides(
            include_listened, popularity_penalty, diversity, novelty_weight
        )
        recommendations = recommend_artists_for_user(
            model=self.artifact.model,
            user_id=user_id,
            user_item_matrix=self.artifact.user_item_matrix,
            mappings=self.artifact.mappings,
            top_k=top_k,
            include_listened=include_listened,
            artist_stats=self.artifact.artist_stats,
            popularity_penalty=popularity_penalty,
            diversity=diversity,
            novelty_weight=novelty_weight,
        )
        ranker = self.artifact.ltr_model
        if ranker is not None:
            recommendations = rank_with_ltr(
                ranker,
                user_id=user_id,
                user_item_matrix=self.artifact.user_item_matrix,
                mappings=self.artifact.mappings,
                model=self.artifact.model,
                artist_stats=self.artifact.artist_stats,
                recommendations=recommendations,
                top_k=top_k,
            )
        return {
            "user_id": user_id,
            "strategy": "ltr_personalized",
            "recommendations": recommendations,
        }

    def recommend_profile(
        self,
        artist_ids: list[str] | None = None,
        genres: list[str] | None = None,
        mood_tags: list[str] | None = None,
        top_k: int = 10,
        explain: bool = False,
    ) -> dict[str, Any]:
        """Recommend artists from onboarding preferences."""
        scores, selected_artist_ids, preference_tokens = profile_content_scores(
            content_artifacts=self.artifact.content_artifacts,
            artist_ids=artist_ids,
            genres=genres,
            mood_tags=mood_tags,
        )
        recommendations = recommend_from_scores(
            scores=scores,
            content_artifacts=self.artifact.content_artifacts,
            artist_stats=self.artifact.artist_stats,
            top_k=top_k,
            exclude_artist_ids=set(selected_artist_ids),
            reference_artist_ids=selected_artist_ids,
            preference_tokens=preference_tokens,
            explain=explain,
        )
        for recommendation in recommendations:
            artist_index = self.artifact.content_artifacts.artist_id_to_content_index[
                str(recommendation["artist_id"])
            ]
            recommendation["score_components"] = {
                "content_score": float(scores[artist_index]),
                "hybrid_score": float(scores[artist_index]),
            }

        return {
            "strategy": "content_profile",
            "recommendations": recommendations,
        }

    def recommend_session(
        self,
        artist_ids: list[str] | None = None,
        genres: list[str] | None = None,
        mood_tags: list[str] | None = None,
        user_id: str | None = None,
        top_k: int = 10,
        exclude_artist_ids: list[str] | None = None,
        include_listened: bool | None = None,
        popularity_penalty: float | None = None,
        diversity: float | None = None,
        novelty_weight: float | None = None,
        content_weight: float | None = None,
        explain: bool = False,
    ) -> dict[str, Any]:
        """Recommend artists for a short-term listening session."""
        content_weight = self._content_weight(content_weight)
        (
            include_listened,
            popularity_penalty,
            diversity,
            novelty_weight,
        ) = self._ranking_overrides(
            include_listened, popularity_penalty, diversity, novelty_weight
        )
        session_scores, selected_artist_ids, preference_tokens = profile_content_scores(
            content_artifacts=self.artifact.content_artifacts,
            artist_ids=artist_ids,
            genres=genres,
            mood_tags=mood_tags,
        )
        scores = session_scores
        strategy = "session_content"
        message = None
        reference_artist_ids = list(selected_artist_ids)
        excluded_artist_ids = set(exclude_artist_ids or [])
        excluded_artist_ids.update(selected_artist_ids)
        score_components = {"session_content_score": session_scores}

        if user_id:
            if user_id in self.artifact.mappings["user_id_to_index"]:
                collaborative_scores = self._collaborative_scores_for_user(user_id)
                scores = hybrid_scores(
                    collaborative_scores=collaborative_scores,
                    content_scores=session_scores,
                    content_weight=content_weight,
                )
                listened_artist_ids = content_listened_artist_ids(
                    user_id=user_id,
                    user_item_matrix=self.artifact.user_item_matrix,
                    mappings=self.artifact.mappings,
                )
                reference_artist_ids = list(
                    dict.fromkeys(selected_artist_ids + listened_artist_ids)
                )
                if not include_listened:
                    excluded_artist_ids.update(listened_artist_ids)
                score_components = {
                    "collaborative_score": collaborative_scores,
                    "session_content_score": session_scores,
                    "hybrid_score": scores,
                }
                strategy = "session_hybrid"
            else:
                message = (
                    f"Unknown user_id '{user_id}'. Returning session content "
                    "recommendations."
                )

        recommendations = self._rank_content_scores(
            scores=scores,
            top_k=top_k,
            exclude_artist_ids=excluded_artist_ids,
            reference_artist_ids=reference_artist_ids,
            preference_tokens=preference_tokens,
            explain=explain,
            popularity_penalty=popularity_penalty,
            diversity=diversity,
            novelty_weight=novelty_weight,
            score_components=score_components,
        )
        response = {
            "user_id": user_id,
            "strategy": strategy,
            "content_weight": content_weight,
            "seed_artist_ids": selected_artist_ids,
            "genres": genres or [],
            "mood_tags": mood_tags or [],
            "excluded_artist_ids": sorted(excluded_artist_ids),
            "recommendations": recommendations,
        }
        if message:
            response["message"] = message
        return response

    def popular_artists(self, top_k: int) -> dict[str, Any]:
        """Return globally popular artists from the training data."""
        return {
            "strategy": "popular_baseline",
            "recommendations": popular_artists(self.artifact.artist_stats, top_k=top_k),
        }

    def browse_artists(
        self,
        *,
        query: str | None = None,
        genre: str | None = None,
        mood_tag: str | None = None,
        country: str | None = None,
        era: str | None = None,
        offset: int = 0,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Search and page through the artist catalog."""
        if isinstance(offset, bool) or offset < 0:
            raise ValueError("offset must be a non-negative integer.")
        if isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer.")

        normalized_filters = {
            "genre": _normalize_catalog_filter(genre),
            "mood_tag": _normalize_catalog_filter(mood_tag),
            "country": _normalize_catalog_filter(country),
            "era": _normalize_catalog_filter(era),
        }
        normalized_query = _normalize_catalog_filter(query)
        artists: list[dict[str, Any]] = []
        for row in self.artifact.content_artifacts.metadata.itertuples(index=False):
            artist_id = str(row.artist_id)
            artist = {
                **self.artifact.artist_stats.get(artist_id, {}),
                "artist_id": artist_id,
                "artist_name": str(row.artist_name),
                "genres": _split_catalog_terms(row.genres),
                "mood_tags": _split_catalog_terms(row.mood_tags),
                "country": str(row.country),
                "era": str(row.era),
            }
            if not _artist_matches_catalog(
                artist,
                query=normalized_query,
                **normalized_filters,
            ):
                continue
            artists.append(artist)

        artists.sort(
            key=lambda artist: (
                int(artist.get("popularity_rank", len(artists) + 1)),
                str(artist["artist_name"]).casefold(),
                str(artist["artist_id"]),
            )
        )
        total = len(artists)
        page = artists[offset : offset + limit]
        return {
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < total,
            "artists": page,
        }

    def similar_artists(
        self,
        artist_id: str,
        top_k: int,
        method: Literal["als", "content", "hybrid"] = "als",
        content_weight: float | None = None,
        explain: bool = False,
    ) -> dict[str, Any]:
        """Find artists similar to a selected artist."""
        with self.tracer.span(
            "service.similar_artists",
            attributes={
                "artist_id": str(artist_id),
                "top_k": int(top_k),
                "method": str(method),
            },
            kind=SpanKind.INTERNAL,
        ) as span:
            res = self._similar_artists_internal(
                artist_id=artist_id,
                top_k=top_k,
                method=method,
                content_weight=content_weight,
                explain=explain,
            )
            recs = res.get("recommendations", [])
            span.set_attribute(
                "recommendation.count",
                len(recs) if isinstance(recs, list) else 0,
            )
            return res

    def _similar_artists_internal(
        self,
        artist_id: str,
        top_k: int,
        method: Literal["als", "content", "hybrid"] = "als",
        content_weight: float | None = None,
        explain: bool = False,
    ) -> dict[str, Any]:
        """Internal artist similarity implementation."""
        if method == "als":
            recommendations = get_similar_artists(
                model=self.artifact.model,
                artist_id=artist_id,
                mappings=self.artifact.mappings,
                top_k=top_k,
                artist_stats=self.artifact.artist_stats,
            )
            strategy = "als_similarity"
        elif method == "content":
            recommendations = content_similar_artists(
                artist_id=artist_id,
                content_artifacts=self.artifact.content_artifacts,
                artist_stats=self.artifact.artist_stats,
                top_k=top_k,
                explain=explain,
            )
            strategy = "content_similarity"
        elif method == "hybrid":
            content_weight = self._content_weight(content_weight)
            collaborative_scores = self._collaborative_similarity_scores(artist_id)
            content_scores = content_similarity_scores(
                artist_id=artist_id,
                content_artifacts=self.artifact.content_artifacts,
            )
            blended_scores = hybrid_scores(
                collaborative_scores=collaborative_scores,
                content_scores=content_scores,
                content_weight=content_weight,
            )
            recommendations = self._rank_content_scores(
                scores=blended_scores,
                top_k=top_k,
                exclude_artist_ids={artist_id},
                reference_artist_ids=[artist_id],
                explain=explain,
                score_components={
                    "collaborative_score": collaborative_scores,
                    "content_score": content_scores,
                    "hybrid_score": blended_scores,
                },
            )
            strategy = "hybrid_similarity"
        else:
            raise ValueError("method must be one of: als, content, hybrid.")

        return {
            "artist_id": artist_id,
            "strategy": strategy,
            "similar_artists": recommendations,
        }

    def content_similar_artists(
        self,
        artist_id: str,
        top_k: int,
        explain: bool = False,
    ) -> dict[str, Any]:
        """Find artists similar to a selected artist by metadata only."""
        recommendations = content_similar_artists(
            artist_id=artist_id,
            content_artifacts=self.artifact.content_artifacts,
            artist_stats=self.artifact.artist_stats,
            top_k=top_k,
            explain=explain,
        )
        return {
            "artist_id": artist_id,
            "strategy": "content_similarity",
            "similar_artists": recommendations,
        }

    def _track_resources(self) -> TrackServingResources:
        """Return bundled track resources, falling back to CSV loading."""
        if self.artifact.track_bundle is not None:
            return self.artifact.track_bundle
        cached = self.__dict__.get("_track_resources_cache")
        if cached is None:
            try:
                cached = load_track_serving_resources(
                    RAW_TRACK_DATA_PATH, RAW_TRACK_METADATA_PATH
                )
            except FileNotFoundError as error:
                raise ValueError(
                    "Track data not found. Expected sample track CSVs under "
                    "data/raw/ (sample_track_interactions.csv and "
                    "sample_track_metadata.csv)."
                ) from error
            self.__dict__["_track_resources_cache"] = cached
        return cached

    def recommend_tracks(
        self,
        user_id: str,
        top_k: int,
        include_listened: bool | None = None,
        popularity_penalty: float | None = None,
        diversity: float | None = None,
        novelty_weight: float | None = None,
        explain: bool = False,
        method: str = "similarity",
        content_weight: float | None = None,
        ltr: bool = False,
    ) -> dict[str, Any]:
        """Recommend tracks for a user with audio-feature similarity."""
        with self.tracer.span(
            "service.recommend_tracks",
            attributes={
                "user_id": str(user_id),
                "top_k": int(top_k),
                "method": str(method),
                "ltr": bool(ltr),
            },
            kind=SpanKind.INTERNAL,
        ) as span:
            res = self._recommend_tracks_internal(
                user_id=user_id,
                top_k=top_k,
                include_listened=include_listened,
                popularity_penalty=popularity_penalty,
                diversity=diversity,
                novelty_weight=novelty_weight,
                explain=explain,
                method=method,
                content_weight=content_weight,
                ltr=ltr,
            )
            recs = res.get("recommendations", [])
            span.set_attribute(
                "recommendation.count",
                len(recs) if isinstance(recs, list) else 0,
            )
            return res

    def _recommend_tracks_internal(
        self,
        user_id: str,
        top_k: int,
        include_listened: bool | None = None,
        popularity_penalty: float | None = None,
        diversity: float | None = None,
        novelty_weight: float | None = None,
        explain: bool = False,
        method: str = "similarity",
        content_weight: float | None = None,
        ltr: bool = False,
    ) -> dict[str, Any]:
        """Internal track recommendation implementation."""
        if method not in ("similarity", "hybrid"):
            raise ValueError("method must be one of: similarity, hybrid.")
        if type(ltr) is not bool:
            raise ValueError("ltr must be a boolean.")
        content_weight = self._content_weight(content_weight)
        (
            include_listened,
            popularity_penalty,
            diversity,
            novelty_weight,
        ) = self._ranking_overrides(
            include_listened, popularity_penalty, diversity, novelty_weight
        )
        validate_ranking_parameters(
            top_k,
            diversity=diversity,
            popularity_penalty=popularity_penalty,
            novelty_weight=novelty_weight,
        )
        if type(explain) is not bool:
            raise ValueError("explain must be a boolean.")
        resources = self._track_resources()
        if user_id not in resources.user_track_matrix.index:
            raise ValueError(f"Unknown user_id: {user_id}")
        if float(resources.user_track_matrix.loc[user_id].sum()) == 0:
            return {
                "user_id": user_id,
                "strategy": "popular_fallback",
                "recommendations": [
                    self._enrich_track_recommendation(resources, rec)
                    for rec in popular_tracks(resources.track_stats, top_k=top_k)
                ],
            }
        track_artists = {
            track_id: str(entry["artist_id"])
            for track_id, entry in resources.track_lookup.items()
        }
        artist_taste_per_track = None
        if method == "hybrid":
            if user_id not in self.artifact.mappings["user_id_to_index"]:
                raise ValueError(
                    f"Unknown user_id for hybrid track recommendations: {user_id}"
                )
            artist_scores = self._collaborative_scores_for_user(user_id)
            artist_taste_per_track = artist_affinity_to_track_scores(
                artist_scores=artist_scores,
                artist_id_to_index=self.artifact.mappings["artist_id_to_index"],
                track_id_to_index=resources.track_id_to_index,
                track_artists=track_artists,
            )
        track_name_lookup = {
            track_id: str(entry["track_name"])
            for track_id, entry in resources.track_lookup.items()
        }
        track_artist_lookup = {
            track_id: str(entry["artist_name"])
            for track_id, entry in resources.track_lookup.items()
        }
        recommendations = recommend_tracks_for_user(
            user_id=user_id,
            user_track_matrix=resources.user_track_matrix,
            track_similarity_matrix=resources.similarity_matrix,
            track_id_to_index=resources.track_id_to_index,
            top_k=top_k,
            include_listened=include_listened,
            track_stats=resources.track_stats,
            feature_matrix=resources.feature_matrix,
            popularity_penalty=popularity_penalty,
            diversity=diversity,
            novelty_weight=novelty_weight,
            explain=explain,
            track_name_lookup=track_name_lookup,
            track_artist_lookup=track_artist_lookup,
            artist_taste_per_track=artist_taste_per_track,
            content_weight=content_weight,
        )
        if ltr and getattr(self.artifact, "track_ltr_model", None) is not None:
            recommendations = rank_tracks_with_ltr(
                self.artifact.track_ltr_model,
                recommendations=recommendations,
                user_id=user_id,
                resources=resources,
                top_k=top_k,
            )
        if ltr:
            strategy = "track_hybrid_ltr" if method == "hybrid" else "track_ltr"
        else:
            strategy = "track_hybrid" if method == "hybrid" else "track_similarity"
        return {
            "user_id": user_id,
            "method": method,
            "strategy": strategy,
            "recommendations": [
                self._enrich_track_recommendation(resources, rec)
                for rec in recommendations
            ],
        }

    def recommend_tracks_ltr(
        self,
        user_id: str,
        top_k: int,
        include_listened: bool | None = None,
        popularity_penalty: float | None = None,
        diversity: float | None = None,
        novelty_weight: float | None = None,
        explain: bool = False,
        method: str = "similarity",
        content_weight: float | None = None,
    ) -> dict[str, Any]:
        """Recommend tracks re-ranked by the track learning-to-rank model.

        Requires an artifact bundled with a track LTR ranker. If no track ranker
        is bundled, the base track recommendations are returned unchanged.
        """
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

    def popular_tracks(self, top_k: int) -> dict[str, Any]:
        """Return globally popular tracks from the track data."""
        validate_ranking_parameters(top_k)
        resources = self._track_resources()
        return {
            "strategy": "popular_baseline",
            "recommendations": [
                self._enrich_track_recommendation(resources, rec)
                for rec in popular_tracks(resources.track_stats, top_k=top_k)
            ],
        }

    def similar_tracks(
        self,
        track_id: str,
        top_k: int,
    ) -> dict[str, Any]:
        """Find tracks similar to a selected track by audio features."""
        validate_ranking_parameters(top_k)
        resources = self._track_resources()
        if track_id not in resources.track_id_to_index:
            raise ValueError(f"Unknown track_id: {track_id}")
        recommendations = get_similar_tracks(
            track_id=track_id,
            track_similarity_matrix=resources.similarity_matrix,
            track_id_to_index=resources.track_id_to_index,
            top_k=top_k,
        )
        return {
            "track_id": track_id,
            "strategy": "track_similarity",
            "similar_tracks": [
                self._enrich_track_recommendation(resources, rec)
                for rec in recommendations
            ],
        }

    @staticmethod
    def _enrich_track_recommendation(
        resources: TrackServingResources,
        recommendation: dict[str, Any],
    ) -> dict[str, Any]:
        """Attach track metadata to a track recommendation."""
        track_id = str(recommendation["track_id"])
        enriched = dict(recommendation)
        enriched.update(resources.track_lookup.get(track_id, {"track_id": track_id}))
        return enriched

    def browse_tracks(
        self,
        *,
        query: str | None = None,
        artist: str | None = None,
        offset: int = 0,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Search and page through the track catalog."""
        if isinstance(offset, bool) or offset < 0:
            raise ValueError("offset must be a non-negative integer.")
        if isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer.")

        resources = self._track_resources()
        normalized_query = _normalize_catalog_filter(query)
        normalized_artist = _normalize_catalog_filter(artist)
        tracks: list[dict[str, Any]] = []
        for track_id in resources.track_ids:
            entry = {
                **resources.track_stats.get(track_id, {}),
                **resources.track_lookup.get(track_id, {"track_id": track_id}),
            }
            if normalized_artist and normalized_artist not in {
                str(entry.get("artist_id", "")).casefold(),
                str(entry.get("artist_name", "")).casefold(),
            }:
                continue
            if normalized_query and not any(
                normalized_query in str(entry.get(field, "")).casefold()
                for field in ("track_id", "track_name", "artist_id", "artist_name")
            ):
                continue
            tracks.append(entry)

        tracks.sort(
            key=lambda track: (
                int(track.get("popularity_rank", len(tracks) + 1)),
                str(track.get("track_name", "")).casefold(),
                str(track["track_id"]),
            )
        )
        total = len(tracks)
        page = tracks[offset : offset + limit]
        return {
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < total,
            "tracks": page,
        }

    def _content_weight(self, content_weight: float | None) -> float:
        if content_weight is None:
            content_weight = float(
                self.artifact.hybrid_config.get(
                    "default_content_weight",
                    DEFAULT_CONTENT_WEIGHT,
                )
            )
        validate_content_weight(content_weight)
        return content_weight

    def _ranking_config(self) -> dict[str, Any]:
        """Return the champion reranking settings stored on the artifact."""
        ranking_config = self.artifact.ranking_config
        return {
            "include_listened": bool(ranking_config["include_listened"]),
            "popularity_penalty": float(ranking_config["popularity_penalty"]),
            "diversity": float(ranking_config["diversity"]),
            "novelty_weight": float(ranking_config.get("novelty_weight", 0.0)),
        }

    def _ranking_overrides(
        self,
        include_listened: bool | None,
        popularity_penalty: float | None,
        diversity: float | None,
        novelty_weight: float | None = None,
    ) -> tuple[bool, float, float, float]:
        """Resolve reranking knobs, falling back to the champion settings."""
        champion = self._ranking_config()
        return (
            champion["include_listened"]
            if include_listened is None
            else include_listened,
            champion["popularity_penalty"]
            if popularity_penalty is None
            else popularity_penalty,
            champion["diversity"] if diversity is None else diversity,
            champion["novelty_weight"] if novelty_weight is None else novelty_weight,
        )

    def _collaborative_scores_for_user(self, user_id: str) -> np.ndarray:
        user_index = self.artifact.mappings["user_id_to_index"][user_id]
        # implicit library naming is inverted after transposing the user-item
        # matrix: item_factors holds user latent vectors and user_factors holds
        # artist (item) latent vectors.
        user_latent = self.artifact.model.item_factors
        artist_latent = self.artifact.model.user_factors
        return cast(np.ndarray, artist_latent @ user_latent[user_index])

    def _collaborative_similarity_scores(self, artist_id: str) -> np.ndarray:
        artist_id_to_index = self.artifact.mappings["artist_id_to_index"]
        if artist_id not in artist_id_to_index:
            raise ValueError(f"Unknown artist_id: {artist_id}")

        artist_index = artist_id_to_index[artist_id]
        # See _collaborative_scores_for_user for naming rationale.
        artist_latent = self.artifact.model.user_factors
        query_vector = artist_latent[artist_index]
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            return np.zeros(artist_latent.shape[0])

        norms = np.linalg.norm(artist_latent, axis=1)
        denominator = norms * query_norm
        return cast(
            np.ndarray,
            np.divide(
                artist_latent @ query_vector,
                denominator,
                out=np.zeros_like(norms),
                where=denominator != 0,
            ),
        )

    def _rank_content_scores(
        self,
        scores: np.ndarray,
        top_k: int,
        exclude_artist_ids: set[str] | None = None,
        reference_artist_ids: list[str] | None = None,
        preference_tokens: set[str] | None = None,
        explain: bool = False,
        popularity_penalty: float = 0.0,
        diversity: float = 0.0,
        novelty_weight: float = 0.0,
        score_components: dict[str, np.ndarray] | None = None,
    ) -> list[dict[str, Any]]:
        validate_ranking_parameters(
            top_k,
            diversity=diversity,
            popularity_penalty=popularity_penalty,
            novelty_weight=novelty_weight,
        )
        index_to_artist_id = self.artifact.content_artifacts.content_index_to_artist_id
        adjusted_scores = apply_popularity_penalty(
            scores=scores,
            index_to_artist_id=index_to_artist_id,
            artist_stats=self.artifact.artist_stats,
            popularity_penalty=popularity_penalty,
        )
        excluded = exclude_artist_ids or set()
        ranked_indices = np.argsort(adjusted_scores)[::-1]
        candidate_indices = [
            int(index)
            for index in ranked_indices
            if index_to_artist_id[int(index)] not in excluded
        ]
        diversity_factors = (
            self.artifact.content_artifacts.content_matrix.toarray()
            if (diversity > 0 or novelty_weight > 0) and len(candidate_indices) > 1
            else np.empty((0, 0))
        )
        if novelty_weight > 0.0:
            from music_recommender.multi_objective import rerank_multi_objective

            final_indices = rerank_multi_objective(
                candidate_indices=candidate_indices,
                scores=adjusted_scores,
                feature_matrix=diversity_factors,
                item_stats=self.artifact.artist_stats,
                index_to_id=index_to_artist_id,
                top_k=top_k,
                relevance_weight=max(0.0, 1.0 - diversity - novelty_weight),
                diversity_weight=diversity,
                novelty_weight=novelty_weight,
            )
        else:
            final_indices = rerank_with_diversity(
                candidate_indices=candidate_indices,
                scores=adjusted_scores,
                artist_factors=diversity_factors,
                top_k=top_k,
                diversity=diversity,
            )

        recommendations: list[dict[str, Any]] = []
        for artist_index in final_indices:
            artist_id = index_to_artist_id[int(artist_index)]
            recommendation = build_content_recommendation(
                artist_id=artist_id,
                score=float(adjusted_scores[artist_index]),
                content_artifacts=self.artifact.content_artifacts,
                artist_stats=self.artifact.artist_stats,
                reference_artist_ids=reference_artist_ids,
                preference_tokens=preference_tokens,
                explain=explain,
            )
            if score_components:
                recommendation["score_components"] = {
                    name: float(values[artist_index])
                    for name, values in score_components.items()
                }
                if popularity_penalty:
                    recommendation["score_components"]["adjusted_score"] = float(
                        adjusted_scores[artist_index]
                    )
            recommendations.append(recommendation)

        return recommendations


def _normalize_catalog_filter(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().casefold()
    return normalized or None


def _split_catalog_terms(value: Any) -> list[str]:
    return [term.strip() for term in str(value).split(";") if term.strip()]


def _artist_matches_catalog(
    artist: dict[str, Any],
    *,
    query: str | None,
    genre: str | None,
    mood_tag: str | None,
    country: str | None,
    era: str | None,
) -> bool:
    normalized_genres = {value.casefold() for value in artist["genres"]}
    normalized_moods = {value.casefold() for value in artist["mood_tags"]}
    if genre and genre not in normalized_genres:
        return False
    if mood_tag and mood_tag not in normalized_moods:
        return False
    if country and country != str(artist["country"]).casefold():
        return False
    if era and era != str(artist["era"]).casefold():
        return False
    if query:
        searchable_values = [
            artist["artist_id"],
            artist["artist_name"],
            *artist["genres"],
            *artist["mood_tags"],
            artist["country"],
            artist["era"],
        ]
        return any(query in str(value).casefold() for value in searchable_values)
    return True
