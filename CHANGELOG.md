# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.56.0] - 2026-12-26

### Added

- **Real-Time Listening Graph Community Detection & Taste-Cluster Overlap Engine (Phase 205):**
  - Implemented `ListeningGraphCommunityEngine` in `src/music_recommender/graph_community.py` with `ConsensusStrategy`, `CommunityRole`, `GraphEdge`, `CommunitySummary`, `TasteClusterOverlap`, `PlaylistTrackEntry`, and `CollaborativePlaylist`.
  - Added deterministic weighted bipartite Label Propagation community detection (`detect_communities()`), user structural role classification (`CORE`, `BRIDGE`, `PERIPHERAL`), pairwise Jaccard & weighted cosine taste-cluster overlap (`compute_taste_overlap()`), neighbor discovery (`find_taste_neighbors()`), `sync_from_artifact()`, and JSON state persistence.

- **Collaborative Playlist Co-Authoring Consensus Ranker, Telemetry & Operator Controls (Phase 206):**
  - Added 5 multi-user consensus ranking strategies (`borda`, `weighted_mean`, `least_misery`, `most_pleasure`, `fair_round_robin`) with community-affinity propagation, group harmony score, and fairness min-satisfaction metrics (`co_author_playlist()`).
  - Integrated `ListeningGraphCommunityEngine` into `RecommenderService` and Prometheus exposition (`music_recommender_graph_communities_total`, `music_recommender_graph_edges_total`, `music_recommender_collaborative_playlists_total`).
  - Added FastAPI routes `GET /graph/status`, `POST /graph/communities/detect`, `GET /graph/communities`, `POST /graph/overlap`, `POST /graph/playlists/co-author`, and `GET /graph/playlists`.
  - Added operator CLI commands `music-recommender graph-status`, `music-recommender graph-communities`, and `music-recommender co-author-playlist`, plus the `"Graph & Playlists"` Streamlit dashboard tab.

## [0.55.0] - 2026-12-16

### Added

- **Chaos Fault-Injection Controller & Blast-Radius Simulator (Phase 203):**
  - Implemented `ChaosRollbackController` in `src/music_recommender/chaos_rollback.py` with `FaultType`, `RollbackActionType`, `PlaybookExecutionStatus`, `ChaosFaultRule`, `FaultInjectionResult`, and `BlastRadiusReport`.
  - Added deterministic SHA-256 fault bucketing (`evaluate_fault()`), latency/error blast-radius simulation (`simulate_blast_radius()`), and JSON state snapshot persistence (`export_state()`, `import_state()`, `save_state()`, `load_state()`).

- **Automated Canary Rollback Playbooks, Telemetry & Operator Controls (Phase 204):**
  - Implemented `RollbackPlaybookStep`, `RollbackPlaybook`, `RollbackExecutionRecord`, built-in default rollback playbooks, manual execution (`trigger_rollback()`), and threshold-based automatic rollback (`evaluate_and_auto_rollback()`) linked directly to `ShadowCanaryRouter.rollback()`.
  - Integrated `ChaosRollbackController` into `RecommenderService` and Prometheus exposition (`music_recommender_chaos_active_rules`, `music_recommender_chaos_injections_total`, `music_recommender_chaos_rollbacks_executed_total`).
  - Added FastAPI routes `GET /chaos/status`, `GET /chaos/playbooks`, `POST /chaos/faults`, `POST /chaos/simulate`, and `POST /chaos/rollback`.
  - Added operator CLI commands `music-recommender chaos-status`, `music-recommender chaos-simulate`, and `music-recommender chaos-rollback`, plus the `"Chaos & Rollback"` Streamlit dashboard tab.

## [0.54.0] - 2026-12-07

### Added

- **Multi-Modal Audio/Lyrics Semantic Vector Index (Phase 201):**
  - Implemented `MultiModalVectorIndex` in `src/music_recommender/multimodal_index.py` with `ModalityType`, `ModalityWeights`, `MultiModalItem`, `VectorSearchHit`, and `ANNRecallBenchmark`.
  - Added weighted collaborative/audio/lyrics embedding fusion, deterministic random-hyperplane LSH bucketing, multi-probe ANN search (`search_ann()`), exact cosine search (`search_exact()`), `sync_from_artifact()`, and JSON state snapshot persistence.

- **Hybrid ANN Recall@K Evaluator, Telemetry & Operator Controls (Phase 202):**
  - Added Recall@K & latency speedup benchmarking (`evaluate_ann_recall()`) comparing LSH-ANN against exact cosine ground truth.
  - Integrated `MultiModalVectorIndex` into `RecommenderService` and Prometheus exposition (`music_recommender_vector_index_items_total`, `music_recommender_vector_index_queries_total`, `music_recommender_vector_index_ann_recall_at_k`).
  - Added FastAPI routes `GET /vector-index/status`, `POST /vector-index/search`, and `POST /vector-index/benchmark`.
  - Added operator CLI commands `music-recommender vector-index-status` and `music-recommender vector-index-benchmark`, plus the `"Vector Index & ANN"` Streamlit dashboard tab.

## [0.53.0] - 2026-12-04

### Added

- **Bias & Fairness Auditing Engine (Phase 199):**
  - Implemented `ModelCardFairnessEngine` in `src/music_recommender/model_card.py` with `ComplianceStatus`, `FairnessThresholds`, `FairnessAuditReport`, `ModelCard`, and `compute_gini()`.
  - Added exposure Gini, long-tail exposure share, catalog coverage, and group disparity auditing with configurable compliance thresholds and JSON state snapshot persistence.

- **Automated Model Card Compliance Export, Telemetry & Operator Controls (Phase 200):**
  - Added structured Markdown/JSON compliance model card generation (`generate_model_card()`, `ModelCard.to_markdown()`).
  - Integrated `ModelCardFairnessEngine` into `RecommenderService` and Prometheus exposition (`music_recommender_fairness_audits_total`, `music_recommender_fairness_exposure_gini`, `music_recommender_model_cards_generated_total`).
  - Added FastAPI routes `GET /governance/status`, `POST /governance/fairness/audit`, `POST /governance/model-card`, and `GET /governance/model-card/latest`.
  - Added operator CLI commands `music-recommender fairness-audit` and `music-recommender model-card`, plus the `"Model Card & Fairness"` Streamlit dashboard tab.

## [0.52.0] - 2026-12-02

### Added

- **Multi-Tenant Cost Attribution & Unit-Economics Ledger (Phase 197):**
  - Implemented `CostAttributionEngine` in `src/music_recommender/cost_attribution.py` with `ResourceCategory`, `CostRateCard`, `TenantBudgetPolicy`, `TenantCostSummary`, and `CapacityForecast`.
  - Added per-tenant USD attribution across inference, feature store CPU, storage, egress, and training, with budget alert/overage flags and JSON state snapshot persistence.

- **Linear Capacity Forecasting, Telemetry & Operator Controls (Phase 198):**
  - Added OLS linear-trend capacity forecasting (`forecast_capacity()`) estimating future daily requests, recommended serving replicas, headroom percentage, and projected monthly USD spend.
  - Integrated `CostAttributionEngine` into `RecommenderService` and Prometheus exposition (`music_recommender_cost_attributed_usd_total`, `music_recommender_cost_tenants_tracked`, `music_recommender_cost_tenants_over_budget`).
  - Added FastAPI routes `GET /cost/status`, `POST /cost/usage`, `GET /cost/tenants/{tenant_id}`, and `POST /cost/forecast`.
  - Added operator CLI commands `music-recommender cost-status` and `music-recommender capacity-forecast`, plus the `"Cost & Capacity"` Streamlit dashboard tab.

## [0.51.0] - 2026-11-29

### Added

- **Real-Time Listening Session Mood Trajectory Modeling (Phase 195):**
  - Implemented `MoodTrajectoryEngine` in `src/music_recommender/mood_trajectory.py` with `TrajectoryArc` (`warm_up`, `cool_down`, `peak_arc`, `steady_vibe`, `mood_lift`), `MoodPoint`, `SequencedPlaylist`, and catalog mood-tag coordinate inference (`infer_mood_point()`).
  - Added greedy arc-adherence + transition-smoothness playlist sequencing, session ledger tracking, and JSON state snapshot persistence.

- **Adaptive Playlist Sequencing API, Telemetry & Operator Controls (Phase 196):**
  - Integrated `MoodTrajectoryEngine` into `RecommenderService` and Prometheus exposition (`music_recommender_trajectory_playlists_sequenced_total`, `music_recommender_trajectory_active_sessions`, `music_recommender_trajectory_mean_smoothness`).
  - Added FastAPI routes `GET /trajectory/status`, `POST /trajectory/sequence`, and `GET /trajectory/sessions/{session_id}`.
  - Added operator CLI commands `music-recommender trajectory-status` and `music-recommender trajectory-sequence`, plus the `"Mood Trajectory"` Streamlit dashboard tab.

## [0.50.0] - 2026-11-28

### Added

- **Cross-Platform Cold-Start Metadata Transfer Learning (Phase 193):**
  - Implemented `ColdStartTransferEngine` in `src/music_recommender/cold_start_transfer.py` with `OnboardingStatus`, `ExternalArtistProfile`, `AnchorArtist`, `TransferNeighbor`, and `OnboardedArtistRecord`.
  - Added weighted semantic metadata similarity projection into the collaborative embedding space, deterministic SHA-256 fallback embeddings for novel genres, `sync_from_artifact()` anchor syncing, and JSON state snapshot persistence.

- **Semantic Artist Onboarding Pipeline, Telemetry & Operator Controls (Phase 194):**
  - Integrated `ColdStartTransferEngine` into `RecommenderService` and Prometheus exposition (`music_recommender_cold_start_anchors_registered`, `music_recommender_cold_start_artists_onboarded_total`, `music_recommender_cold_start_mean_confidence`).
  - Added FastAPI routes `GET /onboarding/status`, `POST /onboarding/artists`, `GET /onboarding/artists`, and `GET /onboarding/artists/{artist_id}`.
  - Added operator CLI commands `music-recommender onboarding-status` and `music-recommender onboard-artist`, plus the `"Cold-Start Onboarding"` Streamlit dashboard tab.

## [0.49.0] - 2026-11-26

### Added

- **Automated Incident Postmortem Generator & Root-Cause Runbook Matcher (Phase 191):**
  - Implemented `PostmortemEngine` in `src/music_recommender/postmortem.py` with `IncidentSeverity`, `SLATarget`, `RunbookEntry`, `PostmortemActionItem`, `IncidentPostmortem`, and `SLAComplianceReport`.
  - Added built-in root-cause runbooks, symptom/tag runbook matching (`match_runbooks()`), structured postmortem synthesis with Markdown export (`to_markdown()`), and JSON state snapshot persistence (`export_state()`, `import_state()`, `save_state()`, `load_state()`).

- **Rolling SLA Compliance Reporting, Telemetry & Operator Controls (Phase 192):**
  - Added rolling SLA availability and error-budget burn accounting (`compute_sla_report()`, `record_downtime_event()`).
  - Integrated `PostmortemEngine` into `RecommenderService` and Prometheus exposition (`music_recommender_postmortems_generated_total`, `music_recommender_sla_availability_pct`, `music_recommender_sla_error_budget_remaining_pct`).
  - Added FastAPI routes `GET /postmortem/status`, `POST /postmortem/generate`, `GET /postmortem/sla`, and `GET /postmortem/runbooks`.
  - Added operator CLI commands `music-recommender postmortem-generate` and `music-recommender sla-report`, plus the `"Postmortems & SLA"` Streamlit dashboard tab.

## [0.48.0] - 2026-11-20

### Added

- **Federated Privacy-Preserving Personalization & Differential Privacy Budgets (Phase 189):**
  - Implemented `FederatedPrivacyManager` in `src/music_recommender/privacy.py` with `ConsentScope`, `ConsentRecord`, `PrivacyBudgetConfig`, and `PrivacyBudgetState`.
  - Added per-user epsilon/delta budget accounting, L2 norm clipping, Gaussian DP noise injection (`clip_and_add_dp_noise()`), and JSON state snapshot persistence (`export_state()`, `import_state()`, `save_state()`, `load_state()`).

- **Consent-Gated Federated Aggregation, Telemetry & Operator Controls (Phase 190):**
  - Added `aggregate_federated_updates()` gating participation on `FEDERATED_UPDATES` consent and remaining privacy budget.
  - Integrated `FederatedPrivacyManager` into `RecommenderService` and Prometheus exposition (`music_recommender_privacy_consent_records`, `music_recommender_privacy_epsilon_spent_total`, `music_recommender_privacy_federated_rounds_total`).
  - Added FastAPI routes `GET /privacy/status`, `POST /privacy/consent/{user_id}`, `GET /privacy/budget/{user_id}`, and `POST /privacy/federated/aggregate`.
  - Added operator CLI commands `music-recommender privacy-status` and `music-recommender privacy-consent`, plus the `"Privacy & DP Budgets"` Streamlit dashboard tab.

## [0.47.0] - 2026-11-18

### Added

- **Interactive Explainability Graph & Counterfactual Recourse (Phase 187):**
  - Implemented `ExplainabilityEngine` in `src/music_recommender/explainability.py` with `ExplanationNode`, `ExplanationEdge`, `CounterfactualSuggestion`, and `UserPreferenceProfile`.
  - Added 3-layer `user -> genre/mood/factor -> artist` explanation graph construction (`build_explanation_graph()`), actionable counterfactual recourse generation (`generate_counterfactuals()`), and JSON state snapshot persistence (`export_state()`, `import_state()`, `save_state()`, `load_state()`).

- **User Preference Controls, Telemetry & Operator Controls (Phase 188):**
  - Integrated `ExplainabilityEngine` into `RecommenderService` (`get_explainability_status()`, `get_user_preferences()`, `set_user_preferences()`, `explain_recommendation_graph()`, `generate_counterfactual_recourse()`) and Prometheus exposition (`music_recommender_explainability_preference_profiles`, `music_recommender_explainability_graphs_generated_total`).
  - Added FastAPI routes `GET /explain/preferences/{user_id}`, `POST /explain/preferences/{user_id}`, `GET /explain/graph/{user_id}`, and `POST /explain/counterfactual`.
  - Added operator CLI commands `music-recommender explain-graph` and `music-recommender user-preferences`, plus the `"Explainability & Controls"` Streamlit dashboard tab.

## [0.46.0] - 2026-11-17

### Added

- **Multi-Region Model Replication & Edge Artifact Caching (Phase 185):**
  - Implemented `MultiRegionReplicator` in `src/music_recommender/replication.py` with `RegionHealth`, `ArtifactManifest` (SHA-256 verification), `RegionEndpoint`, and `GeoRoutingDecision`.
  - Added regional edge cache synchronization (`sync_region()`, `sync_all_regions()`), composite regional health scoring, and deterministic JSON state snapshot persistence (`export_state()`, `import_state()`, `save_state()`, `load_state()`).

- **Geo-Failover Routing, Telemetry & Operator Controls (Phase 186):**
  - Integrated `MultiRegionReplicator` into `RecommenderService` (`get_replication_status()`, `register_replication_region()`, `sync_replication_regions()`, `route_geo_request()`) and Prometheus exposition (`music_recommender_replication_regions_total`, `music_recommender_replication_regions_healthy`, `music_recommender_replication_regions_synced`).
  - Added FastAPI routes `GET /replication/status`, `POST /replication/regions`, `POST /replication/sync`, and `POST /replication/route`.
  - Added operator CLI commands `music-recommender replication-status` and `music-recommender replication-sync`, plus the `"Multi-Region & Edge"` Streamlit dashboard tab.

## [0.45.0] - 2026-11-16

### Added

- **Feature Store Drift Monitoring & Embedding Staleness Detection (Phase 183):**
  - Implemented `FeatureDriftMonitor` in `src/music_recommender/feature_drift.py` with `DriftSeverity`, `FeatureBaseline`, `DriftMonitorConfig`, `FeatureDriftReport`, `EmbeddingStalenessReport`, and `RetrainTriggerDecision`.
  - Added Population Stability Index (PSI) and mean z-shift drift computation against registered feature baselines, embedding age & cosine retention staleness checks, and JSON state snapshot persistence (`export_state()`, `import_state()`, `save_state()`, `load_state()`).

- **Automated Retraining Triggers, Telemetry & Operator Controls (Phase 184):**
  - Integrated `FeatureDriftMonitor` into `RecommenderService` (`get_feature_drift_status()`, `register_feature_baseline()`, `record_feature_observations()`, `evaluate_feature_drift()`, `acknowledge_retrain()`) and Prometheus exposition (`music_recommender_feature_drift_psi_max`, `music_recommender_embedding_age_hours`, `music_recommender_retrain_recommended`).
  - Added FastAPI routes `GET /drift/status`, `POST /drift/baseline`, `POST /drift/observe`, `POST /drift/evaluate`, and `POST /drift/acknowledge-retrain`.
  - Added operator CLI commands `music-recommender drift-status` and `music-recommender drift-evaluate`, plus the `"Feature Drift"` Streamlit dashboard tab.

## [0.44.0] - 2026-11-15

### Added

- **Automated Model Shadow Deployment & Canary Traffic Splitting (Phase 181):**
  - Implemented `ShadowCanaryRouter` in `src/music_recommender/canary.py` with `DeploymentMode`, `CanaryPolicy`, `RoutingDecision`, deterministic SHA-256 sticky bucketing, configurable canary traffic weights (`0.0..1.0`), and sampled shadow traffic mirroring (`record_shadow_comparison()` with Jaccard overlap and latency delta tracking).
  - Added deterministic JSON state snapshot persistence (`export_state()`, `import_state()`, `save_state()`, `load_state()`).

- **Online A/B Guardrails, Telemetry & Operator Controls (Phase 182):**
  - Implemented `ABGuardrailConfig`, `ArmMetrics`, and `GuardrailEvaluation` with two-proportion z-test CTR significance (`math.erfc`), error-rate delta, and p95 latency ratio guardrails triggering automated canary rollback (`ROLLED_BACK`) or promotion (`PROMOTED`).
  - Integrated `ShadowCanaryRouter` into `RecommenderService` and Prometheus exposition (`music_recommender_canary_weight`, `music_recommender_canary_requests_total`, `music_recommender_canary_errors_total`).
  - Added FastAPI routes `GET /canary/status`, `POST /canary/configure`, `POST /canary/evaluate`, `POST /canary/rollback`, and `POST /canary/promote`.
  - Added operator CLI commands `music-recommender canary-status` and `music-recommender canary-configure`, plus the `"Shadow & Canary"` Streamlit dashboard tab.

## [0.43.0] - 2026-11-14

### Added

- **Distributed Rate Limiting & Token-Bucket Throttling (Phase 179):**
  - Implemented `RateLimiterEngine` in `src/music_recommender/ratelimit.py` supporting `TenantTier` (`free`, `pro`, `enterprise`), `RateLimitAlgorithm` (`token_bucket`, `sliding_window`, `hybrid`), `QuotaPolicy`, `TokenBucketState`, `SlidingWindowState`, and `RateLimitDecision`.
  - Added automated `AbuseGuardrailConfig` quarantine triggers with manual `block_tenant()` / `unblock_tenant()` controls and deterministic JSON state snapshot sync (`export_state()`, `import_state()`, `save_state()`, `load_state()`).
  - Implemented `RateLimitMiddleware` in `api/middleware.py` extracting tenant identities (`X-Tenant-ID`, `X-API-Key`, or client IP), injecting `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset` headers, and returning HTTP `429` with `Retry-After` when enabled.

- **Tenant Quota Governance, Telemetry & Operator Controls (Phase 180):**
  - Integrated `RateLimiterEngine` into `RecommenderService` (`get_rate_limit_stats()`, `get_tenant_quota()`, `set_tenant_tier()`, `block_tenant()`, `unblock_tenant()`) and Prometheus exposition (`music_recommender_ratelimit_requests_allowed_total`, `music_recommender_ratelimit_requests_rejected_total`, `music_recommender_ratelimit_blocked_tenants`).
  - Added FastAPI governance routes `GET /ratelimit/stats`, `GET /ratelimit/tenants/{tenant_id}`, `POST /ratelimit/tenants/{tenant_id}/tier`, and `POST /ratelimit/tenants/{tenant_id}/unblock`.
  - Added operator CLI commands `music-recommender ratelimit-stats` and `music-recommender tenant-quota` (`--set-tier`, `--unblock`, `--json`), plus the "Rate Limits & Quotas" Streamlit dashboard tab.

## [0.42.0] - 2026-11-13

### Added

- **Distributed Trace Context Propagation & OpenTelemetry Span Ingestion (Phase 177):**
  - Canonical W3C Trace Context specification implementation (`TraceContext`) supporting `traceparent` (`00-{trace_id}-{span_id}-{trace_flags}`) and `tracestate` comma-separated vendor state parsing and serialization with strict 16-byte/8-byte hex validation.
  - Thread-safe and task-safe `DistributedTracer` utilizing Python's `contextvars.ContextVar` for ambient trace context propagation across async tasks and multithreaded operations without explicit parameter threading.
  - Rich span data model (`SpanRecord`, `SpanKind`, `SpanStatus`, `SpanEvent`) with start/finish lifecycle tracking, nanosecond timestamps, exception capture, and in-memory ring-buffer storage (capacity 5,000).
  - OpenTelemetry OTLP standard JSON serializer (`to_otlp_dict()` and `to_otlp_export()`) with typed attributes (`stringValue`, `intValue`, `doubleValue`, `boolValue`) for direct collector compatibility.
  - `TraceContextMiddleware` in `api/middleware.py` automatically extracting incoming W3C traceparents, creating parent-linked server spans, and injecting response headers (`traceparent`, `x-trace-id`, `x-span-id`, `tracestate`).
  - Traced instrumentation across core `RecommenderService` operations (`recommend_user`, `similar_artists`, `recommend_tracks`, `evaluate_alerts`).

- **Alert-to-Trace Correlator & Operator Trace Inspection Tools (Phase 178):**
  - Automated `AlertTraceCorrelator` linking alert firing transitions and `IncidentLifecycleRecord`s to candidate distributed traces and root-cause error spans within an anomaly time window.
  - FastAPI endpoints `GET /traces`, `GET /traces/{trace_id}`, `GET /traces/export/otlp`, and `POST /traces/correlate/alert`.
  - Operator CLI commands `music-recommender list-traces` (with `--limit`, `--name`, `--status`, `--trace-id`, and `--json`) and `music-recommender trace-inspect` (with `--json` and `--otlp`).
  - Interactive Streamlit dashboard "Distributed Traces" explorer tab with live span search, timeline viewer, and incident-to-trace root cause correlation widget.

## [0.41.0] - 2026-11-12

### Added

- **Alert Incident Analytics & MTTD/MTTR Telemetry (Phase 175):**
  - Thread-safe `IncidentLifecycleRecord`, `RuleIncidentStats`, `AlertIncidentTracker`, and `AlertIncidentAnalytics` evaluating alert firing/resolved lifecycles.
  - Quantitative reliability metrics including Mean Time to Detect (MTTD), Mean Time to Resolve (MTTR), Mean Time Between Failures (MTBF), and Service Level Objective (SLO) availability compliance percentages.
  - Automatic transition correlation and persistence in `data/alerts/incidents.json` with recovery across service restarts.
  - Integration into `RecommenderService.evaluate_alerts()` recording incident transitions, remediations triggered, and silence status.

- **Prometheus Alert Metrics Exporter & Operational Observability (Phase 176):**
  - OpenMetrics/Prometheus gauge families: `music_recommender_alert_active` (labeled by rule and severity), `music_recommender_alert_mttd_seconds`, `music_recommender_alert_mttr_seconds`, `music_recommender_alert_silences_active`, `music_recommender_alert_maintenance_active`, and `music_recommender_alert_circuit_breaker_state` (labeled by channel).
  - FastAPI endpoints `GET /alerts/analytics`, `GET /alerts/analytics/incidents`, and `GET /alerts/analytics/slo`.
  - Operator CLI commands `music-recommender alert-analytics` (with `--window`, `--slo-target`, and `--json`) and `music-recommender incident-history` (with `--limit`, `--rule`, `--active-only`, and `--json`).
  - Streamlit dashboard sidebar real-time indicators for MTTD, MTTR, and SLO availability compliance.

## [0.40.0] - 2026-11-11

### Added

- **Alert Silencing & Scheduled Maintenance Windows (Phase 173):**
  - Thread-safe `AlertSilencingEngine` evaluating active alerts against flexible `AlertSilenceRule` matchers (`SilenceMatcher`: rule name, severity, and regex/exact label pairs) and `MaintenanceWindow` schedules.
  - Granular suppression decisions (`SilenceDecision.ACTIVE`, `SUPPRESSED_SILENCE_RULE`, `SUPPRESSED_MAINTENANCE_WINDOW`) suppressing outbound notification dispatch while preserving transition logs.
  - JSON file persistence for silence rules and maintenance windows (`data/alerts/silences.json`).
  - Integration into `RecommenderService` (`add_silence_rule`, `remove_silence_rule`, `get_silence_rules`, `schedule_maintenance_window`, `cancel_maintenance_window`, `get_maintenance_windows`).
  - FastAPI endpoints `GET /alerts/silences`, `POST /alerts/silences`, `DELETE /alerts/silences/{silence_id}`, `GET /alerts/maintenance`, `POST /alerts/maintenance`, and `DELETE /alerts/maintenance/{window_id}`.
  - Operator CLI commands `silence-alert`, `list-silences`, `expire-silence`, `schedule-maintenance`, and `list-maintenance`.
  - Streamlit dashboard sidebar visibility for active alert silences and scheduled maintenance windows.

- **Slack & Microsoft Teams Rich Card Webhook Adapters (Phase 174):**
  - `SlackWebhookAdapter` generating Block Kit JSON payloads featuring color-coded severity bars (`#E01E5A` danger, `#ECB22E` warning, `#2EB886` resolved), alert summaries, markdown metric details, and interactive dashboard links.
  - `TeamsWebhookAdapter` generating Microsoft Teams Office 365 Connector / Adaptive Cards with formatted FactSets (rule, severity, metric expression, current value, timestamp) and OpenUri dashboard action buttons.
  - Direct integration into `MultiChannelDispatcher` via `register_slack()` and `register_teams()` with full circuit breaking, rate limiting, and silencing suppression support.

## [0.39.0] - 2026-11-10

### Added

- **Automated Incident Remediation & Self-Healing Actions (Phase 171):**
  - Thread-safe `IncidentRemediationRunner` executing targeted self-healing operations (`RemediationRule`) upon alert transition triggers with per-action cooldown suppression, max attempt bounds, and execution duration profiling.
  - Built-in action types `RemediationActionType` (`flush_feedback_queue`, `restart_maintenance_worker`, `rotate_alert_storage`, `purge_dlq`, `trigger_online_fold`, `trip_circuit_breaker`, and `custom_callback`).
  - Integration into `RecommenderService.evaluate_alerts(remediate=True)` with default self-healing handlers and rules for high queue utilization, degraded worker health, dead-letter storage, and delivery failure rates.
  - FastAPI endpoints `GET /alerts/remediation/rules`, `GET /alerts/remediation/history`, and `POST /alerts/remediation/trigger` (with dry-run simulation support).
  - Operator CLI commands `music-recommender remediation-history` and `music-recommender trigger-action`.
  - Streamlit dashboard sidebar section displaying recent automated self-healing actions.

- **Outbound Webhook & Gateway Circuit Breaking (Phase 172):**
  - Robust three-state machine `CircuitBreaker` (`CLOSED`, `OPEN`, `HALF_OPEN`) with configurable failure thresholds, recovery timeout windows, and half-open probe success counts (`CircuitBreakerConfig`).
  - Native protection in `WebhookDispatcher` and `MultiChannelDispatcher` failing fast (HTTP 503) without network exhaustion when downstream gateways or webhooks are degraded.
  - Manual override capability via `CircuitBreaker.trip()` and `reset()`.
  - FastAPI endpoints `GET /alerts/circuit-breaker/stats` and `POST /alerts/circuit-breaker/reset`.
  - Operator CLI command `music-recommender circuit-stats` with `--reset` and `--json` support.
  - Streamlit dashboard sidebar real-time status badges and trip counters for all outbound circuit breakers.

## [0.38.0] - 2026-11-09

### Added

- **Alert Notification Throttling & Deduplication (Phase 169):**
  - Sliding-window rate-limiter and deduplicator `AlertNotificationThrottler` with `AlertThrottleConfig` and `ThrottleDecision`.
  - Configurable deduplication window (`dedup_window_seconds`), sliding rate limit window (`max_alerts_per_window` / `window_seconds`), and firing repeat interval suppression (`repeat_interval_seconds`).
  - Thread-safe metric tracking for total evaluated, allowed, suppressed duplicates, rate limited, and repeat suppressed alerts.
  - FastAPI endpoints `GET /alerts/throttling/stats` and `POST /alerts/throttling/reset`.
  - Operator CLI command `music-recommender throttle-stats` with `--reset` and `--json` support.
  - Streamlit dashboard sidebar throttling indicator displaying active suppression totals and breakdown.

- **Escalation Policies & Multi-Channel Incident Gateways (Phase 170):**
  - Ordered multi-tier escalation policies `AlertEscalationPolicy`, `AlertEscalationTier`, and `AlertEscalationEngine` tracking alert firing duration and triggering graduated channel notifications with repeat capabilities.
  - Native standard-library incident gateways `PagerDutyGateway` (Events API v2 trigger/resolve) and `OpsgenieGateway` (Alert API v2 create/close) with rich Prometheus metadata.
  - Unified `MultiChannelDispatcher` coordinating channel routing, throttling checks, and tiered escalation execution.
  - `RecommenderService` integration methods: `get_alert_throttling_stats`, `reset_alert_throttling`, `get_alert_escalation_history`, and `dispatch_multichannel_alerts`.
  - FastAPI endpoint `POST /alerts/gateway/test` supporting synthetic test dispatches to PagerDuty, Opsgenie, and Webhook.
  - Operator CLI command `music-recommender test-gateway` for verifying gateway connectivity and credential validity.

## [0.37.0] - 2026-11-08

### Added

- **Alert Log Rotation, Retention Pruning & Disaster Recovery Archive Bundles (Phase 167):**
  - Automatic and on-demand size-capped rotation (`rotate_storage`) in `AlertSpilloverStorage` with `.1`, `.2`, etc. generational indexing and configurable max backups.
  - `AlertLogRotationConfig` dataclass configuring size thresholds, backup counts, retention duration, and auto-rotation toggles.
  - Age-based retention policy enforcement `enforce_retention()` to automatically prune obsolete rotated backup files.
  - Disaster recovery archive export `create_archive_bundle()` and restore inspection `restore_archive_bundle()` supporting compressed `.tar.gz` and `.zip` snapshots with manifest metadata.
  - FastAPI endpoints `POST /alerts/rotate` (trigger rotation and retention pruning) and `GET /alerts/archive` (stream compressed snapshot bundle).
  - Operator CLI commands `music-recommender rotate-alerts` and `music-recommender archive-alerts`.
- **Automated DLQ Retry Engine with Exponential Backoff (Phase 168):**
  - `DLQRetryPolicy`, `DLQRetryResult`, and `DLQRetryReport` supporting truncated exponential backoff retry calculation.
  - Automated `retry_dead_letters()` execution with HTTP re-dispatch, channel/reason filtering, retry count tracking, and auto-removal of resolved notifications from the DLQ.
  - FastAPI endpoint `POST /alerts/dlq/retry` with filter options and dry-run simulation.
  - Operator CLI command `music-recommender retry-dlq` with detailed table and JSON outputs.
  - Enhanced storage observability via `GET /alerts/storage/stats` and Streamlit dashboard sidebar rotated backup counts.

## [0.36.0] - 2026-10-31

### Added

- **InfluxDB Line Protocol 2.0 & Telemetry Push Adapter (Phase 163):**
  - Pure-Python InfluxDB Line Protocol 2.0 metrics formatter `render_influxdb_line_protocol()` and `export_influxdb_metrics()` in `src/music_recommender/telemetry.py` with nanosecond timestamps and escaping for measurements, tag sets, and field values.
  - `TelemetryPushAdapter`, `TelemetryPushConfig`, and `TelemetryPushResult` supporting on-demand metric push via HTTP to remote ingestion systems (InfluxDB v2/v3, VictoriaMetrics, Telegraf, Prometheus Remote-Write bridges) with dry-run support and timing metrics.
  - FastAPI endpoints `GET /metrics/influxdb` and `POST /metrics/push` in `api/main.py`.
  - Operator CLI command `music-recommender push-metrics` and support for `--format influxdb` in `music-recommender export-metrics`.
- **Alert Root-Cause Correlation Graph (Phase 164):**
  - Directed Acyclic Graph (DAG) correlation engine `AlertCorrelationGraph`, causal rule model `AlertCausalRule`, and `AlertCorrelationReport` in `src/music_recommender/alerting.py`.
  - `DEFAULT_ALERT_CORRELATION_RULES` defining causal dependencies between streaming queue saturation, record drops, pipeline health degradation, maintenance worker stoppage, sweep errors, and policy drift rollbacks.
  - Incident causal chain tracing, root-cause isolation, and downstream symptom suppression within configurable time windows.
  - FastAPI endpoints `GET /alerts/correlation` (analyzing active service history) and `POST /alerts/correlate` (analyzing arbitrary incident batches).
  - Operator CLI command `music-recommender alert-correlate` with tabular ASCII tree and JSON output.
  - Streamlit dashboard sidebar visibility for active incident root causes and linked symptoms.
- **Comprehensive Verification:**
  - Full test suite across InfluxDB line protocol escaping, push adapter dry-run and mock HTTP calls, DAG correlation rules, root-cause isolation, API endpoints, CLI commands, and dashboard rendering.

## [0.35.0] - 2026-10-29

### Added

- **Alert Dead-Letter Queue (DLQ) & Persistent Spillover (Phase 159):**
  - Persistent, append-only JSON Lines (`.jsonl`) file storage `AlertSpilloverStorage` in `src/music_recommender/alerting.py` for audit logging of evicted alerts (`alerts_spillover.jsonl`) and rejected/malformed notifications (`alerts_dlq.jsonl`).
  - `DeadLetterAlertRecord` model capturing unparseable payloads, error messages, headers, source IP, and timestamps.
  - Automatic eviction spillover in `AlertHistoryBuffer` preserving older alerts to disk when memory capacity is reached.
  - FastAPI endpoints `GET /alerts/dlq` (inspect DLQ items), `DELETE /alerts/dlq` (purge DLQ items), and `POST /alerts/replay` (replay alert events into the service).
  - Added `include_spillover` query parameter to `GET /alerts/history` to merge in-memory ring buffer with persisted spillover records.
- **Incident Sequence Replay & Operator CLI Tooling (Phase 160):**
  - Sequential alert replay engine `AlertReplayEngine` capable of loading `.json` arrays and `.jsonl` streams, validating schemas, and timed dispatch against webhook endpoints with dry-run support.
  - `music-recommender alert-dlq`: inspect captured dead letters in tabular or JSON format, or purge the queue with `--purge`.
  - `music-recommender replay-alerts`: replay serialized alert notifications against a webhook URL with configurable interval and dry-run flag.
  - Supported `--include-spillover` flag in `music-recommender alert-history`.
- **Dashboard Visibility & Comprehensive Verification:**
  - Streamlit dashboard sidebar visibility for dead-letter queue count and persisted spillover metrics.
  - Full test coverage across storage resilience, eviction spillover, DLQ capture/purge, replay engine, CLI commands, and Streamlit rendering.

## [0.34.0] - 2026-10-24

### Added

- **Alertmanager Webhook Receiver & History Buffer (Phase 154):**
  - Thread-safe in-memory ring buffer `AlertHistoryBuffer` in `src/music_recommender/alerting.py` for recording received alert notifications with bounded memory footprint (default 500 events).
  - Robust multi-format alert payload parser `parse_alert_payload()` supporting Prometheus/Alertmanager v4 webhook schema (`alerts[]` array with labels, annotations, and timestamps) and internal transition webhook dictionaries.
  - FastAPI endpoints `POST /alerts/webhook` and `GET /alerts/history` in `api/main.py` allowing Prometheus/Alertmanager and testing tools to ingest alert notifications and query historical records with channel, status, and severity filters.
  - Service integration via `RecommenderService.record_alert_event()` and `RecommenderService.get_alert_history()`.
- **Operator Audit Tooling & Dashboard Integration:**
  - Added CLI command `music-recommender alert-history` in `src/music_recommender/cli.py` with tabular formatting, structured JSON output (`--format json`), and filtering by channel, status, and severity.
  - Streamlit dashboard sidebar integration displaying recent alert notifications inside the `Alert Rules & States` expander.
- **Test Suite:**
  - Unit tests for `parse_alert_payload` and `AlertHistoryBuffer` ring buffer eviction and query filters in `tests/test_alerting.py`.
  - Comprehensive API integration tests for `POST /alerts/webhook` (both standard and fallback modes) and `GET /alerts/history` in `tests/test_api.py`.
  - CLI tests for `alert-history` table, JSON, filter options, and offline service fallback in `tests/test_cli.py`.
  - Dashboard test verifying recent notifications rendering in `tests/test_dashboard.py`.

## [0.33.0] - 2026-10-24

### Added

- **Alertmanager Multi-Tier Routing & Storm Inhibition (Phase 149):**
  - Multi-tier alert routing generator `render_alertmanager_config` and `AlertmanagerConfig` in `src/music_recommender/alerting.py` routing alerts by severity (`critical` with 1h repeat interval vs `warning` with 4h repeat interval).
  - Storm-prevention inhibition rules preventing warning alert spam when root-cause `ServiceDown` alert is actively firing.
  - Pre-generated configuration shipped at `configs/alertmanager.yml`, with CLI generator mode via `python -m music_recommender.alerting --alertmanager [PATH]`.
  - Configured Alertmanager target `alertmanager:9093` in `configs/prometheus.yml`.
  - Added `alertmanager` service to `compose.yaml` under the `observability` profile.
- **Operator Alert CLI Tooling:**
  - `music-recommender check-alerts`: evaluates alert rules against live or offline metrics, formatted as interactive status tables or structured JSON (`--format json`), with filters (`--firing-only`, `--severity`), and automated health gate exit codes (`--fail-on-critical`).
  - `music-recommender test-alert`: dispatches synthetic test alert notifications to verify webhook receiver connectivity, with `--dry-run` inspection mode.
- **Dashboard Alert Monitoring:**
  - Real-time alert status banner in the Streamlit sidebar (green when 0 firing, warning/error banner when firing).
  - Collapsible expander detailing active alert rules, severity badges, and current evaluation status.
- **Comprehensive Verification Suite:**
  - Unit tests for Alertmanager configuration generation, inhibition rules, and CLI generator flag in `tests/test_alerting.py`.
  - CLI tests for `check-alerts` and `test-alert` options, output formats, and error exits in `tests/test_cli.py`.
  - Dashboard alert rendering tests for healthy and firing states in `tests/test_dashboard.py`.
  - Observability integration tests validating YAML schemas and compose dependencies in `tests/test_observability_integration.py`.

## [0.32.0] - 2026-10-22

### Fixed

- **Maintenance daemon operational hardening (Phase 144):** the Docker Compose
  `maintenance` service healthcheck previously polled
  `http://127.0.0.1:8000/maintenance/status`, an endpoint the
  `maintenance-daemon` CLI process does not serve, so the container could never
  report healthy.
  - Added `maintenance-daemon --heartbeat-path`, which writes a JSON heartbeat
    file every daemon cycle (immediate first beat) containing an epoch
    timestamp, `"running": true`, and the worker metrics snapshot.
  - The Compose healthcheck now verifies heartbeat freshness (timestamp within
    2x the sweep interval) and the `running` flag, replacing the impossible
    HTTP probe. A wedged or exited daemon loop now renders the container
    unhealthy for orchestrator restarts.
  - `_write_maintenance_heartbeat` survives worker metric failures
    (best-effort metrics) and creates parent directories as needed.

### Added

- Dashboard "Cold-Start Bandit" tab shows a compact maintenance daemon
  liveness line (running/stopped state, cycles, sweeps, records folded,
  errors) whenever `bandit_status()["maintenance_worker"]` is present.
- README documentation for the heartbeat flag, heartbeat freshness
  healthcheck probe, and the rationale for the file-based liveness signal.
- Five heartbeat tests in `tests/test_cli.py` (content and freshness, worker
  metric propagation, broken-worker resilience, daemon loop end-to-end beat)
  plus expanded dashboard render assertions for the liveness caption.

## [0.31.0] - 2026-10-21

### Added

- Scheduled Online Bandit Fold (Phases 139-142): operationalize the cold-start
  bandit feedback loop with dedicated CLI, API, and Docker Compose controls for
  the `BanditMaintenanceWorker` background daemon.
  - **CLI commands** (`src/music_recommender/cli.py`):
    - `maintenance-daemon`: starts the maintenance worker as a scheduled daemon
      with configurable interval, pending-record threshold, gamma, snapshot
      options, drift guardrails, and auto-rollback.
    - `maintenance-status`: reports worker metrics (running state, cycle/sweep
      counts, records folded, errors, interval, last sweep timing) with optional
      JSON output (`--json`) for monitoring pipelines.
    - `trigger-fold`: invokes an immediate manual feedback fold, with optional
      gamma override and graceful error handling for missing state files.
  - **REST API endpoints** (`api/main.py`):
    - `GET /maintenance/status`: returns worker metrics and status when active,
      or `{"active": false, "message": "Maintenance worker not configured"}`.
    - `POST /maintenance/trigger`: triggers an immediate manual fold, returning
      the sweep outcome (records folded, errors).
  - **Docker Compose integration** (`compose.yaml`):
    - Optional `maintenance` service running the daemon with health check
      against `/maintenance/status`, enabled via `docker compose --profile
      maintenance up`.
  - **Tests** (`tests/test_cli.py`, `tests/test_api.py`): unit tests for all
    three CLI commands and both API endpoints.
  - **Documentation**: README updated with usage examples for CLI, Python
    `RecommenderService`, REST API, and Docker Compose deployment.

### Tests

- 1172 tests pass; added 10 new tests covering maintenance CLI commands and
  API endpoints.

## [0.30.0] - 2026-10-17

### Added

- Grafana Dashboard Templates & Observability Parity (Phase 138):
  - Production Grafana dashboard template (`configs/grafana/dashboards/music-recommender-overview.json`): 23 panels visualizing 7 telemetry subsystems: service status & runtime info, artifact counts, HTTP traffic & latency distributions (p50/p95/p99), streaming feedback queue depth/utilization, asynchronous maintenance worker latencies & drift rollbacks, and cold-start bandit arm weights.
  - Automated Grafana provisioning: `configs/grafana/provisioning/dashboards/dashboards.yaml` and `configs/grafana/provisioning/datasources/datasources.yaml` configuring Prometheus datasource and dashboard provider.
  - Docker Compose observability profile: added `prometheus` and `grafana` services to `compose.yaml` run via `docker compose --profile observability up`.
  - Dashboard Prometheus metric validator: `validate_dashboard_metrics()` in `src/music_recommender/telemetry.py` validating that dashboard PromQL expressions bind to known metric families.
  - Operator CLI dashboard validation command: `music-recommender validate-dashboard` with `--json` option and descriptive status messages.
  - End-to-end observability integration test suite (`tests/test_observability_integration.py`): tests verifying Prometheus scrape compatibility, alert rules, and dashboard panel bindings.
  - Restored repository-wide `ruff format --check .` compliance across all modules.

- CLI & Service Metrics Export Tooling (Phase 137):
  - CLI `export-metrics` command (`music-recommender export-metrics`): exports full system, artifact, streaming, maintenance, and request telemetry in Prometheus text exposition (0.0.4) or structured JSON format (`--format prometheus|json`).
  - Custom labels & timestamp support: `--label / -l key=value` option with strict Prometheus label name regex validation, and `--include-timestamps` option applying millisecond timestamps across all exported metric samples.
  - Flexible output destinations: writes directly to stdout or persists to a file via `--output / -o` (automatically creating parent directory structures).
  - Telemetry & Service serialization enhancements: `MetricFamily.to_dict()` and `MetricSample.to_dict()` serialization models, `export_metrics_json()` helper in `telemetry.py` and `RecommenderService.export_metrics_json()`, supporting custom labels, indentation, and timestamp injection.
  - Resilient uninitialized fallback: gracefully falls back to baseline operational telemetry (`music_recommender_up 0`) when model artifacts or services are uninitialized.

- Alerting Rule Definitions & Webhook Notification Dispatch (Phase 136):
  - `src/music_recommender/alerting.py`: validated `AlertRule` model and `DEFAULT_ALERT_RULES` (service down, streaming health, queue utilization, dropped records, flush errors, stopped maintenance worker, sweep errors, drift violations, automatic rollbacks) over the Phase 135 metric families; `AlertEvaluator` with `pending → firing → resolved` state, `for_evaluations` debounce, and counter-increase rules.
  - `WebhookDispatcher`: JSON POST per transition using the standard library, exponential-backoff retries, and failure isolation (errors are logged, never raised).
  - `RecommenderService.evaluate_alerts()` and `GET /alerts` (`dispatch=false` evaluates without notifying; reports `ServiceDown` when artifacts are not loaded); webhook configured via `MUSIC_RECOMMENDER_ALERT_WEBHOOK_URL` or `alert_webhook_url=`.
  - `configs/alert-rules.yml` generated from the same rule definitions (`python -m music_recommender.alerting configs/alert-rules.yml`), loaded by `configs/prometheus.yml` via `rule_files`, with a test guarding against drift.
- Prometheus Metrics Exporter Endpoint & OpenTelemetry Collectors (Phase 135):
  - Pure-Python Prometheus 0.0.4 text exposition generator (`src/music_recommender/telemetry.py`): provides `MetricType` (`GAUGE`, `COUNTER`, `HISTOGRAM`, `SUMMARY`), `MetricFamily`, `MetricSample`, label sanitization/escaping, and deterministic text rendering without external dependencies.
  - Granular telemetry extraction (`collect_service_metric_families`): exposes `music_recommender_info`, `music_recommender_up`, artifact counts, cold-start bandit arm weights, champion snapshot info, streaming feedback queue metrics (depth, capacity, utilization ratio, enqueued, flushed, dropped, errors), maintenance worker timings/cycles/sweeps/drift/rollbacks, and streaming health status flags.
  - HTTP request telemetry tracking (`RequestTelemetryTracker`): thread-safe tracking of request counts by endpoint, HTTP method, and status code (`music_recommender_http_requests_total`) and execution duration histogram buckets, sum, and count (`music_recommender_http_request_duration_seconds`).
  - FastAPI `/metrics` endpoint (`GET /metrics`): standard text exposition response (`text/plain; version=0.0.4; charset=utf-8`) for scraping by Prometheus and OpenTelemetry collectors.
  - `RecommenderService.export_prometheus_metrics()`: programmatic metrics export supporting custom labels.
  - Turn-key collector templates: `configs/prometheus.yml` (server scrape job) and `configs/otel-collector-config.yaml` (OpenTelemetry Collector pipeline with Prometheus receiver and OTLP/Prometheus exporters).

## [0.29.0] - 2026-10-08

### Added

- Real-Time Streaming Feedback Ingestion and Asynchronous Policy Maintenance Worker:
  - Streaming feedback ingestion queue (`StreamingFeedbackQueue`): thread-safe, non-blocking ingestion buffering feedback records in memory with bounded capacity (`max_queue_size`), configurable backpressure strategies (`drop_oldest`, `reject`, `block`), and an asynchronous background flush worker persisting atomic batches (`append_bandit_feedback_batch`) to disk without blocking serving threads.
  - Background maintenance daemon worker (`BanditMaintenanceWorker`): dedicated background daemon thread executing periodic feedback sweeps, coordinated flushing with `StreamingFeedbackQueue`, automatic state snapshot rotation (`snapshot_on_sweep`), policy hot-reloading (`auto_update_policy`), and clean thread synchronization.
  - Automated drift guardrails & safe rollback: `evaluate_drift_safety` validating candidate states against `DriftSafetyThresholds` (maximum $L_2$ norm drift, minimum cosine similarity, maximum mean reward drop, and dominant arm flipping); champion snapshot management (`tag_champion_snapshot`, `get_champion_snapshot`) pinning verified production models; and safe rollback (`rollback_bandit_state`) restoring active state and dynamically refreshing serving policy weights.
  - Granular observability and telemetry instrumentation:
    - Enhanced `StreamingQueueMetrics` tracking queue depth, capacity, utilization %, backpressure strategy, and batch flush counts.
    - Enhanced `MaintenanceWorkerMetrics` tracking sweep cycle counts, records folded, and sweep duration profiling (min, max, avg, total, last).
    - Off-Policy Evaluation (OPE) 95% confidence intervals (`ci_95`) computed for IPS, Direct Method (DM), and Doubly Robust (DR) policy value estimators.
    - `RecommenderService.streaming_health()` evaluating real-time operational health (`healthy`, `degraded`, `unhealthy`) across queues, daemons, error rates, and drift violations.
    - `RecommenderService.bandit_observability()` aggregating diagnostics across buffers, latencies, guardrails, snapshots, and counterfactual evaluations.
  - CLI commands & options:
    - `bandit-observability` command displaying visual diagnostics tables and structured JSON export (`--json`).
    - `bandit-status` command supporting a `--json` export option for monitoring pipelines.
    - `bandit-rollback` command for operator-driven state rollback to champion or target snapshots.
    - `bandit-drift` supports `--check-safety` with configurable threshold options.
    - `bandit-snapshot` supports `--tag-champion`.
    - `bandit-sweep` supports `--enable-guardrails` and `--auto-rollback`.
  - API endpoints:
    - `GET /health/streaming`: returns streaming ingestion and maintenance daemon health status (HTTP 200 for healthy/degraded, HTTP 503 for unhealthy); root `GET /health` reports high-level streaming status.
    - `GET /bandit/observability`: comprehensive diagnostics payload with optional on-demand OPE evaluation (`?include_ope=true`).
    - `POST /bandit/drift/safety`: evaluates drift safety of current state against champion or specified reference snapshot.
    - `POST /bandit/rollback`: triggers active state rollback to a designated snapshot or champion.
    - `POST /bandit/snapshots/champion`: tags a persisted snapshot as the production champion.
  - Dashboard integration: Cold-Start Bandit tab expanded with real-time streaming health banner & warning alerts, streaming feedback ingestion queue metrics with interactive "Flush Feedback Queue" button, asynchronous maintenance daemon telemetry with sweep latency profiling and "Trigger Maintenance Sweep" button, champion snapshot indicator and interactive tagging, state rollback controls, automated drift safety verification with pass/breach alerts, an observability telemetry diagnostics expander, and OPE 95% confidence intervals in counterfactual evaluation tables.

### Tests

- 1084 automated tests passing with 93.74% total code coverage (well above the required 75%):
  - `tests/test_bandit.py`: unit tests for `StreamingFeedbackQueue`, `BanditMaintenanceWorker`, `evaluate_drift_safety`, champion snapshot helpers, `rollback_bandit_state`, sweep duration profiling, and OPE confidence intervals.
  - `tests/test_service.py`: integration tests for streaming queue routing, maintenance daemon lifecycle, drift safety evaluation, rollback policy hot-reloading, `streaming_health()`, and `bandit_observability()`.
  - `tests/test_cli.py`: CLI testing for `bandit-observability`, `bandit-status --json`, `bandit-rollback`, `bandit-drift --check-safety`, `bandit-snapshot --tag-champion`, and `bandit-sweep --enable-guardrails`.
  - `tests/test_api.py`: FastAPI route testing for `/health/streaming`, `/bandit/observability`, `/bandit/drift/safety`, `/bandit/rollback`, and `/bandit/snapshots/champion`.
  - `tests/test_dashboard.py`: Streamlit AppTest tests for streaming health banners, queue metrics and flush button, maintenance telemetry and sweep trigger, champion tagging, state rollback, drift safety pass and breach alerts, observability diagnostics expander, and OPE 95% confidence intervals.


### Added

- Contextual Bandit Off-Policy Evaluation (OPE), Epsilon-Greedy Exploration, and Multi-Policy Comparative Benchmarking:
  - Contextual Epsilon-Greedy exploration policy (`EpsilonGreedyContextualBandit` extending `BaseContextualBandit` alongside `LinUCB` and `ThompsonSampling`), featuring ridge regression state updates, dynamic exploration cooling schedule $\epsilon(t) = \max(0, \epsilon_0 / (1 + \lambda t))$, and reproducible arm selection.
  - Off-Policy Evaluation (OPE) engine: `compute_off_policy_evaluation` implementing Inverse Propensity Scoring (IPS), Self-Normalized IPS (SnIPS), Direct Method (DM) with regularized ridge regression, and Doubly Robust (DR) estimation with standard errors, match rates, and Effective Sample Size (ESS) metrics.
  - Multi-policy comparative simulation benchmarking: `compare_bandit_simulation_policies` testing LinUCB, Thompson Sampling, and Epsilon-Greedy across identical holdout splits, reporting side-by-side rewards, regrets, win rates, and arm distributions.
  - Cold-start policy derivation from state snapshots: `derive_cold_start_policy` and `derive_cold_start_policy_from_state` supporting dynamic temperature annealing schedule $\tau(t) = \max(\tau_{\min}, \tau_0 / (1 + \lambda_{\text{temp}} t))$ with softmax arm weights.
  - Persistence helpers: `write_bandit_comparison_report`, `load_bandit_comparison_report`, `write_ope_report`, and `load_ope_report`.
  - Service integration: `RecommenderService.evaluate_bandit_off_policy`, `RecommenderService.compare_bandit_policies`, `RecommenderService.derive_cold_start_policy_from_state`, and `supported_policies` metadata in `bandit_status()`.
  - CLI commands & options:
    - `simulate-bandit` supports `--compare-policies` and `--policies` benchmarking flags, with formatted comparative leaderboard tables, as well as `policy_type="epsilon_greedy"`.
    - `bandit-policy` supports direct state derivation via `--from-state`, with annealing options `--temperature-decay` and `--min-temperature`.
    - New `bandit-eval-offline` command computing IPS, SnIPS, DM, and DR estimators over feedback journals with candidate state or policy targets and optional report persistence.
  - API endpoints:
    - `POST /bandit/evaluate/off-policy`: counterfactual policy evaluation on feedback journals.
    - `POST /bandit/evaluate/compare`: multi-policy comparative simulation benchmarking.
    - `POST /bandit/policy/derive`: cold-start policy derivation from state or simulation reports with temperature annealing.
  - Dashboard integration: Cold-Start Bandit tab features interactive policy derivation with temperature annealing sliders, an Off-Policy Evaluation (OPE) explorer with estimator tables and sample size metrics, and a Multi-Policy Comparative Benchmark runner with leaderboard visualization.

### Tests

- 994 automated tests passing with 95.02% total code coverage (well above the required 75%):
  - `tests/test_bandit.py`: full unit coverage for `EpsilonGreedyContextualBandit`, state-driven `derive_cold_start_policy` with temperature annealing, `compute_off_policy_evaluation` (IPS/SnIPS/DM/DR/ESS/edge cases), and `compare_bandit_simulation_policies`.
  - `tests/test_service.py`: integration tests for `evaluate_bandit_off_policy`, `compare_bandit_policies`, `derive_cold_start_policy_from_state`, and `supported_policies` status.
  - `tests/test_cli.py`: end-to-end CLI tests for `simulate-bandit --compare-policies`, `bandit-policy --from-state`, and `bandit-eval-offline`.
  - `tests/test_api.py`: FastAPI routes for `/bandit/evaluate/off-policy`, `/bandit/evaluate/compare`, and `/bandit/policy/derive` with success, not found, and validation error paths.
  - `tests/test_dashboard.py`: Streamlit dashboard testing for cold-start derivation, OPE evaluation, and comparative benchmarking.

## [0.27.0] - 2026-09-30

### Added

- Discounted fold engine & Thompson Sampling arm policies:
  - Thompson Sampling contextual bandit policy (`ThompsonSamplingContextualBandit` extending `BaseContextualBandit`) alongside `LinUCBContextualBandit` with Bayesian posterior sampling and seed reproducibility.
  - Recency reward discounting factor $\gamma \in (0, 1]$ for exponential recency weighting ($A \leftarrow \gamma A + x x^T$, $b \leftarrow \gamma b + r x$) in bandit updates, `fold_bandit_state`, and `sweep_bandit_journal`.
  - Dynamic exploration cooling schedule $\alpha(t) = \alpha_0 / (1 + \lambda t)$ with decay parameter $\lambda \ge 0$.
  - Service configuration: `RecommenderService` supports `bandit_policy_type`, `bandit_alpha_decay`, and `bandit_gamma` settings via constructor parameters and environment variables (`MUSIC_RECOMMENDER_BANDIT_POLICY_TYPE`, `MUSIC_RECOMMENDER_BANDIT_ALPHA_DECAY`, `MUSIC_RECOMMENDER_BANDIT_GAMMA`).
  - Recency-weighted sweeps: `sweep_bandit_feedback` and auto-sweeps pass configured $\gamma$ to feedback folding.
  - CLI tooling: `simulate-bandit` supports `--policy-type`, `--alpha-decay`, and `--gamma`; `bandit-update` and `bandit-sweep` accept `--gamma`; `bandit-status` displays policy model and decay schedule metrics.
  - API endpoints: `GET /bandit/status` exposes `policy_type`, `alpha_decay`, and `gamma`; `POST /bandit/update` accepts optional `gamma` parameter.
  - Dashboard integration: Cold-Start Bandit tab displays policy model, dynamic alpha schedule, and includes interactive gamma discount control for feedback folding.

## [0.26.0] - 2026-09-27

### Added

- Automated online bandit sweeping, state snapshotting, and policy drift tracking:
  - Online auto-sweep: `RecommenderService` supports a configurable `auto_sweep_threshold` (or `MUSIC_RECOMMENDER_BANDIT_AUTO_SWEEP_THRESHOLD` environment variable, defaulting to 50); when serving cold-start impressions with `--record-feedback`, the service automatically folds pending observations when the threshold is reached.
  - Background worker CLI: new `bandit-sweep` command with `--threshold`, `--snapshot-on-sweep`, `--loop`, and `--interval` flags for standalone scheduled or continuous daemon execution.
  - State snapshotting: timestamped snapshots in `reports/bandit_snapshots/` via `save_bandit_snapshot`, `list_bandit_snapshots`, `load_bandit_snapshot`, `restore_bandit_snapshot`, and `prune_bandit_snapshots`.
  - Snapshot CLI: `bandit-snapshot` command supporting `--create [--label LABEL]`, `--list`, `--restore SNAPSHOT_NAME`, and `--prune KEEP_N`.
  - Policy drift computation: `compute_arm_thetas` and `compute_bandit_drift` measuring ridge regression coefficient drift ($\Delta\theta = A^{-1}b$, $L_2$ norm, cosine similarity), per-arm selection growth, reward changes, and dominant arm shifts.
  - Drift CLI: `bandit-drift` command with formatted comparison table against the latest or specified reference snapshot.
  - API endpoints: `GET /bandit/snapshots` (list snapshots), `POST /bandit/snapshots` (create snapshot with optional label), and `GET /bandit/drift` (parameter and reward drift analysis); `GET /bandit/status` reports `auto_sweep_threshold` and `snapshots_count`.
  - Dashboard integration: Cold-Start Bandit tab now features auto-sweep threshold indicator, interactive Snapshot Management (label input, create button, snapshot table), and Policy Drift View (reference snapshot selector, summary metrics, and per-arm weight delta table).

### Tests

- Comprehensive unit and integration test coverage across all new components:
  - `tests/test_bandit_snapshots.py`: snapshot saving, listing, loading, restoring, pruning, corrupted state handling, ridge coefficient computation, and drift tracking with dominant arm changes.
  - `tests/test_service.py`: auto-sweep validation, threshold triggers on live serving, snapshot creation, listing, restoration, pruning, and drift computation.
  - `tests/test_cli.py`: snapshot management (`bandit-snapshot`), drift comparison (`bandit-drift`), and automated sweeping (`bandit-sweep` with threshold and loop modes).
  - `tests/test_api.py`: FastAPI routes for snapshot listing, creation, and drift analysis, error handling (404/422), and lifecycle status attributes.
  - `tests/test_dashboard.py`: Streamlit dashboard testing for snapshot creation, snapshot table rendering, drift metrics, and error surfacing.

### Documentation

- README documents automated sweeping, state snapshot management, drift tracking CLI commands, API endpoints, and dashboard features.
- PLAN marks Milestone 0.26.0 complete and outlines the 0.27.0 milestone.

## [0.25.0] - 2026-09-26

### Added

- Configurable bandit context features: the cold-start bandit's per-user
  context vector is now built from a named feature registry instead of a fixed
  tuple, and the active feature set is resolved from one place everywhere.
  - `CONTEXT_FEATURE_EXTRACTORS` registry (`feature registry.py`) with
    validated `log_plays`, `log_unique_artists`, `mean_popularity_rank`
    extractors; `validate_context_features` rejects empty, unknown, or
    duplicate sets with a clear error; `resolve_context_features` applies a
    fixed precedence: explicit value > `MUSIC_RECOMMENDER_CONTEXT_FEATURES`
    env var (comma-separated) > `reports/bandit_context_features.json`
    (`save_bandit_context_features` / `load_bandit_context_features`) >
    default registry set.
  - `LinUCBContextualBandit` accepts an optional `context_features` set that
    must match the context dimension; the served/simulated set is recorded in
    bandit state, and `from_state` / folds validate recorded sets against
    requested ones (mismatched features are named in the error).
  - CLI: `simulate-bandit --context-features` overrides the set for one run;
    `bandit-update --context-features` cross-checks a fold; new `bandit-context`
    command prints the effective set and its source (and `--set` persists a new
    set); `bandit-status` reports the state's recorded features.
  - Service: `RecommenderService` resolves the set once, exposes it in
    `metadata()` and `bandit_status()`, validates serve-time contexts against
    it, and thread-safe `sweep_bandit_feedback(context_features=...)`.
  - API: `GET /bandit/status` includes the resolved `context_features`;
    `POST /bandit/update` accepts an optional `{"context_features": [...]}`
    body cross-checked against the state's recorded set (mismatch → 422,
    sharing the CLI's validation path).
  - Dashboard: "Cold-Start Bandit" tab shows the active context feature set
    (state-recorded names preferred over the resolved default).

### Tests

- 909 tests; added coverage for the feature registry and validation, persisted
  config round-trips and precedence/env overrides, subset/reordered/unknown
  cold-start contexts, state round-trips and fold mismatch diagnostics, service
  resolution and serve-context validation, CLI flag/command/status reporting,
  API status/update payload validation, and the dashboard feature caption.

### Documentation

- README documents the feature registry, resolution precedence,
  `bandit-context`, the new CLI/API surfaces, and the dashboard caption; PLAN
  moved to the shipped 0.25.0 milestone; CHANGELOG updated.

## [0.24.0] - 2026-09-26

### Added

- Online bandit state lifecycle and observability: served feedback folding is
  now **idempotent and schedulable**, and the whole bandit lifecycle is
  inspectable from the service, CLI, API, and dashboard.
  - `sweep_bandit_journal`: folds only the pending (not-yet-folded) records of a
    feedback journal into a bandit state, recording a fold watermark
    (`journal_fold_offset` / `journal_folded_at`) in the state config so reruns
    never double-count; a journal that shrank below the watermark is treated as
    fresh.
  - `pending_feedback_count` and `summarize_bandit_lifecycle`: readable snapshot
    of state (per-arm selections/cumulative/mean reward, alpha, context dim),
    active policy, journal length and pending count, and last fold.
  - `RecommenderService.bandit_status()` and `sweep_bandit_feedback()`: the
    lifecycle snapshot, the idempotent fold, and a new top-level `bandit`
    field in `/metadata` that degrades to an error diagnostic on corrupt state.
  - CLI: `bandit-update` folds the journal through the watermarked sweep and
    reports remaining pending; new read-only `bandit-status` prints the
    lifecycle and exits 0 when files are absent, 1 when corrupt.
  - API: `GET /bandit/status` returns the snapshot; `POST /bandit/update` folds
    pending served feedback (missing state → 404, corrupt/validation → 422).
  - Dashboard: "Cold-Start Bandit" tab renders the lifecycle and a "Fold
    pending feedback" action that runs the idempotent sweep.

### Tests

- 858 tests; added coverage for the journal sweep (pending-only folding,
  accumulation over a prior state, watermark reset on journal shrink, invalid
  watermark), the lifecycle summary, service status/sweep/idempotency and
  metadata integration, CLI status and repeat-fold idempotency, the API status
  and update endpoints, and the dashboard bandit tab (render, fold, missing
  state, fold errors).

### Documentation

- README documents idempotent journal folding, `bandit-status`, the new API
  endpoints, and the dashboard tab; PLAN moved to the shipped 0.24.0
  milestone; CHANGELOG updated.

## [0.23.0] - 2026-09-25

### Added

- Contextual, per-arm served bandit feedback: live serves now journal real
  request context and credit every positive-weight policy arm, so
  `bandit-update` folds feedback influence across the whole policy instead of
  only the dominant arm.
  - `feedback_records_from_bandit_serve`: returns one `{context, arm, reward,
    user_id}` record per positive-weight policy arm — each reward is the
    precision@k of the blended serve against that arm's own ranking; arms are
    emitted in a stable sorted order.
  - `feedback_from_bandit_serve` delegates to the per-arm builder and keeps the
    dominant-arm single-record contract for existing callers.
  - `validate_serve_context`: rejects non-numeric, non-finite, and wrong-length
    context vectors; `neutral_serve_context` remains the default when the caller
    supplies nothing.
  - `RecommenderService.recommend_user(context)`: the `bandit_fallback` branch
    validates caller context up front and appends the per-arm batch to the
    journal, reporting dominant arm, reward, credited arms, and the recorded
    context in its response.
  - CLI: `recommend-user --context a,b,c` parses and forwards the observation
    window (rejected without `--record-feedback` or with `--ltr`); the feedback
    line lists the credited arms.
  - API: `GET /recommend/user/{user_id}?context=a,b,c` forwards the parsed
    context; malformed or empty values raise 422.

### Tests

- 829 tests; added coverage for per-arm record attribution and fold
  determinism, serve-context validation, service per-arm batching with caller
  and neutral contexts plus invalid-context rejection, CLI forwarding and
  rejection paths, and the API context query-param wiring.

### Documentation

- README documents the contextual per-arm served-feedback flow
  (`recommend-user --record-feedback --context=...` → `bandit-update`) and the
  API equivalent; PLAN and CHANGELOG updated for the 0.23.0 milestone.

## [0.22.0] - 2026-09-24

### Added

- Online serving closes the bandit feedback loop end-to-end: the live
  `recommend-user` cold-start branch can journal its own serve feedback so
  served traffic folds back into the next simulation prior.
  - `dominant_policy_arm`: deterministic highest-weight policy arm selection
    (lexicographic tie-break).
  - `feedback_from_bandit_serve`: builds a validated `{context, arm, reward}`
    record directly from a blended bandit serve — the reward is the precision@k
    of the served response against the dominant arm's own ranking, an
    engagement proxy computed entirely from the serve.
  - `neutral_serve_context`: the zero cold-start context of a brand-new user.
  - `RecommenderService.recommend_user(record_feedback, feedback_journal_path)`:
    the `bandit_fallback` branch appends the serve feedback to the journal
    (default `reports/bandit_feedback.json`) and reports arm/reward/path in its
    response; known users and the `popular_fallback` branch never record.
  - CLI: `recommend-user --record-feedback` (with `--feedback-path`) journals
    and prints where the serve feedback was recorded.
  - API: `GET /recommend/user/{user_id}?record_feedback=true` records the
    serve feedback for the bandit branch.

### Tests

- 811 tests; added coverage for serve-feedback record determinism and
  validation, the pure-popular reward-1.0 reduction, neutral context, folding a
  serve feedback record into a prior state, service recording on/off and
  known-user exclusion, CLI pass-through and `--record-feedback` + `--ltr`
  rejection, and the API query-param wiring.

### Documentation

- README documents the served-feedback flow
  (`recommend-user --record-feedback` → `bandit-update`) and the API equivalent;
  PLAN and CHANGELOG updated for the 0.22.0 milestone.

## [0.21.0] - 2026-09-23

### Added

- Online bandit feedback loop: the LinUCB cold-start engine's learned state is a
  persisted, mergeable prior so experience accumulates across runs:
  - `snapshot_bandit_state` / `LinUCBContextualBandit.from_state`: export and
    restore the engine's sufficient statistics (per-arm `a`, `b`, `selections`,
    `rewards`) plus config, so a restored engine behaves identically.
  - `write_bandit_state` / `load_bandit_state`: persistent JSON state files
    (default `reports/bandit_state.json`).
  - `append_bandit_feedback` / `load_bandit_feedback`: a JSON feedback journal
    (default `reports/bandit_feedback.json`) accumulating `{context, arm, reward}`
    observations per served request.
  - `fold_bandit_state`: replays feedback batches through the engine's additive
    ridge update (`A += x xᵀ`, `b += r x`, tally increments), returning an
    updated prior; `feedback_from_report` extracts round observations from a
    report so offline batches fold too.
  - `simulate_cold_start_exploration(initial_state=...)`: resumes learning from
    a persisted prior, validated against arms/context_features/alpha; round
    records now carry the served `context` vector and the report config records
    the prior's selections and total reward.
  - CLI: `simulate-bandit --from-state` (resume from a prior) and `--write-state`
    (persist the trained state); `bandit-update` (fold a report or journal into
    a prior state) and `record-bandit-feedback` (journal a served-request
    observation).

### Tests

- 796 tests, ~96.6% statement coverage; added unit tests for state
  snapshot/restore roundtrips and validation, additive fold correctness vs.
  direct engine updates, feedback journal append/load and error paths, report
  round-context extraction, prior-seeded simulation determinism and cumulative
  prior stats, and CLI wiring/error paths for the new and extended commands.

## [0.20.0] - 2026-09-22

### Added

- Live cold-start bandit serving integration: bandit simulation results now drive
  production cold-start rankings instead of a static popularity fallback:
  - `derive_cold_start_policy` in `bandit.py`: converts a bandit report into per-arm
    serving weights through a deterministic softmax over the learned mean rewards.
  - `rank_cold_start_bandit`: serves top-k cold-start artists via a Borda-style
    policy-weighted blend across arms, reducing exactly to `popular_artists` when
    the policy is `{"popular": 1.0}`.
  - `write_cold_start_policy` / `load_cold_start_policy`: persist and validate the
    serving policy JSON (default `reports/cold_start_policy.json`).
  - `RecommenderService.from_artifacts` auto-loads the policy file when present;
    `recommend_user` serves unknown users with strategy `bandit_fallback`
    (policy-weighted blend) when a policy is set and keeps `popular_fallback`
    otherwise. `metadata()` reports the active cold-start strategy and weights.
  - CLI: `bandit-policy` command derives and persists serving weights from a bandit
    report; `recommend-user --cold-start-policy-path` serves with an explicit
    policy file, while the default auto-loads the project policy.

### Tests

- 767 tests, ~96.8% statement coverage; added unit tests for policy derivation
  (determinism, temperature, softmax ordering, validation), blended serving
  ranking (pure-popular equivalence, top-k/validation, determinism), policy JSON
  roundtrip/validation, service `bandit_fallback`/`popular_fallback` paths and
  policy auto-load, and CLI `bandit-policy` plus `recommend-user` policy wiring.

## [0.19.0] - 2026-09-22

### Added

- Cold-start exploration bandit simulation: `bandit.py` module simulating an online
  contextual multi-armed bandit (LinUCB) that decides which cold-start strategy to serve
  per user context, learning precision@k-style engagement rewards online:
  - `LinUCBContextualBandit`: deterministic UCB arm selection with per-arm ridge
    regression over context features.
  - `rank_cold_start_arm`: `popular` (training-set popularity, the current production
    fallback), `balanced` (mild mid-tail penalty), and `long_tail` (strong long-tail
    exploration) arms.
  - `simulate_cold_start_exploration`: warm/cold user splits, bootstrap-context
    windows, per-round precision@k rewards, and regret against best-in-hindsight and
    the always-popular control; deterministic for a given seed.
  - `write_bandit_report` / `load_bandit_report`: standardized JSON report persistence.
- CLI command: `simulate-bandit` mirroring `evaluate-surfaces`, with `--top-k`,
  `--rounds`, `--seed`, `--arms`, `--holdout-ratio`, `--alpha`, `--report-name`,
  and `--report-dir`, rendering per-arm selection/reward tables and writing reports
  to `reports/bandit_simulation.json` by default.

### Tests

- 745 tests, 96.8% statement coverage; added comprehensive unit and CLI test suites for
  bandit engine selection/updates, arm ranking, context building, simulation determinism,
  report roundtrips/schema validation, and the `simulate-bandit` CLI including error paths.

## [0.18.0] - 2026-09-19

### Added

- Track-side Learning-to-Rank (LTR) Serving Parity:
  - Artifact bundle persistence: `train_track_ltr_ranker` output is bundled into `ArtifactBundle` (`track_ltr_ranker` / `track_ltr_ranker.joblib`).
  - Serving service integration: `RecommenderService.recommend_tracks_ltr` generates candidate recommendations and re-ranks them using the persisted track LTR model, falling back gracefully to similarity or popular tracks.
  - API endpoint: `GET /recommend/tracks/{user_id}/ltr` (and alias `GET /tracks/recommend/{user_id}/ltr`) with full parameter validation and error handling.
  - CLI flag: `track-recommendations --ltr` to request LTR re-ranked track recommendations directly from the command line.
  - Streamlit dashboard: interactive toggle in the Track Recommendations tab enabling LTR re-ranking alongside existing ranking controls.
- Multi-Objective Re-Ranking & Pareto Frontier Engine:
  - `multi_objective.py` engine implementing scalarized multi-objective re-ranking (`re_rank_multi_objective`) balancing relevance, diversity, and novelty.
  - Dominance analysis: `dominates` and `compute_pareto_frontier` algorithms identifying the non-dominated Pareto frontier and finding the best balanced configuration across multi-dimensional objectives.
- Global Novelty Weight Control:
  - `novelty_weight` parameter added across all recommendation methods in `RecommenderService` (`recommend_user`, `recommend_user_als`, `recommend_user_ltr`, `recommend_session`, `recommend_tracks`, `recommend_tracks_ltr`).
  - FastAPI query parameter `novelty_weight: UnitInterval = 0.0` exposed across artist and track recommendation endpoints.
  - CLI flags: `--novelty-weight` added to `recommend-user` and `track-recommendations`.
  - Streamlit dashboard: interactive Novelty Weight sliders added to Personalized and Track recommendation interfaces.
- Multi-Objective Pareto Frontier Evaluation:
  - `evaluate_pareto_frontier`, `write_pareto_report`, and `load_pareto_report` in `evaluate.py` performing multi-dimensional grid sweeps over relevance, diversity, and novelty, extracting the Pareto frontier and identifying the best balanced trade-off.
  - CLI command: `evaluate --pareto-frontier` rendering detailed configuration evaluation tables, annotating Pareto-optimal configs, and persisting standardized JSON reports to `reports/pareto_frontier.json`.
  - Track holdout evaluation parity: `evaluate_track_holdout` accepts `novelty_weight`, propagating it to similarity and hybrid candidate recommendation arms.

### Tests

- 723 tests, 96.8% statement coverage; added comprehensive unit, service, API, and CLI test suites for track LTR serving, scalarized multi-objective re-ranking, Pareto frontier extraction, novelty weighting, and Pareto evaluation sweeps.

## [0.17.0] - 2026-09-18

### Added

- Track-side Learning-to-Rank (LTR): `train_track_ltr_ranker` and `rank_tracks_with_ltr`
  in `ltr.py`, fitting a pointwise Ridge regressor over content similarity,
  log1p total plays, normalized popularity rank, and user interaction count.
- Track holdout evaluation LTR arm: `evaluate_track_holdout` accepts `learn_to_rank: bool = False`,
  training the ranker on held-in interactions and reporting the re-ranked candidates under the `ltr` arm.
- CLI `--learn-to-rank`: `evaluate-tracks --learn-to-rank` option in `cli.py`, reporting
  `Similarity` and `LTR` arms (or alongside `Popularity` and `Hybrid` when combined with
  `--compare-baseline` or `--compare-all`), with `--ablations` mutual exclusion.
- Cross-surface evaluation parity reporting: `surfaces.py` module (`compare_surface_metrics`,
  `write_surface_comparison_report`, `load_surface_comparison_report`) and new CLI command
  `evaluate-surfaces`, evaluating artist and track recommendation systems side by side on
  equivalent holdout splits, computing per-metric deltas, and persisting standardized JSON reports.

### Tests

- 680 tests, 96.8% statement coverage; added comprehensive unit and CLI tests for
  track LTR ranker training/inference, track holdout LTR evaluation, `evaluate-tracks --learn-to-rank`,
  cross-surface comparison calculations, report serialization roundtrips, and `evaluate-surfaces` CLI.

## [0.16.0] - 2026-09-17

### Added

- Track-side ablation suite: `ablate_track_parameter_settings` helper in
  `track_evaluate.py` plus `evaluate-tracks --ablations` and `--report-dir` in
  `cli.py`. Systematically ablates active ranking parameters
  (`popularity_penalty`, `diversity`, `include_listened`) across holdouts,
  printing champion metrics, ablation arm rows, and knob importance rankings.
- Standardized track ablation reports: persisted to `reports/` as JSON
  (`track_ablation_importance.json` by default or customized with `--report-name`
  and `--report-dir`), matching the schema used by artist ablation reports.
- Full end-to-end integration: track ablation reports are automatically
  aggregated by `ablation-summary` alongside artist reports and rendered in the
  Streamlit dashboard's ablation summary tab.

### Tests

- 653 tests, 96.8% statement coverage; added comprehensive unit and CLI tests for
  track ablations, flag mutual exclusion, neutral champion rejection, report
  persistence round-trip, and aggregation via `ablation-summary`.

## [0.15.0] - 2026-09-16

### Added

- Track-side A/B parity: `compare_track_parameter_settings` and the
  `evaluate-tracks --compare-settings` option now mirror the artist-side
  harness. Each semicolon-separated `label:key=value,...` setting runs the
  same holdout with its reranking kwargs, printing one metric row per label
  plus winners-by-metric and the overall leaderboard. Mutually exclusive
  with `--compare-baseline` and `--compare-all`.
- Dedicated unit tests for `baselines.popular_artists` covering popularity
  ordering, exclusions, empty stats, tie-breaking, and invalid `top_k`.
- Expanded `resolve_project_root` edge-case tests (blank environment value,
  surrounding whitespace stripping, and home-directory expansion).

### Fixed

- Replaced the bare `assert artist_taste_per_track is not None` in
  `recommend_tracks_for_user` with an explicit `ValueError` runtime guard
  that survives `python -O` (optimized) execution.
- Narrowed the taste-model training fallback in `train_and_save_model` from
  a bare `except Exception` to `(ValueError, RuntimeError)` and elevated the
  skip log from debug to warning so operators can see when the optional
  artist-taste model is skipped.

### Changed

- `cli.py` now imports numpy locally inside `track-recommendations` instead
  of at module load, reducing startup cost for every other CLI command.
- Refactored the `ltr.py` grouped play-count feature build to remove both
  `noqa: E501` suppressions using an intermediate variable.

### Tests

- 641 tests, ~96.6% statement coverage (up from 611 in 0.13.0); added
  `test_baselines.py`, expanded `test_config.py`, and covered
  `compare_track_parameter_settings` plus the new CLI option and its mutual
  exclusion error.

## [0.14.0] - 2026-09-14

### Added

- Track evaluation now reports `unexpectedness_at_k` and
  `intra_list_diversity`, closing the last two metric gaps with artist-side
  evaluation. The CLI `evaluate-tracks` prints both metrics.
- `evaluate_track_holdout` and the `evaluate-tracks` CLI accept
  `--compare-all`, running similarity, popularity, and hybrid strategies in a
  single pass and returning all three arms as a labelled dict. Mutually
  exclusive with `--compare-baseline`.
- Three notebook walkthroughs in `notebooks/`: data exploration (01),
  API serving (02), and evaluation with compare_all (03).

## [0.13.0] - 2026-09-12

### Added

- Hybrid track explanations now name the collaborative driver: with
  `explain=true`, hybrid hits carry an `Artist affinity: <artist>` reason
  whenever the recommended track's artist contributed positively on the
  collaborative side (`track_artist_lookup`, wired through the service, CLI,
  and track evaluation).
- The dashboard `recommendation_frame` renders a `Score components` column
  (`content … · collab …`) for hybrid responses instead of discarding the
  blended score breakdown.
- Structured logging: `music_recommender.logging_setup.configure_logging`
  (idempotent) is configured by the CLI app callback and at API startup; the
  API middleware logs one line per request (`method`, `path`, `status`,
  `request_id`, `duration`), and the training pipeline, model fit, artifact
  loading, and API service load emit summary records. Documented under
  README "Logging".

### Fixed

- Removed a duplicated docstring/initializer in Spotify `fetch_audio_features`
  and collapsed redundant `except (ValueError, Exception)` tuples in the CLI.
- Renamed `evaluate-tracks --report-path` to `--report-name`: the value names
  a file stored under the reports directory, not a path.
- Removed the unused `config.PROCESSED_DATA_DIR`.
- Extracted the dashboard ablation-summary table shaping
  (`_ablation_ranking_rows`) and body rendering
  (`_render_ablation_summary_body`) into testable units.

### Tests

- Covered the LTR API route (success + 422), the LTR dashboard branch, the
  ablation-summary rendering, quality-threshold parsing edge cases, track
  interaction/metadata validator branches, and the truncated track-catalog
  caption; added logging tests for `configure_logging`, middleware request
  lines, ALS training logs, and artifact-load logs. 611 tests, ~96.8%
  statement coverage.

## [0.12.0] - 2026-09-12

### Added

- Hybrid taste-driven track recommendations (`method=hybrid`): a small ALS
  model fit on artist plays captures collaborative artist taste, which is
  mapped to per-track affinities and blended with the audio-feature
  ("content") similarity via `content.py::hybrid_scores`. `content_weight`
  balances the two signals (0.0 = pure artist taste, 1.0 = pure content),
  matching the artist-side hybrid math. Hybrid recommendations carry
  `score_components` with content, collaborative, and hybrid scores.
- Hybrid support across surfaces: `recommend_tracks_for_user`,
  `RecommenderService.recommend_tracks` (`method`, `content_weight`),
  `GET /tracks/recommend/{user_id}?method=hybrid&content_weight=0.5`, the
  `track-recommendations --method --content-weight` CLI, and a Method
  selector + Artist-taste slider on the dashboard Tracks tab.
- Hybrid track evaluation: `evaluate_track_holdout` and the
  `evaluate-tracks` CLI accept `method`/`content_weight`, training the
  artist-taste model on each fold's held-in interactions so the hybrid arm
  can be costed side-by-side with the pure content arm.
- New track helpers for reuse: `train_track_artist_taste`,
  `artist_taste_scores_for_user`, and `artist_affinity_to_track_scores`.

## [0.11.0] - 2026-09-11

### Added

- Track recommendation explanations (`explain`), matching the artist side.
  `recommend_tracks_for_user` attaches reasons citing the listened tracks
  that drove each recommendation; the service, API
  (`GET /tracks/recommend/{user_id}?explain=true`), CLI
  (`track-recommendations --explain`), and dashboard Tracks tab (Why column)
  all expose them.
- Cold-start fallback for track recommendations: users with a listening
  profile but no track history receive popular tracks
  (`strategy: popular_fallback`) instead of an empty list.
- Track recommendations honor the artifact champion ranking config via
  `_ranking_overrides` when callers omit `popularity_penalty`, `diversity`,
  or `include_listened`, matching the artist surfaces.
- `explanation_coverage` and `serendipity_at_k` metrics in track holdout
  evaluation and `evaluate-tracks` output, for parity with the artist
  evaluator.

## [0.10.0] - 2026-09-11

### Added

- Popularity penalty and diversity knobs for track recommendations, matched to
  the artist side. `recommend_tracks_for_user` applies an MMR-style diversity
  pass over the audio-feature matrix and a play-ranked popularity penalty; the
  service (`popularity_penalty`, `diversity`), API
  (`GET /tracks/recommend/{user_id}?popularity_penalty=&diversity=`), CLI
  (`track-recommendations --popularity-penalty --diversity`), and dashboard
  Tracks tab all expose them.
- Audio-feature matrix persisted on `TrackServingResources` (`feature_matrix`)
  and validated on artifact bundles so diversity reranking works for both
  live-CSV and bundled track resources.
- Tunable track evaluation: `evaluate_track_holdout` and `evaluate-tracks`
  forward the same popularity-penalty and diversity knobs into the holdout
  recommender for tuning experiments.
- Persistent track evaluation reports: `write_track_report` /
  `load_track_report` and `evaluate-tracks --report-path`, storing the run
  configuration and per-arm metrics under a stable schema in `reports/`.
- Top tracks baseline surfaced across surfaces: the `popular_tracks` helper,
  `RecommenderService.popular_tracks`, `GET /tracks/popular`, and a
  `popular-tracks` CLI command.

## [0.9.0] - 2026-09-08

### Added

- Popularity-baseline comparison for track evaluation
  (`evaluate-tracks --compare-baseline`), reporting similarity and popularity
  arms side by side on identical holdouts.

## [0.8.0] - 2026-09-08

### Added

- Browsable track catalog table in the dashboard Tracks tab, backed by the
  shared `browse_tracks` service contract.
- Bumped pinned GitHub Actions (`setup-uv` v10.0.1, `docker/login-action`
  v4.6.0, `actions/attest` v4.2.2; verified SHAs), closing dependabot PRs
  #1, #3, and #4.

## [0.7.0] - 2026-09-07

### Added

- Track catalog browsing: `RecommenderService.browse_tracks` with free-text
  search, artist filter, and pagination, served via `GET /tracks/catalog`.
- Bumped the `actions/upload-artifact` pin to v7.0.1 (verified SHA),
  superseding dependabot PR #5.

## [0.6.0] - 2026-09-06

### Added

- Average popularity and novelty in track holdout evaluation, backed by
  bundled track popularity statistics (`build_track_stats`).
- Track catalog search in the dashboard Tracks tab.
- JUnit failure annotations in CI (`mikepenz/action-junit-report`, pinned) so
  failing tests are visible per-test without log access.

### Fixed

- Pinned plain CLI rendering in tests (`_TYPER_FORCE_DISABLE_TERMINAL`), fixing
  Linux CI failures where Typer's forced terminal output dropped usage-error
  messages under `FORCE_COLOR`/`GITHUB_ACTIONS`.
- Sorted ablation arms for deterministic knob ordering across runs.

## [0.5.0] - 2026-09-05

### Added

- Strict mypy checks and a 75% coverage regression gate in local, CI, and
  release verification.
- Corruption tests for artifact mappings, numeric model data, content
  alignment, artist statistics, provenance, and training configuration.
- API request correlation and processing-time response headers.
- OpenAPI metadata, CORS support with exposed request headers, and enriched
  FastAPI documentation.
- Makefile, `.editorconfig`, `.pre-commit-config.yaml`, Dependabot, and
  GitHub issue/PR templates for smoother contributor workflows.
- Type-safe method parameter constrained to `Literal["als", "content", "hybrid"]`.
- Custom `__repr__` for `RecommenderArtifact` and `ContentArtifacts`.
- `py.typed` marker for downstream mypy support.
- `CONTRIBUTING.md` and `SECURITY.md`.
- Locked pre-commit tooling in the development dependency group.
- Regression coverage for metadata text preservation, API metadata/CORS headers,
  sparse recommendation serving, and path validation.
- CLI command tests covering every training, evaluation, serving, and catalog
  command, including artifact inspection, onboarding profiles, and session mixes.
- An end-to-end `train_and_save_model` happy-path test that trains on temporary
  CSVs and verifies model, mappings, and artifact bundle persistence.
- Regression tests confirming a failed training run leaves no partial model or
  artifact bundle on disk.
- Missing-value validation coverage for every interaction and artist metadata
  column, closing the remaining schema-validation gaps.
- Regression coverage for every FastAPI route happy path and service-error
  response, raising the API module to full coverage.
- Edge-case coverage for scoring, ranking, model, preprocessing, content, and
  tracking modules, including zero-score matrices, degenerate profiles,
  corrupt artifact loads, and failed experiment-tracking wraps.
- Regression tests for request-body-limit middleware, the Streamlit dashboard
  submit flows and fallback/error states, and artifact validation error paths
  (version, mapping, factor, content, metadata, and fingerprint mismatches).
- CLI regression tests for metadata preparation, GPU fallback echoes, tracked
  artifact logging, and per-command service-error exits, plus evaluation
  empty-input and metadata-fallback paths.
- GPU fallback coverage for ALS training, including failed GPU model creation,
  failed GPU fitting, and `to_cpu` conversion on CPU-only hardware.
- Regression tests for the legacy artifacts loader success path, the POSIX
  parent-directory fsync branch, and the package version fallback when the
  distribution metadata is unavailable.
- A long-tail `unexpectedness_at_k` metric that reports the share of
  recommendations surfacing from the bottom half of the popularity ranking.
  It is included in evaluation summaries, the CLI `evaluate` output, and the
  tracked metrics document, making the popularity bias tradeoff explicit.
- A relevance-weighted `serendipity_at_k` metric that measures the share of
  relevant top-K recommendations also coming from the popularity long tail,
  completing the serendipity dimension of the evaluation summary.
- Full 100% statement coverage, with the two `__main__` entry points and one
  defensive guard documented as deliberate exclusions, plus a `make coverage`
  target for the report.
- An A/B parameter-settings comparison harness (`compare_parameter_settings`)
  that evaluates the same ALS pipeline under different reranking settings on
  identical holdouts, exposed through `evaluate --compare-settings` with
  `label:key=value,...` parsing and labeled metric rows in the CLI output and
  the tracked metrics document.
- Batting-average style strategy selection for A/B results:
  `select_winning_strategies` names the per-metric winner between settings and
  `strategy_leaderboard` ranks them by metrics won (ties broken by NDCG@K). The
  `evaluate --compare-settings` output ends with the winner-by-metric list and
  the overall best setting.
- Champion ranking settings promoted into serving: `train` records
  `popularity_penalty`, `diversity`, and `include_listened` as the artifact's
  ranking configuration, and `recommend_user`, `recommend_user_als`, and
  `recommend_session` serve them as defaults whenever the caller does not pass
  explicit knobs. Legacy bundles without the configuration fall back to neutral
  settings.
- `evaluate --promote-winner`: after an `--compare-settings` A/B run, retrain
  the model with the overall winner's ranking parameters and save the new
  artifact, closing the loop from comparison to serving.
- `evaluate --learn-to-rank`: a pointwise learning-to-rank re-ranker built on a
  ridge regressor over collaborative/popularity/user features. It is trained on
  each fold and used to re-rank the ALS candidates, reported as an additional
  `ltr` arm in the holdout metrics. The new `music_recommender.ltr` module
  exposes `train_ltr_ranker` and `rank_with_ltr`.
- Learning-to-rank in serving: `train` trains the re-ranker and persists it on
  the artifact bundle alongside the collaborative model. `recommend_user_ltr`
  serves it, re-ranking the ALS candidates with the `ltr_personalized` strategy
  (falling back to the standard hybrid list when no ranker is bundled), and it
  is exposed through `recommend-user --ltr`. Champion ranking settings still
  apply to the underlying candidates.
- `evaluate --ablations`: ablation / feature-importance reporting for the
  champion ranking configuration. `build_ablation_settings` derives a
  `no_<knob>` arm for every active knob plus a fully neutral `no_ranking` arm,
  `ablation_importances` reports each arm's signed per-metric delta versus the
  champion, and the CLI prints a knob importance ranking by total absolute
  impact. It is an alternative to `--compare-settings`/`--promote-winner` and
  cannot be combined with them.
- Persistent ablation reports: `evaluate --ablations` also writes a JSON report
  (arm metrics, signed deltas, and knob importance ranking under a stable
  schema) to `reports/`, overridden with `--report-dir`, so runs over different
  datasets produce comparable importance signals.
- `ablation-summary`: aggregates every persisted ablation report in a directory
  and reports, per knob, the mean/median/std of the total impact across runs
  plus the run count, ranked by mean impact. This surfaces which knobs stay
  important across datasets versus whose effect depends on the data. The
  aggregated result is also persisted as a JSON report (default
  `reports/ablation_summary.json`, overridden with `--summary-path`) for
  downstream dashboards and CI.
- API endpoint `GET /evaluation/ablation-summary` serves the persisted
  aggregated knob-importance summary (HTTP 404 when no summary has been
  generated, HTTP 422 if the file is unparsable), so dashboards and CI can pull
  the aggregated evaluation deterministically.
- API endpoint `GET /recommend/user/{user_id}/ltr` serves LTR re-ranked
  recommendations; dashboard adds an LTR toggle and an Ablation Summary tab.
- `evaluate --min-quality-threshold`: CI quality gate for `--promote-winner`
  that only promotes when all `metric=value` thresholds are met.
- Spotify integration (`music_recommender.spotify`, optional `spotify` extra)
  with artist/track search, top tracks, related artists, and audio features,
  plus `spotify-*` CLI commands.
- `spotify-import-catalog`: imports Spotify top tracks plus audio features for
  a list of artists into a track-metadata CSV matching the track contract.
- `evaluate --fail-on-quality-gate`: strict mode for `--min-quality-threshold`
  that exits non-zero when the winning setting misses the bar, for CI gates.
- Scheduled `quality-gate` workflow: weekly/on-demand gated A/B promotion plus
  knob ablation, uploading the reports via a pinned `actions/upload-artifact`.
- Optional `track_bundle` on the versioned artifact: `train` persists track
  interactions, the audio-feature matrix, similarity, and lookup; serving
  prefers the bundle and falls back to CSVs for legacy bundles.
- Track holdout evaluation (`music_recommender.track_evaluate`,
  `evaluate-tracks` CLI) reporting precision, recall, MAP, NDCG, and catalog
  coverage over repeated per-user splits.
- Track-level recommendations (`music_recommender.tracks`) with audio-feature
  content similarity, sample `sample_track_interactions.csv` /
  `sample_track_metadata.csv`, and `prepare-track-data`,
  `track-recommendations`, `similar-tracks` CLI commands.
- Track serving in `RecommenderService` (`recommend_tracks`, `similar_tracks`
  with enriched track metadata), API endpoints `GET /tracks/recommend/{user_id}`
  and `GET /tracks/similar/{track_id}`, and a dashboard Tracks tab with
  track-aware result rendering.
- `PLAN.md` with completed phases, in-progress work, and next steps.

### Fixed

- Model persistence is deferred until metadata validation, content build, and
  artifact construction all succeed, so a failed retraining run no longer leaves
  a new model file next to an older artifact bundle.
- CLI demo now surfaces genuine runtime training failures as clean errors with a
  non-zero exit code, matching the training command.
- ALS training now rejects complex-valued interaction matrices instead of
  letting them slip through numeric validation.
- Artifact age formatting treats naive (timezone-less) timestamps as UTC rather
  than crashing on the timestamp subtraction.
- CLI training now surfaces genuine runtime training failures as clean errors
  with a non-zero exit code instead of dumping a raw traceback.
- String dtype loading to preserve leading zeroes in artist identifiers.
- `MUSIC_RECOMMENDER_ROOT` and MLflow tracking URI resolution now strips
  surrounding whitespace.
- `atomic_joblib_dump` fsyncs temporary files and parent directory for durability.
- Training and evaluation CLI commands report errors without tracebacks.
- Large request bodies are rejected above 64 KiB before unbounded parsing.
- API user and artist path identifiers now reject blank or oversized values.
- `load_model` and `load_mappings` now raise actionable errors on corrupt files.
- Dataset fingerprinting gracefully handles unreadable source files.
- Shared `is_finite_number` utility and `_weighted_profile` empty-array guard.
- `zip()` calls in evaluation now use `strict=True` to catch length mismatches.
- Eliminated loop variable shadowing in `get_similar_artists`.

### Changed

- CORS origins now configurable via `CORS_ORIGINS` environment variable.
- Pre-commit uses the project's locked environment for strict mypy checks.
- CI validates `compose.yaml` before building containers.
- Ruff lint expanded with `SIM` and `C4` simplifications.
- Docker images now use `STOPSIGNAL SIGTERM` for graceful shutdown.
- Dockerfiles declare explicit `STOPSIGNAL SIGTERM` for graceful shutdown.
- Consistent `from __future__ import annotations` across all source modules.
- Recommendation request bodies now reject unknown fields, implicit type
  coercion, blank values, oversized strings, and unbounded preference lists.
- Training, filtering, ranking, and evaluation parameters now fail fast with
  actionable errors before expensive processing or artifact writes.
- Artifact loading now verifies mapping bijections, finite matrices and factors,
  content metadata alignment, popularity statistics, dataset fingerprints, and
  recorded training settings.
- Sparse content recommendations avoid dense matrix conversion when diversity
  reranking is disabled.
- MIME type for content metadata is validated before parsing.
- Clarified implicit library inverted naming for latent factors.
- Deduplicated `Recommendation` type alias into `recommend` module.
- Removed duplicate `METADATA_TEXT_COLUMNS` constant.
- Extracted magic explanation limits into named constants in `content.py`.
- Removed redundant `(?u)` regex flag from TF-IDF pattern.

## [0.4.0] - 2026-07-24

### Added

- Hybrid ALS and metadata recommendations with score explanations.
- Cold-start taste profiles and session-aware recommendation mixes.
- Popularity penalty, diversity reranking, novelty, coverage, and baseline
  evaluation metrics.
- Searchable, filterable, paginated artist catalog shared by the API and
  dashboard.
- Interactive Streamlit recommendation studio.
- Optional MLflow tracking for training and evaluation parameters, metrics,
  tags, and artifacts.
- Versioned serving bundles, CLI entry point, FastAPI service, container health
  checks, and Docker Compose deployment.
- Tag-gated GitHub Container Registry publication for API and dashboard images
  with OCI metadata and provenance attestations.

### Changed

- Interaction ingestion now preserves text identifiers, trims whitespace, and
  aggregates duplicate user-artist signals before training.
- Evaluation normalizes event rows before holdout splitting to prevent
  duplicate-pair leakage.
- Model, mapping, and serving artifacts are written atomically and validated
  structurally on load.
- API result sizes are bounded and invalid artifacts produce readiness failures
  without taking down the liveness route.
- Python package metadata now includes license, authorship, classifiers,
  keywords, project links, and an installed version command.

### Security

- Upgraded FastAPI, Starlette, and idna to patched dependency floors.
- Migrated API tests to HTTPX2 and made the full suite warning-free.
- Pinned release actions to immutable commits and disabled reusable caches and
  persisted checkout credentials in artifact-publishing jobs.

[Unreleased]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/compare/v0.15.0...HEAD
[0.15.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/releases/tag/v0.13.0
[0.12.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/releases/tag/v0.12.0
[0.11.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/releases/tag/v0.11.0
[0.10.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/releases/tag/v0.10.0
[0.9.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/releases/tag/v0.9.0
[0.8.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/releases/tag/v0.8.0
[0.7.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/releases/tag/v0.7.0
[0.6.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/releases/tag/v0.6.0
[0.5.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/releases/tag/v0.5.0
[0.4.0]: https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System/releases/tag/v0.4.0
