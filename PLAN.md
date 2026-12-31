# Project Plan — Music Recommender System

This plan tracks completed phases, the current phase, and next steps.
It is updated incrementally as phases land.

## Current milestone (0.56.0) — ready for review (branch `phase/205-graph-community-playlist`)

Real-Time Listening Graph Community Detection & Collaborative Playlist Co-Authoring.
The 0.55.0 release delivered automated canary rollback playbooks and a chaos fault-injection harness.
This milestone equips the platform with a user-artist bipartite listening graph community detector, taste-cluster overlap engine, and collaborative playlist co-authoring consensus ranker:
a Listening Graph Community Engine (`ListeningGraphCommunityEngine`, `ConsensusStrategy`, `CommunityRole`, `GraphEdge`, `CommunitySummary`, `TasteClusterOverlap`, `PlaylistTrackEntry`, `CollaborativePlaylist`) supporting deterministic weighted bipartite Label Propagation, pairwise Jaccard/cosine taste-cluster overlap, and 5 group consensus ranking strategies (`borda`, `weighted_mean`, `least_misery`, `most_pleasure`, `fair_round_robin`) with JSON state persistence;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/graph/*` routes, operator CLI (`graph-status`, `graph-communities`, `co-author-playlist`), and Streamlit dashboard (`Graph & Playlists`).

- Phase 205 — User-artist bipartite graph community detector & taste-cluster overlap engine (`graph_community.py`, completed).
- Phase 206 — Collaborative playlist co-authoring consensus ranker, API/CLI/dashboard integration, and CI release (completed).

## Next milestone (0.57.0) — planned

Streaming Audio Feature Drift & Real-Time Acoustic Mood Fingerprinting.
- Phase 207 — Acoustic feature stream ingestion & real-time mood fingerprint index.
- Phase 208 — Acoustic drift detector, API/CLI/dashboard integration, and CI release.

## Previous milestone (0.55.0) — shipped (branch `phase/203-chaos-rollback-playbooks`, PR #57)

Automated Canary Rollback Playbooks & Chaos Fault-Injection Harness.
The 0.54.0 release delivered a multi-modal audio/lyrics semantic vector index and hybrid ANN Recall@K evaluator.
This milestone equips the platform with a deterministic chaos fault-injection harness, blast-radius simulator, and automated canary rollback playbooks:
a Chaos & Rollback Controller (`ChaosRollbackController`, `FaultType`, `RollbackActionType`, `PlaybookExecutionStatus`, `ChaosFaultRule`, `FaultInjectionResult`, `BlastRadiusReport`, `RollbackPlaybookStep`, `RollbackPlaybook`, `RollbackExecutionRecord`) supporting deterministic SHA-256 fault injection, latency/error blast-radius simulation, threshold-triggered canary rollback playbooks integrated with `ShadowCanaryRouter`, and JSON state persistence;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/chaos/*` routes, operator CLI (`chaos-status`, `chaos-simulate`, `chaos-rollback`), and Streamlit dashboard (`Chaos & Rollback`).

- Phase 203 — Fault-injection chaos controller & latency/error blast-radius simulator (`chaos_rollback.py`, completed).
- Phase 204 — Automated canary rollback triggers, API/CLI/dashboard integration, and CI release (completed).

## Previous milestone (0.54.0) — shipped (branch `phase/201-multimodal-vector-index`, PR #56)

Multi-Modal Audio/Lyrics Semantic Vector Index & Hybrid ANN Recall Evaluator.
The 0.53.0 release delivered automated model card generation, bias & fairness auditing, and compliance export.
This milestone equips the platform with multi-modal vector fusion (collaborative + audio + lyrics) and an LSH-based ANN Recall@K benchmark harness:
a Multi-Modal Vector Index (`MultiModalVectorIndex`, `ModalityType`, `ModalityWeights`, `MultiModalItem`, `VectorSearchHit`, `ANNRecallBenchmark`) supporting deterministic random-hyperplane LSH bucketing, exact vs ANN retrieval, Recall@K evaluation, and JSON persistence;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/vector-index/*` routes, operator CLI (`vector-index-status`, `vector-index-benchmark`), and Streamlit dashboard (`Vector Index & ANN`).

- Phase 201 — Multi-modal vector index fusion & recall@K benchmark harness (`multimodal_index.py`, completed).
- Phase 202 — Hybrid ANN retrieval diagnostics, API/CLI/dashboard integration, and CI release (completed).

## Previous milestone (0.53.0) — shipped (branch `phase/199-model-card-fairness`, PR #53)

Automated Model Card Generation, Bias & Fairness Auditing, and Compliance Export.
The 0.52.0 release delivered multi-tenant cost attribution, serving SLO budgeting, and capacity forecasting.
This milestone equips the platform with automated bias/fairness auditing and structured compliance model card export:
a Model Card & Fairness Engine (`ModelCardFairnessEngine`, `ComplianceStatus`, `FairnessThresholds`, `FairnessAuditReport`, `ModelCard`) computing exposure Gini, long-tail share, catalog coverage, and group disparity, generating Markdown/JSON model cards with JSON persistence;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/governance/*` routes, operator CLI (`fairness-audit`, `model-card`), and Streamlit dashboard (`Model Card & Fairness`).

- Phase 199 — Popularity/exposure fairness auditor & bias metrics engine (`model_card.py`, completed).
- Phase 200 — Automated Markdown/JSON model card exporter, API/CLI/dashboard integration, and CI release (completed).

## Previous milestone (0.52.0) — ready for review (branch `phase/197-cost-attribution-capacity`, PR #52)

Multi-Tenant Cost Attribution, Serving SLO Budgeting, and Capacity Forecasting.
The 0.51.0 release delivered real-time listening session mood trajectory modeling and adaptive playlist sequencing.
This milestone equips the platform with FinOps multi-tenant cost attribution, serving SLO budget guardrails, and capacity forecasting:
a Cost Attribution & Capacity Engine (`CostAttributionEngine`, `ResourceCategory`, `CostRateCard`, `TenantBudgetPolicy`, `TenantCostSummary`, `CapacityForecast`) tracking per-tenant USD spend across inference, compute, storage, egress, and training, plus linear-trend replica/cost capacity forecasting and JSON persistence;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/cost/*` routes, operator CLI (`cost-status`, `capacity-forecast`), and Streamlit dashboard (`Cost & Capacity`).

- Phase 197 — Per-tenant serving cost attribution & unit-economics ledger (`cost_attribution.py`, completed).
- Phase 198 — Capacity forecasting, API/CLI/dashboard integration, and CI release (completed).

## Previous milestone (0.51.0) — shipped (branch `phase/195-session-mood-trajectory`, PR #51)

Real-Time Listening Session Mood Trajectory & Adaptive Playlist Sequencing.
The 0.50.0 release delivered cross-platform cold-start metadata transfer learning and semantic artist onboarding.
This milestone equips the platform with real-time listening session mood trajectory modeling and adaptive playlist sequencing:
a Mood Trajectory Engine (`MoodTrajectoryEngine`, `TrajectoryArc`, `MoodPoint`, `SequencedPlaylist`) generating smooth energy/valence arcs (`warm_up`, `cool_down`, `peak_arc`, `steady_vibe`, `mood_lift`) with transition smoothness and arc-adherence scoring and JSON persistence;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/trajectory/*` routes, operator CLI (`trajectory-status`, `trajectory-sequence`), and Streamlit dashboard (`Mood Trajectory`).

- Phase 195 — Session mood trajectory modeling & smoothness scoring (`mood_trajectory.py`, completed).
- Phase 196 — Adaptive playlist sequencing, API/CLI/dashboard integration, and CI release (completed).

## Previous milestone (0.50.0) — shipped (branch `phase/193-cold-start-onboarding`, PR #50)

Cross-Platform Cold-Start Metadata Transfer Learning and Semantic Artist Onboarding.
The 0.49.0 release delivered automated incident postmortem synthesis, root-cause runbooks, and SLA reporting.
This milestone equips the platform with zero-interaction artist onboarding via cross-platform metadata transfer learning:
a Cold-Start Transfer Engine (`ColdStartTransferEngine`, `OnboardingStatus`, `ExternalArtistProfile`, `TransferNeighbor`, `OnboardedArtistRecord`) aligning external artist metadata (genres, moods, country, era) to catalog anchor embeddings with transfer confidence scoring and JSON persistence;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/onboarding/*` routes, operator CLI (`onboarding-status`, `onboard-artist`), and Streamlit dashboard (`Cold-Start Onboarding`).

- Phase 193 — Metadata feature transfer & cold-start embedding alignment (`cold_start_transfer.py`, completed).
- Phase 194 — Onboarding pipeline, API/CLI/dashboard integration, and CI release (completed).

## Previous milestone (0.49.0) — shipped (branch `phase/191-incident-postmortems`, PR #48 & PR #49)

Automated Incident Postmortem Generator, Root-Cause Runbooks, and SLA Reporting.
The 0.48.0 release delivered federated privacy-preserving personalization, differential privacy noise budgets, and a consent ledger.
This milestone equips the platform with automated incident postmortem synthesis, root-cause runbook matching, and SLA/error-budget compliance reporting:
a Postmortem & SLA Engine (`PostmortemEngine`, `IncidentSeverity`, `SLATarget`, `RunbookEntry`, `PostmortemActionItem`, `IncidentPostmortem`, `SLAComplianceReport`) generating structured postmortems with Markdown export, symptom-based runbook matching, and rolling SLA error-budget burn accounting;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/postmortem/*` routes, operator CLI (`postmortem-generate`, `sla-report`), and Streamlit dashboard (`Postmortems & SLA`).

- Phase 191 — Structured postmortem synthesis & root-cause runbook matcher (`postmortem.py`, completed).
- Phase 192 — SLA compliance reporting, API/CLI/dashboard integration, and CI release (completed).

## Previous milestone (0.48.0) — shipped (branch `phase/189-federated-privacy`, PR #46)

Federated Privacy-Preserving Personalization, Differential Privacy Noise Budgets, and Consent Ledger.
The 0.47.0 release delivered interactive explainability graphs, counterfactual recourse, and user preference controls.
This milestone equips the platform with privacy-preserving federated personalization, DP budget accounting, and user consent governance:
a Federated Privacy Engine (`FederatedPrivacyManager`, `ConsentScope`, `ConsentRecord`, `PrivacyBudgetConfig`, `PrivacyBudgetState`) supporting per-user epsilon/delta budgets, L2 clipping, Gaussian DP noise injection, and consent-gated federated update aggregation;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/privacy/*` routes, operator CLI (`privacy-status`, `privacy-consent`), and Streamlit dashboard (`Privacy & DP Budgets`).

- Phase 189 — Differential privacy budget accountant and consent ledger (`privacy.py`, completed).
- Phase 190 — Privacy-preserving aggregation, API/CLI/dashboard integration, clean CI (completed).

## Previous milestone (0.47.0) — shipped (branch `phase/187-explainability-recourse`, PR #45)

Interactive Explainability Graph, Counterfactual Recourse, and User Preference Controls.
The 0.46.0 release delivered multi-region model replication, edge artifact caching, and geo-failover routing.
This milestone equips the platform with interactive explainability graphs, counterfactual recourse, and user preference overrides:
an Explainability & Recourse Engine (`ExplainabilityEngine`, `ExplanationNode`, `ExplanationEdge`, `CounterfactualSuggestion`, `UserPreferenceProfile`) generating user-to-factor-to-artist graphs, counterfactual recourse actions, and user preference filtering/re-ranking;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/explain/*` routes, operator CLI (`explain-graph`, `user-preferences`), and Streamlit dashboard (`Explainability & Controls`).

- Phase 187 — Counterfactual explanation & recourse engine (`explainability.py`, completed).
- Phase 188 — User preference override controls, API/CLI/dashboard integration, clean CI (completed).

## Previous milestone (0.46.0) — shipped (branch `phase/185-multi-region-replication`, PR #44)

Multi-Region Model Replication, Edge Artifact Caching, and Geo-Failover Routing.
The 0.45.0 release delivered feature store drift monitoring, embedding staleness detection, and automated retraining triggers.
This milestone equips the platform with multi-region model replication, edge artifact caching, and geo-failover routing:
a Multi-Region Replicator (`MultiRegionReplicator`, `RegionHealth`, `ArtifactManifest`, `RegionEndpoint`, `GeoRoutingDecision`) supporting SHA-256 manifest verification, edge cache sync, regional health scoring, and deterministic geo-failover routing;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/replication/*` routes, operator CLI (`replication-status`, `replication-sync`), and Streamlit dashboard (`Multi-Region & Edge`).

- Phase 185 — Edge artifact manifest sync and regional health scoring (`replication.py`, completed).
- Phase 186 — Geo-failover routing policy, API/CLI/dashboard integration, clean CI (completed).

## Previous milestone (0.45.0) — shipped (branch `phase/183-feature-drift-monitoring`, PR #43)

Feature Store Drift Monitoring, Embedding Staleness Detection, and Automated Retraining Triggers.
The 0.44.0 release delivered automated model shadow deployment, canary traffic splitting, and online A/B guardrails.
This milestone equips the platform with automated feature drift monitoring, embedding staleness detection, and retraining trigger governance:
a Feature Drift & Staleness Engine (`FeatureDriftMonitor`, `FeatureBaseline`, `DriftMonitorConfig`, `FeatureDriftReport`, `EmbeddingStalenessReport`, `RetrainTriggerDecision`) computing Population Stability Index (PSI), mean z-shift, embedding age, and cosine retention with cooldown-guarded retraining triggers;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/drift/*` routes, operator CLI (`drift-status`, `drift-evaluate`), and Streamlit dashboard (`Feature Drift`).

- Phase 183 — Feature distribution drift & embedding staleness detector (`feature_drift.py`, completed).
- Phase 184 — Automated retraining trigger policy, API/CLI/dashboard integration, clean CI (completed).

## Previous milestone (0.44.0) — shipped (branch `phase/181-shadow-canary-deployment`, PR #39 & #40)

Automated Model Shadow Deployment, Canary Traffic Splitting, and Online A/B Guardrails.
The 0.43.0 release delivered distributed rate limiting, token-bucket throttling, and tenant quota governance.
This milestone equips the platform with safe, automated model rollout capabilities:
a Shadow & Canary Routing Engine (`ShadowCanaryRouter`, `CanaryPolicy`, `RoutingDecision`, `DeploymentMode`, `ABGuardrailConfig`, `GuardrailEvaluation`) supporting deterministic sticky bucketing, sampled shadow traffic mirroring, two-proportion z-test CTR significance, error/latency guardrails, and automated rollback;
integration with `RecommenderService`, Prometheus telemetry, FastAPI `/canary/*` routes, operator CLI (`canary-status`, `canary-configure`), and Streamlit dashboard (`Shadow & Canary`).

- Phase 181 — Shadow traffic mirroring and canary routing policy engine (`canary.py`, completed).
- Phase 182 — Real-time statistical significance, automated canary rollback guardrails, API/CLI/dashboard integration, clean CI (completed).

## Previous milestone (0.43.0) — shipped (branch `phase/179-rate-limiting-and-quotas`, PR #38)

Distributed Rate Limiting, Token-Bucket Throttling, and Tenant Quota Governance.
The 0.42.0 release delivered distributed trace context propagation, OpenTelemetry span ingestion, and alert-to-trace correlation.
This milestone equips the platform with multi-tenant rate limiting, quota governance, and abuse protection:
a Rate Limiting & Quota Engine (`RateLimiterEngine`, `QuotaPolicy`, `TenantTier`, `RateLimitDecision`, `AbuseGuardrailConfig`) supporting dual Token-Bucket and Sliding-Window algorithms alongside daily tenant quotas;
automated abuse detection guardrails quarantining abusive tenants/IPs with JSON state snapshot synchronization;
HTTP middleware (`RateLimitMiddleware` in `api/middleware.py`), `RecommenderService` quota governance APIs, Prometheus rate-limit metrics, FastAPI endpoints (`/ratelimit/*`), operator CLI tooling (`ratelimit-stats`, `tenant-quota`), and Streamlit dashboard visibility.

- Phase 179 — Token-bucket and sliding-window rate limiting engine with tiered tenant quotas:
  `TenantTier`, `QuotaPolicy`, `RateLimitDecision`, `RateLimiterEngine` in `ratelimit.py` (completed).
- Phase 180 — Distributed rate limit synchronization, abuse detection guardrails, API/CLI/dashboard integration, clean CI (completed).

## Previous milestone (0.42.0) — shipped (branch `phase/177-distributed-tracing`, PR #37)

Distributed Trace Context Propagation, OpenTelemetry Span Ingestion, and Alert-to-Trace Correlator.
The 0.41.0 release delivered alert incident analytics, MTTD/MTTR telemetry calculation, and Prometheus alert exporter metrics.
This milestone equips the platform with end-to-end distributed tracing, OpenTelemetry interoperability, and automated alert-to-trace correlation:
a Distributed Tracing Engine (`TraceContext`, `SpanRecord`, `DistributedTracer`, `SpanKind`, `SpanStatus`) supporting the W3C Trace Context standard (`traceparent`, `tracestate`), thread/async context management via `contextvars`, and bounded in-memory ring buffering with OTLP JSON export capability;
an Alert-to-Trace Correlator (`AlertTraceCorrelator`) linking firing/resolved alert incidents directly with candidate traces exhibiting errors or high latency within the anomaly window;
HTTP middleware integration (`TraceContextMiddleware` in `api/middleware.py`), `RecommenderService` internal pipeline instrumentation (`service.recommend_user`, `service.similar_artists`, `service.recommend_tracks`, `service.evaluate_alerts`), FastAPI endpoints (`/traces/*`), operator CLI tooling (`trace-inspect`, `list-traces`), and Streamlit dashboard timeline visualization.

- Phase 177 — Distributed trace context propagation across recommendation pipelines and background evaluators:
  `TraceContext`, `SpanRecord`, `DistributedTracer`, `TraceContextMiddleware` in `tracing.py` and `middleware.py` (completed). ✅
- Phase 178 — Alert-to-trace deep linking and OpenTelemetry span correlation:
  `AlertTraceCorrelator`, service integration, API endpoints, CLI commands, dashboard timeline, clean CI (completed). ✅

## Previous milestone (0.41.0) — shipped (branch `phase/175-analytics-and-prometheus-alerts`, PR #36)

Alert Incident Analytics, MTTD/MTTR Telemetry, and Prometheus Alert Exporter.
The 0.40.0 release introduced dynamic alert silencing, maintenance window schedules, and Slack/Teams webhook adapters.
This milestone hardens production observability with incident lifecycle tracking and quantitative reliability metrics:
an Alert Incident Analytics Engine (`IncidentLifecycleRecord`, `RuleIncidentStats`, `AlertIncidentTracker`, `AlertIncidentAnalytics`)
that tracks full incident lifecycles (started_at, resolved_at, duration_seconds), computing quantitative reliability metrics
including Mean Time to Detect (MTTD), Mean Time to Resolve (MTTR), Mean Time Between Failures (MTBF), and Service Level Objective (SLO) compliance percentages;
a Prometheus Alert Metrics Exporter exposing native OpenMetrics/Prometheus gauge and histogram families for live alert status, MTTD, MTTR,
active silence counts, maintenance window states, and circuit breaker health;
FastAPI endpoints (`/alerts/analytics/*`), operator CLI commands (`alert-analytics`, `incident-history`), and Streamlit dashboard telemetry visualizations.

- Phase 175 — Incident metrics aggregation, MTTD/MTTR telemetry calculation, and historical SLO compliance:
  `IncidentLifecycleRecord`, `RuleIncidentStats`, `AlertIncidentTracker`, `AlertIncidentAnalytics` in `alerting.py` (shipped). ✅
- Phase 176 — Export of alerting telemetry and incident state to Prometheus gauge/histogram metrics:
  Prometheus metric exposition, service integration, API endpoints, CLI commands, dashboard indicators, clean CI (shipped). ✅

## Previous milestone (0.40.0) — shipped (branch `phase/173-silencing-and-chat-adapters`, PR #35)

Alert Silencing, Maintenance Window Schedules, and Slack/Teams Webhook Adapters.
The 0.39.0 release introduced automated incident remediation and outbound circuit breaking.
This milestone delivers dynamic alert silencing and team collaboration integrations:
an Alert Silencing & Maintenance Window Engine (`AlertSilenceRule`, `SilenceMatcher`, `MaintenanceWindow`, `AlertSilencingEngine`)
that matches active alerts against targeted silence criteria (rule name, severity, labels) and scheduled maintenance windows;
Slack and Microsoft Teams rich card adapters (`SlackWebhookAdapter`, `TeamsWebhookAdapter`) delivering interactive,
structured notification cards integrated into `MultiChannelDispatcher`;
FastAPI endpoints (`/alerts/silences/*`, `/alerts/maintenance/*`), operator CLI commands (`silence-alert`, `list-silences`,
`expire-silence`, `schedule-maintenance`, `list-maintenance`), and Streamlit dashboard controls.

- Phase 173 — Dynamic alert silencing rules and scheduled maintenance window suppression:
  `AlertSilenceRule`, `SilenceMatcher`, `MaintenanceWindow`, `AlertSilencingEngine` in `alerting.py` (shipped). ✅
- Phase 174 — Slack and Microsoft Teams rich card notification adapters:
  `SlackWebhookAdapter`, `TeamsWebhookAdapter`, dispatcher integration, service integration, API endpoints, CLI commands, dashboard indicators, clean CI (shipped). ✅

## Previous milestone (0.39.0) — shipped (branch `phase/171-remediation-and-circuit-breaker`, PR #34)

Alert Notification Throttling, Escalation Policies, and Multi-Channel Incident Gateways.
The 0.37.0 release hardened persistent alert storage with size-capped log rotation, age retention, DLQ backoff retries, and archive bundles.
This milestone prevents alert notification storms and adds enterprise incident management integrations:
sliding-window deduplication and throttling (`AlertNotificationThrottler`), tiered time-based escalation
(`AlertEscalationPolicy`, `AlertEscalationEngine`), outbound multi-channel dispatchers for PagerDuty Events API v2
and Opsgenie Alert API v2 (`PagerDutyGateway`, `OpsgenieGateway`, `MultiChannelDispatcher`), API observability
(`GET /alerts/throttling/stats`, `POST /alerts/gateway/test`), operator CLI tooling (`throttle-stats`, `test-gateway`),
and Streamlit dashboard visibility.

- Phase 169 — Notification throttling, deduplication, and escalation engine:
  `AlertThrottleConfig`, `AlertNotificationThrottler`, `AlertEscalationPolicy`, `AlertEscalationEngine` in `alerting.py` (shipped). ✅
- Phase 170 — Outbound PagerDuty & Opsgenie gateways, multi-channel dispatcher, and 0.38.0 release:
  `PagerDutyGateway`, `OpsgenieGateway`, `MultiChannelDispatcher`, service & API integration, CLI commands, dashboard indicators, clean CI (shipped). ✅

## Previous milestone (0.37.0) — shipped (branch `phase/167-alert-rotation-and-retention`, PR #31)

## Previous milestone (0.36.0) — shipped (branch `phase/163-remote-write-and-correlation`, PR #27)

Push-Based Telemetry Exporter (InfluxDB Line Protocol & Prometheus Remote-Write) and Incident Root-Cause Alert Correlation Graph.
The 0.35.0 release introduced persistent disk spillover, dead-letter queuing (DLQ), and alert incident replay.
This milestone delivers push-based metric export (InfluxDB Line Protocol 2.0 and Prometheus remote-write HTTP adapter),
on-demand metric push endpoints and CLI tools (`POST /metrics/push`, `music-recommender push-metrics`), a directed
acyclic alert root-cause correlation engine (`AlertCorrelationGraph`) with causal chain extraction, and dashboard
sidebar root-cause visibility (`GET /alerts/correlation`, `POST /alerts/correlate`, `music-recommender alert-correlate`).

- Phase 163 — Push-based telemetry & InfluxDB Line Protocol:
  `format_influxdb_line_protocol`, `TelemetryPushConfig`, and `TelemetryPushAdapter` in `telemetry.py` (shipped). ✅
- Phase 164 — Alert root-cause correlation graph:
  `AlertCausalRule`, `AlertCorrelationGraph`, and incident report models in `alerting.py` (shipped). ✅
- Phase 165 — Service & API integration:
  `GET /metrics/influxdb`, `POST /metrics/push`, `GET /alerts/correlation`, and `POST /alerts/correlate` in `api/main.py` (shipped). ✅
- Phase 166 — CLI tooling, dashboard, and 0.36.0 release:
  CLI commands (`push-metrics`, `alert-correlate`), dashboard indicator, docs, version bump to 0.36.0, clean CI (shipped). ✅

## Previous milestone (0.35.0) — shipped (branch `phase/159-alert-dlq-and-replay`, PR #26)

Alert Dead-Letter Queue (DLQ), Persistent Spillover Storage, Incident Sequence Replay, and Operator Audit Tooling.
The 0.34.0 release provided the in-memory receiver endpoint `POST /alerts/webhook` and audit history `GET /alerts/history`.
This milestone hardens alerting against buffer overflow and forensic data loss by providing persistent JSONL disk spillover,
a dedicated dead-letter queue (DLQ) for unparseable or rejected alert notifications with audit metadata, a sequential alert
replay engine for postmortems and staging drills (`music-recommender replay-alerts`), and operator CLI DLQ inspection tooling
(`music-recommender alert-dlq`).

- Phase 159 — Dead-Letter Queue & Spillover Storage:
  `DeadLetterAlertRecord`, `AlertSpilloverStorage`, and eviction spillover in `AlertHistoryBuffer` (shipped). ✅
- Phase 160 — Alert Replay Engine & CLI:
  `AlertReplayEngine`, `replay-alerts` and `alert-dlq` commands in `cli.py` (shipped). ✅
- Phase 161 — API & Dashboard integration:
  DLQ endpoints (`GET /alerts/dlq`, `DELETE /alerts/dlq`, `POST /alerts/replay`) and dashboard DLQ warning badge (shipped). ✅
- Phase 162 — Integration tests, docs, and 0.35.0 release:
  Unit, API, and CLI tests, documentation, version bump to 0.35.0, clean CI (shipped). ✅


## Previous milestone (0.34.0) — shipped (branch `phase/154-alertmanager-webhook-receiver`, PR #22)

Alertmanager Webhook Ingestion, Alert History, and Operator Audit Tooling.
The 0.33.0 release connected Prometheus alerting rules to Alertmanager with multi-tier routing
and storm inhibition. This milestone closed the loop by providing the receiver endpoint
`POST /alerts/webhook` and history endpoint `GET /alerts/history` in FastAPI, an in-memory
ring-buffer history with audit logging, operator CLI tooling (`alert-history`), and dashboard
alert notification history visibility.

- Phase 154 — Webhook ingestion data structures:
  `ReceivedAlertEvent`, `parse_alert_payload`, and thread-safe `AlertHistoryBuffer` in `alerting.py` (shipped). ✅
- Phase 155 — FastAPI webhook & history endpoints:
  `POST /alerts/webhook` and `GET /alerts/history` in `api/main.py` (shipped). ✅
- Phase 156 — Service integration:
  Attach `alert_history` buffer to `RecommenderService` (shipped). ✅
- Phase 157 — Operator CLI & dashboard visibility:
  `alert-history` command in `cli.py` and recent alerts expander in `dashboard.py` (shipped). ✅
- Phase 158 — Integration tests, docs, and 0.34.0 release:
  API, CLI, and dashboard tests, documentation, version bump to 0.34.0, clean CI (shipped). ✅

## Previous milestone (0.33.0) — shipped (branch `phase/149-alertmanager-routing`, draft PR #21)

Alertmanager Multi-Tier Routing, Operator Alert CLI, and Dashboard Alert Monitoring.
The 0.30.0 release declared Prometheus alerting rules and basic webhook dispatch,
and 0.32.0 hardened daemon operational health. This milestone connects the alerting
architecture to Prometheus Alertmanager, adds inhibition rules to prevent alert storms,
supplies operator CLI tooling for alert inspection and synthetic verification, surfaces
real-time alert health in the Streamlit dashboard, and releases 0.33.0 with 100% green CI.

- Phase 149 — Alertmanager configuration generator & inhibition rules:
  `render_alertmanager_config` generates multi-tier routing (critical vs warning) and
  storm-prevention inhibition rules; shipped in `configs/alertmanager.yml`. ✅
  (`072e51b`, `cc5c0ca`, `d84e1af`, `a3424a6`, `eb6d604`)
- Phase 150 — Prometheus Alertmanager wiring & Docker Compose:
  Configure Alertmanager in `configs/prometheus.yml` and add `alertmanager` service in `compose.yaml`. ✅
  (`64684a8`, `b643cb3`)
- Phase 151 — Operator Alert CLI:
  Add `check-alerts` and `test-alert` commands to `src/music_recommender/cli.py`. ✅
  (`7d53c68`, `0efe238`)
- Phase 152 — Dashboard alert health monitoring:
  Sidebar alert badge and dedicated alert status section in `src/music_recommender/dashboard.py`. ✅
  (`216c421`, `4e74a3b`, `318ab9e`)
- Phase 153 — Comprehensive integration tests, docs, and 0.33.0 release:
  Alertmanager and CLI tests, README/CHANGELOG updates, version bump to 0.33.0, clean CI. ✅
  (`88da984`, `890843f`, `4068e0a`, `d3eaf58`, `c889581`)

## Previous milestone (0.32.0) — shipped (branch `phase/144-maintenance-hardening`, draft PR #20)

Maintenance daemon operational hardening. The 0.31.0 release exposed the
`BanditMaintenanceWorker` through CLI, API, and Docker Compose, but the compose
`maintenance` service healthcheck polls an HTTP endpoint that the
`maintenance-daemon` CLI never serves, so every container instance reports
unhealthy. This milestone makes the daemon self-monitoring and deployable:
a heartbeat file written by the daemon and validated by the compose health
check, maintenance worker visibility in the dashboard, and release packaging.

- Phase 144 — Daemon heartbeat: `maintenance-daemon --heartbeat-path` writes a
  JSON heartbeat (timestamp, running flag, worker metrics snapshot) every
  daemon cycle; compose healthcheck validates heartbeat freshness. ✅
  (`85b3622`, `3ed70e4`, tests `a9731cd`/`85b81fc`)
- Phase 145 — Dashboard visibility: the Cold-Start Bandit tab renders the
  maintenance worker status (running, cycles, sweeps, folded records, errors)
  when the service reports an active worker. ✅ (`1d11674`, `aa9fdb3`)
- Phase 146 — Compose hardening: `maintenance` service healthcheck switches to
  the heartbeat freshness probe (/tmp heartbeat tmpfs) so the container reports
  healthy only while the daemon loop is alive. ✅ (`3477085`)
- Phase 147 — Tests and docs: heartbeat unit tests, dashboard render tests,
  compose YAML validation, README/CHANGELOG updates. ✅ (`a9731cd`,
  `85b81fc`, `aa9fdb3`, `c2b6f6d`, `676a30e`)
- Phase 148 — Release 0.32.0: version bump, lockfile refresh, full CI-parity
  suite, remote CI green (run 39847823632: Test/lint/build + container both
  success). ✅ (`5d4c8c7`, `08f4a95`)

## Previous milestone (0.31.0) — shipped

Scheduled Online Bandit Fold. The 0.24.0 idempotent sweep, 0.30.0
observability stack, and existing `BanditMaintenanceWorker` in `bandit.py`
make it safe and measurable to automate the folding of live bandit feedback.
This milestone adds CLI control, API endpoints, and Docker Compose integration
for the maintenance worker to expose operational visibility and control.

- Phase 139 — CLI control: `maintenance-daemon` command to start the worker,
  `maintenance-status` to inspect worker state, and `trigger-fold` for
  ad-hoc manual folds. ✅
- Phase 140 — API endpoints: `/maintenance/status` to return worker metrics,
  `POST /maintenance/trigger` to invoke an immediate sweep. ✅
- Phase 141 — Docker Compose integration: optional `maintenance` service in
  `compose.yaml` with health check, using the existing `BanditMaintenanceWorker`. ✅
- Phase 142 — Tests and docs: unit tests for CLI commands, API tests for
  maintenance endpoints, README and CHANGELOG updates. ✅
- Phase 143 — Release 0.31.0: version bump, docs, CHANGELOG, full CI verification. ✅

## Previous milestone (0.30.0) — shipped

Production Telemetry Exporters, Prometheus Metrics Scraping, and Alerting Rules.
Production observability pipelines require standard metric export formats for scraping by Prometheus or OpenTelemetry collectors and actionable threshold alerts:
1. Standard Prometheus metrics endpoint (`/metrics`) exposing real-time queue depth, sweep durations, error rates, and drift violations.
2. Alerting threshold specifications and webhook dispatch for degraded health, high queue utilization, and drift breaches.
3. Operator CLI exporter command (`music-recommender export-metrics`).
4. Grafana / Prometheus dashboard templates and documentation.

- Phase 135 — Prometheus metrics exporter endpoint & OpenTelemetry collectors:
  Standard Prometheus text exposition endpoint (`/metrics`), pure-Python metric generator, and OpenTelemetry collector configs. ✓
  - Objective: Build a production-grade Prometheus text format (version 0.0.4) metrics exporter in `src/music_recommender/telemetry.py` without third-party runtime dependencies, expose a standard `GET /metrics` endpoint in FastAPI (`api/main.py`), implement `export_prometheus_metrics()` on `RecommenderService`, track API request counts and latency distributions, and provide ready-to-use Prometheus scrape and OpenTelemetry Collector configuration templates in `configs/`.
  - Acceptance Criteria:
    - AC-1: Pure-Python Prometheus 0.0.4 exposition format metric formatter in `telemetry.py` supporting `GAUGE`, `COUNTER`, and `HISTOGRAM`/`SUMMARY` metric families with strict label escaping and comment formatting. ✓
    - AC-2: Exposes system info, service liveness, artifact inventory statistics, and cold-start bandit arm weights/champion metadata as standard Prometheus gauges. ✓
    - AC-3: Exposes streaming feedback queue telemetry (depth, capacity, utilization ratio, enqueued, flushed, dropped, flush errors) and maintenance worker daemon telemetry (status, cycles, sweeps, folded records, sweep latencies, drift evaluations/violations, rollbacks). ✓
    - AC-4: `RecommenderService.export_prometheus_metrics()` provides programmatic text export with optional custom labels and timestamp inclusion. ✓
    - AC-5: FastAPI application exposes `GET /metrics` with HTTP 200 and Content-Type `text/plain; version=0.0.4; charset=utf-8`. ✓
    - AC-6: HTTP request instrumentation middleware tracks endpoint hit counts and request duration percentiles in Prometheus metric families. ✓
    - AC-7: Production-ready collector configuration templates provided in `configs/prometheus.yml` and `configs/otel-collector-config.yaml`. ✓
    - AC-8: Comprehensive test suite across `tests/test_telemetry.py`, `tests/test_api.py`, and `tests/test_service.py` with 0 regressions across the entire repository. ✓
  - Implementation Tasks:
    - Task 1: Update `PLAN.md` with Phase 135 roadmap and create `docs/PROGRESS.md`. ✓
    - Task 2: Implement core Prometheus exposition data structures and formatting utilities in `src/music_recommender/telemetry.py`. ✓
    - Task 3: Implement streaming queue, maintenance worker, and artifact metric extractors in `src/music_recommender/telemetry.py`. ✓
    - Task 4: Implement thread-safe request telemetry tracker in `src/music_recommender/telemetry.py`. ✓
    - Task 5: Integrate `export_prometheus_metrics()` and request recording into `RecommenderService` in `src/music_recommender/service.py`. ✓
    - Task 6: Expose `GET /metrics` endpoint and request tracking middleware in `api/main.py`. ✓
    - Task 7: Provide standard scrape and collector templates in `configs/prometheus.yml` and `configs/otel-collector-config.yaml`. ✓
    - Task 8: Implement unit tests in `tests/test_telemetry.py`. ✓
    - Task 9: Implement service integration tests for metrics export in `tests/test_service.py`. ✓
    - Task 10: Implement API integration tests for `GET /metrics` in `tests/test_api.py`. ✓
    - Task 11: Implement configuration validation tests for Prometheus and OpenTelemetry configs in `tests/test_telemetry.py`. ✓
    - Task 12: Run full test suite, lint, and typecheck verifications. ✓
    - Task 13: Update `README.md` documenting `/metrics` and OpenTelemetry collector setup. ✓
    - Task 14: Finalize progress records, push commits, and update draft PR. ✓
- Phase 136 — Alerting rule definitions & automated notification dispatch:
  Threshold rules over Prometheus metric families, pending/firing/resolved evaluator, webhook notifications, and generated Prometheus rules. ✓
  - Objective: Add a pure-Python alerting layer (`src/music_recommender/alerting.py`) that declares threshold rules over the Phase 135 metric families, evaluates them with pending→firing→resolved state, dispatches transition notifications to a webhook, exposes the state via `GET /alerts`, and ships a matching Prometheus rule file generated from the same rule definitions.
  - Scope: `AlertRule` / default rule set (service down, degraded/unhealthy streaming health, high queue utilization, dropped records, flush errors, maintenance worker stopped, maintenance errors, drift violations, rollbacks); `AlertEvaluator` with `for_evaluations` debounce; `WebhookDispatcher` (stdlib `urllib`, retries, injectable sender, failures never raise into serving); `RecommenderService.evaluate_alerts()` + `MUSIC_RECOMMENDER_ALERT_WEBHOOK_URL`; `GET /alerts`; `configs/alert-rules.yml` + `rule_files` in `configs/prometheus.yml`; README/CHANGELOG docs.
  - Acceptance Criteria (each verified by tests in `tests/test_alerting.py`, `tests/test_service.py`, `tests/test_api.py`):
    - AC-1: Rule model validates names, comparators, thresholds, and severities; invalid rules raise `ValueError`. ✓
    - AC-2: Default rules cover every condition listed in Scope and reference only metric names emitted by `telemetry.py`. ✓
    - AC-3: Evaluator transitions inactive→pending→firing after `for_evaluations` consecutive breaches and firing→resolved on recovery; missing metrics never fire. ✓
    - AC-4: Webhook dispatcher POSTs a JSON payload per transition, retries on failure, and swallows/logs final failures. ✓
    - AC-5: `RecommenderService.evaluate_alerts()` evaluates live metrics and dispatches to the configured webhook (constructor arg or env var). ✓
    - AC-6: `GET /alerts` returns HTTP 200 with rule states (also when the service is not loaded, reporting the `ServiceDown` alert). ✓
    - AC-7: `configs/alert-rules.yml` is valid YAML, referenced from `configs/prometheus.yml`, and byte-identical to the output of the generator from the default rules. ✓
    - AC-8: Full suite, ruff, and mypy show 0 regressions. ✓
  - Validation plan: focused pytest per module; end-to-end run of a real FastAPI TestClient against a stubbed webhook receiver; full `pytest`, `ruff check`, `mypy`.
  - Exclusions: CLI `export-metrics` (Phase 137), dashboards/release (Phase 138), Alertmanager routing config (out of scope; Prometheus rules only).
  - Implementation Tasks:
    - Task 1: Roadmap entry and progress record. ✓
    - Task 2: Rule model, validation, and default rules. ✓
    - Task 3: Evaluator with state machine. ✓
    - Task 4: Webhook dispatcher. ✓
    - Task 5: Prometheus rule-file generator and `configs/alert-rules.yml`. ✓
    - Task 6: Service integration. ✓
    - Task 7: `GET /alerts` endpoint. ✓
    - Task 8: Docs, final verification, PR. ✓
- Phase 137 — CLI & Service metrics export tooling:
  Operator CLI tooling (`music-recommender export-metrics`) and service JSON serialization. ✓
  - Objective: Deliver operator CLI tooling (`music-recommender export-metrics`) to export system and service metrics in Prometheus text exposition (0.0.4) format or structured JSON directly from the terminal or scripts, supporting stdout and file output destinations, custom labels, timestamp suppression/inclusion, and graceful uninitialized/offline handling.
  - Scope:
    - CLI command `export-metrics` in `src/music_recommender/cli.py` with options: `--output / -o`, `--format` (`prometheus` | `json`), `--label / -l` (multi-value `key=value`), and `--include-timestamps`.
    - Custom label parser helper `_parse_label_option` in `cli.py` with validation against Prometheus label identifier conventions.
    - JSON export serializer for metric families in `src/music_recommender/telemetry.py`.
    - Graceful fallback: when model artifacts are not found or corrupted, export baseline service metrics (`music_recommender_up 0` and runtime/version info) rather than crashing or terminating with unhandled stack trace.
    - Integration into `RecommenderService.export_metrics_json()`.
    - Unit tests in `tests/test_cli.py` and `tests/test_telemetry.py`.
    - CLI documentation updates in `README.md` and changelog entry in `CHANGELOG.md`.
  - Acceptance Criteria (each verified by tests in `tests/test_cli.py` and `tests/test_telemetry.py`):
    - AC-1: `music-recommender export-metrics` outputs valid Prometheus exposition text (0.0.4) to stdout by default with exit code 0. ✓
    - AC-2: `music-recommender export-metrics --format json` outputs valid structured JSON representation of metric families to stdout with exit code 0. ✓
    - AC-3: `--output / -o <path>` writes metrics to the specified file path, creates parent directories if necessary, and reports success. ✓
    - AC-4: `--label / -l <key=value>` parses and attaches custom labels to exported metric families, rejecting invalid label key identifiers with a clean exit code 1 error. ✓
    - AC-5: `--include-timestamps` controls timestamp inclusion on metric samples. ✓
    - AC-6: When model artifacts are missing or uninitialized, `export-metrics` succeeds with exit code 0, outputting offline/down metrics (`music_recommender_up 0`). ✓
    - AC-7: Full test suite, ruff linting, and mypy typechecking pass with 0 regressions. ✓
  - Validation plan: focused pytest tests in `tests/test_cli.py` and `tests/test_telemetry.py`; end-to-end CLI execution with `--output`, `--format json`, and custom labels; full `pytest`, `ruff check`, `mypy`.
  - Exclusions: Grafana dashboard templates and 0.30.0 release packaging (deferred to Phase 138).
  - Implementation Tasks:
    - Task 1: Update `PLAN.md` with Phase 137 roadmap and create `docs/PROGRESS.md`. ✓
    - Task 2: Implement JSON metric serialization in `src/music_recommender/telemetry.py`. ✓
    - Task 3: Implement custom label option parser `_parse_label_option` in `src/music_recommender/cli.py`. ✓
    - Task 4: Implement `export-metrics` command in `src/music_recommender/cli.py`. ✓
    - Task 5: Add comprehensive CLI tests in `tests/test_cli.py`. ✓
    - Task 6: Add telemetry tests for JSON metric serialization in `tests/test_telemetry.py`. ✓
    - Task 7: Update `README.md` and `CHANGELOG.md`. ✓
    - Task 8: Run full validation suite (lint, typecheck, tests) and finalize PR. ✓
- Phase 138 — Integration testing, dashboard templates, and 0.30.0 release:
  Production Grafana dashboard templates, telemetry validator, end-to-end observability integration test suite, and 0.30.0 release. ✓
  - Objective: Complete Milestone 0.30.0 by repairing broken CI formatting across all modules, delivering production-grade Grafana dashboard provisioning and templates visualizing all Prometheus telemetry, building a validator tool and end-to-end integration tests for telemetry and alerting pipelines, updating release documentation, and releasing 0.30.0 with 100% green CI.
  - Scope:
    - Codebase ruff format compliance across 13 source and test files to restore clean CI.
    - Grafana dashboard definition `configs/grafana/dashboards/music-recommender-overview.json` covering service health, streaming queue, maintenance worker, HTTP requests, bandit arm weights, artifact inventory, and alerts.
    - Grafana provisioning configurations `dashboards.yaml` and `datasources.yaml`.
    - Observability service definitions in `compose.yaml`.
    - Dashboard metric validator helper `validate_dashboard_metrics` in `src/music_recommender/telemetry.py` and CLI command `validate-dashboard` in `src/music_recommender/cli.py`.
    - End-to-end integration test suite `tests/test_observability_integration.py`.
    - Bump version to `0.30.0` in `pyproject.toml` and update `README.md`, `CHANGELOG.md`, `PLAN.md`, and `docs/PROGRESS.md`.
  - Acceptance Criteria:
    - AC-1: All 13 repository source and test files pass `uv run ruff format --check .` with zero formatting differences. ✓
    - AC-2: Production Grafana dashboard template `configs/grafana/dashboards/music-recommender-overview.json` is valid JSON and covers all 7 telemetry subsystems. ✓
    - AC-3: Grafana provisioning configurations are valid YAML and correctly configured for Prometheus integration. ✓
    - AC-4: `compose.yaml` defines optional observability services (`prometheus` and `grafana`) and passes `docker compose config --quiet`. ✓
    - AC-5: Dashboard validator (`validate_dashboard_metrics` and `music-recommender validate-dashboard` CLI command) verifies metric references against known metric families. ✓
    - AC-6: Integration test suite `tests/test_observability_integration.py` passes 100%. ✓
    - AC-7: Version bumped to `0.30.0` in `pyproject.toml`, distribution builds cleanly (`uv build`), and docs are updated. ✓
    - AC-8: All local CI-parity checks and remote CI workflow runs pass 100% green. ✓
  - Validation plan: `ruff format --check .`, `ruff check .`, `mypy`, `pytest tests/test_observability_integration.py`, full `pytest`, `docker compose config --quiet`, `uv build`.
  - Implementation Tasks:
    - Task 1: Update `docs/ROADMAP.md` and `PLAN.md`. ✓
    - Task 2: Format existing source files (`bandit.py`, `cli.py`, `dashboard.py`, `service.py`, `telemetry.py`). ✓
    - Task 3: Format existing test files (`test_api.py`, `test_bandit.py`, `test_bandit_snapshots.py`, `test_cli.py`, `test_config.py`, `test_dashboard.py`, `test_service.py`, `test_telemetry.py`). ✓
    - Task 4: Verify formatting and CI parity locally (`ruff format --check .`, `ruff check .`). ✓
    - Task 5: Create Grafana dashboard template `configs/grafana/dashboards/music-recommender-overview.json`. ✓
    - Task 6: Create Grafana provisioning configurations `dashboards.yaml` and `datasources.yaml`. ✓
    - Task 7: Update `compose.yaml` with Prometheus and Grafana observability services and verify with `docker compose config --quiet`. ✓
    - Task 8: Implement dashboard metric validator helper in `src/music_recommender/telemetry.py`. ✓
    - Task 9: Implement `validate-dashboard` CLI command in `src/music_recommender/cli.py`. ✓
    - Task 10: Implement unit tests for dashboard validation in `tests/test_telemetry.py` and `tests/test_cli.py`. ✓
    - Task 11: Implement end-to-end observability integration test suite `tests/test_observability_integration.py`. ✓
    - Task 12: Bump package version to `0.30.0` in `pyproject.toml` and test `uv build`. ✓
    - Task 13: Update `README.md` and `CHANGELOG.md` with 0.30.0 observability guides and release notes. ✓
    - Task 14: Update `docs/PROGRESS.md` and `PLAN.md` marking Phase 138 and Milestone 0.30.0 complete. ✓
    - Task 15: Run full CI parity suite locally, push micro-commits, monitor remote GitHub Actions run to green, and open draft PR.


## Previous milestone (0.29.0) — shipped

Real-Time Streaming Feedback Ingestion and Asynchronous Policy Maintenance Worker.
High-throughput production serving benefits from decoupling feedback journaling and policy update sweeps from synchronous request-response threads:
1. Buffered in-memory feedback queue with non-blocking async flush worker to disk/stream.
2. Background daemon maintenance thread within `RecommenderService` for automatic periodic sweeping and snapshot rotation without external CLI dependencies.
3. Sliding-window drift alerts and automatic rollback to champion snapshots when policy divergence exceeds safety thresholds.
4. Health & observability endpoints exposing real-time queue depth, sweep latency, and OPE confidence intervals.

- Phase 130 — Streaming feedback ingestion queue & worker:
  `StreamingFeedbackQueue` with non-blocking enqueue, batch worker, and backpressure handling. ✓
  - Objective: Decouple feedback collection from request-response serving latency by buffering feedback records in a thread-safe, bounded memory queue and asynchronously flushing them in atomic batches to disk.
  - Acceptance Criteria:
    - AC-1: `append_bandit_feedback_batch` atomically persists batches of validated feedback records to the feedback journal. ✓
    - AC-2: `StreamingFeedbackQueue` provides thread-safe non-blocking ingestion with bounded memory (`max_queue_size`). ✓
    - AC-3: Backpressure strategies (`drop_oldest`, `reject`, `block`) prevent runaway memory usage under burst load. ✓
    - AC-4: Background worker flushes on batch size threshold or elapsed flush interval, handling I/O errors gracefully. ✓
    - AC-5: Manual `flush()` and `close()` ensure zero record loss on planned shutdown or service teardown. ✓
    - AC-6: `RecommenderService` supports optional `feedback_queue` to route cold-start bandit feedback non-blockingly, reporting queue metrics in `bandit_status()` and `metadata()`. ✓
    - AC-7: Comprehensive test suite for queue concurrency, backpressure, batch writing, and service integration. ✓
  - Implementation Tasks:
    - Task 1: Atomic batch journal append helper (`append_bandit_feedback_batch`) in `bandit.py`. ✓
    - Task 2: Core `StreamingFeedbackQueue` class with worker daemon and backpressure policies in `bandit.py`. ✓
    - Task 3: Unit tests for `append_bandit_feedback_batch` and `StreamingFeedbackQueue` in `tests/test_bandit.py`. ✓
    - Task 4: Service integration in `RecommenderService` (`service.py`) and status exposure. ✓
    - Task 5: Integration tests in `tests/test_service.py`. ✓
    - Task 6: Documentation updates in `README.md` and `PLAN.md`. ✓
- Phase 131 — Service async maintenance daemon:
  Integrated background maintenance thread in `RecommenderService` with graceful shutdown. ✓
  - Objective: Automate background bandit state maintenance and policy hot-reloading within `RecommenderService` using an asynchronous daemon worker that periodically sweeps feedback without blocking serving threads, coordinates with `StreamingFeedbackQueue`, supports snapshot rotation, and ensures clean lifecycle teardown.
  - Acceptance Criteria:
    - AC-1: `BanditMaintenanceWorker` provides a dedicated background daemon thread executing periodic sweeps on configurable intervals (`interval_seconds`) when pending feedback reaches `min_pending_records`. ✓
    - AC-2: Worker coordinates with `StreamingFeedbackQueue` by flushing buffered in-memory feedback prior to checking pending feedback counts. ✓
    - AC-3: Snapshot rotation support (`snapshot_on_sweep`) automatically creates state snapshots upon successful folding and prunes historical snapshots according to retention limits. ✓
    - AC-4: Policy hot-reloading (`auto_update_policy`) derives fresh cold-start policy weights and dynamically refreshes `RecommenderService.cold_start_policy` in-memory. ✓
    - AC-5: Thread synchronization locks prevent race conditions between background sweeps, explicit service operations, and request-serving paths. ✓
    - AC-6: Maintenance telemetry and health metrics (`cycles_count`, `sweeps_count`, `records_folded_count`, `last_sweep_at`, `last_sweep_duration_seconds`, `last_error`) are exposed in `BanditMaintenanceWorker.get_metrics()`, `service.maintenance_status()`, and `service.bandit_status()`. ✓
    - AC-7: Clean lifecycle management (`start`, `stop`, `trigger_sweep`, `close`) integrated into `RecommenderService.close()`, service context manager, and FastAPI `lifespan`. ✓
    - AC-8: Environment variable and constructor configuration support across `service.py` and `config.py`. ✓
    - AC-9: Comprehensive unit and integration test coverage for worker loops, flushing, hot-reloading, snapshot rotation, and teardown. ✓
  - Implementation Tasks:
    - Task 1: Add configuration constants and environment variables in `config.py`. ✓
    - Task 2: Implement `MaintenanceWorkerMetrics` and `BanditMaintenanceWorker` in `bandit.py`. ✓
    - Task 3: Unit tests for `BanditMaintenanceWorker` in `tests/test_bandit.py`. ✓
    - Task 4: Integrate maintenance daemon into `RecommenderService` in `service.py`. ✓
    - Task 5: Integrate service teardown in `api/main.py` lifespan. ✓
    - Task 6: Integration tests in `tests/test_service.py` and `tests/test_api.py`. ✓
    - Task 7: Documentation in `README.md` and mark Phase 131 complete in `PLAN.md`. ✓
- Phase 132 — Automated drift guardrails & rollback:
  `evaluate_drift_safety` and automatic fallback/restore to known good snapshot. ✓
  - Objective: Protect live production serving from model degradation, extreme parameter drift, and unintended arm flipping by evaluating newly folded bandit states against baseline or champion snapshots using configurable drift guardrails (`evaluate_drift_safety`), and automatically triggering safe state rollback (`rollback_bandit_state`) when safety thresholds are breached.
  - Acceptance Criteria:
    - AC-1: Core drift safety evaluation (`evaluate_drift_safety`, `DriftSafetyThresholds`, `DriftSafetyResult`) validates candidate states or drift summaries against thresholds for maximum $L_2$ drift, minimum cosine similarity, maximum mean reward drop, and dominant arm flipping. ✓
    - AC-2: Champion snapshot management (`tag_champion_snapshot`, `get_champion_snapshot`) enables identifying and pinning verified production champion models. ✓
    - AC-3: State rollback helper (`rollback_bandit_state`) atomically restores active bandit state from a designated snapshot or the latest champion snapshot, returning structured rollback metadata. ✓
    - AC-4: `BanditMaintenanceWorker` integrates automated drift safety evaluation on every feedback sweep, recording drift metrics and automatically rolling back to champion snapshot when `auto_rollback_on_drift` is enabled. ✓
    - AC-5: Configuration constants and environment variables in `config.py` support configuring drift guardrails and thresholds. ✓
    - AC-6: `RecommenderService` exposes drift safety evaluation, rollback, and champion tagging methods, dynamically refreshes active serving policy upon rollback, and exposes drift telemetry in status and metadata. ✓
    - AC-7: CLI commands (`bandit-drift --check-safety`, `bandit-rollback`, `bandit-snapshot --tag-champion`, `bandit-sweep --enable-guardrails`) provide comprehensive operator controls. ✓
    - AC-8: REST API endpoints (`POST /bandit/drift/safety`, `POST /bandit/rollback`, `POST /bandit/snapshots/champion`, `GET /bandit/status`) expose drift guardrails and rollback capabilities to remote clients. ✓
    - AC-9: Comprehensive unit, service, CLI, and API test coverage validating safety breaches, clean passes, worker auto-rollback, service hot-reloading, and error paths. ✓
    - AC-10: Complete user and operator documentation in `README.md`. ✓
  - Implementation Tasks:
    - Task 1: Add configuration constants and environment variables in `config.py`. ✓
    - Task 2: Implement core drift safety evaluation and champion rollback helpers (`DriftSafetyThresholds`, `DriftSafetyResult`, `evaluate_drift_safety`, `tag_champion_snapshot`, `get_champion_snapshot`, `rollback_bandit_state`) in `bandit.py` with unit tests. ✓
    - Task 3: Integrate drift safety evaluation and automated rollback into `BanditMaintenanceWorker` in `bandit.py` with unit tests. ✓
    - Task 4: Integrate drift safety evaluation, state rollback, and champion management into `RecommenderService` in `service.py` with integration tests. ✓
    - Task 5: Integrate CLI commands and flags (`bandit-rollback`, `bandit-drift --check-safety`, `bandit-snapshot --tag-champion`, `bandit-sweep --enable-guardrails`) in `cli.py` with CLI tests. ✓
    - Task 6: Expose REST API endpoints (`POST /bandit/drift/safety`, `POST /bandit/rollback`, `POST /bandit/snapshots/champion`) in `api/main.py` with API tests. ✓
    - Task 7: Update `README.md` documentation and mark Phase 132 complete in `PLAN.md`. ✓
- Phase 133 — Observability tooling & CLI/API instrumentation:
  Metrics for queue depth, sweep timing, and streaming health endpoints. ✓
  - Objective: Provide production-grade observability and telemetry instrumentation across streaming feedback ingestion, background maintenance daemon sweeps, drift safety guardrails, and off-policy evaluation (OPE). Expose real-time queue depth and saturation, granular sweep latency profiling (min, max, avg), automated streaming health checks (healthy, degraded, unhealthy), operator CLI tooling (bandit-observability), and REST API health and diagnostics endpoints (GET /health/streaming, GET /bandit/observability).
  - Acceptance Criteria:
    - AC-1: Enhanced `StreamingQueueMetrics` tracks queue capacity (`max_queue_size`), saturation percentage (`utilization_pct`), backpressure policy, and batch flush count. ✓
    - AC-2: Enhanced `MaintenanceWorkerMetrics` tracks total sweep duration, minimum sweep duration, maximum sweep duration, and average sweep duration across all executed sweeps. ✓
    - AC-3: `compute_off_policy_evaluation` computes and includes 95% confidence intervals (`ci_95`) for IPS, Direct Method (DM), and Doubly Robust (DR) policy value estimators. ✓
    - AC-4: `RecommenderService.streaming_health()` assesses real-time health (`healthy`, `degraded`, `unhealthy`) across queue buffering, worker daemon liveness, error rates, and drift violations, with actionable diagnostic warnings. ✓
    - AC-5: `RecommenderService.bandit_observability()` aggregates streaming queue metrics, worker sweep timing statistics, guardrail telemetry, snapshot inventory, and optional OPE confidence intervals. ✓
    - AC-6: CLI command `bandit-observability` reports formatted visual diagnostics tables and JSON output (`--json`) for streaming queue, worker sweep timings, guardrails, and health warnings. ✓
    - AC-7: CLI command `bandit-status` supports a `--json` export option for monitoring pipelines. ✓
    - AC-8: REST API endpoint `GET /health/streaming` returns streaming and maintenance health (returning HTTP 200 for healthy/degraded, HTTP 503 for unhealthy); root `GET /health` reports high-level streaming status. ✓
    - AC-9: REST API endpoint `GET /bandit/observability` exposes end-to-end diagnostics metrics with optional OPE calculation (`?include_ope=true`). ✓
    - AC-10: Comprehensive test coverage for all metrics models, sweep timing profiling, health grading, CLI commands, and API endpoints without regressions. ✓
    - AC-11: Complete operator and user documentation in `README.md`. ✓
  - Implementation Tasks:
    - Task 1: Update `PLAN.md` with detailed Phase 133 objective, acceptance criteria, and task breakdown. ✓
    - Task 2: Enhance metrics models (`StreamingQueueMetrics`, `MaintenanceWorkerMetrics`), sweep timing profiling in `BanditMaintenanceWorker`, and 95% confidence intervals in `compute_off_policy_evaluation` in `bandit.py` with unit tests. ✓
    - Task 3: Implement `streaming_health()` and `bandit_observability()` in `RecommenderService` in `service.py` with integration tests. ✓
    - Task 4: Implement `bandit-observability` CLI command and `--json` flag on `bandit-status` in `cli.py` with CLI tests. ✓
    - Task 5: Expose `GET /health/streaming` and `GET /bandit/observability` in `api/main.py`, updating `GET /health` with streaming status, with API tests. ✓
    - Task 6: Document observability tooling, health endpoints, and CLI commands in `README.md` and mark Phase 133 complete in `PLAN.md`. ✓
- Phase 134 — Dashboard, testing, and 0.29.0 release:
  Streaming queue controls, maintenance telemetry, drift guardrails & rollback, observability cards, OPE confidence intervals, and 0.29.0 release. ✓
  - Objective: Complete the 0.29.0 release milestone by exposing real-time streaming feedback queue metrics, asynchronous maintenance daemon telemetry, drift safety guardrails, champion snapshot management, automated rollback, and streaming health diagnostics directly in the Streamlit operator dashboard (`Cold-Start Bandit` tab), displaying 95% confidence intervals in OPE results, backing all additions with unit and integration tests, verifying the full test suite and quality gates, bumping the project version to 0.29.0, updating the documentation (`CHANGELOG.md`, `README.md`, `PLAN.md`), and delivering the release.
  - Acceptance Criteria:
    - AC-1: Dashboard Cold-Start Bandit tab displays streaming feedback queue metrics (queue depth, capacity, utilization %, backpressure strategy, flush stats) and provides an interactive "Flush Feedback Queue" button that invokes `service.flush_feedback()`. ✓
    - AC-2: Dashboard displays maintenance daemon worker status, sweep cycle count, records folded, and sweep latency profiling (min, max, avg, total, last) with an interactive "Trigger Maintenance Sweep" button invoking `service.trigger_maintenance_sweep()`. ✓
    - AC-3: Dashboard displays champion snapshot metadata, provides a "Tag as Champion" button invoking `service.tag_champion_snapshot()`, and provides a state rollback control invoking `service.rollback_bandit_state()` with serving policy refresh. ✓
    - AC-4: Dashboard provides an interactive "Verify Drift Safety" button invoking `service.evaluate_bandit_drift_safety()`, displaying a pass/breach badge, threshold comparison metrics, and violation reasons. ✓
    - AC-5: Dashboard displays a real-time streaming health card (Healthy / Degraded / Unhealthy) from `service.streaming_health()` with active warning alerts when issues are detected. ✓
    - AC-6: Dashboard OPE results table renders 95% confidence intervals (`ci_95`) for IPS, Direct Method, and Doubly Robust estimators. ✓
    - AC-7: Comprehensive test suite in `tests/test_dashboard.py` validates all new UI components, buttons, error handling, and states with 0 regressions across the entire test suite. ✓
    - AC-8: Release packaging and documentation complete: `pyproject.toml` bumped to 0.29.0, `CHANGELOG.md` updated with comprehensive 0.29.0 entry, `README.md` updated, and `PLAN.md` updated. ✓
  - Implementation Tasks:
    - Task 1: Update `PLAN.md` and create `docs/PROGRESS.md` with Phase 134 roadmap, acceptance criteria, and decision log. ✓
    - Task 2: Implement streaming queue metrics and interactive flush feedback controls in `src/music_recommender/dashboard.py`. ✓
    - Task 3: Implement maintenance daemon status, sweep latency profiling, and manual sweep trigger controls in `src/music_recommender/dashboard.py`. ✓
    - Task 4: Implement champion snapshot display, tagging, and state rollback controls in `src/music_recommender/dashboard.py`. ✓
    - Task 5: Implement drift safety guardrails verification and threshold diagnostics in `src/music_recommender/dashboard.py`. ✓
    - Task 6: Implement streaming health status card and observability diagnostics in `src/music_recommender/dashboard.py`. ✓
    - Task 7: Update OPE results table in `src/music_recommender/dashboard.py` to display 95% confidence intervals. ✓
    - Task 8: Update `FakeDashboardService` in `tests/test_dashboard.py` with mock support for all new service methods and properties. ✓
    - Task 9: Add tests for streaming queue controls and flush feedback in `tests/test_dashboard.py`. ✓
    - Task 10: Add tests for maintenance daemon telemetry and sweep trigger in `tests/test_dashboard.py`. ✓
    - Task 11: Add tests for champion tagging and state rollback in `tests/test_dashboard.py`. ✓
    - Task 12: Add tests for drift safety evaluation (pass and breach) in `tests/test_dashboard.py`. ✓
    - Task 13: Add tests for streaming health card and observability diagnostics in `tests/test_dashboard.py`. ✓
    - Task 14: Add tests for OPE 95% confidence intervals display in `tests/test_dashboard.py`. ✓
    - Task 15: Run full verification suite (lint, typecheck, tests, coverage) and ensure all pass. ✓
    - Task 16: Bump version to 0.29.0 in `pyproject.toml`. ✓
    - Task 17: Update `CHANGELOG.md` with 0.29.0 release notes covering Phases 130-134. ✓
    - Task 18: Update `README.md` with dashboard and streaming architecture documentation. ✓
    - Task 19: Finalize `PLAN.md` and `docs/PROGRESS.md`, marking Phase 134 and Milestone 0.29.0 complete. ✓
    - Task 20: Push phase branch and open draft pull request. ✓

## Previous milestone (0.28.0) — shipped

Contextual Bandit Off-Policy Evaluation (OPE), Epsilon-Greedy Exploration, and Multi-Policy Comparative Benchmarking.
Production cold-start recommendation requires evaluating and benchmarking bandit policies safely before live deployment. Previously, operators could only simulate one policy at a time in isolation, had no mechanism to evaluate candidate policies on historical logged feedback without live traffic risk, could only derive serving policies from offline simulation reports rather than production state snapshots, and lacked the classic epsilon-greedy contextual exploration baseline. This milestone delivered:
1. Epsilon-Greedy contextual bandit policy (`EpsilonGreedyContextualBandit`) with dynamic epsilon cooling schedule $\epsilon(t) = \epsilon_0 / (1 + \lambda t)$ and reproducible seeded exploration.
2. State-driven policy derivation with dynamic temperature annealing: `derive_cold_start_policy` accepts either simulation reports or persisted bandit states / snapshots, applying temperature annealing $\tau(t) = \max(\tau_{min}, \tau_0 / (1 + \lambda_{temp} t))$.
3. Off-Policy Evaluation (OPE) engine: Inverse Propensity Scoring (IPS), Self-Normalized IPS (SnIPS), Direct Method (DM), and Doubly Robust (DR) estimation with standard errors and effective sample sizes on logged feedback.
4. Multi-policy comparative simulation benchmarking: `compare_bandit_simulation_policies` runs candidate policies across identical cold-start holdout splits, reporting side-by-side rewards, regrets, win rates, and arm distributions.
5. End-to-end integration across Service, CLI (`simulate-bandit --compare-policies`, `bandit-eval-offline`, `bandit-policy --from-state`), FastAPI endpoints (`POST /bandit/evaluate/off-policy`, `POST /bandit/evaluate/compare`, `POST /bandit/policy/derive`), and Streamlit dashboard controls.

- Phase 124 — Epsilon-Greedy contextual bandit engine & dynamic temperature annealing:
  `EpsilonGreedyContextualBandit` extending `BaseContextualBandit`, state snapshot/restore support,
  and state/snapshot-driven policy derivation in `derive_cold_start_policy` with temperature annealing. ✓
- Phase 125 — Off-Policy Evaluation (OPE) & multi-policy benchmarking engine:
  `compute_off_policy_evaluation` (IPS, SnIPS, DM, DR), `compare_bandit_simulation_policies`,
  report serializers `write_bandit_comparison_report` and `write_ope_report`. ✓
- Phase 126 — Service integration:
  `RecommenderService.evaluate_bandit_off_policy`, `compare_bandit_policies`, and
  `derive_cold_start_policy_from_state`, with `bandit_status()` and `metadata()` exposure. ✓
- Phase 127 — CLI tooling for OPE and multi-policy comparison:
  `simulate-bandit --compare-policies`, `bandit-eval-offline`, and `bandit-policy --from-state`. ✓
- Phase 128 — API endpoints for OPE and policy derivation:
  `POST /bandit/evaluate/off-policy`, `POST /bandit/evaluate/compare`, and `POST /bandit/policy/derive`. ✓
- Phase 129 — Dashboard, testing, documentation, and 0.28.0 release:
  Cold-Start Bandit tab OPE and comparison views, full test suite pass (994 tests, 95.02% coverage), version bump to 0.28.0 in
  `pyproject.toml`, updated `README.md`, `CHANGELOG.md`, `PLAN.md`. ✓

## Previous milestone (0.27.0) — shipped

Bandit Exponential Reward Discounting and Thompson Sampling Arm Policies.
Over time, user tastes and song popularity shift, causing early cold-start
feedback to dominate ridge regression estimates without adapting to seasonal or
trend changes. In addition, LinUCB with fixed $\alpha$ can over-explore suboptimal
arms once estimates stabilize. This milestone introduces:
1. Exponential reward discounting / recency weighting: customizable decay factor
   $\gamma \in (0, 1]$ applied during feedback folding ($A \leftarrow \gamma A + x x^T$,
   $b \leftarrow \gamma b + r x$) so that recent impressions carry higher weight.
2. Thompson Sampling bandit policy: Bayesian posterior sampling for contextual
   bandit arm selection alongside LinUCB.
3. Exploration schedule / decay: dynamic $\alpha(t) = \alpha_0 / (1 + \lambda t)$
   cooling for stable production exploitation.
4. Comprehensive CLI, service, API, and dashboard policy controls.

- Phase 118 — Discounted fold engine & Thompson Sampling implementation:
  `ThompsonSamplingContextualBandit` alongside `LinUCBContextualBandit`,
  exponential recency discounting factor $\gamma \in (0, 1]$, dynamic alpha cooling schedule.
- Phase 119 — Service policy configuration and dynamic exploration scheduling:
  `bandit_policy_type`, `bandit_alpha_decay`, `bandit_gamma` in `RecommenderService`,
  recency-weighted feedback sweeps, and policy parameter exposure in `bandit_status()`.
- Phase 120 — CLI tooling for decay tuning and policy evaluation:
  `--policy-type`, `--alpha-decay`, and `--gamma` in `simulate-bandit`, `--gamma` in
  `bandit-update` and `bandit-sweep`, policy model display in `bandit-status`.
- Phase 121 — API endpoints and request-level policy selection:
  `policy_type`, `alpha_decay`, and `gamma` exposed in `GET /bandit/status`,
  `POST /bandit/update` payload accepts optional `gamma`.
- Phase 122 — Dashboard policy switching and recency-weighted reward visualization:
  Cold-Start Bandit tab displays policy model and dynamic alpha schedule with interactive
  `gamma` discount slider when folding.
- Phase 123 — Documentation, testing, and 0.27.0 release:
  Full test suite pass, version bump to 0.27.0 in `pyproject.toml`, updated `README.md`, `CHANGELOG.md`, `PLAN.md`.

## Previous milestone (0.26.0) — shipped

Automated online bandit sweeping, state snapshotting, and policy drift
tracking. Live serving appends feedback to the journal, but folding previously
required manual operator intervention via `bandit-update` or `POST /bandit/update`.
Furthermore, `bandit_state.json` was updated in place with no historical audit
trail, snapshot retention, or parameter drift tracking. This milestone delivers:
1. Automated online sweeping: configurable auto-sweep threshold in the service
   (`auto_sweep_threshold`) that folds pending feedback automatically during serving
   when pending count reaches the threshold, plus a daemon/worker CLI command
   (`bandit-sweep --loop --interval`).
2. Bandit state snapshotting: timestamped snapshots (`save_bandit_snapshot`,
   `list_bandit_snapshots`, `load_bandit_snapshot`, `restore_bandit_snapshot`,
   `prune_bandit_snapshots`) stored in `reports/bandit_snapshots/`.
3. Policy parameter drift tracking: `compute_bandit_drift` measuring ridge
   coefficient drift ($\Delta \theta$, $L_2$ norm, cosine similarity), selection
   growth, reward changes, and dominant arm shifts between any two states or snapshots.
4. End-to-end integration: CLI commands (`bandit-snapshot`, `bandit-drift`,
   `bandit-sweep`), API endpoints (`GET /bandit/snapshots`, `POST /bandit/snapshots`,
   `GET /bandit/drift`), and Streamlit dashboard controls on the Cold-Start Bandit tab.

- Phase 112 — Bandit state snapshotting & drift engine: `compute_arm_thetas`,
  `compute_bandit_drift`, `save_bandit_snapshot`, `list_bandit_snapshots`,
  `load_bandit_snapshot`, `restore_bandit_snapshot`, `prune_bandit_snapshots`
  in `bandit.py`.
- Phase 113 — Service auto-sweep & snapshot integration: `auto_sweep_threshold`
  in `RecommenderService`, automatic sweep execution in `recommend_user`,
  snapshot/drift methods, and metadata/status exposure.
- Phase 114 — CLI commands: `bandit-snapshot` (create/list/restore/prune),
  `bandit-drift` (formatted drift table), and `bandit-sweep` (interval loop or threshold).
- Phase 115 — API endpoints: `GET/POST /bandit/snapshots`, `GET /bandit/drift`,
  and auto-sweep threshold reporting in `/bandit/status`.
- Phase 116 — Dashboard: snapshot management and drift comparison view on the
  Cold-Start Bandit tab.
- Phase 117 — Docs and release: PLAN, README, CHANGELOG, version bump to 0.26.0.

## Previous milestone (0.25.0) — shipped

Configurable bandit context features. The cold-start bandit's context
feature set is a hard-coded tuple (`DEFAULT_CONTEXT_FEATURES`) threaded through
default arguments across simulation, serving, feedback recording, folding, and
observability. A team cannot choose or reorder the observation-window features
without editing source, unknown feature names fail with a raw `KeyError`, and
dimension mismatches surface only as scattered runtime checks that derive from
the default tuple. This milestone makes the active feature set a single
validated source of truth — explicit argument, environment variable, or
persisted JSON config — and derives every context dimension from it, so custom
feature sets work end to end and mismatches fail fast with actionable errors.

- Phase 102 — Feature registry: `CONTEXT_FEATURE_REGISTRY` maps feature names
  to value extractors; `resolve_context_features` validates a requested set
  (non-empty, known names, no duplicates) with a clear error listing the
  supported features.
- Phase 103 — Persisted config: `save_bandit_context_features` /
  `load_bandit_context_features` (default `reports/bandit_context_features.json`)
  plus a `MUSIC_RECOMMENDER_CONTEXT_FEATURES` environment override.
- Phase 104 — Registry-driven context building: `build_cold_start_context`
  resolves feature values through the registry (subsets and reordering
  supported) instead of a hard-coded dict lookup.
- Phase 105 — CLI simulation wiring: `simulate-bandit --context-features a,b,c`
  resolves the feature set and the report records it; validation rejects
  unknown names up front.
- Phase 106 — State/fold consistency: snapshots record `context_features`;
  `fold_bandit_state` and `sweep_bandit_journal` report dimension mismatches
  with an actionable message; `bandit-update --context-features` checks the
  state's recorded dimension.
- Phase 107 — Service integration: `RecommenderService` resolves the active
  features once, `recommend_user` validate/injects caller contexts against
  them, and `metadata()` / `bandit_status()` expose the feature set.
- Phase 108 — CLI observability: new `bandit-context` command to view/save the
  active set; `bandit-status` prints the resolved features.
- Phase 109 — API: `/bandit/status` includes the resolved features; optional
  `context_features` on `/bandit/update` validates against the state.
- Phase 110 — Dashboard: the Cold-Start Bandit tab shows the resolved feature
  set alongside the lifecycle.
- Phase 111 — Docs and release: PLAN, README, CHANGELOG, version bump to 0.25.0.

## Previous milestone (0.24.0) — shipped

Online bandit state lifecycle and observability. Live serves append to the
feedback journal but nothing folds those observations into the persisted
bandit state automatically: `bandit-update` re-folds the *entire* journal on
every run, so a repeated or scheduled invocation double-counts previously
folded records, and the bandit state / journal statistics are only visible in
raw JSON files. This milestone makes the online fold idempotent (safe to
schedule) and surfaces the bandit lifecycle in the service, API, CLI, and
dashboard.

- Phase 94 — Idempotent journal sweep: `sweep_bandit_journal` folds only the
  pending (not-yet-folded) records into a bandit state and records a fold
  watermark (`journal_fold_offset`, `journal_folded_at`) in the state config,
  so repeated sweeps are safe; a journal that shrank below the offset resets
  the watermark.
- Phase 95 — Status summary: `pending_feedback_count` and
  `summarize_bandit_lifecycle` build a readable snapshot (per-arm
  selections/rewards/mean reward, active policy weights, journal record and
  pending counts, last fold time) from the persisted files.
- Phase 96 — Service integration: `RecommenderService.bandit_status()` and
  `sweep_bandit_feedback()`; `metadata()` gains a top-level `bandit` state
  summary.
- Phase 97 — CLI: `bandit-status` command (read-only) and `bandit-update`
  folds the journal through the idempotent sweep.
- Phase 98 — API: `GET /bandit/status` and `POST /bandit/update` (the online
  sweep returning the updated status).
- Phase 99 — Dashboard: a "Cold-Start Bandit" tab renders the lifecycle status
  with a "fold pending feedback" action.
- Phase 100 — Tests: sweep idempotency/watermark/reset, status summary with and
  without files, and service/CLI/API/dashboard wiring. 858 tests.
- Phase 101 — Docs and release: PLAN, README (online sweep and
  observability), CHANGELOG, version bump to 0.24.0.

## Previous milestone (0.23.0) — shipped

Contextual, per-arm served bandit feedback. 0.22.0 records served feedback but
the context is always the neutral zero vector (the folded ridge update is a
no-op on `A`/`b` for live serves) and only the dominant policy arm receives
reward credit. This milestone makes live feedback genuinely train the
contextual prior and credit every arm of the policy.

- Phase 87 — Per-arm serve feedback records: `feedback_records_from_bandit_serve`
  returns one validated record per policy arm, each rewarded by the precision@k
  of the blended serve against that arm's own ranking; `feedback_from_bandit_serve`
  delegates to it (dominant-arm record, unchanged contract).
- Phase 88 — Serve-context validation: `validate_serve_context` enforces a
  finite, non-empty numeric vector of the default feature dimension so caller
  supplied contexts can be folded safely; wired into the serve-feedback path.
- Phase 89 — Service integration: `recommend_user` accepts an optional
  `context` and records the full per-arm feedback batch when `record_feedback`
  is set, echoing the dominant arm plus the list of credited arms.
- Phase 90 — CLI wiring: `recommend-user --context "a,b,c"` forwards a real
  observation window (rejected without `--record-feedback`).
- Phase 91 — API wiring: `GET /recommend/user/{user_id}?context=a,b,c` forwards
  the observation context.
- Phase 92 — Tests: per-arm record attribution/determinism, context validation,
  service/CLI/API wiring and error paths.
- Phase 93 — Docs and release: PLAN, README (contextual feedback), CHANGELOG,
  version bump to 0.23.0.

## Previous milestone (0.22.0) — shipped

Online serve-feedback loop. `recommend-user` (unknown-user branch) records the
served feedback — the neutral cold-start context, the dominant arm of the
active policy, and an engagement reward computed from the blended serving
response — into the feedback journal that `record-bandit-feedback` writes and
`bandit-update` folds. This closes the loop described in 0.21.0 end-to-end
without any new dependency.

- Phase 81 — Serve-feedback helpers: `dominant_policy_arm` (deterministic
  highest-weight arm, lexicographic tie-break) and
  `feedback_from_bandit_serve` (validated `{context, arm, reward}` record whose
  reward is the precision@k of the blended serve against the dominant arm's own
  ranking); `neutral_serve_context` exposes the brand-new-user zero context.
- Phase 82 — Service integration: `RecommenderService.recommend_user` gained
  `record_feedback` and `feedback_journal_path`; the `bandit_fallback` branch
  appends to the journal (`reports/bandit_feedback.json` by default) and reports
  arm/reward/path in its response. Known users and `popular_fallback` never
  record.
- Phase 83 — CLI: `recommend-user --record-feedback` (plus `--feedback-path`),
  printing where feedback was recorded; rejected together with `--ltr`.
- Phase 84 — API: `GET /recommend/user/{user_id}?record_feedback=true`.
- Phase 85 — Tests: helper determinism/validation, pure-popular reward-1.0,
  neutral context, fold of a serve record into a prior, service on/off and
  known-user exclusion, CLI and API wiring. 811 tests.
- Phase 86 — Docs and release: PLAN, README (online feedback), CHANGELOG,
  version bump to 0.22.0.

## Previous milestone (0.14.0) — shipped

- Phase 41 — Track evaluation parity metrics: added `unexpectedness_at_k`
  and `intra_list_diversity` to the track evaluator, closing the last two
  metric gaps with artist-side evaluation. (commit `8031656`)
- Phase 42 — Track compare-all mode: `evaluate_track_holdout` and the
  `evaluate-tracks` CLI accept `--compare-all`, running similarity,
  popularity, and hybrid strategies in a single pass for side-by-side
  comparison. Mutually exclusive with `--compare-baseline`. (commit `b3f2625`)
- Phase 43 — Notebook walkthroughs: three notebooks in `notebooks/` covering
  data exploration, API serving, and evaluation with `compare_all`.
  (commit `529bd81`)
- Phase 44 — Docs and release: refreshed PLAN, README, CHANGELOG, bumped to
  0.14.0.
- Release 0.14.0 — shipped and published (tag `v0.14.0`).

## Completed (0.13.0 era)

- Phase 37 — Hybrid artist-taste explainability: track recommendations in
  hybrid mode explain the collaborative driver ("Artist affinity: X") next
  to the content reasons, and the dashboard renders `score_components` for
  hybrid hits so the blended score is visible where README promises it.
  (commit `4a896bd`)
- Phase 38 — Structured logging: a shared `configure_logging` helper, request
  logging in the API middleware, and INFO logs for training, artifact
  load/build, and the CLI train/eval commands close the observability gap.
  (commit `c30bfa7`)
- Phase 39 — Track-surface quality sweep: fix audit-found bugs (spotify
  duplicate init, redundant CLI except tuple, `--report-path` semantics),
  remove dead config, and add tests for the uncovered behavior (LTR API +
  dashboard, ablation summary render, quality-threshold errors, track
  validators, truncated track-catalog caption). (commit `18326f3`)
- Phase 40 — Docs and release: refreshed README roadmap/TOC/Logging section,
  CHANGELOG, bumped to 0.13.0. (commit `06e9606`)
- Release 0.13.0 — shipped and published (tag `v0.13.0`, release run
  34660611573 succeeded, both GHCR images live).

## Completed

- Phase 1 — Core ALS + hybrid artist recommendations, artifact bundle, CLI.
- Phase 2 — FastAPI service, Streamlit dashboard, Docker, CI.
- Phase 3 — Ranking controls (penalty/diversity), evaluation + baselines.
- Phase 4 — LTR re-ranker in training/eval (`ltr_personalized`, `--ltr`).
- Phase 5 — A/B compare-settings, promote-winner, ablation reports + summary.
- Phase 6 — LTR via API (`GET /recommend/user/{user_id}/ltr`) + dashboard
  toggle, ablation-summary dashboard tab.
- Phase 7 — CI quality gate (`--min-quality-threshold`) for auto-promotion.
- Phase 8 — Spotify integration module + CLI (search, artist, top tracks,
  related, audio features) with optional `spotify` extra.
- Phase 9 — Track-level recommendations with audio-feature similarity,
  sample track CSVs, `prepare-track-data`, `track-recommendations`,
  `similar-tracks`.

## Completed (track era, 0.9→0.12)

- Phase 10 — Docs refresh (README, CHANGELOG, data README, PLAN) — ongoing
  habit, refreshed with each release.
- Phase 25 — Track popularity baseline (`recommend_popular_tracks`) with
  `evaluate-tracks --compare-baseline` reporting both arms.
- Release 0.9.0 — shipped and published (tag `v0.9.0`, release run #5
  succeeded, both GHCR images live).
- Phase 26 — Track ranking knobs (popularity penalty + audio-feature
  diversity) exposed across service, API, CLI, and dashboard, with the
  audio-feature matrix persisted on `TrackServingResources` and validated on
  artifact bundles.
- Phase 27 — Tunable track evaluation: `evaluate_track_holdout` and
  `evaluate-tracks` accept the same penalty/diversity knobs.
- Phase 28 — Track evaluation reports: `write_track_report` /
  `load_track_report` and `evaluate-tracks --report-path` write stable JSON
  run reports to `reports/`.
- Phase 29 — Top tracks baseline surfaced across surfaces: `popular_tracks`
  helper, `RecommenderService.popular_tracks`, `GET /tracks/popular`, and a
  `popular-tracks` CLI command.
- Release 0.10.0 — shipped and published (tag `v0.10.0`, release run
  34545220536 succeeded, both GHCR images live).
- Phase 30 — Track recommendation explanations (`explain` parity): reasons
  citing listened tracks on the function, service, API, CLI, and dashboard.
- Phase 31 — Cold-start fallback: users without track listening history get
  popular tracks (`popular_fallback`) instead of an empty list.
- Phase 32 — Track recommendations honor the artifact champion ranking
  config via `_ranking_overrides`, matching the artist surfaces.
- Phase 33 — Track evaluation reports `explanation_coverage` and, with it,
  keeps `evaluate-tracks` output parity with the artist evaluator.
- Phase 34 — Track evaluation also reports `serendipity_at_k`, surfacing
  whether relevant recommendations come from the popularity long tail.
- Release 0.11.0 — shipped and published (tag `v0.11.0`, release run
  34546595097 succeeded, both GHCR images live).
- Phase 35 — Hybrid taste-driven track recommendations: the `track_hybrid`
  strategy blends collaborative artist taste (a small ALS fit on artist
  plays) with audio-feature similarity via `content.py::hybrid_scores`,
  exposed as `method`/`content_weight` on the track recommendations
  function, `RecommenderService`, the API, CLI, and dashboard. Hybrid hits
  carry `score_components` (content, collaborative, and hybrid scores).
- Phase 36 — Hybrid track evaluation: `evaluate_track_holdout` and the
  `evaluate-tracks` CLI accept `method`/`content_weight`, training the
  artist-taste model per fold on the held-in interactions for a costed
  side-by-side against the pure content arm.
- Release 0.12.0 — shipped and published (tag `v0.12.0`, release run
  34652949643 succeeded, both GHCR images live).

## Historical (0.5→0.8 era, later superseded in scope by the track era)

- Release 0.5.0 — shipped code-wise (tag `v0.5.0`); the release workflow's
  verify job was red for a pre-existing reason, so GHCR publication did NOT
  happen. Treat 0.6.0 as the published release.
- Phase 18 — CI triage: fixed pre-existing `FORCE_COLOR`-sensitive CLI output
  assertions via a hermetic `_TYPER_FORCE_DISABLE_TERMINAL` test env, fixed
  nondeterministic ablation arm order, pinned JUnit failure annotations.
- Release 0.6.0 — shipped and published (tag `v0.6.0`; first release whose
  CI was green on main since Aug 30).
- Phase 21 — Dependabot #5 triaged by pinning upload-artifact v7.0.1 in-repo.
- Release 0.7.0 — shipped (tag `v0.7.0`).
- Phase 23 — Dependabot triage: `setup-uv` v10.0.1, `login-action` v4.6.0,
  `attest` v4.2.2 pinned (verified SHAs), closing PRs #1/#3/#4/#5.
- Release 0.8.0 — shipped and published (tag `v0.8.0`, release run #4
  succeeded, both GHCR images live).

## Completed (0.15.0 era)

- Phase 45 — Replace bare `assert` in production code with runtime guards
  that raise `ValueError` (tracks.py `artist_taste_per_track` check).
  (commit `3618412`)
- Phase 46 — Narrow broad `except Exception` in taste-model training
  (model.py) to `(ValueError, RuntimeError)` and log at `warning` level
  instead of `debug`. (commit `4661ea4`)
- Phase 47 — Move top-level `numpy` import in `cli.py` to local scope for
  faster CLI startup. (commit `09ce619`)
- Phase 48 — Remove `noqa: E501` suppressions in `ltr.py` by reformatting
  long lines with an intermediate variable. (commit `b800b00`)
- Phase 49 — Add dedicated unit tests for `baselines.py` (`popular_artists`
  with exclusions, empty stats, tie-breaking, top_k boundary).
  (commit `bb3e62a`)
- Phase 50 — Expand `test_config.py` edge-case coverage (blank env var,
  whitespace stripping, home-expansion). (commit `f660deb`)
- Phase 52 — Track-side A/B parity: `compare_track_parameter_settings` plus
  `evaluate-tracks --compare-settings` mirroring `evaluate-artists`, with
  labeled metric rows, winners-by-metric, and the overall leaderboard.
  Mutually exclusive with `--compare-baseline` / `--compare-all`.
  (commits `f0df062`, `6f1720b`, `cdc6396`)
- Phase 51 — Docs and release: refreshed PLAN, README, CHANGELOG, bumped to
  0.15.0.

## Completed (0.16.0 era)

- Phase 53 — Track-side ablation suite: `ablate_track_parameter_settings`
  helper in `track_evaluate.py` plus `evaluate-tracks --ablations` and
  `--report-dir` in `cli.py`, reporting champion row, ablation arm deltas,
  knob importance rankings, and persisting standardized JSON ablation reports
  that integrate directly with `ablation-summary` and the dashboard.
- Phase 54 — Docs and release: refreshed PLAN, README, CHANGELOG, bumped to
  0.16.0.

## Completed (0.17.0 era)

- Phase 55 — Track LTR re-ranker: `train_track_ltr_ranker` and `rank_tracks_with_ltr`
  in `ltr.py`, training a pointwise Ridge model using content similarity, log plays,
  normalized popularity rank, and user interaction count. (commit `8eb4098`)
- Phase 56 — Track holdout evaluation LTR arm: `evaluate_track_holdout` accepts
  `learn_to_rank: bool = False`, fitting the ranker per fold on held-in interactions
  and evaluating the re-ranked candidates under the `ltr` arm. (commit `8fbb5e0`)
- Phase 57 — CLI support for track LTR: `evaluate-tracks --learn-to-rank` option
  in `cli.py`, supporting single, baseline, and all-arm comparisons with mutual
  exclusion enforcement. (commit `92c724f`)
- Phase 58 — Cross-surface evaluation parity reporting: `surfaces.py` helper module
  and `evaluate-surfaces` CLI command comparing artist ALS and track audio-feature
  similarity side by side on equivalent holdouts with per-metric deltas and persistent
  JSON reports. (commit `c3cc8ac`)
- Phase 59 — Docs and release: refreshed PLAN, README, CHANGELOG, bumped to 0.17.0.

## Previous milestone (0.18.0) — shipped

- Phase 60 — Track LTR model serving parity: include track LTR ranker in artifact
  bundle and serve via `RecommenderService.recommend_tracks_ltr`. (commit `4afbd34`)
- Phase 61 — Track LTR API, CLI, and Dashboard: `GET /recommend/tracks/{user_id}/ltr`,
  `track-recommendations --ltr`, and Streamlit UI toggle. (commit `92fd72e`)
- Phase 62 — Multi-objective candidate re-ranking & Pareto frontier engine:
  `multi_objective.py` implementing scalarized re-ranking, dominance checks, and
  Pareto frontier computation. (commit `0978d99`)
- Phase 63 — Global novelty weight controls across all recommendation surfaces:
  service, API, CLI (`--novelty-weight`), and dashboard sliders. (commit `1855c5c`)
- Phase 64 — Multi-objective Pareto frontier evaluation and CLI: `evaluate_pareto_frontier`,
  `evaluate --pareto-frontier` command, and track evaluation parity. (commit `ee6ecd0`)
- Phase 65 — Docs and release: refreshed PLAN, README, CHANGELOG, bumped to 0.18.0.

## Previous milestone (0.21.0) — shipped

Online bandit updates from live serving feedback: the LinUCB engine's learned
state (ridge-statistics A/b, selection counts, cumulative rewards) becomes a
persisted, mergeable prior. Simulation resumes from a prior state, a feedback
journal captures reward observed per served request, and an update step folds
new observations into the prior so the next simulation (and the policy derived
from its report) starts from accumulated experience instead of scratch.

- Phase 75 — LinUCB state snapshot/restore:
  - `snapshot_bandit_state` / `LinUCBContextualBandit.from_state`: export and
    restore the engine's sufficient statistics (per-arm `a`, `b`,
    `selections`, `rewards`) plus config (arms, context_dim, alpha), with
    full validation so a restored engine is byte-identical in behavior.
  - `write_bandit_state` / `load_bandit_state`: persistent JSON state files
    mirroring the report/policy I/O pattern; default `reports/bandit_state.json`.
    (commit `17642e8`)
- Phase 76 — Feedback journal and additive fold:
  - `append_bandit_feedback` / `load_bandit_feedback`: append/read served-
    request observations `{context, arm, reward}` at `reports/bandit_feedback.json`.
  - `fold_bandit_state`: apply a batch of feedback records to a prior state by
    replaying the engine's additive ridge regression (`A += x xᵀ`,
    `b += r x`, tally increments), returning an updated prior.
  - `feedback_from_report`: extract round observations from a bandit report so
    offline batches can be folded too. (commit `96db512`)
- Phase 77 — Simulation from a prior:
  - `simulate_cold_start_exploration` gains `initial_state`; round records now
    carry the `context` vector so reports are replayable as feedback. Report
    config records `prior` selections/rewards and arms statistics accumulate
    prior + new learning. (commit `d54a919`)
- Phase 78 — CLI wiring:
  - `simulate-bandit --from-state` (resume learning from a persisted state), and
    `--write-state` writes the trained state to `reports/bandit_state.json`.
  - New `bandit-update` command folding a report or journal into a prior state
    (defaults to the persisted state), printing per-arm stats.
  - New `record-bandit-feedback` command appending a served-request observation
    to the feedback journal. (commits `8fe81c1`, `9e19f5b`)
- Phase 79 — Tests: state snapshot/restore roundtrips and validation, additive
  fold correctness vs. direct engine updates, feedback journal append/load,
  report-context extraction, prior-seeded simulation determinism and cumulative
  stats, CLI wiring and error paths. (796 tests total)
- Phase 80 — Docs and release: PLAN, README (feedback loop), CHANGELOG, version
  bump to 0.21.0.

## Previous milestone (0.20.0) — shipped

Live serving integration of the cold-start bandit: the `popular_fallback` path is
rewritten so an unknown user is served by the bandit's learned policy (arm weights
from a `simulate-bandit` report) instead of pure popularity, while the old behavior
is preserved when no policy file exists.

- Phase 70 — Bandit policy derivation and serving ranking:
  - `derive_cold_start_policy(report)`: read a bandit report and compute per-arm
    serving weights (softmax over `mean_reward`), deterministic.
  - `rank_cold_start_bandit(policy, artist_stats, top_k)`: serve top-k by a
    positional weighted blend of the arm rankings (Borda-style), deterministic,
    reducing to `popular_artists` when the policy is `{"popular": 1.0}`.
  - `write_cold_start_policy` / `load_cold_start_policy`: persist/validate the
    policy JSON, mirroring the report helpers. (commits `fd9018f`, `1234ca2`)
- Phase 71 — Service integration: `RecommenderService` gains a `cold_start_policy`
  loaded by `from_artifacts` (from `COLD_START_POLICY_PATH` when present);
  `recommend_user` unknown-user branch serves `bandit_fallback` when a policy is
  set and keeps `popular_fallback` otherwise; `metadata()` reports the active
  cold-start strategy. (commit `0bfde00`)
- Phase 72 — CLI: `bandit-policy` command (derive weights from a bandit report and
  write the policy JSON) and `recommend-user --cold-start-policy-path` to serve
  with the learned policy. (commits `410f9a1`, `1619571`)
- Phase 73 — Tests: policy derivation determinism/validation, blended ranking
  behavior, policy report roundtrip, service `bandit_fallback`/`popular_fallback`
  paths, `metadata` strategy, and CLI end-to-end + error paths.
- Phase 74 — Docs and release: PLAN, README (bandit serving), CHANGELOG, version
  bump to 0.20.0.

## Previous milestone (0.19.0) — shipped

- Phase 66 — Cold-start exploration bandit simulation:
  - `bandit.py` with a LinUCB contextual bandit engine (`LinUCBContextualBandit`)
    that learns, per context, which cold-start arm (strategy) serves new users
    best. (commit `d4c1093`)
  - Cold-start arm registry (`DEFAULT_COLD_START_ARMS`):
    `popular` (existing `popular_artists` baseline), `balanced` and `long_tail`
    (increasingly aggressive popularity-penalty strategies).
  - `simulate_cold_start_exploration`: offline harness that holds out users,
    derives a bootstrap context from each cold user's earliest interactions,
    serves an arm per round, rewards precision@k against held-out plays, and
    tracks selection counts, cumulative reward, and regret vs. the in-hindsight
    best arm — alongside the static `popular` control.
  - `write_bandit_report` / `load_bandit_report`: persistent JSON reports
    mirroring the `surfaces.py` pattern.
- Phase 67 — CLI wiring: `simulate-bandit` command exposing `--top-k`,
  `--rounds`, `--seed`, `--arms`, `--holdout-ratio`, `--alpha`, and
  `--report-name` / `--report-dir`.
- Phase 68 — Tests: engine update/select, arm ordering, reward computation,
  simulation determinism and regret, report roundtrip/schema validation, and
  CLI output + error paths. (`d4c1093`, `08608d7`)
- Phase 69 — Docs and release: PLAN, README (evaluation + CLI), CHANGELOG,
  version bump to 0.19.0.

## Next steps (after 0.31.0)

1. Two-tower neural candidate retrieval (PyTorch / ONNX runtime) — deferred
   until a real-scale catalog is available: the current sample dataset (18
   artists, 36 tracks) cannot meaningfully train or validate a neural
   retrieval model, and the phase would add heavy new dependencies.
2. Scheduled online fold: ✅ shipped in 0.31.0 as the
   `BanditMaintenanceWorker` driven `maintenance-daemon` CLI, maintenance
   status/trigger API endpoints, and the `compose.yaml` `maintenance` profile;
   0.32.0 hardens its deployment health reporting.
3. New context feature extractors (beyond the registry's shipped three) —
   requires a catalog with the corresponding signals; the 0.25.0 registry
   makes this a config-only change.
4. Alertmanager routing config (multi-tier severity routing beyond the
   Prometheus rule definitions shipped in 0.30.0) — deferred; the shipped
   `alert-rules.yml` covers firing notification via webhook dispatch.

## Quality gates (every change)

- `uv run pytest -q` — tests must pass.
- `uv run ruff check .`
- `uv run mypy`
- Coverage ≥75% (`pytest --cov`).
- Small atomic commits, push after each green gate.
