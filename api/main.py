"""FastAPI app for serving music recommendations."""

import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from api.middleware import (
    RateLimitMiddleware,
    RequestSafetyMiddleware,
    TraceContextMiddleware,
)
from music_recommender import __version__
from music_recommender.alerting import (
    AlertEvaluator,
    AlertHistoryBuffer,
    AlertIncidentTracker,
    AlertNotificationThrottler,
    AlertRule,
    AlertSilenceRule,
    AlertSilencingEngine,
    AlertSpilloverStorage,
    AlertTransition,
    DeadLetterAlertRecord,
    DLQRetryPolicy,
    IncidentRemediationRunner,
    MaintenanceWindow,
    MultiChannelDispatcher,
    OpsgenieGateway,
    PagerDutyGateway,
    ReceivedAlertEvent,
    RemediationActionType,
    RemediationRule,
    SilenceMatcher,
    parse_alert_payload,
)
from music_recommender.bandit import (
    DriftSafetyThresholds,
    derive_cold_start_policy,
    load_bandit_report,
)
from music_recommender.config import (
    BANDIT_SNAPSHOTS_DIR,
    COLD_START_POLICY_PATH,
    DEFAULT_CONTENT_WEIGHT,
    REPORTS_DIR,
)
from music_recommender.evaluate import load_ablation_summary_report
from music_recommender.logging_setup import configure_logging
from music_recommender.service import RecommenderService
from music_recommender.telemetry import (
    collect_service_metric_families,
    export_prometheus_metrics,
)

configure_logging()

logger = logging.getLogger("music_recommender.api.main")

_CORS_ORIGINS_ENV = "CORS_ORIGINS"
_CORS_ORIGINS_RAW = os.getenv(_CORS_ORIGINS_ENV, "*")

service: RecommenderService | None = None
service_load_error: str | None = None
_fallback_alert_evaluator = AlertEvaluator()
_fallback_storage: AlertSpilloverStorage | None = AlertSpilloverStorage(
    storage_dir=Path("data/alerts")
)
_fallback_alert_history = AlertHistoryBuffer(spillover_storage=_fallback_storage)
_fallback_alert_throttler = AlertNotificationThrottler()
_fallback_alert_multichannel_dispatcher = MultiChannelDispatcher(
    throttler=_fallback_alert_throttler
)
_fallback_remediation_runner = IncidentRemediationRunner()
_fallback_silencing_engine = AlertSilencingEngine()
_fallback_alert_multichannel_dispatcher.silencing_engine = _fallback_silencing_engine
_fallback_incident_tracker = AlertIncidentTracker()
_fallback_remediation_runner.register_rule(
    RemediationRule(
        rule_name="StreamingQueueHighUtilization",
        action_type=RemediationActionType.FLUSH_FEEDBACK_QUEUE,
        cooldown_seconds=60.0,
    )
)
_fallback_remediation_runner.register_rule(
    RemediationRule(
        rule_name="StreamingHealthDegraded",
        action_type=RemediationActionType.RESTART_MAINTENANCE_WORKER,
        cooldown_seconds=120.0,
    )
)
_fallback_remediation_runner.register_rule(
    RemediationRule(
        rule_name="DeadLetterSpilloverHigh",
        action_type=RemediationActionType.ROTATE_ALERT_STORAGE,
        cooldown_seconds=300.0,
    )
)
_fallback_remediation_runner.register_rule(
    RemediationRule(
        rule_name="AlertDeliveryFailureRateHigh",
        action_type=RemediationActionType.TRIP_CIRCUIT_BREAKER,
        cooldown_seconds=120.0,
        parameters={"channel": "webhook"},
    )
)
_fallback_remediation_runner.register_handler(
    RemediationActionType.FLUSH_FEEDBACK_QUEUE,
    lambda tr, params: (
        True,
        "Fallback flush feedback queue no-op",
        {"flushed": False},
    ),
)
_fallback_remediation_runner.register_handler(
    RemediationActionType.RESTART_MAINTENANCE_WORKER,
    lambda tr, params: (True, "Fallback restart worker no-op", {"restarted": False}),
)
_fallback_remediation_runner.register_handler(
    RemediationActionType.ROTATE_ALERT_STORAGE,
    lambda tr, params: (True, "Fallback rotate storage no-op", {"rotated": False}),
)
_fallback_remediation_runner.register_handler(
    RemediationActionType.TRIGGER_ONLINE_FOLD,
    lambda tr, params: (True, "Fallback online fold no-op", {"folded": False}),
)
_fallback_remediation_runner.register_handler(
    RemediationActionType.TRIP_CIRCUIT_BREAKER,
    lambda tr, params: (
        True,
        f"Fallback trip circuit breaker for {params.get('channel', 'webhook')}",
        {"channel": params.get("channel", "webhook")},
    ),
)


def _get_alert_storage() -> AlertSpilloverStorage | None:
    if service is not None and service.alert_spillover_storage is not None:
        return service.alert_spillover_storage
    return _fallback_storage


ABLATION_SUMMARY_PATH = REPORTS_DIR / "ablation_summary.json"

MAX_API_RESULTS = 100
MAX_REQUEST_VALUES = 100
MAX_REQUEST_BODY_BYTES = 64 * 1024
PositiveTopK = Annotated[int, Query(ge=1, le=MAX_API_RESULTS)]
UnitInterval = Annotated[float, Query(ge=0.0, le=1.0)]
SimilarityMethod = Literal["als", "content", "hybrid"]
OptionalCatalogText = Annotated[str | None, Query(max_length=100)]
CatalogOffset = Annotated[int, Query(ge=0)]
CatalogLimit = Annotated[int, Query(ge=1, le=MAX_API_RESULTS)]
RequestText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
]


class ProfileRecommendationRequest(BaseModel):
    """Onboarding preference payload for content-based recommendations."""

    model_config = ConfigDict(strict=True, extra="forbid")

    artist_ids: list[RequestText] = Field(
        default_factory=list,
        max_length=MAX_REQUEST_VALUES,
    )
    genres: list[RequestText] = Field(
        default_factory=list,
        max_length=MAX_REQUEST_VALUES,
    )
    mood_tags: list[RequestText] = Field(
        default_factory=list,
        max_length=MAX_REQUEST_VALUES,
    )
    top_k: int = Field(default=10, ge=1, le=MAX_API_RESULTS)
    explain: bool = False


class SessionRecommendationRequest(BaseModel):
    """Short-term listening session payload for v4 recommendations."""

    model_config = ConfigDict(strict=True, extra="forbid")

    artist_ids: list[RequestText] = Field(
        default_factory=list,
        max_length=MAX_REQUEST_VALUES,
    )
    genres: list[RequestText] = Field(
        default_factory=list,
        max_length=MAX_REQUEST_VALUES,
    )
    mood_tags: list[RequestText] = Field(
        default_factory=list,
        max_length=MAX_REQUEST_VALUES,
    )
    user_id: RequestText | None = None
    top_k: int = Field(default=10, ge=1, le=MAX_API_RESULTS)
    exclude_artist_ids: list[RequestText] = Field(
        default_factory=list,
        max_length=MAX_REQUEST_VALUES,
    )
    include_listened: bool = False
    diversity: float = Field(default=0.0, ge=0.0, le=1.0)
    popularity_penalty: float = Field(default=0.0, ge=0.0, le=1.0)
    novelty_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    content_weight: float = Field(
        default=DEFAULT_CONTENT_WEIGHT,
        ge=0.0,
        le=1.0,
    )
    explain: bool = False


def load_service() -> None:
    """Load model artifacts once at API startup when available."""
    global service, service_load_error
    try:
        service = RecommenderService.from_artifacts()
        service_load_error = None
        logger.info(
            "service_loaded users=%s",
            service.artifact.metadata.get("num_users"),
        )
    except (FileNotFoundError, ValueError) as error:
        service = None
        service_load_error = str(error)
        logger.warning("service_unavailable reason=%s", error)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize the recommender service once for the API process."""
    load_service()
    try:
        yield
    finally:
        if service is not None:
            try:
                service.close()
            except Exception as err:
                logger.warning(
                    "Error closing service during API lifespan shutdown: %s",
                    err,
                )


app = FastAPI(
    title="Music Recommendation System API",
    description=(
        "Hybrid ALS + content-based artist recommendations with explainable "
        "ranking, cold-start onboarding, and session-aware mixes."
    ),
    version=__version__,
    contact={
        "name": "Music Recommender System",
        "url": "https://github.com/Mohamed-ahmed-shokry/Music-Recommender-System",
    },
    license_info={"name": "MIT", "url": "https://opensource.org/licenses/MIT"},
    lifespan=lifespan,
)
_cors_origins = [
    origin.strip() for origin in _CORS_ORIGINS_RAW.split(",") if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Request-ID",
        "X-Process-Time",
        "traceparent",
        "tracestate",
        "X-Trace-ID",
        "X-Span-ID",
        "X-RateLimit-Limit",
        "X-RateLimit-Remaining",
        "X-RateLimit-Reset",
        "Retry-After",
    ],
)
app.add_middleware(
    RateLimitMiddleware,
)
app.add_middleware(
    TraceContextMiddleware,
)
app.add_middleware(
    RequestSafetyMiddleware,
    max_body_bytes=MAX_REQUEST_BODY_BYTES,
)


def get_service() -> RecommenderService:
    """Return the loaded service or a clear training error."""
    if service is None:
        raise HTTPException(
            status_code=503,
            detail=service_load_error
            or "Model artifacts not found. Train the model first.",
        )
    return service


@app.get("/")
def root() -> dict[str, str]:
    """Return a simple API health message."""
    return {"message": "Music Recommendation System API"}


@app.get("/health")
def health() -> dict[str, object]:
    """Return service health and artifact availability."""
    return get_service().health()


@app.get("/health/streaming")
def health_streaming(response: Response) -> dict[str, object]:
    """Return streaming feedback ingestion and maintenance health."""
    health_data = get_service().streaming_health()
    if health_data.get("status") == "unhealthy":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return health_data


@app.get("/metrics")
def metrics() -> Response:
    """Return Prometheus text exposition format (0.0.4) metrics for scraping."""
    return PlainTextResponse(
        content=export_prometheus_metrics(service),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/metrics/influxdb")
def metrics_influxdb(
    measurement: str = "music_recommender",
) -> Response:
    """Return metrics in InfluxDB Line Protocol 2.0 format."""
    from music_recommender.telemetry import export_influxdb_metrics

    return PlainTextResponse(
        content=export_influxdb_metrics(
            service,
            default_measurement=measurement,
        ),
        media_type="text/plain; charset=utf-8",
    )


@app.post("/metrics/push")
async def metrics_push(request: Request) -> dict[str, object]:
    """Push current service metrics to a remote telemetry collector."""
    from music_recommender.telemetry import (
        TelemetryPushAdapter,
        TelemetryPushConfig,
        collect_service_metric_families,
        get_global_request_tracker,
    )

    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON payload: {exc}",
        ) from exc

    if not isinstance(body, dict) or "endpoint_url" not in body:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Payload must include 'endpoint_url'.",
        )

    try:
        cfg = TelemetryPushConfig(
            endpoint_url=str(body["endpoint_url"]),
            protocol=body.get("protocol", "influxdb"),
            headers=body.get("headers", {}),
            timeout_seconds=float(body.get("timeout_seconds", 10.0)),
            default_measurement=body.get("default_measurement", "music_recommender"),
            dry_run=bool(body.get("dry_run", False)),
        )
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid push configuration: {err}",
        ) from err

    families = collect_service_metric_families(service)
    families.extend(get_global_request_tracker().to_metric_families())

    adapter = TelemetryPushAdapter()
    res = adapter.push(families, cfg)
    return res.to_dict()


@app.get("/alerts")
def alerts(dispatch: bool = True) -> dict[str, object]:
    """Evaluate alert rules against live metrics and return their states.

    State changes are posted to the configured alert webhook unless
    ``dispatch=false``. When artifacts are not loaded the ``ServiceDown``
    alert is reported instead of an HTTP error.
    """
    if service is not None:
        return service.evaluate_alerts(dispatch=dispatch)
    transitions = _fallback_alert_evaluator.evaluate(
        collect_service_metric_families(None)
    )
    states = _fallback_alert_evaluator.states()
    return {
        "alerts": states,
        "firing_count": sum(1 for a in states if a["status"] == "firing"),
        "transitions": [t.to_dict() for t in transitions],
        "webhook_configured": False,
        "notifications_delivered": 0,
    }


@app.post("/alerts/webhook")
async def alerts_webhook(
    request: Request,
    channel: str | None = None,
) -> dict[str, object]:
    """Ingest alert notifications from Alertmanager or direct webhooks."""
    import json as _json

    raw_bytes = await request.body()
    raw_str = raw_bytes.decode("utf-8", errors="replace")

    try:
        body = _json.loads(raw_str)
    except Exception as exc:
        logger.warning("Failed to decode JSON payload in /alerts/webhook: %s", exc)
        dlq_rec = DeadLetterAlertRecord(
            reason="malformed_json",
            raw_payload=raw_str[:5000],
            channel=channel or "default",
            error_message=str(exc),
            headers=dict(request.headers),
            source=request.client.host if request.client else None,
        )
        storage = _get_alert_storage()
        if storage is not None:
            storage.record_dead_letter(dlq_rec)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON payload: {exc}",
        ) from exc

    if not isinstance(body, dict):
        dlq_rec = DeadLetterAlertRecord(
            reason="invalid_payload_type",
            raw_payload=raw_str[:5000],
            channel=channel or "default",
            error_message="Expected JSON object, got " + type(body).__name__,
            headers=dict(request.headers),
            source=request.client.host if request.client else None,
        )
        storage = _get_alert_storage()
        if storage is not None:
            storage.record_dead_letter(dlq_rec)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Alert payload must be a JSON object.",
        )

    events = parse_alert_payload(body, channel=channel)
    history = service.alert_history if service is not None else _fallback_alert_history
    history.record_many(events)

    for event in events:
        log_level = logging.ERROR if event.severity == "critical" else logging.WARNING
        logger.log(
            log_level,
            "Received alert [%s] %s (status=%s, channel=%s): %s",
            event.severity.upper(),
            event.alertname,
            event.status,
            event.channel or "default",
            event.summary,
        )

    return {
        "status": "received",
        "count": len(events),
        "channel": channel,
        "alerts": [e.alertname for e in events],
    }


@app.get("/alerts/history")
def alerts_history(
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    channel: str | None = None,
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    severity: str | None = None,
    include_spillover: bool = False,
) -> dict[str, object]:
    """Return recently received alert notifications matching criteria."""
    history = service.alert_history if service is not None else _fallback_alert_history
    if include_spillover and hasattr(history, "get_combined_events"):
        combined = history.get_combined_events(
            limit=limit,
            channel=channel,
            status=status_filter,
            severity=severity,
        )
        return {
            "total": len(combined),
            "events": combined,
            "spillover_included": True,
        }
    events = history.get_events(
        limit=limit,
        channel=channel,
        status=status_filter,
        severity=severity,
    )
    return {
        "total": len(events),
        "events": [e.to_dict() for e in events],
        "spillover_included": False,
    }


@app.get("/alerts/dlq")
def alerts_dlq(
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> dict[str, object]:
    """Return captured dead-letter alert notifications from persistent storage."""
    storage = _get_alert_storage()
    records = storage.read_dead_letters(limit=limit) if storage is not None else []
    return {
        "total": len(records),
        "records": records,
    }


@app.delete("/alerts/dlq")
def purge_alerts_dlq() -> dict[str, object]:
    """Clear all records in the dead-letter queue."""
    storage = _get_alert_storage()
    purged_count = storage.purge_dead_letters() if storage is not None else 0
    return {
        "status": "purged",
        "purged_count": purged_count,
    }


@app.get("/alerts/storage/stats")
def alert_storage_stats() -> dict[str, object]:
    """Return storage metrics, file sizes, and rotation configurations."""
    storage = _get_alert_storage()
    if storage is None:
        return {
            "spillover_count": 0,
            "spillover_bytes": 0,
            "spillover_rotations": 0,
            "dlq_count": 0,
            "dlq_bytes": 0,
            "dlq_rotations": 0,
            "storage_dir": None,
        }
    return cast(dict[str, object], storage.get_stats())


@app.post("/alerts/rotate")
def alerts_rotate(
    max_backups: Annotated[int, Query(ge=1, le=20)] = 5,
    max_age_days: Annotated[float, Query(ge=0.1, le=365.0)] = 30.0,
) -> dict[str, object]:
    """Trigger file rotation and retention pruning for persistent alert storage."""
    storage = _get_alert_storage()
    if storage is None:
        return {
            "status": "noop",
            "spillover_rotated": False,
            "dlq_rotated": False,
            "pruned_files": 0,
        }
    rot = storage.rotate_storage(max_backups=max_backups)
    ret = storage.enforce_retention(max_age_days=max_age_days, max_backups=max_backups)
    return {
        "status": "rotated",
        "spillover_rotated": rot["spillover_rotated"],
        "dlq_rotated": rot["dlq_rotated"],
        "pruned_files": ret.get("pruned_files", 0),
    }


@app.post("/alerts/dlq/retry")
def alerts_dlq_retry(
    max_retries: Annotated[int, Query(ge=1, le=10)] = 3,
    channel: Annotated[str | None, Query(max_length=50)] = None,
    reason: Annotated[str | None, Query(max_length=50)] = None,
    dry_run: bool = False,
    target_url: Annotated[str | None, Query(max_length=255)] = None,
) -> dict[str, object]:
    """Retry dead-letter alert queue records with exponential backoff."""
    storage = _get_alert_storage()
    if storage is None:
        return {
            "total_scanned": 0,
            "retried": 0,
            "succeeded": 0,
            "failed": 0,
            "exhausted": 0,
            "dry_run": dry_run,
            "results": [],
        }
    policy = DLQRetryPolicy(max_retries=max_retries)
    report = storage.retry_dead_letters(
        policy=policy,
        target_url=target_url,
        channel=channel,
        reason=reason,
        dry_run=dry_run,
    )
    return cast(dict[str, object], report.to_dict())


@app.get("/alerts/archive")
def alerts_archive(
    format: Annotated[str, Query(pattern=r"^(tar\.gz|zip)$")] = "tar.gz",
) -> Response:
    """Create and stream a compressed disaster recovery archive of alert logs."""
    import tempfile

    storage = _get_alert_storage()
    if storage is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Alert storage is not configured",
        )
    temp_dir = Path(tempfile.gettempdir())
    ext = "zip" if format == "zip" else "tar.gz"
    archive_file = temp_dir / f"alert_archive_{int(time.time())}.{ext}"
    try:
        storage.create_archive_bundle(archive_file, format=format)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create archive bundle: {exc}",
        ) from exc

    media_type = "application/zip" if format == "zip" else "application/gzip"
    return FileResponse(
        archive_file,
        media_type=media_type,
        filename=archive_file.name,
    )


class GatewayTestRequest(BaseModel):
    """Payload to test alert dispatch to an external incident gateway."""

    model_config = ConfigDict(extra="forbid")

    gateway: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = (
        Field(..., description="Target gateway: pagerduty, opsgenie, or webhook")
    )
    routing_key: str | None = Field(
        default=None, description="Routing key for PagerDuty"
    )
    api_key: str | None = Field(default=None, description="API key for Opsgenie")
    endpoint_url: str | None = Field(default=None, description="Custom endpoint URL")
    alertname: str = Field(default="TestAlert", description="Alert rule name")
    severity: str = Field(
        default="warning", description="Severity: warning or critical"
    )
    summary: str = Field(default="Synthetic test alert", description="Alert summary")
    event: str = Field(default="firing", description="Event type: firing or resolved")


@app.get("/alerts/throttling/stats")
def alert_throttling_stats() -> dict[str, object]:
    """Return metrics and state of alert notification rate-limiting."""
    if service is not None:
        return cast(dict[str, object], service.get_alert_throttling_stats())
    return cast(dict[str, object], _fallback_alert_throttler.get_stats())


@app.post("/alerts/throttling/reset")
def alert_throttling_reset() -> dict[str, object]:
    """Reset the alert notification throttling counters and state."""
    if service is not None:
        service.reset_alert_throttling()
    else:
        _fallback_alert_throttler.reset()
    return {"status": "ok", "message": "Alert notification throttling state reset"}


@app.post("/alerts/gateway/test")
def alert_gateway_test(payload: GatewayTestRequest) -> dict[str, object]:
    """Test dispatching a synthetic alert notification to a gateway."""
    gateway_type = payload.gateway.lower()
    if gateway_type not in ("pagerduty", "opsgenie", "webhook"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported gateway type '{payload.gateway}'. "
                "Must be 'pagerduty', 'opsgenie', or 'webhook'."
            ),
        )

    rule = AlertRule(
        name=payload.alertname,
        metric="test_metric",
        comparator=">",
        threshold=1.0,
        severity=payload.severity,
        summary=payload.summary,
    )
    transition = AlertTransition(
        rule=rule,
        event=payload.event,
        value=1.5,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )

    if gateway_type == "pagerduty":
        routing_key = payload.routing_key or os.getenv("PAGERDUTY_ROUTING_KEY", "")
        if not routing_key:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Routing key is required for PagerDuty gateway test.",
            )
        gw = PagerDutyGateway(
            routing_key=routing_key,
            endpoint_url=payload.endpoint_url
            or "https://events.pagerduty.com/v2/enqueue",
        )
        ok, code, msg = gw.send(transition)
        return {
            "gateway": "pagerduty",
            "success": ok,
            "status_code": code,
            "response": msg,
        }

    if gateway_type == "opsgenie":
        api_key = payload.api_key or os.getenv("OPSGENIE_API_KEY", "")
        if not api_key:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="API key is required for Opsgenie gateway test.",
            )
        gw_og = OpsgenieGateway(
            api_key=api_key,
            endpoint_url=payload.endpoint_url or "https://api.opsgenie.com/v2/alerts",
        )
        ok, code, msg = gw_og.send(transition)
        return {
            "gateway": "opsgenie",
            "success": ok,
            "status_code": code,
            "response": msg,
        }

    # webhook
    url = payload.endpoint_url or os.getenv("ALERT_WEBHOOK_URL", "")
    if not url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="endpoint_url is required for webhook gateway test.",
        )
    from music_recommender.alerting import WebhookDispatcher

    try:
        dispatcher = WebhookDispatcher(url)
        delivered = dispatcher.dispatch([transition])
        return {
            "gateway": "webhook",
            "success": delivered > 0,
            "status_code": 200 if delivered > 0 else 500,
            "delivered": delivered,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Webhook delivery failed: {exc}",
        ) from exc


class SilenceMatcherModel(BaseModel):
    """Matcher criteria for alert silencing."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        ...,
        description="Target property: rule_name, alertname, severity, or label key",
    )
    value: str = Field(..., description="Value to match")
    is_regex: bool = Field(False, description="Match using regular expression")


class CreateSilenceRequest(BaseModel):
    """Request payload to create a new alert silence rule."""

    model_config = ConfigDict(extra="forbid")

    silence_id: str | None = Field(
        None, description="Optional custom silence identifier"
    )
    matchers: list[SilenceMatcherModel] = Field(
        default_factory=list, description="List of matchers"
    )
    duration_seconds: float | None = Field(
        None, description="Silence duration in seconds from now"
    )
    starts_at: float | None = Field(
        None, description="Silence start timestamp (epoch seconds)"
    )
    ends_at: float | None = Field(
        None, description="Silence end timestamp (epoch seconds)"
    )
    author: str = Field("operator", description="Author creating the silence")
    comment: str = Field("", description="Context or explanation for silence")


class CreateMaintenanceWindowRequest(BaseModel):
    """Request payload to schedule a maintenance window."""

    model_config = ConfigDict(extra="forbid")

    window_id: str | None = Field(None, description="Optional custom window identifier")
    name: str = Field(
        "scheduled_maintenance", description="Name of the maintenance window"
    )
    duration_seconds: float | None = Field(
        None, description="Window duration in seconds from now"
    )
    starts_at: float | None = Field(
        None, description="Window start timestamp (epoch seconds)"
    )
    ends_at: float | None = Field(
        None, description="Window end timestamp (epoch seconds)"
    )
    suppress_all: bool = Field(
        True, description="Suppress all alert rules during window"
    )
    affected_rules: list[str] = Field(
        default_factory=list, description="Specific rules to suppress"
    )
    author: str = Field("operator", description="Author scheduling the window")
    description: str = Field("", description="Details regarding maintenance tasks")


class RemediationTriggerRequest(BaseModel):
    """Payload to trigger an automated self-healing remediation action."""

    model_config = ConfigDict(extra="forbid")

    rule_name: str = Field(
        default="manual", description="Alert rule or trigger identifier"
    )
    action_type: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1)
    ] = Field(..., description="Remediation action type")
    parameters: dict[str, Any] = Field(
        default_factory=dict, description="Action parameters"
    )
    dry_run: bool = Field(
        default=False, description="Simulate action without side effects"
    )


@app.get("/alerts/remediation/rules")
def alerts_remediation_rules() -> dict[str, object]:
    """Return configured automated incident remediation rules."""
    rules = (
        service.get_remediation_rules()
        if service is not None
        else _fallback_remediation_runner.get_rules()
    )
    return {"rules": rules, "count": len(rules)}


@app.get("/alerts/remediation/history")
def alerts_remediation_history(
    limit: Annotated[int, Query(ge=1, le=1000)] = 50,
) -> dict[str, object]:
    """Return execution history of self-healing remediation actions."""
    history = (
        service.get_remediation_history(limit=limit)
        if service is not None
        else _fallback_remediation_runner.get_history(limit=limit)
    )
    return {"history": history, "count": len(history)}


@app.post("/alerts/remediation/trigger")
def alerts_remediation_trigger(payload: RemediationTriggerRequest) -> dict[str, object]:
    """Manually trigger a self-healing remediation action on demand."""
    if service is not None:
        result = service.trigger_remediation_action(
            rule_name=payload.rule_name,
            action_type=payload.action_type,
            parameters=payload.parameters,
            dry_run=payload.dry_run,
        )
    else:
        res = _fallback_remediation_runner.execute_action(
            rule_name=payload.rule_name,
            action_type=payload.action_type,
            parameters=payload.parameters,
            dry_run=payload.dry_run,
        )
        result = res.to_dict()
    return {"status": "ok", "result": result}


@app.get("/alerts/circuit-breaker/stats")
def alert_circuit_breaker_stats() -> dict[str, object]:
    """Return health states and trip counters for outbound circuit breakers."""
    cbs = (
        service.get_circuit_breaker_stats()
        if service is not None
        else _fallback_alert_multichannel_dispatcher.get_stats().get(
            "circuit_breakers", {}
        )
    )
    return {"circuit_breakers": cbs}


@app.post("/alerts/circuit-breaker/reset")
def alert_circuit_breaker_reset() -> dict[str, object]:
    """Reset all outbound circuit breakers back to CLOSED."""
    if service is not None:
        service.reset_circuit_breakers()
    else:
        _fallback_alert_multichannel_dispatcher.reset()
    return {"status": "ok", "message": "Circuit breakers reset to CLOSED"}


@app.get("/alerts/silences")
def alerts_silences_list(
    active_only: bool = False,
) -> dict[str, object]:
    """Return active or all alert silence rules."""
    if service is not None:
        rules = service.get_silence_rules(active_only=active_only)
    else:
        raw_rules = _fallback_silencing_engine.list_silences(active_only=active_only)
        rules = [r.to_dict() for r in raw_rules]
    return {"silences": rules, "count": len(rules)}


@app.post("/alerts/silences")
def alerts_silences_create(payload: CreateSilenceRequest) -> dict[str, object]:
    """Create an alert silence rule."""
    now = time.time()
    starts_at = payload.starts_at if payload.starts_at is not None else now
    if payload.ends_at is not None:
        ends_at = payload.ends_at
    elif payload.duration_seconds is not None:
        ends_at = starts_at + payload.duration_seconds
    else:
        ends_at = starts_at + 3600.0

    matchers = [
        SilenceMatcher(name=m.name, value=m.value, is_regex=m.is_regex)
        for m in payload.matchers
    ]
    rule_kwargs: dict[str, Any] = {
        "matchers": matchers,
        "starts_at": starts_at,
        "ends_at": ends_at,
        "author": payload.author,
        "comment": payload.comment,
        "enabled": True,
    }
    if payload.silence_id:
        rule_kwargs["silence_id"] = payload.silence_id

    silence_rule = AlertSilenceRule(**rule_kwargs)
    if service is not None:
        created = service.add_silence_rule(silence_rule)
    else:
        created = _fallback_silencing_engine.add_silence(silence_rule)
    return {"status": "ok", "silence": created.to_dict()}


@app.delete("/alerts/silences/{silence_id}")
def alerts_silences_delete(silence_id: str) -> dict[str, object]:
    """Delete or cancel an alert silence rule."""
    if service is not None:
        removed = service.remove_silence_rule(silence_id)
    else:
        removed = _fallback_silencing_engine.remove_silence(silence_id)
    if not removed:
        raise HTTPException(
            status_code=404, detail=f"Silence rule '{silence_id}' not found"
        )
    return {"status": "ok", "removed": True, "silence_id": silence_id}


@app.get("/alerts/maintenance")
def alerts_maintenance_list(
    active_only: bool = False,
) -> dict[str, object]:
    """Return active or all scheduled maintenance windows."""
    if service is not None:
        windows = service.get_maintenance_windows(active_only=active_only)
    else:
        raw_windows = _fallback_silencing_engine.list_maintenance_windows(
            active_only=active_only
        )
        windows = [w.to_dict() for w in raw_windows]
    return {"maintenance_windows": windows, "count": len(windows)}


@app.post("/alerts/maintenance")
def alerts_maintenance_create(
    payload: CreateMaintenanceWindowRequest,
) -> dict[str, object]:
    """Schedule a maintenance window for alert suppression."""
    now = time.time()
    starts_at = payload.starts_at if payload.starts_at is not None else now
    if payload.ends_at is not None:
        ends_at = payload.ends_at
    elif payload.duration_seconds is not None:
        ends_at = starts_at + payload.duration_seconds
    else:
        ends_at = starts_at + 7200.0

    mw_kwargs: dict[str, Any] = {
        "name": payload.name,
        "starts_at": starts_at,
        "ends_at": ends_at,
        "suppress_all": payload.suppress_all,
        "affected_rules": payload.affected_rules,
        "author": payload.author,
        "description": payload.description,
        "enabled": True,
    }
    if payload.window_id:
        mw_kwargs["window_id"] = payload.window_id

    window = MaintenanceWindow(**mw_kwargs)
    if service is not None:
        created = service.schedule_maintenance_window(window)
    else:
        created = _fallback_silencing_engine.add_maintenance_window(window)
    return {"status": "ok", "maintenance_window": created.to_dict()}


@app.delete("/alerts/maintenance/{window_id}")
def alerts_maintenance_delete(window_id: str) -> dict[str, object]:
    """Cancel a scheduled maintenance window."""
    if service is not None:
        removed = service.cancel_maintenance_window(window_id)
    else:
        removed = _fallback_silencing_engine.remove_maintenance_window(window_id)
    if not removed:
        raise HTTPException(
            status_code=404, detail=f"Maintenance window '{window_id}' not found"
        )
    return {"status": "ok", "cancelled": True, "window_id": window_id}


@app.get("/alerts/analytics")
def alerts_analytics_summary(
    window_seconds: float = 86400.0,
    slo_target_pct: float = 99.9,
) -> dict[str, object]:
    """Return aggregated incident analytics (MTTD, MTTR, MTBF, and SLO compliance)."""
    if service is not None:
        summary = service.get_incident_analytics(
            window_seconds=window_seconds,
            slo_target_pct=slo_target_pct,
        )
    else:
        summary = _fallback_incident_tracker.get_analytics(
            window_seconds=window_seconds,
            slo_target_pct=slo_target_pct,
        )
    summary["window_seconds"] = window_seconds
    summary["slo_target_pct"] = slo_target_pct
    return summary


@app.get("/alerts/analytics/incidents")
def alerts_analytics_incidents(
    limit: int = 50,
    rule_name: str | None = None,
    active_only: bool = False,
) -> dict[str, object]:
    """Return historical or active incident lifecycle records."""
    if service is not None:
        incidents = service.get_incident_history(
            limit=limit,
            rule_name=rule_name,
            active_only=active_only,
        )
    else:
        if active_only:
            recs = _fallback_incident_tracker.get_active_incidents()
            if rule_name:
                recs = [r for r in recs if r.rule_name == rule_name]
            incidents = [r.to_dict() for r in recs[:limit]]
        else:
            recs = _fallback_incident_tracker.get_history(
                limit=limit, rule_name=rule_name
            )
            incidents = [r.to_dict() for r in recs]
    return {
        "incidents": incidents,
        "count": len(incidents),
        "active_only": active_only,
    }


@app.get("/alerts/analytics/slo")
def alerts_analytics_slo(
    window_seconds: float = 86400.0,
    slo_target_pct: float = 99.9,
) -> dict[str, object]:
    """Return Service Level Objective (SLO) compliance percentages per alert rule."""
    if service is not None:
        report = service.get_slo_compliance_report(
            window_seconds=window_seconds,
            slo_target_pct=slo_target_pct,
        )
    else:
        stats = _fallback_incident_tracker.get_all_rule_stats(
            window_seconds=window_seconds,
            slo_target_pct=slo_target_pct,
        )
        report = {
            "window_seconds": window_seconds,
            "slo_target_pct": slo_target_pct,
            "rules": {name: s.to_dict() for name, s in stats.items()},
        }
    return report


@app.post("/alerts/replay")
async def alerts_replay(
    request: Request,
    dry_run: bool = False,
) -> dict[str, object]:
    """Replay alert events into the active alert history buffer."""
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON payload: {exc}",
        ) from exc

    if not isinstance(body, dict) or "events" not in body:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Payload must be a JSON object containing an 'events' list.",
        )

    raw_events = body.get("events")
    if not isinstance(raw_events, list):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="'events' must be a list of alert objects.",
        )

    parsed_events: list[ReceivedAlertEvent] = []
    for item in raw_events:
        if isinstance(item, dict):
            parsed_events.extend(parse_alert_payload(item))

    if not dry_run:
        history = (
            service.alert_history if service is not None else _fallback_alert_history
        )
        history.record_many(parsed_events)

    return {
        "status": "replayed" if not dry_run else "dry_run",
        "replayed_count": len(parsed_events),
        "dry_run": dry_run,
        "alerts": [e.alertname for e in parsed_events],
    }


@app.get("/alerts/correlation")
def alerts_correlation(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    window_seconds: Annotated[float, Query(ge=1.0, le=86400.0)] = 300.0,
    include_spillover: bool = False,
) -> dict[str, object]:
    """Perform incident root-cause correlation analysis over active alert history."""
    from music_recommender.alerting import AlertCorrelationGraph

    if service is not None:
        report = service.correlate_alert_history(
            limit=limit,
            window_seconds=window_seconds,
            include_spillover=include_spillover,
        )
        return cast(dict[str, object], report.to_dict())

    events = _fallback_alert_history.get_events(limit=limit)
    graph = AlertCorrelationGraph()
    fallback_report = graph.correlate(events, window_seconds=window_seconds)
    return cast(dict[str, object], fallback_report.to_dict())


@app.post("/alerts/correlate")
async def alerts_correlate(
    request: Request,
    window_seconds: float = 300.0,
) -> dict[str, object]:
    """Analyze an arbitrary collection of alert events and attribute root causes."""
    from music_recommender.alerting import AlertCorrelationGraph

    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON payload: {exc}",
        ) from exc

    if not isinstance(body, dict) or "alerts" not in body:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Payload must be a JSON object containing an 'alerts' list.",
        )

    alerts_list = body.get("alerts")
    if not isinstance(alerts_list, list):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="'alerts' must be a list of alert notifications.",
        )

    graph = AlertCorrelationGraph()
    report = graph.correlate(alerts_list, window_seconds=window_seconds)
    return report.to_dict()


class TraceCorrelationRequest(BaseModel):
    """Payload for correlating an alert or incident with candidate traces."""

    model_config = ConfigDict(extra="forbid")

    alert_name: str = Field(..., min_length=1, max_length=128)
    timestamp: float | None = Field(default=None, ge=0.0)
    window_seconds: float = Field(default=300.0, ge=1.0, le=86400.0)
    incident_id: str | None = Field(default=None, max_length=64)


@app.get("/traces")
def get_traces(
    trace_id: str | None = None,
    name: str | None = None,
    status: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """Search buffered execution spans."""
    lim = max(1, min(limit, 1000))
    if service is not None:
        spans = service.search_spans(
            trace_id=trace_id, name=name, status=status, limit=lim
        )
    else:
        from music_recommender.tracing import get_global_tracer

        spans = get_global_tracer().get_spans(
            trace_id=trace_id, name=name, status=status, limit=lim
        )
    return {
        "count": len(spans),
        "spans": [s.to_dict() for s in spans],
    }


@app.get("/traces/export/otlp")
def export_traces_otlp(
    trace_id: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """Export stored spans into canonical OpenTelemetry JSON format."""
    lim = max(1, min(limit, 1000))
    if service is not None:
        return service.export_otlp_traces(trace_id=trace_id, limit=lim)
    from music_recommender.tracing import get_global_tracer

    return get_global_tracer().to_otlp_export(trace_id=trace_id, limit=lim)


@app.get("/traces/{trace_id}")
def get_trace_by_id(trace_id: str) -> dict[str, Any]:
    """Retrieve all spans belonging to a trace, ordered chronologically."""
    tid = trace_id.strip().lower()
    if service is not None:
        spans = service.get_trace(tid)
    else:
        from music_recommender.tracing import get_global_tracer

        spans = get_global_tracer().get_trace(tid)

    if not spans:
        raise HTTPException(
            status_code=404,
            detail=f"Trace '{trace_id}' not found.",
        )
    return {
        "trace_id": tid,
        "span_count": len(spans),
        "spans": [s.to_dict() for s in spans],
    }


@app.post("/traces/correlate/alert")
def correlate_alert_traces(req: TraceCorrelationRequest) -> dict[str, Any]:
    """Correlate an alert or incident with candidate traces and error spans."""
    if service is not None:
        result = service.correlate_alert_traces(
            alert_name=req.alert_name,
            timestamp=req.timestamp,
            window_seconds=req.window_seconds,
            incident_id=req.incident_id,
        )
    else:
        from music_recommender.tracing import (
            AlertTraceCorrelator,
            get_global_tracer,
        )

        correlator = AlertTraceCorrelator(get_global_tracer())
        result = correlator.correlate(
            alert_name=req.alert_name,
            timestamp=req.timestamp,
            window_seconds=req.window_seconds,
            incident_id=req.incident_id,
        )
    return result.to_dict()


@app.get("/maintenance/status")
def maintenance_status() -> dict[str, object]:
    """Return the maintenance worker status and metrics if active."""
    svc = get_service()
    status = svc.maintenance_status()
    if status is None:
        return {"active": False, "message": "Maintenance worker not configured"}
    return {"active": True, **status}


class TriggerFoldRequest(BaseModel):
    """Request body for triggering a manual maintenance fold."""

    model_config = {"extra": "forbid"}


@app.post("/maintenance/trigger")
def trigger_fold(payload: TriggerFoldRequest | None = None) -> dict[str, object]:
    """Trigger an immediate bandit feedback fold (manual sweep)."""
    svc = get_service()
    try:
        result = svc.trigger_maintenance_sweep()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fold failed: {e}") from e
    return {"success": True, **result}


@app.get("/metadata")
def metadata() -> dict[str, object]:
    """Return loaded artifact metadata."""
    return get_service().metadata()


@app.get("/evaluation/ablation-summary")
def ablation_summary() -> dict[str, object]:
    """Return the persisted aggregated ablation-importance summary."""
    try:
        return load_ablation_summary_report(ABLATION_SUMMARY_PATH)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="No aggregated ablation summary found. Run "
            "`music_recommender.cli ablation-summary` first.",
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/popular-artists")
def popular_artists(top_k: PositiveTopK = 10) -> dict[str, object]:
    """Return globally popular artists."""
    try:
        return get_service().popular_artists(top_k=top_k)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/catalog/artists")
def browse_artists(
    query: OptionalCatalogText = None,
    genre: OptionalCatalogText = None,
    mood_tag: OptionalCatalogText = None,
    country: OptionalCatalogText = None,
    era: OptionalCatalogText = None,
    offset: CatalogOffset = 0,
    limit: CatalogLimit = 25,
) -> dict[str, object]:
    """Search and page through artists available to the recommender."""
    try:
        return get_service().browse_artists(
            query=query,
            genre=genre,
            mood_tag=mood_tag,
            country=country,
            era=era,
            offset=offset,
            limit=limit,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/recommend/user/{user_id}")
def recommend_user(
    user_id: RequestText,
    top_k: PositiveTopK = 10,
    include_listened: bool = False,
    diversity: UnitInterval = 0.0,
    popularity_penalty: UnitInterval = 0.0,
    novelty_weight: UnitInterval = 0.0,
    content_weight: UnitInterval = DEFAULT_CONTENT_WEIGHT,
    explain: bool = False,
    record_feedback: bool = False,
    context: str | None = None,
) -> dict[str, object]:
    """Return artist recommendations for a user.

    When ``record_feedback`` is set and the user is served via the cold-start
    bandit branch, one feedback record per positive-weight policy arm is
    appended to the bandit feedback journal. ``context`` optionally carries the
    cold-start feature vector observed for this request, so the recorded
    feedback is contextual instead of the neutral vector.
    """
    try:
        parsed_context: list[float] | None = None
        if context is not None:
            parsed_context = [
                float(value.strip()) for value in context.split(",") if value.strip()
            ]
            if not parsed_context:
                raise ValueError("Serve context must be a non-empty vector.")
        return get_service().recommend_user(
            user_id=user_id,
            top_k=top_k,
            include_listened=include_listened,
            diversity=diversity,
            popularity_penalty=popularity_penalty,
            novelty_weight=novelty_weight,
            content_weight=content_weight,
            explain=explain,
            record_feedback=record_feedback,
            context=parsed_context,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/recommend/profile")
def recommend_profile(request: ProfileRecommendationRequest) -> dict[str, object]:
    """Return recommendations from favorite artists and metadata preferences."""
    try:
        return get_service().recommend_profile(
            artist_ids=request.artist_ids,
            genres=request.genres,
            mood_tags=request.mood_tags,
            top_k=request.top_k,
            explain=request.explain,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/recommend/session")
def recommend_session(request: SessionRecommendationRequest) -> dict[str, object]:
    """Return session recommendations from short-term taste signals."""
    try:
        return get_service().recommend_session(
            artist_ids=request.artist_ids,
            genres=request.genres,
            mood_tags=request.mood_tags,
            user_id=request.user_id,
            top_k=request.top_k,
            exclude_artist_ids=request.exclude_artist_ids,
            include_listened=request.include_listened,
            diversity=request.diversity,
            popularity_penalty=request.popularity_penalty,
            novelty_weight=request.novelty_weight,
            content_weight=request.content_weight,
            explain=request.explain,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/similar-artists/{artist_id}")
def similar_artists(
    artist_id: RequestText,
    top_k: PositiveTopK = 10,
    method: SimilarityMethod = "als",
    content_weight: UnitInterval = DEFAULT_CONTENT_WEIGHT,
    explain: bool = False,
) -> dict[str, object]:
    """Return artists similar to a selected artist."""
    try:
        return get_service().similar_artists(
            artist_id=artist_id,
            top_k=top_k,
            method=method,
            content_weight=content_weight,
            explain=explain,
        )
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/content-similar-artists/{artist_id}")
def content_similar_artists(
    artist_id: RequestText,
    top_k: PositiveTopK = 10,
    explain: bool = False,
) -> dict[str, object]:
    """Return artists similar to a selected artist by metadata only."""
    try:
        return get_service().content_similar_artists(
            artist_id=artist_id,
            top_k=top_k,
            explain=explain,
        )
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/recommend/user/{user_id}/ltr")
def recommend_user_ltr(
    user_id: RequestText,
    top_k: PositiveTopK = 10,
    include_listened: bool = False,
    diversity: UnitInterval = 0.0,
    popularity_penalty: UnitInterval = 0.0,
    novelty_weight: UnitInterval = 0.0,
) -> dict[str, object]:
    """Return LTR re-ranked artist recommendations for a user."""
    try:
        return get_service().recommend_user_ltr(
            user_id=user_id,
            top_k=top_k,
            include_listened=include_listened,
            diversity=diversity,
            popularity_penalty=popularity_penalty,
            novelty_weight=novelty_weight,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/tracks/recommend/{user_id}")
def recommend_tracks(
    user_id: RequestText,
    top_k: PositiveTopK = 10,
    include_listened: bool = False,
    diversity: UnitInterval = 0.0,
    popularity_penalty: UnitInterval = 0.0,
    novelty_weight: UnitInterval = 0.0,
    explain: bool = False,
    method: Literal["similarity", "hybrid"] = "similarity",
    content_weight: UnitInterval | None = None,
    ltr: bool = False,
) -> dict[str, object]:
    """Return track recommendations for a user with audio-feature similarity.

    The ``hybrid`` method blends collaborative artist taste with the
    audio-feature content scores.
    """
    try:
        return get_service().recommend_tracks(
            user_id=user_id,
            top_k=top_k,
            include_listened=include_listened,
            diversity=diversity,
            popularity_penalty=popularity_penalty,
            novelty_weight=novelty_weight,
            explain=explain,
            method=method,
            content_weight=content_weight,
            ltr=ltr,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/tracks/recommend/{user_id}/ltr")
def recommend_tracks_ltr(
    user_id: RequestText,
    top_k: PositiveTopK = 10,
    include_listened: bool = False,
    diversity: UnitInterval = 0.0,
    popularity_penalty: UnitInterval = 0.0,
    novelty_weight: UnitInterval = 0.0,
    explain: bool = False,
    method: Literal["similarity", "hybrid"] = "similarity",
    content_weight: UnitInterval | None = None,
) -> dict[str, object]:
    """Return LTR re-ranked track recommendations for a user."""
    try:
        return get_service().recommend_tracks_ltr(
            user_id=user_id,
            top_k=top_k,
            include_listened=include_listened,
            diversity=diversity,
            popularity_penalty=popularity_penalty,
            novelty_weight=novelty_weight,
            explain=explain,
            method=method,
            content_weight=content_weight,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/tracks/similar/{track_id}")
def similar_tracks(
    track_id: RequestText,
    top_k: PositiveTopK = 10,
) -> dict[str, object]:
    """Return tracks similar to a selected track by audio features."""
    try:
        return get_service().similar_tracks(
            track_id=track_id,
            top_k=top_k,
        )
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/tracks/popular")
def popular_tracks(top_k: PositiveTopK = 10) -> dict[str, object]:
    """Return globally popular tracks from the track data."""
    try:
        return get_service().popular_tracks(top_k=top_k)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/tracks/catalog")
def browse_tracks(
    query: OptionalCatalogText = None,
    artist: OptionalCatalogText = None,
    offset: CatalogOffset = 0,
    limit: CatalogLimit = 25,
) -> dict[str, object]:
    """Search and page through tracks available to the recommender."""
    try:
        return get_service().browse_tracks(
            query=query,
            artist=artist,
            offset=offset,
            limit=limit,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/bandit/status")
def bandit_status() -> dict[str, object]:
    """Return the cold-start bandit lifecycle snapshot."""
    service = get_service()
    status = service.bandit_status()
    status["context_features"] = list(service.context_features)
    return status


class BanditUpdateRequest(BaseModel):
    """Optional validation body for folding bandit feedback."""

    model_config = ConfigDict(strict=True, extra="forbid")

    context_features: list[str] | None = Field(
        default=None,
        max_length=MAX_REQUEST_VALUES,
        description=(
            "Expected context feature names; verified against the state's "
            "recorded set before folding."
        ),
    )
    gamma: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Optional recency discount factor gamma in range (0, 1].",
    )


@app.post("/bandit/update")
def bandit_update(
    payload: BanditUpdateRequest | None = None,
) -> dict[str, object]:
    """Fold pending served feedback into the persisted bandit state."""
    try:
        return get_service().sweep_bandit_feedback(
            context_features=(
                payload.context_features if payload is not None else None
            ),
            gamma=(payload.gamma if payload is not None else None),
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=f"Bandit state not found: {error}",
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class BanditSnapshotRequest(BaseModel):
    """Optional payload for creating a bandit state snapshot."""

    model_config = ConfigDict(strict=True, extra="forbid")

    label: str | None = Field(
        default=None,
        max_length=64,
        description="Optional human-readable label for the snapshot.",
    )


@app.get("/bandit/snapshots")
def list_bandit_snapshots() -> dict[str, object]:
    """List persisted bandit state snapshots sorted newest first."""
    snapshots = get_service().list_bandit_snapshots()
    return {
        "snapshots": snapshots,
        "count": len(snapshots),
    }


@app.post("/bandit/snapshots", status_code=201)
def create_bandit_snapshot(
    payload: BanditSnapshotRequest | None = None,
) -> dict[str, object]:
    """Create a new timestamped snapshot of the active bandit state."""
    try:
        path = get_service().create_bandit_snapshot(
            label=payload.label if payload is not None else None
        )
        return {
            "created": True,
            "filename": path.name,
            "path": str(path),
        }
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=f"Bandit state not found: {error}",
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/bandit/drift")
def get_bandit_drift(
    reference: str | None = Query(
        default=None,
        description=(
            "Optional snapshot path or filename to compare against; "
            "defaults to latest snapshot."
        ),
    ),
) -> dict[str, object]:
    """Compute drift between reference snapshot and current state."""
    try:
        service = get_service()
        ref_path = None
        if reference is not None:
            ref_candidate = Path(reference)
            if not ref_candidate.is_file():
                candidate = BANDIT_SNAPSHOTS_DIR / reference
                if candidate.is_file():
                    ref_candidate = candidate
            ref_path = ref_candidate
        return service.compute_bandit_drift(reference_path=ref_path)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=f"State or reference snapshot not found: {error}",
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class BanditChampionTagRequest(BaseModel):
    """Request payload for tagging a snapshot as champion."""

    model_config = ConfigDict(strict=True, extra="forbid")

    snapshot_path: str = Field(
        description="Snapshot filename or full path to pin as champion.",
    )


class BanditDriftSafetyRequest(BaseModel):
    """Request payload for evaluating bandit drift safety."""

    model_config = ConfigDict(strict=True, extra="forbid")

    reference_snapshot: str | None = Field(
        default=None,
        description="Optional path or filename of reference snapshot.",
    )
    max_l2_drift: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional maximum L2 drift threshold override.",
    )
    min_cosine_similarity: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional minimum cosine similarity threshold override.",
    )
    max_reward_drop: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional maximum reward drop threshold override.",
    )
    allow_dominant_arm_change: bool = Field(
        default=True,
        description="Whether to permit changes in dominant arm without violation.",
    )


class BanditRollbackRequest(BaseModel):
    """Request payload for rolling back bandit state to champion or snapshot."""

    model_config = ConfigDict(strict=True, extra="forbid")

    snapshot_path: str | None = Field(
        default=None,
        description="Optional explicit snapshot path or filename to restore.",
    )
    update_active_policy: bool = Field(
        default=True,
        description="Whether to reload serving cold-start policy in memory.",
    )


@app.post("/bandit/snapshots/champion")
def bandit_tag_champion_snapshot(
    payload: BanditChampionTagRequest,
) -> dict[str, object]:
    """Tag a persisted bandit snapshot as the verified production champion."""
    try:
        srv = get_service()
        return srv.tag_champion_snapshot(snapshot_path=payload.snapshot_path)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/bandit/snapshots/champion")
def bandit_get_champion() -> dict[str, object]:
    """Get active champion snapshot metadata."""
    srv = get_service()
    champ = srv.get_champion_snapshot()
    if champ is None:
        raise HTTPException(status_code=404, detail="No champion snapshot found.")
    return champ


@app.post("/bandit/drift/safety")
def bandit_drift_safety(
    payload: BanditDriftSafetyRequest | None = None,
) -> dict[str, object]:
    """Evaluate drift safety between active state and reference snapshot."""
    try:
        srv = get_service()
        req = payload or BanditDriftSafetyRequest()
        thresholds: DriftSafetyThresholds | None = None
        if (
            req.max_l2_drift is not None
            or req.min_cosine_similarity is not None
            or req.max_reward_drop is not None
            or not req.allow_dominant_arm_change
        ):
            base_thresh = getattr(srv, "drift_thresholds", None)
            base_l2 = base_thresh.max_l2_drift if base_thresh else 0.5
            base_cos = base_thresh.min_cosine_similarity if base_thresh else 0.8
            base_drop = base_thresh.max_reward_drop if base_thresh else 0.2
            thresholds = DriftSafetyThresholds(
                max_l2_drift=(
                    req.max_l2_drift if req.max_l2_drift is not None else base_l2
                ),
                min_cosine_similarity=(
                    req.min_cosine_similarity
                    if req.min_cosine_similarity is not None
                    else base_cos
                ),
                max_reward_drop=(
                    req.max_reward_drop
                    if req.max_reward_drop is not None
                    else base_drop
                ),
                allow_dominant_arm_change=req.allow_dominant_arm_change,
            )
        return srv.evaluate_bandit_drift_safety(
            reference_path=req.reference_snapshot,
            thresholds=thresholds,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/bandit/rollback")
def bandit_rollback(
    payload: BanditRollbackRequest | None = None,
) -> dict[str, object]:
    """Roll back the active bandit state to champion or specified snapshot."""
    try:
        srv = get_service()
        req = payload or BanditRollbackRequest()
        return srv.rollback_bandit_state(
            snapshot_path=req.snapshot_path,
            update_active_policy=req.update_active_policy,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/bandit/observability")
def bandit_observability(
    include_ope: bool = Query(
        default=False,
        description="Whether to run and attach off-policy evaluation.",
    ),
) -> dict[str, object]:
    """Return consolidated bandit observability diagnostics and telemetry."""
    try:
        return get_service().bandit_observability(include_ope=include_ope)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=f"Resource not found: {error}",
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class BanditOpeRequest(BaseModel):
    """Optional validation body for off-policy evaluation."""

    model_config = ConfigDict(strict=True, extra="forbid")

    feedback_journal_path: str | None = Field(
        default=None,
        description="Optional path to logged feedback journal.",
    )
    target_policy: str | dict[str, float] | None = Field(
        default=None,
        description=(
            "Candidate policy algorithm ('linucb', 'thompson_sampling', "
            "'epsilon_greedy'), arm name, or static weights dict."
        ),
    )
    min_propensity: float = Field(
        default=0.01,
        gt=0.0,
        le=1.0,
        description="Minimum propensity clipping threshold.",
    )
    ridge_lambda: float = Field(
        default=1.0,
        gt=0.0,
        description="Ridge regression L2 regularization for Direct Method.",
    )


class BanditCompareRequest(BaseModel):
    """Optional payload for multi-policy comparative benchmarking."""

    model_config = ConfigDict(strict=True, extra="forbid")

    policies: list[str | dict[str, object]] | None = Field(
        default=None,
        description="List of policy names or spec dicts to benchmark.",
    )
    top_k: int = Field(
        default=5,
        gt=0,
        le=MAX_API_RESULTS,
        description="Number of recommendations per cold-start user.",
    )
    rounds: int = Field(
        default=20,
        gt=0,
        le=500,
        description="Number of simulation rounds.",
    )
    seed: int = Field(
        default=42,
        description="RNG seed for simulation.",
    )
    holdout_ratio: float = Field(
        default=0.5,
        gt=0.0,
        lt=1.0,
        description="Fraction of users held out for evaluation.",
    )


class BanditDerivePolicyRequest(BaseModel):
    """Payload for deriving cold-start serving weights."""

    model_config = ConfigDict(strict=True, extra="forbid")

    from_state: str | None = Field(
        default=None,
        description="Optional path to a bandit state snapshot JSON.",
    )
    report_path: str | None = Field(
        default=None,
        description="Optional path to a bandit simulation report JSON.",
    )
    temperature: float = Field(
        default=1.0,
        gt=0.0,
        description="Softmax temperature for arm weights.",
    )
    temperature_decay: float = Field(
        default=0.0,
        ge=0.0,
        description="Annealing decay rate lambda >= 0.",
    )
    min_temperature: float = Field(
        default=0.05,
        gt=0.0,
        description="Minimum temperature floor under annealing schedule.",
    )
    persist: bool = Field(
        default=False,
        description="Whether to persist derived policy to default serving location.",
    )


@app.post("/bandit/evaluate/off-policy")
def bandit_evaluate_off_policy(
    payload: BanditOpeRequest | None = None,
) -> dict[str, object]:
    """Evaluate candidate policy offline on logged feedback using OPE."""
    try:
        service = get_service()
        req = payload or BanditOpeRequest()
        return service.evaluate_bandit_off_policy(
            target_policy=req.target_policy,
            feedback_journal_path=req.feedback_journal_path,
            min_propensity=req.min_propensity,
            ridge_lambda=req.ridge_lambda,
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=f"Feedback journal or policy not found: {error}",
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/bandit/evaluate/compare")
def bandit_evaluate_compare(
    payload: BanditCompareRequest | None = None,
) -> dict[str, object]:
    """Benchmark multiple contextual bandit policies on identical holdouts."""
    try:
        service = get_service()
        req = payload or BanditCompareRequest()
        return service.compare_bandit_policies(
            policies=req.policies,
            top_k=req.top_k,
            rounds=req.rounds,
            seed=req.seed,
            holdout_ratio=req.holdout_ratio,
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=f"Interactions data not found: {error}",
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/bandit/policy/derive")
def bandit_policy_derive(
    payload: BanditDerivePolicyRequest | None = None,
) -> dict[str, object]:
    """Derive cold-start serving weights with optional temperature annealing."""
    try:
        service = get_service()
        req = payload or BanditDerivePolicyRequest()
        persist_path = COLD_START_POLICY_PATH if req.persist else None

        if req.report_path is not None:
            report_data = load_bandit_report(req.report_path)
            derived = derive_cold_start_policy(
                report_data,
                temperature=req.temperature,
                temperature_decay=req.temperature_decay,
                min_temperature=req.min_temperature,
            )
            if persist_path is not None:
                service.cold_start_policy = derived
            source = f"report:{req.report_path}"
        else:
            derived = service.derive_cold_start_policy_from_state(
                state_path=req.from_state,
                temperature=req.temperature,
                temperature_decay=req.temperature_decay,
                min_temperature=req.min_temperature,
                persist_path=persist_path,
                update_active_policy=req.persist,
            )
            source = (
                f"state:{req.from_state}"
                if req.from_state is not None
                else "active_state"
            )

        return {
            "source": source,
            "policy": derived,
            "temperature": req.temperature,
            "temperature_decay": req.temperature_decay,
            "min_temperature": req.min_temperature,
            "persisted": req.persist,
        }
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=f"Source state or report not found: {error}",
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class TenantTierUpdateRequest(BaseModel):
    """Payload for updating a tenant's rate-limit and quota tier."""

    model_config = ConfigDict(extra="forbid")

    tier: str


@app.get("/ratelimit/stats")
def get_ratelimit_stats() -> dict[str, Any]:
    """Return aggregate rate-limiter telemetry and active tenant quotas."""
    if service is not None:
        return service.get_rate_limit_stats()
    from music_recommender.ratelimit import get_global_rate_limiter

    return get_global_rate_limiter().get_stats()


@app.get("/ratelimit/tenants/{tenant_id}")
def get_tenant_quota(tenant_id: str) -> dict[str, Any]:
    """Return detailed rate-limit and daily quota usage for a tenant."""
    tid = tenant_id.strip()
    if not tid:
        raise HTTPException(status_code=422, detail="tenant_id must be non-empty")
    if service is not None:
        return service.get_tenant_quota(tid)
    from music_recommender.ratelimit import get_global_rate_limiter

    return get_global_rate_limiter().get_tenant_usage(tid)


@app.post("/ratelimit/tenants/{tenant_id}/tier")
def update_tenant_tier(
    tenant_id: str,
    payload: TenantTierUpdateRequest,
) -> dict[str, Any]:
    """Assign a rate-limit tier (free, pro, enterprise) to a tenant."""
    from music_recommender.ratelimit import TenantTier, get_global_rate_limiter

    tid = tenant_id.strip()
    if not tid:
        raise HTTPException(status_code=422, detail="tenant_id must be non-empty")
    try:
        resolved_tier = TenantTier(payload.tier.strip().lower())
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported tier '{payload.tier}'. Expected: free, pro, enterprise."
            ),
        ) from error

    if service is not None:
        return service.set_tenant_tier(tid, resolved_tier)
    engine = get_global_rate_limiter()
    policy = engine.set_tenant_tier(tid, resolved_tier)
    return {"policy": policy.to_dict(), "usage": engine.get_tenant_usage(tid)}


@app.post("/ratelimit/tenants/{tenant_id}/unblock")
def unblock_tenant_endpoint(tenant_id: str) -> dict[str, Any]:
    """Lift a quarantine block on a tenant and clear recent violations."""
    tid = tenant_id.strip()
    if not tid:
        raise HTTPException(status_code=422, detail="tenant_id must be non-empty")
    if service is not None:
        return service.unblock_tenant(tid)
    from music_recommender.ratelimit import get_global_rate_limiter

    engine = get_global_rate_limiter()
    was_blocked = engine.unblock_tenant(tid)
    return {
        "tenant_id": tid,
        "unblocked": True,
        "was_blocked": was_blocked,
        "usage": engine.get_tenant_usage(tid),
    }


class CanaryConfigureRequest(BaseModel):
    """Payload for updating shadow deployment and canary routing policy."""

    model_config = ConfigDict(extra="forbid")

    canary_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    shadow_enabled: bool | None = None
    shadow_sample_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    candidate_version: str | None = None
    mode: str | None = None


class CanaryEvaluateRequest(BaseModel):
    """Payload for evaluating online A/B canary guardrails."""

    model_config = ConfigDict(extra="forbid")

    auto_rollback: bool = True


class CanaryRollbackRequest(BaseModel):
    """Payload for manually rolling back canary/shadow traffic."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="manual_rollback", min_length=1)


@app.get("/canary/status")
def get_canary_status_endpoint() -> dict[str, Any]:
    """Return active shadow/canary policy, arm metrics, and evaluation."""
    if service is not None:
        return service.get_canary_status()
    from music_recommender.canary import get_global_canary_router

    return get_global_canary_router().get_status()


@app.post("/canary/configure")
def configure_canary_endpoint(payload: CanaryConfigureRequest) -> dict[str, Any]:
    """Update canary traffic weight, shadow sampling, or deployment mode."""
    from music_recommender.canary import DeploymentMode, get_global_canary_router

    resolved_mode: DeploymentMode | None = None
    if payload.mode is not None:
        try:
            resolved_mode = DeploymentMode(payload.mode.strip().lower())
        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported deployment mode '{payload.mode}'.",
            ) from error

    if service is not None:
        return service.configure_canary(
            canary_weight=payload.canary_weight,
            shadow_enabled=payload.shadow_enabled,
            shadow_sample_rate=payload.shadow_sample_rate,
            candidate_version=payload.candidate_version,
            mode=resolved_mode,
        )
    router = get_global_canary_router()
    router.update_policy(
        canary_weight=payload.canary_weight,
        shadow_enabled=payload.shadow_enabled,
        shadow_sample_rate=payload.shadow_sample_rate,
        candidate_version=payload.candidate_version,
        mode=resolved_mode,
    )
    return router.get_status()


@app.post("/canary/evaluate")
def evaluate_canary_endpoint(
    payload: CanaryEvaluateRequest | None = None,
) -> dict[str, Any]:
    """Evaluate online A/B guardrails and optionally trigger auto-rollback."""
    req = payload or CanaryEvaluateRequest()
    if service is not None:
        return service.evaluate_canary_guardrails(auto_rollback=req.auto_rollback)
    from music_recommender.canary import get_global_canary_router

    router = get_global_canary_router()
    evaluation = router.evaluate_guardrails(auto_rollback=req.auto_rollback)
    return {"evaluation": evaluation.to_dict(), "policy": router.policy.to_dict()}


@app.post("/canary/rollback")
def rollback_canary_endpoint(
    payload: CanaryRollbackRequest | None = None,
) -> dict[str, Any]:
    """Immediately roll back canary/shadow traffic to champion."""
    req = payload or CanaryRollbackRequest()
    if service is not None:
        return service.rollback_canary(reason=req.reason)
    from music_recommender.canary import get_global_canary_router

    router = get_global_canary_router()
    policy = router.rollback(reason=req.reason)
    return {"rolled_back": True, "reason": req.reason, "policy": policy.to_dict()}


@app.post("/canary/promote")
def promote_canary_endpoint() -> dict[str, Any]:
    """Promote the canary candidate to 100% serving traffic."""
    if service is not None:
        return service.promote_canary()
    from music_recommender.canary import get_global_canary_router

    router = get_global_canary_router()
    policy = router.promote()
    return {"promoted": True, "policy": policy.to_dict()}


class DriftBaselineRequest(BaseModel):
    """Payload for registering a feature baseline distribution."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str = Field(..., min_length=1)
    values: list[float] = Field(..., min_length=1)
    bins: int = Field(default=10, ge=2, le=100)


class DriftObserveRequest(BaseModel):
    """Payload for recording feature observations for drift detection."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str = Field(..., min_length=1)
    values: list[float] = Field(..., min_length=1)


class DriftEvaluateRequest(BaseModel):
    """Payload for evaluating feature drift and embedding staleness."""

    model_config = ConfigDict(extra="forbid")

    record_trigger: bool = True


class DriftAcknowledgeRequest(BaseModel):
    """Payload for acknowledging retraining completion."""

    model_config = ConfigDict(extra="forbid")

    clear_observations: bool = True


@app.get("/drift/status")
def get_drift_status_endpoint() -> dict[str, Any]:
    """Return feature drift baselines, observation counts, and staleness."""
    if service is not None:
        return service.get_feature_drift_status()
    from music_recommender.feature_drift import get_global_drift_monitor

    return get_global_drift_monitor().get_status()


@app.post("/drift/baseline")
def register_drift_baseline_endpoint(
    payload: DriftBaselineRequest,
) -> dict[str, Any]:
    """Register a reference baseline distribution for a monitored feature."""
    try:
        if service is not None:
            return service.register_feature_baseline(
                payload.feature_name,
                payload.values,
                bins=payload.bins,
            )
        from music_recommender.feature_drift import get_global_drift_monitor

        baseline = get_global_drift_monitor().register_baseline(
            payload.feature_name,
            payload.values,
            bins=payload.bins,
        )
        return baseline.to_dict()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/drift/observe")
def record_drift_observations_endpoint(
    payload: DriftObserveRequest,
) -> dict[str, Any]:
    """Record recent observations for a monitored feature."""
    try:
        if service is not None:
            return service.record_feature_observations(
                payload.feature_name,
                payload.values,
            )
        from music_recommender.feature_drift import get_global_drift_monitor

        count = get_global_drift_monitor().record_observations(
            payload.feature_name,
            payload.values,
        )
        return {"feature_name": payload.feature_name, "observation_count": count}
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/drift/evaluate")
def evaluate_drift_endpoint(
    payload: DriftEvaluateRequest | None = None,
) -> dict[str, Any]:
    """Evaluate feature drift, embedding staleness, and retrain recommendation."""
    req = payload or DriftEvaluateRequest()
    if service is not None:
        return service.drift_monitor.evaluate_drift(record_trigger=req.record_trigger)
    from music_recommender.feature_drift import get_global_drift_monitor

    return get_global_drift_monitor().evaluate_drift(record_trigger=req.record_trigger)


@app.post("/drift/acknowledge-retrain")
def acknowledge_retrain_endpoint(
    payload: DriftAcknowledgeRequest | None = None,
) -> dict[str, Any]:
    """Acknowledge retraining completion and start the retrain cooldown window."""
    req = payload or DriftAcknowledgeRequest()
    if service is not None:
        return service.acknowledge_retrain(clear_observations=req.clear_observations)
    from music_recommender.feature_drift import get_global_drift_monitor

    return get_global_drift_monitor().acknowledge_retrain(
        clear_observations=req.clear_observations
    )


class RegionRegisterRequest(BaseModel):
    """Payload for registering a regional serving endpoint."""

    model_config = ConfigDict(extra="forbid")

    region_id: str = Field(..., min_length=1)
    endpoint_url: str = Field(..., min_length=1)
    priority: int = Field(default=1, ge=1)
    weight: float = Field(default=1.0, gt=0.0)


class ReplicationSyncRequest(BaseModel):
    """Payload for syncing model artifacts across regional edge caches."""

    model_config = ConfigDict(extra="forbid")

    region_id: str | None = None
    model_version: str | None = None


class GeoRouteRequest(BaseModel):
    """Payload for requesting a geo-failover routing decision."""

    model_config = ConfigDict(extra="forbid")

    preferred_region: str | None = None


@app.get("/replication/status")
def get_replication_status_endpoint() -> dict[str, Any]:
    """Return active manifest, regional edge cache status, and failover stats."""
    if service is not None:
        return service.get_replication_status()
    from music_recommender.replication import get_global_replicator

    return get_global_replicator().get_status()


@app.post("/replication/regions")
def register_replication_region_endpoint(
    payload: RegionRegisterRequest,
) -> dict[str, Any]:
    """Register or update a regional serving endpoint."""
    try:
        if service is not None:
            return service.register_replication_region(
                payload.region_id,
                payload.endpoint_url,
                priority=payload.priority,
                weight=payload.weight,
            )
        from music_recommender.replication import get_global_replicator

        rep = get_global_replicator()
        endpoint = rep.register_region(
            payload.region_id,
            payload.endpoint_url,
            priority=payload.priority,
            weight=payload.weight,
        )
        return endpoint.to_dict(rep._manifest)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/replication/sync")
def sync_replication_endpoint(
    payload: ReplicationSyncRequest | None = None,
) -> dict[str, Any]:
    """Publish optional model_version and sync regional edge caches."""
    req = payload or ReplicationSyncRequest()
    try:
        if service is not None:
            if req.model_version is not None:
                service.replicator.publish_manifest(req.model_version)
            return service.sync_replication_regions(region_id=req.region_id)
        from music_recommender.replication import get_global_replicator

        rep = get_global_replicator()
        if req.model_version is not None:
            rep.publish_manifest(req.model_version)
        if req.region_id is not None:
            return rep.sync_region(req.region_id).to_dict(rep._manifest)
        return rep.sync_all_regions()
    except (ValueError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/replication/route")
def route_geo_endpoint(
    payload: GeoRouteRequest | None = None,
) -> dict[str, Any]:
    """Select optimal healthy serving region with automatic geo-failover."""
    req = payload or GeoRouteRequest()
    try:
        if service is not None:
            return service.route_geo_request(preferred_region=req.preferred_region)
        from music_recommender.replication import get_global_replicator

        return (
            get_global_replicator()
            .route_request(preferred_region=req.preferred_region)
            .to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class UserPreferenceUpdateRequest(BaseModel):
    """Payload for updating user preference overrides."""

    model_config = ConfigDict(extra="forbid")

    boosted_genres: dict[str, float] | None = None
    muted_genres: list[str] | None = None
    boosted_moods: dict[str, float] | None = None
    blocked_artists: list[str] | None = None
    content_weight_override: float | None = Field(default=None, ge=0.0, le=1.0)


class CounterfactualRequest(BaseModel):
    """Payload for generating counterfactual recourse for a target artist."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(..., min_length=1)
    artist_id: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    top_cutoff_score: float = Field(default=1.0, ge=0.0)
    genres: str | None = None
    mood_tags: str | None = None
    score: float = 0.0


@app.get("/explain/preferences/{user_id}")
def get_user_preferences_endpoint(user_id: str) -> dict[str, Any]:
    """Return user preference override profile."""
    try:
        if service is not None:
            return service.get_user_preferences(user_id)
        from music_recommender.explainability import get_global_explainability_engine

        return (
            get_global_explainability_engine().get_user_preferences(user_id).to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/explain/preferences/{user_id}")
def update_user_preferences_endpoint(
    user_id: str,
    payload: UserPreferenceUpdateRequest,
) -> dict[str, Any]:
    """Create or update user preference overrides."""
    try:
        if service is not None:
            return service.set_user_preferences(
                user_id,
                boosted_genres=payload.boosted_genres,
                muted_genres=payload.muted_genres,
                boosted_moods=payload.boosted_moods,
                blocked_artists=payload.blocked_artists,
                content_weight_override=payload.content_weight_override,
            )
        from music_recommender.explainability import get_global_explainability_engine

        return (
            get_global_explainability_engine()
            .set_user_preferences(
                user_id,
                boosted_genres=payload.boosted_genres,
                muted_genres=payload.muted_genres,
                boosted_moods=payload.boosted_moods,
                blocked_artists=payload.blocked_artists,
                content_weight_override=payload.content_weight_override,
            )
            .to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/explain/graph/{user_id}")
def get_explanation_graph_endpoint(
    user_id: str,
    top_k: int = Query(default=5, ge=1, le=50),
) -> dict[str, Any]:
    """Return an interactive explanation graph for a user's recommendations."""
    try:
        if service is not None:
            return service.explain_recommendation_graph(user_id, top_k=top_k)
        from music_recommender.explainability import get_global_explainability_engine

        return get_global_explainability_engine().build_explanation_graph(user_id, [])
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/explain/counterfactual")
def generate_counterfactual_endpoint(
    payload: CounterfactualRequest,
) -> dict[str, Any]:
    """Generate actionable counterfactual recourse suggestions for a target artist."""
    try:
        if service is not None:
            return service.generate_counterfactual_recourse(
                payload.user_id,
                payload.artist_id,
                top_k=payload.top_k,
            )
        from music_recommender.explainability import get_global_explainability_engine

        suggestions = get_global_explainability_engine().generate_counterfactuals(
            payload.user_id,
            {
                "artist_id": payload.artist_id,
                "score": payload.score,
                "genres": payload.genres,
                "mood_tags": payload.mood_tags,
            },
            top_cutoff_score=payload.top_cutoff_score,
        )
        return {
            "user_id": payload.user_id,
            "artist_id": payload.artist_id,
            "top_cutoff_score": payload.top_cutoff_score,
            "suggestions": [s.to_dict() for s in suggestions],
        }
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class ConsentUpdateRequest(BaseModel):
    """Payload for updating a user's privacy consent scopes."""

    model_config = ConfigDict(extra="forbid")

    scopes: list[str] = Field(default_factory=list)


class FederatedUserUpdate(BaseModel):
    """Single user gradient/embedding update for DP federated aggregation."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(..., min_length=1)
    vector: list[float] = Field(..., min_length=1)


class FederatedAggregateRequest(BaseModel):
    """Payload for running a consent-gated DP federated aggregation round."""

    model_config = ConfigDict(extra="forbid")

    updates: list[FederatedUserUpdate] = Field(..., min_length=1)
    epsilon_per_user: float = Field(default=0.5, gt=0.0)
    seed: int | None = None


@app.get("/privacy/status")
def get_privacy_status_endpoint() -> dict[str, Any]:
    """Return federated privacy consent ledger and DP budget telemetry."""
    if service is not None:
        return service.get_privacy_status()
    from music_recommender.privacy import get_global_privacy_manager

    return get_global_privacy_manager().get_status()


@app.post("/privacy/consent/{user_id}")
def update_user_consent_endpoint(
    user_id: str,
    payload: ConsentUpdateRequest,
) -> dict[str, Any]:
    """Grant or replace consent scopes for a user."""
    try:
        if service is not None:
            return service.set_user_consent(user_id, payload.scopes)
        from music_recommender.privacy import get_global_privacy_manager

        return (
            get_global_privacy_manager().set_consent(user_id, payload.scopes).to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/privacy/budget/{user_id}")
def get_user_privacy_budget_endpoint(user_id: str) -> dict[str, Any]:
    """Return differential privacy epsilon/delta budget state for a user."""
    try:
        if service is not None:
            return service.get_user_privacy_budget(user_id)
        from music_recommender.privacy import get_global_privacy_manager

        return get_global_privacy_manager().get_budget(user_id).to_dict()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/privacy/federated/aggregate")
def aggregate_federated_endpoint(
    payload: FederatedAggregateRequest,
) -> dict[str, Any]:
    """Aggregate consented user updates with L2 clipping and DP noise."""
    pairs = [(u.user_id, u.vector) for u in payload.updates]
    try:
        if service is not None:
            return service.aggregate_federated_updates(
                pairs,
                epsilon_per_user=payload.epsilon_per_user,
                seed=payload.seed,
            )
        from music_recommender.privacy import get_global_privacy_manager

        return get_global_privacy_manager().aggregate_federated_updates(
            pairs,
            epsilon_per_user=payload.epsilon_per_user,
            seed=payload.seed,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class PostmortemGenerateRequest(BaseModel):
    """Payload for generating a structured incident postmortem."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    severity: str = Field(default="sev2", min_length=1)
    duration_minutes: float = Field(..., ge=0.0)
    symptoms: list[str] = Field(default_factory=list)
    root_cause_summary: str | None = None
    timeline: list[str] | None = None


@app.get("/postmortem/status")
def get_postmortem_status_endpoint() -> dict[str, Any]:
    """Return incident postmortem engine status and SLA compliance summary."""
    if service is not None:
        return service.get_postmortem_status()
    from music_recommender.postmortem import get_global_postmortem_engine

    return get_global_postmortem_engine().get_status()


@app.post("/postmortem/generate")
def generate_postmortem_endpoint(
    payload: PostmortemGenerateRequest,
) -> dict[str, Any]:
    """Generate a structured incident postmortem and match root-cause runbooks."""
    try:
        if service is not None:
            return service.generate_incident_postmortem(
                incident_id=payload.incident_id,
                title=payload.title,
                severity=payload.severity,
                duration_minutes=payload.duration_minutes,
                symptoms=payload.symptoms,
                root_cause_summary=payload.root_cause_summary,
                timeline=payload.timeline,
            )
        from music_recommender.postmortem import get_global_postmortem_engine

        return (
            get_global_postmortem_engine()
            .generate_postmortem(
                incident_id=payload.incident_id,
                title=payload.title,
                severity=payload.severity,
                duration_minutes=payload.duration_minutes,
                symptoms=payload.symptoms,
                root_cause_summary=payload.root_cause_summary,
                timeline=payload.timeline,
            )
            .to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/postmortem/sla")
def get_postmortem_sla_endpoint() -> dict[str, Any]:
    """Return rolling SLA compliance and error-budget burn report."""
    if service is not None:
        return service.get_sla_compliance_report()
    from music_recommender.postmortem import get_global_postmortem_engine

    return get_global_postmortem_engine().compute_sla_report().to_dict()


@app.get("/postmortem/runbooks")
def get_postmortem_runbooks_endpoint(
    symptoms: str | None = Query(default=None),
    top_k: int = Query(default=3, ge=1, le=20),
) -> dict[str, Any]:
    """List root-cause runbooks or match runbooks by comma-separated symptoms."""
    symptom_list = (
        [s.strip() for s in symptoms.split(",") if s.strip()] if symptoms else []
    )
    if symptom_list:
        if service is not None:
            matched = service.match_incident_runbooks(symptom_list, top_k=top_k)
        else:
            from music_recommender.postmortem import get_global_postmortem_engine

            matched = [
                rb.to_dict()
                for rb in get_global_postmortem_engine().match_runbooks(
                    symptom_list, top_k=top_k
                )
            ]
        return {"symptoms": symptom_list, "runbooks": matched, "count": len(matched)}

    from music_recommender.postmortem import get_global_postmortem_engine

    engine = (
        service.postmortem_engine
        if service is not None
        else get_global_postmortem_engine()
    )
    all_runbooks = [rb.to_dict() for rb in engine.list_runbooks()]
    return {"symptoms": [], "runbooks": all_runbooks, "count": len(all_runbooks)}


class OnboardArtistRequest(BaseModel):
    """Payload for onboarding a cold-start external artist via metadata transfer."""

    model_config = ConfigDict(extra="forbid")

    artist_id: str = Field(..., min_length=1)
    artist_name: str = Field(..., min_length=1)
    source_platform: str = Field(default="spotify", min_length=1)
    genres: list[str] = Field(default_factory=list)
    mood_tags: list[str] = Field(default_factory=list)
    country: str = ""
    era: str = ""
    external_popularity: float = Field(default=0.0, ge=0.0, le=1.0)
    top_k_anchors: int = Field(default=5, ge=1, le=20)
    min_confidence: float = Field(default=0.25, ge=0.0, le=1.0)


@app.get("/onboarding/status")
def get_onboarding_status_endpoint() -> dict[str, Any]:
    """Return cold-start metadata transfer and onboarding telemetry."""
    if service is not None:
        return service.get_cold_start_transfer_status()
    from music_recommender.cold_start_transfer import get_global_transfer_engine

    return get_global_transfer_engine().get_status()


@app.post("/onboarding/artists")
def onboard_artist_endpoint(payload: OnboardArtistRequest) -> dict[str, Any]:
    """Project and onboard a zero-interaction external artist."""
    try:
        if service is not None:
            return service.onboard_cold_start_artist(
                artist_id=payload.artist_id,
                artist_name=payload.artist_name,
                source_platform=payload.source_platform,
                genres=payload.genres,
                mood_tags=payload.mood_tags,
                country=payload.country,
                era=payload.era,
                external_popularity=payload.external_popularity,
                top_k_anchors=payload.top_k_anchors,
                min_confidence=payload.min_confidence,
            )
        from music_recommender.cold_start_transfer import (
            ExternalArtistProfile,
            get_global_transfer_engine,
        )

        profile = ExternalArtistProfile(
            artist_id=payload.artist_id,
            artist_name=payload.artist_name,
            source_platform=payload.source_platform,
            genres=tuple(payload.genres),
            mood_tags=tuple(payload.mood_tags),
            country=payload.country,
            era=payload.era,
            external_popularity=payload.external_popularity,
        )
        return (
            get_global_transfer_engine()
            .onboard_artist(
                profile,
                top_k_anchors=payload.top_k_anchors,
                min_confidence=payload.min_confidence,
            )
            .to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/onboarding/artists")
def list_onboarded_artists_endpoint() -> dict[str, Any]:
    """List all onboarded cold-start artists."""
    if service is not None:
        artists = service.list_onboarded_artists()
    else:
        from music_recommender.cold_start_transfer import get_global_transfer_engine

        artists = [r.to_dict() for r in get_global_transfer_engine().list_onboarded()]
    return {"artists": artists, "count": len(artists)}


@app.get("/onboarding/artists/{artist_id}")
def get_onboarded_artist_endpoint(artist_id: str) -> dict[str, Any]:
    """Retrieve a specific onboarded cold-start artist record."""
    if service is not None:
        record = service.get_onboarded_artist(artist_id)
    else:
        from music_recommender.cold_start_transfer import get_global_transfer_engine

        rec = get_global_transfer_engine().get_onboarded(artist_id)
        record = rec.to_dict() if rec is not None else None
    if record is None:
        raise HTTPException(
            status_code=404, detail=f"Onboarded artist '{artist_id}' not found."
        )
    return record


class MoodPointPayload(BaseModel):
    """Candidate track/artist mood coordinate for trajectory sequencing."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    energy: float = Field(..., ge=0.0, le=1.0)
    valence: float = Field(..., ge=0.0, le=1.0)
    tempo_bpm: float = Field(default=110.0, gt=0.0)
    mood_tags: list[str] = Field(default_factory=list)


class SequenceTrajectoryRequest(BaseModel):
    """Payload for adaptively sequencing a session playlist along a mood arc."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1)
    arc: str = Field(default="warm_up", min_length=1)
    candidates: list[MoodPointPayload] | None = None
    max_items: int | None = Field(default=10, ge=1, le=50)
    smoothness_weight: float = Field(default=0.4, ge=0.0)


@app.get("/trajectory/status")
def get_trajectory_status_endpoint() -> dict[str, Any]:
    """Return real-time mood trajectory engine telemetry."""
    if service is not None:
        return service.get_mood_trajectory_status()
    from music_recommender.mood_trajectory import get_global_trajectory_engine

    return get_global_trajectory_engine().get_status()


@app.post("/trajectory/sequence")
def sequence_trajectory_endpoint(
    payload: SequenceTrajectoryRequest,
) -> dict[str, Any]:
    """Adaptively sequence a session playlist along a target mood trajectory."""
    try:
        if service is not None:
            raw_cands = (
                [c.model_dump() for c in payload.candidates]
                if payload.candidates is not None
                else None
            )
            return service.sequence_session_playlist(
                session_id=payload.session_id,
                arc=payload.arc,
                candidates=raw_cands,
                max_items=payload.max_items,
                smoothness_weight=payload.smoothness_weight,
            )
        from music_recommender.mood_trajectory import (
            MoodPoint,
            get_global_trajectory_engine,
        )

        if not payload.candidates:
            raise ValueError(
                "candidates must be provided when RecommenderService is unavailable"
            )
        points = [
            MoodPoint(
                item_id=c.item_id,
                title=c.title,
                energy=c.energy,
                valence=c.valence,
                tempo_bpm=c.tempo_bpm,
                mood_tags=tuple(c.mood_tags),
            )
            for c in payload.candidates
        ]
        return (
            get_global_trajectory_engine()
            .sequence_playlist(
                session_id=payload.session_id,
                candidates=points,
                arc=payload.arc,
                max_items=payload.max_items,
                smoothness_weight=payload.smoothness_weight,
            )
            .to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/trajectory/sessions/{session_id}")
def get_trajectory_session_endpoint(session_id: str) -> dict[str, Any]:
    """Retrieve a previously sequenced listening session playlist."""
    if service is not None:
        playlist = service.get_session_mood_playlist(session_id)
    else:
        from music_recommender.mood_trajectory import get_global_trajectory_engine

        rec = get_global_trajectory_engine().get_session_playlist(session_id)
        playlist = rec.to_dict() if rec is not None else None
    if playlist is None:
        raise HTTPException(
            status_code=404, detail=f"Session '{session_id}' not found."
        )
    return playlist


class RecordUsageRequest(BaseModel):
    """Payload for recording billable multi-tenant serving resource usage."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=1)
    requests: int = Field(default=0, ge=0)
    cpu_seconds: float = Field(default=0.0, ge=0.0)
    storage_gb: float = Field(default=0.0, ge=0.0)
    egress_gb: float = Field(default=0.0, ge=0.0)
    training_minutes: float = Field(default=0.0, ge=0.0)


class CapacityForecastRequest(BaseModel):
    """Payload for projecting future serving capacity and monthly spend."""

    model_config = ConfigDict(extra="forbid")

    daily_request_samples: list[float] | None = None
    horizon_days: int = Field(default=30, ge=1, le=365)
    replica_capacity_rps: float = Field(default=50.0, gt=0.0)
    current_replicas: int = Field(default=2, ge=1)
    target_utilization: float = Field(default=0.7, gt=0.0, le=1.0)


@app.get("/cost/status")
def get_cost_status_endpoint() -> dict[str, Any]:
    """Return multi-tenant cost attribution and budget status."""
    if service is not None:
        return service.get_cost_attribution_status()
    from music_recommender.cost_attribution import get_global_cost_engine

    return get_global_cost_engine().get_status()


@app.post("/cost/usage")
def record_cost_usage_endpoint(payload: RecordUsageRequest) -> dict[str, Any]:
    """Record billable resource usage for a tenant and return updated summary."""
    try:
        if service is not None:
            return service.record_tenant_usage(
                payload.tenant_id,
                requests=payload.requests,
                cpu_seconds=payload.cpu_seconds,
                storage_gb=payload.storage_gb,
                egress_gb=payload.egress_gb,
                training_minutes=payload.training_minutes,
            )
        from music_recommender.cost_attribution import get_global_cost_engine

        return (
            get_global_cost_engine()
            .record_usage(
                payload.tenant_id,
                requests=payload.requests,
                cpu_seconds=payload.cpu_seconds,
                storage_gb=payload.storage_gb,
                egress_gb=payload.egress_gb,
                training_minutes=payload.training_minutes,
            )
            .to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/cost/tenants/{tenant_id}")
def get_tenant_cost_endpoint(tenant_id: str) -> dict[str, Any]:
    """Return attributed USD cost summary for a specific tenant."""
    if service is not None:
        return service.get_tenant_cost_summary(tenant_id)
    from music_recommender.cost_attribution import get_global_cost_engine

    return get_global_cost_engine().get_tenant_summary(tenant_id).to_dict()


@app.post("/cost/forecast")
def forecast_capacity_endpoint(payload: CapacityForecastRequest) -> dict[str, Any]:
    """Project serving demand, recommended replicas, headroom, and monthly cost."""
    try:
        if service is not None:
            return service.forecast_serving_capacity(
                daily_request_samples=payload.daily_request_samples,
                horizon_days=payload.horizon_days,
                replica_capacity_rps=payload.replica_capacity_rps,
                current_replicas=payload.current_replicas,
                target_utilization=payload.target_utilization,
            )
        from music_recommender.cost_attribution import get_global_cost_engine

        return (
            get_global_cost_engine()
            .forecast_capacity(
                daily_request_samples=payload.daily_request_samples,
                horizon_days=payload.horizon_days,
                replica_capacity_rps=payload.replica_capacity_rps,
                current_replicas=payload.current_replicas,
                target_utilization=payload.target_utilization,
            )
            .to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class FairnessAuditRequest(BaseModel):
    """Payload for executing a popularity/exposure fairness audit."""

    model_config = ConfigDict(extra="forbid")

    recommendations_by_user: dict[str, list[str]] | None = None
    catalog_item_ids: list[str] | None = None
    item_groups: dict[str, str] | None = None
    sample_users: int = Field(default=5, ge=1, le=50)
    top_k: int = Field(default=5, ge=1, le=50)


class ModelCardRequest(BaseModel):
    """Payload for generating a compliance model card."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(default="hybrid-als-music-recommender", min_length=1)
    model_version: str = Field(default="0.53.0", min_length=1)


@app.get("/governance/status")
def get_governance_status_endpoint() -> dict[str, Any]:
    """Return fairness auditing and model card compliance telemetry."""
    if service is not None:
        return service.get_model_card_status()
    from music_recommender.model_card import get_global_model_card_engine

    return get_global_model_card_engine().get_status()


@app.post("/governance/fairness/audit")
def run_fairness_audit_endpoint(payload: FairnessAuditRequest) -> dict[str, Any]:
    """Run a popularity/exposure fairness audit on provided or sampled recs."""
    try:
        if service is not None:
            return service.run_fairness_audit(
                recommendations_by_user=payload.recommendations_by_user,
                sample_users=payload.sample_users,
                top_k=payload.top_k,
            )
        from music_recommender.model_card import get_global_model_card_engine

        if not payload.recommendations_by_user:
            raise ValueError(
                "recommendations_by_user must be provided when "
                "RecommenderService is unavailable"
            )
        return (
            get_global_model_card_engine()
            .run_fairness_audit(
                payload.recommendations_by_user,
                catalog_item_ids=payload.catalog_item_ids,
                item_groups=payload.item_groups,
            )
            .to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/governance/model-card")
def generate_model_card_endpoint(payload: ModelCardRequest) -> dict[str, Any]:
    """Generate a structured compliance model card with Markdown export."""
    try:
        if service is not None:
            return service.generate_model_card(
                model_name=payload.model_name,
                model_version=payload.model_version,
            )
        from music_recommender.model_card import get_global_model_card_engine

        return (
            get_global_model_card_engine()
            .generate_model_card(
                model_name=payload.model_name,
                model_version=payload.model_version,
            )
            .to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/governance/model-card/latest")
def get_latest_model_card_endpoint() -> dict[str, Any]:
    """Retrieve the most recently generated compliance model card."""
    from music_recommender.model_card import get_global_model_card_engine

    engine = (
        service.model_card_engine
        if service is not None
        else get_global_model_card_engine()
    )
    card = engine.get_latest_card()
    if card is None:
        raise HTTPException(status_code=404, detail="No model card generated yet.")
    return card.to_dict()


class VectorSearchRequest(BaseModel):
    """Payload for multi-modal exact or LSH-ANN vector similarity search."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    use_ann: bool = True
    max_probe_buckets: int = Field(default=6, ge=1, le=64)


class VectorBenchmarkRequest(BaseModel):
    """Payload for evaluating LSH-ANN Recall@K against exact cosine search."""

    model_config = ConfigDict(extra="forbid")

    top_k: int = Field(default=5, ge=1, le=50)
    max_queries: int = Field(default=20, ge=1, le=200)
    max_probe_buckets: int = Field(default=6, ge=1, le=64)


@app.get("/vector-index/status")
def get_vector_index_status_endpoint() -> dict[str, Any]:
    """Return multi-modal semantic vector index and ANN benchmark status."""
    if service is not None:
        return service.get_vector_index_status()
    from music_recommender.multimodal_index import get_global_vector_index

    return get_global_vector_index().get_status()


@app.post("/vector-index/search")
def search_vector_index_endpoint(payload: VectorSearchRequest) -> dict[str, Any]:
    """Search similar items using multi-modal LSH-ANN or exact cosine search."""
    try:
        if service is not None:
            hits = service.search_multimodal_similar(
                payload.item_id,
                top_k=payload.top_k,
                use_ann=payload.use_ann,
                max_probe_buckets=payload.max_probe_buckets,
            )
        else:
            from music_recommender.multimodal_index import get_global_vector_index

            idx = get_global_vector_index()
            raw = (
                idx.search_ann(
                    payload.item_id,
                    top_k=payload.top_k,
                    max_probe_buckets=payload.max_probe_buckets,
                )
                if payload.use_ann
                else idx.search_exact(payload.item_id, top_k=payload.top_k)
            )
            hits = [h.to_dict() for h in raw]
        return {
            "query_item_id": payload.item_id,
            "mode": "ann" if payload.use_ann else "exact",
            "hits": hits,
            "count": len(hits),
        }
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/vector-index/benchmark")
def benchmark_vector_index_endpoint(
    payload: VectorBenchmarkRequest,
) -> dict[str, Any]:
    """Evaluate LSH-ANN Recall@K and latency speedup against exact cosine search."""
    try:
        if service is not None:
            return service.evaluate_vector_index_recall(
                top_k=payload.top_k,
                max_queries=payload.max_queries,
                max_probe_buckets=payload.max_probe_buckets,
            )
        from music_recommender.multimodal_index import get_global_vector_index

        return (
            get_global_vector_index()
            .evaluate_ann_recall(
                top_k=payload.top_k,
                max_queries=payload.max_queries,
                max_probe_buckets=payload.max_probe_buckets,
            )
            .to_dict()
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class ChaosFaultRuleRequest(BaseModel):
    """Payload for registering a deterministic chaos fault-injection rule."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(..., min_length=1)
    fault_type: str = Field(..., min_length=1)
    target_arm: str = Field(default="canary")
    probability: float = Field(default=0.25, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    error_rate_boost: float = Field(default=0.0, ge=0.0, le=1.0)
    blast_radius_pct: float = Field(default=10.0, ge=0.0, le=100.0)
    enabled: bool = True
    description: str = ""


class ChaosSimulateRequest(BaseModel):
    """Payload for simulating latency and error-rate blast radius."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str | None = None
    fault_type: str = Field(default="latency_spike")
    target_arm: str = Field(default="canary")
    probability: float = Field(default=0.25, ge=0.0, le=1.0)
    latency_ms: float = Field(default=250.0, ge=0.0)
    error_rate_boost: float = Field(default=0.0, ge=0.0, le=1.0)
    blast_radius_pct: float = Field(default=20.0, ge=0.0, le=100.0)
    sample_size: int = Field(default=200, ge=1, le=5000)
    baseline_error_rate: float = Field(default=0.01, ge=0.0, le=1.0)
    baseline_p95_ms: float = Field(default=80.0, gt=0.0)
    error_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    latency_threshold_ms: float = Field(default=500.0, gt=0.0)


class ChaosRollbackRequest(BaseModel):
    """Payload for triggering a canary rollback playbook."""

    model_config = ConfigDict(extra="forbid")

    playbook_id: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    dry_run: bool = False


@app.get("/chaos/status")
def get_chaos_status_endpoint() -> dict[str, Any]:
    """Return chaos fault-injection and canary rollback playbook status."""
    if service is not None:
        return service.get_chaos_status()
    from music_recommender.chaos_rollback import get_chaos_controller

    return get_chaos_controller().get_status()


@app.get("/chaos/playbooks")
def list_chaos_playbooks_endpoint() -> dict[str, Any]:
    """Return all registered automated canary rollback playbooks."""
    if service is not None:
        playbooks = service.list_chaos_playbooks()
    else:
        from music_recommender.chaos_rollback import get_chaos_controller

        playbooks = [pb.to_dict() for pb in get_chaos_controller().list_playbooks()]
    return {"playbooks": playbooks, "count": len(playbooks)}


@app.post("/chaos/faults")
def register_chaos_fault_endpoint(payload: ChaosFaultRuleRequest) -> dict[str, Any]:
    """Register or update a deterministic chaos fault-injection rule."""
    try:
        if service is not None:
            return service.register_chaos_fault(
                rule_id=payload.rule_id,
                fault_type=payload.fault_type,
                target_arm=payload.target_arm,
                probability=payload.probability,
                latency_ms=payload.latency_ms,
                error_rate_boost=payload.error_rate_boost,
                blast_radius_pct=payload.blast_radius_pct,
                enabled=payload.enabled,
                description=payload.description,
            )
        from music_recommender.chaos_rollback import (
            ChaosFaultRule,
            FaultType,
            get_chaos_controller,
        )

        rule = ChaosFaultRule(
            rule_id=payload.rule_id,
            fault_type=FaultType(payload.fault_type),
            target_arm=payload.target_arm,
            probability=payload.probability,
            latency_ms=payload.latency_ms,
            error_rate_boost=payload.error_rate_boost,
            blast_radius_pct=payload.blast_radius_pct,
            enabled=payload.enabled,
            description=payload.description,
        )
        return get_chaos_controller().register_fault_rule(rule).to_dict()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/chaos/simulate")
def simulate_chaos_blast_radius_endpoint(
    payload: ChaosSimulateRequest,
) -> dict[str, Any]:
    """Simulate latency and error-rate blast radius for a chaos fault rule."""
    try:
        if service is not None:
            return service.simulate_chaos_blast_radius(
                rule_id=payload.rule_id,
                fault_type=payload.fault_type,
                target_arm=payload.target_arm,
                probability=payload.probability,
                latency_ms=payload.latency_ms,
                error_rate_boost=payload.error_rate_boost,
                blast_radius_pct=payload.blast_radius_pct,
                sample_size=payload.sample_size,
                baseline_error_rate=payload.baseline_error_rate,
                baseline_p95_ms=payload.baseline_p95_ms,
                error_threshold=payload.error_threshold,
                latency_threshold_ms=payload.latency_threshold_ms,
            )
        from music_recommender.chaos_rollback import (
            ChaosFaultRule,
            FaultType,
            get_chaos_controller,
        )

        target: ChaosFaultRule | str = (
            payload.rule_id
            if payload.rule_id is not None
            else ChaosFaultRule(
                rule_id="adhoc-simulation",
                fault_type=FaultType(payload.fault_type),
                target_arm=payload.target_arm,
                probability=payload.probability,
                latency_ms=payload.latency_ms,
                error_rate_boost=payload.error_rate_boost,
                blast_radius_pct=payload.blast_radius_pct,
            )
        )
        return (
            get_chaos_controller()
            .simulate_blast_radius(
                target,
                sample_size=payload.sample_size,
                baseline_error_rate=payload.baseline_error_rate,
                baseline_p95_ms=payload.baseline_p95_ms,
                error_threshold=payload.error_threshold,
                latency_threshold_ms=payload.latency_threshold_ms,
            )
            .to_dict()
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/chaos/rollback")
def trigger_chaos_rollback_endpoint(payload: ChaosRollbackRequest) -> dict[str, Any]:
    """Trigger a canary rollback playbook."""
    try:
        if service is not None:
            return service.trigger_canary_rollback_playbook(
                playbook_id=payload.playbook_id,
                reason=payload.reason,
                dry_run=payload.dry_run,
            )
        from music_recommender.canary import get_global_canary_router
        from music_recommender.chaos_rollback import get_chaos_controller

        return (
            get_chaos_controller()
            .trigger_rollback(
                payload.playbook_id,
                reason=payload.reason,
                canary_router=get_global_canary_router(),
                dry_run=payload.dry_run,
            )
            .to_dict()
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class GraphDetectRequest(BaseModel):
    """Payload for triggering bipartite listening graph community detection."""

    model_config = ConfigDict(extra="forbid")

    max_iterations: int = Field(default=20, ge=1, le=200)


class TasteOverlapRequest(BaseModel):
    """Payload for computing pairwise taste-cluster overlap between two users."""

    model_config = ConfigDict(extra="forbid")

    user_a: str = Field(..., min_length=1)
    user_b: str = Field(..., min_length=1)


@app.get("/graph/status")
def get_graph_status_endpoint() -> dict[str, Any]:
    """Return listening graph community detection and playlist co-authoring status."""
    if service is not None:
        return service.get_graph_community_status()
    from music_recommender.graph_community import get_graph_community_engine

    return get_graph_community_engine().get_status()


@app.post("/graph/communities/detect")
def detect_graph_communities_endpoint(
    payload: GraphDetectRequest,
) -> dict[str, Any]:
    """Run deterministic bipartite Label Propagation community detection."""
    try:
        if service is not None:
            communities = service.detect_graph_communities(
                max_iterations=payload.max_iterations
            )
        else:
            from music_recommender.graph_community import get_graph_community_engine

            communities = [
                c.to_dict()
                for c in get_graph_community_engine().detect_communities(
                    max_iterations=payload.max_iterations
                )
            ]
        return {"communities": communities, "count": len(communities)}
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/graph/communities")
def list_graph_communities_endpoint() -> dict[str, Any]:
    """Return all currently detected listening graph communities."""
    if service is not None:
        communities = service.list_graph_communities()
    else:
        from music_recommender.graph_community import get_graph_community_engine

        communities = [
            c.to_dict() for c in get_graph_community_engine().list_communities()
        ]
    return {"communities": communities, "count": len(communities)}


@app.post("/graph/overlap")
def compute_taste_overlap_endpoint(
    payload: TasteOverlapRequest,
) -> dict[str, Any]:
    """Compute Jaccard and weighted cosine taste-cluster overlap between two users."""
    try:
        if service is not None:
            return service.compute_taste_cluster_overlap(
                user_a=payload.user_a, user_b=payload.user_b
            )
        from music_recommender.graph_community import get_graph_community_engine

        return (
            get_graph_community_engine()
            .compute_taste_overlap(payload.user_a, payload.user_b)
            .to_dict()
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class CollaborativePlaylistRequest(BaseModel):
    """Payload for co-authoring a collaborative playlist across multiple users."""

    model_config = ConfigDict(extra="forbid")

    co_authors: list[str] = Field(..., min_length=2)
    title: str = Field(default="Collaborative Mix", min_length=1)
    strategy: str = Field(default="borda")
    top_k: int = Field(default=10, ge=1, le=100)
    exclude_single_listener: bool = False
    playlist_id: str | None = None


@app.post("/graph/playlists/co-author")
def co_author_playlist_endpoint(
    payload: CollaborativePlaylistRequest,
) -> dict[str, Any]:
    """Co-author a consensus collaborative playlist for multiple users."""
    try:
        if service is not None:
            return service.co_author_collaborative_playlist(
                co_authors=payload.co_authors,
                title=payload.title,
                strategy=payload.strategy,
                top_k=payload.top_k,
                exclude_single_listener=payload.exclude_single_listener,
                playlist_id=payload.playlist_id,
            )
        from music_recommender.graph_community import (
            ConsensusStrategy,
            get_graph_community_engine,
        )

        return (
            get_graph_community_engine()
            .co_author_playlist(
                payload.co_authors,
                title=payload.title,
                strategy=ConsensusStrategy(payload.strategy),
                top_k=payload.top_k,
                exclude_single_listener=payload.exclude_single_listener,
                playlist_id=payload.playlist_id,
            )
            .to_dict()
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/graph/playlists")
def list_collaborative_playlists_endpoint() -> dict[str, Any]:
    """Return all co-authored collaborative playlists."""
    if service is not None:
        playlists = service.list_collaborative_playlists()
    else:
        from music_recommender.graph_community import get_graph_community_engine

        playlists = [
            pl.to_dict() for pl in get_graph_community_engine().list_playlists()
        ]
    return {"playlists": playlists, "count": len(playlists)}
