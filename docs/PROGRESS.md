# Milestone 0.52.0 Progress Record — Phase 197 & 198

## 1. Micro-Task Checklist
- [x] Task 1: Define Phase 197 & 198 roadmap, update `PLAN.md`, and initialize `docs/PROGRESS.md`.
- [x] Task 2: Implement `ResourceCategory`, `CostRateCard`, `TenantBudgetPolicy`, `TenantCostSummary`, and `CapacityForecast` in `src/music_recommender/cost_attribution.py`.
- [x] Task 3: Add unit tests for cost attribution models in `tests/test_cost_attribution.py`.
- [x] Task 4: Implement `CostAttributionEngine` and global accessors in `src/music_recommender/cost_attribution.py`.
- [x] Task 5: Add unit tests for tenant usage attribution, budget alerts, capacity forecasting, and JSON persistence in `tests/test_cost_attribution.py`.
- [x] Task 6: Integrate `CostAttributionEngine` into `RecommenderService` (`src/music_recommender/service.py`) and Prometheus metrics (`src/music_recommender/telemetry.py`).
- [x] Task 7: Add service and telemetry integration tests in `tests/test_service.py`.
- [x] Task 8: Implement `/cost/*` endpoints in `api/main.py`.
- [x] Task 9: Add API integration tests for `/cost/*` in `tests/test_api.py`.
- [x] Task 10: Implement CLI commands `cost-status` and `capacity-forecast` in `src/music_recommender/cli.py`.
- [x] Task 11: Add CLI tests in `tests/test_cli.py`.
- [x] Task 12: Add `"Cost & Capacity"` tab to `src/music_recommender/dashboard.py` and test in `tests/test_dashboard.py`.
- [x] Task 13: Update `README.md`, `CHANGELOG.md`, `PLAN.md`, and `docs/PROGRESS.md` for `0.52.0`.
- [x] Task 14: Bump version to `0.52.0` in `pyproject.toml`, run `uv lock`, and `uv build`.
- [x] Task 15: Run full local CI-parity checks, push to remote, monitor Draft PR CI to 100% green.

## 2. Acceptance Criteria Tracking
| Criterion | Status | Verification Evidence |
| :--- | :---: | :--- |
| AC-1: CostAttributionEngine attributes per-tenant resource usage using CostRateCard and flags budget overages | `Passed` | `tests/test_cost_attribution.py` |
| AC-2: CostAttributionEngine forecasts serving capacity via linear trend extrapolation and supports JSON persistence | `Passed` | `tests/test_cost_attribution.py` |
| AC-3: RecommenderService exposes cost/capacity methods and Prometheus exports cost attribution metrics | `Passed` | `tests/test_service.py` |
| AC-4: FastAPI /cost/* endpoints validate payloads, record usage, inspect tenant spend, and run capacity forecasts | `Passed` | `tests/test_api.py` |
| AC-5: CLI commands cost-status and capacity-forecast execute cleanly in text and --json modes | `Passed` | `tests/test_cli.py` |
| AC-6: Streamlit dashboard renders Cost & Capacity tab cleanly without errors | `Passed` | `tests/test_dashboard.py` |
| AC-7: All local CI-parity checks and remote CI workflow runs pass 100% | `Passed` | Local checks (1421 passed, 92.28% cov) + GitHub Actions CI |

## 3. Autonomous Decisions Log
- **Decision 1 (Configurable Unit-Economics Rate Card)**: Attribute tenant USD spend across five explicit categories (`inference`, `feature_store`, `storage`, `training`, `egress`) via `CostRateCard` so FinOps reporting is transparent and unit-testable without cloud billing SDKs.
- **Decision 2 (Ordinary Least-Squares Capacity Forecaster)**: Use closed-form OLS linear regression over daily request samples to project demand at `t + horizon_days` and size serving replicas against `replica_capacity_rps * target_utilization`.
- **Decision 3 (Thread-Safe Ledger & JSON Snapshot Persistence)**: Protect tenant usage ledgers with `threading.RLock()` and support `export_state()` / `import_state()` / `save_state()` / `load_state()` consistent with the repository's persistence pattern.
