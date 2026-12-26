# Music Recommender System

[![Python](https://img.shields.io/badge/Python-3.11-3776AB)](https://www.python.org/)
[![uv](https://img.shields.io/badge/package%20manager-uv-4B32C3)](https://docs.astral.sh/uv/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![ALS](https://img.shields.io/badge/recommender-implicit%20ALS-111827)](https://github.com/benfred/implicit)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC)](https://docs.pytest.org/)
[![Lint](https://img.shields.io/badge/lint-ruff-D7FF64)](https://docs.astral.sh/ruff/)
[![CI](https://github.com/Mohamed-ahmed-shokry/music-recommender-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Mohamed-ahmed-shokry/music-recommender-system/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A production-style artist recommendation system that turns implicit listening
signals and artist metadata into personalized, explainable music
recommendations.

This project uses collaborative filtering with Alternating Least Squares, ALS,
from the `implicit` library, then blends ALS scores with content-based artist
metadata similarity. It includes a reusable Python package, versioned serving
artifacts, cold-start onboarding, session-aware recommendations,
recommendation explanations, ranking controls, baseline comparison, a Typer CLI,
a FastAPI API, an interactive Streamlit dashboard, Docker deployment, continuous
integration, optional MLflow experiment tracking, tests, linting, and a
portfolio-ready architecture.

## Contents

- [Overview](#overview)
- [What This Project Demonstrates](#what-this-project-demonstrates)
- [System Architecture](#system-architecture)
- [Recommendation Strategies](#recommendation-strategies)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [GPU Support](#gpu-support)
- [CLI Reference](#cli-reference)
- [API Reference](#api-reference)
- [Dashboard](#dashboard)
- [Docker Deployment](#docker-deployment)
- [Evaluation](#evaluation)
- [Experiment Tracking](#experiment-tracking)
- [Artifact Bundle](#artifact-bundle)
- [Observability & Monitoring](#observability--monitoring)
- [Data Contract](#data-contract)
- [Logging](#logging)
- [Model Card](#model-card)
- [Development](#development)
- [Roadmap](#roadmap)
- [License](#license)

## Overview

Music platforms usually do not wait for users to rate songs. They infer taste
from behavior: plays, repeats, skips, saves, follows, and listening frequency.
This project models that idea with artist-level play counts.

The current system:

- trains an ALS model from implicit feedback;
- recommends unseen artists for known users;
- blends collaborative and content-based scores with a configurable weight;
- recommends artists for new users from favorite artists, genres, or mood tags;
- builds short-term session recommendations from a known user plus seed artists,
  genres, moods, and explicit exclusions;
- explains recommendations with score components and matched metadata;
- serves popular fallback recommendations for unknown users;
- finds similar artists from ALS factors, metadata, or a hybrid of both;
- recommends tracks with an optional hybrid artist-taste + audio-feature blend;
- exposes searchable, filterable artist catalog discovery;
- stores everything needed for serving in a versioned artifact bundle;
- compares ALS, popularity, content-only, and hybrid strategies;
- re-ranks candidates with an optional learning-to-rank model;
- tracks reproducible training and evaluation runs in MLflow;
- recommends tracks with audio-feature similarity from sample track data;
- fetches live artist/track/audio-feature data via the optional Spotify extras;
- exposes CLI, API, and interactive dashboard workflows.

The included dataset is intentionally small so the whole project can run quickly
on a laptop. The same pipeline can be pointed at a larger Last.fm-style dataset
with the same columns.

## What This Project Demonstrates

| Area | Implementation |
| --- | --- |
| Recommendation modeling | ALS collaborative filtering with implicit play-count feedback |
| Content modeling | TF-IDF artist metadata vectors for genre, mood, country, and era |
| Hybrid ranking | Configurable ALS plus content scoring with score explanations |
| Session ranking | Short-term seed artists, genre and mood intent, exclusions, and user taste blending |
| Production structure | `src/` package layout, CLI, API, tests, docs, ignored artifacts |
| Serving design | `RecommenderService` loads artifacts once for CLI, API, and dashboard use |
| Deployment | Multi-stage, non-root Docker image with a baked model artifact and health check |
| Continuous integration | Locked install, formatting, lint, tests, package build, and container smoke test |
| Interactive product | Streamlit studio for personalized, profile, session, similarity, and catalog exploration |
| Cold start | Unknown users receive popular fallback or profile/session-based recommendations |
| Ranking controls | Optional listened-item inclusion, popularity penalty, diversity reranking, and novelty weight |
| Multi-objective ranking | Scalarized re-ranking and non-dominated Pareto frontier sweeps over accuracy, diversity, and novelty |
| Evaluation | ALS, popularity, content, and hybrid metrics with novelty and explanations |
| Learning to rank | Ridge re-ranker over collaborative/popularity/user features, served via CLI, API, and dashboard |
| Quality gates | A/B compare-settings with `--promote-winner` and `--min-quality-threshold` CI gate |
| Track recommendations | Audio-feature similarity with sample track fixtures and CLI workflows |
| External data | Optional Spotify integration (search, top tracks, related artists, audio features) |
| Experiment tracking | Optional MLflow training parameters, evaluation metrics, tags, and artifacts |
| Reproducibility | `uv`, `pyproject.toml`, `uv.lock`, deterministic sample data |
| Portfolio polish | README, MIT license, clean commands, model card, roadmap |

## System Architecture

```text
data/raw/sample_interactions.csv      data/raw/sample_artist_metadata.csv
        |
        v
Data validation + metadata validation
        |
        v
User and artist filtering
        |
        v
ID mappings + sparse user-item matrix + content vectors
        |
        v
ALS model training with implicit + hybrid scoring inputs
        |
        v
Versioned v4 recommender artifact bundle
        |
        v
RecommenderService
        |
        +--> Typer CLI
        |
        +--> FastAPI API
        |
        +--> Streamlit dashboard
```

The API uses `RecommenderService`, so model artifacts are loaded once instead of
rebuilding matrices or reloading raw CSV data for every request.

## Recommendation Strategies

| Strategy | When it is used | Behavior |
| --- | --- | --- |
| `hybrid_personalized` | Known user ID | Blends ALS score and content profile score |
| `content_profile` | New user onboarding | Scores artists from favorite artists, genres, and mood tags |
| `session_hybrid` | Known user plus session seeds | Blends long-term ALS taste with short-term artist, genre, and mood intent |
| `session_content` | Session seeds without a known user | Scores artists from short-term artist, genre, and mood intent |
| `content_similarity` | Metadata artist similarity | Finds artists with similar genres, moods, country, and era |
| `hybrid_similarity` | Hybrid artist similarity | Blends ALS factor similarity and content similarity |
| `als_similarity` | ALS artist similarity | Uses cosine similarity between artist factor vectors |
| `track_similarity` | Track recommendations and similarity | Ranks tracks by audio-feature cosine similarity |
| `popular_fallback` | Unknown user ID | Returns globally popular artists from training data |
| `popular_baseline` | Evaluation and CLI baseline | Ranks artists by total plays and listener count |


## Project Structure

```text
music-recommender-system/
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- api/
|   |-- __init__.py
|   |-- main.py
|   `-- middleware.py
|-- artifacts/
|   |-- mappings/
|   `-- models/
|-- data/
|   |-- raw/
|   |   |-- sample_artist_metadata.csv
|   |   |-- sample_interactions.csv
|   |   |-- sample_track_interactions.csv
|   |   `-- sample_track_metadata.csv
|   |-- processed/
|   `-- README.md
|-- notebooks/
|   `-- 01_exploration.ipynb
|-- src/
|   `-- music_recommender/
|       |-- artifacts.py
|       |-- baselines.py
|       |-- cli.py
|       |-- config.py
|       |-- content.py
|       |-- dashboard.py
|       |-- data.py
|       |-- evaluate.py
|       |-- metadata.py
|       |-- model.py
|       |-- preprocessing.py
|       |-- ranking.py
|       |-- recommend.py
|       |-- service.py
|       |-- spotify.py
|       |-- tracking.py
|       |-- tracks.py
|       `-- utils.py
|-- tests/
|-- .dockerignore
|-- CHANGELOG.md
|-- PLAN.md
|-- compose.yaml
|-- Dockerfile
|-- LICENSE
|-- README.md
|-- streamlit_app.py
|-- pyproject.toml
`-- uv.lock
```

Generated model artifacts are ignored by Git.

## Quickstart

Clone and install with `uv`:

```bash
git clone https://github.com/Mohamed-ahmed-shokry/music-recommender-system.git
cd music-recommender-system
uv sync
```

Train the model:

```bash
uv run python -m music_recommender.cli train
```

Run the demo:

```bash
uv run python -m music_recommender.cli demo
```

Start the API:

```bash
uv run uvicorn api.main:app --reload
```

Open the interactive API docs:

```text
http://127.0.0.1:8000/docs
```

## GPU Support

Optional GPU dependencies can be installed with:

```bash
uv sync --extra gpu
```

GPU training also requires compatible NVIDIA CUDA runtime libraries. If the GPU
path is unavailable, training falls back to CPU and records the reason in the
artifact metadata.

CPU training:

```bash
uv run python -m music_recommender.cli train --no-use-gpu
```

## CLI Reference

Check the installed release:

```bash
uv run music-recommender --version
```

Prepare data:

```bash
uv run python -m music_recommender.cli prepare-data
```

Validate artist metadata:

```bash
uv run python -m music_recommender.cli prepare-metadata
```

Train with the default sample dataset:

```bash
uv run python -m music_recommender.cli train
```

Train from a specific CSV:

```bash
uv run python -m music_recommender.cli train --data-path data/raw/sample_interactions.csv
```

Train with explicit interaction and metadata files:

```bash
uv run python -m music_recommender.cli train --data-path data/raw/sample_interactions.csv --metadata-path data/raw/sample_artist_metadata.csv
```

Train with champion reranking settings (served as defaults unless overridden):

```bash
uv run python -m music_recommender.cli train --no-use-gpu --popularity-penalty 0.2 --diversity 0.5 --include-listened
```

Inspect the saved artifact bundle:

```bash
uv run python -m music_recommender.cli artifact-info
```

Recommend artists:

```bash
uv run python -m music_recommender.cli recommend-user --user-id user_1 --top-k 10
```

Recommend with hybrid score explanations:

```bash
uv run python -m music_recommender.cli recommend-user --user-id user_1 --top-k 10 --content-weight 0.25 --explain
```

Recommend with reranking controls (diversity, popularity penalty, and novelty):

```bash
uv run python -m music_recommender.cli recommend-user --user-id user_1 --top-k 10 --content-weight 0.25 --diversity 0.2 --popularity-penalty 0.1 --novelty-weight 0.15
```

Include artists the user already listened to:

```bash
uv run python -m music_recommender.cli recommend-user --user-id user_1 --include-listened
```

Re-rank the recommendations with the bundled learning-to-rank model (trained
during `train` and persisted on the artifact):

```bash
uv run python -m music_recommender.cli recommend-user --user-id user_1 --top-k 10 --ltr
```

`--ltr` asks the service for the `ltr_personalized` strategy, which re-orders the
ALS candidates with the ridge re-ranker described below. If the artifact has no
bundled ranker it falls back to the standard hybrid list. Champion ranking
settings still apply to the underlying candidates.

Show popular artists:

```bash
uv run python -m music_recommender.cli popular-artists --top-k 10
```

Recommend from onboarding preferences:

```bash
uv run python -m music_recommender.cli recommend-profile --artist-ids artist_1,artist_6 --genres pop,electronic --top-k 10 --explain
```

Build a short-term session mix:

```bash
uv run python -m music_recommender.cli recommend-session --user-id user_1 --artist-ids artist_1,artist_6 --genres pop,electronic --mood-tags bright,dancefloor --exclude-artist-ids artist_2 --top-k 10 --content-weight 0.35 --explain
```

Find similar artists with ALS, content, or hybrid similarity:

```bash
uv run python -m music_recommender.cli similar-artists --artist-id artist_2 --method hybrid --top-k 10 --explain
```

Find metadata-similar artists:

```bash
uv run python -m music_recommender.cli content-similar-artists --artist-id artist_2 --top-k 10 --explain
```

Evaluate ALS:

```bash
uv run python -m music_recommender.cli evaluate --top-k 10
```

Compare ALS with a popularity baseline:

```bash
uv run python -m music_recommender.cli evaluate --top-k 10 --folds 5 --compare-baseline
```

Compare ALS, popularity, content-only, and hybrid strategies:

```bash
uv run python -m music_recommender.cli evaluate --top-k 10 --folds 5 --compare-all --no-use-gpu
```

A/B test reranking settings of the same ALS pipeline on identical holdouts:

```bash
uv run python -m music_recommender.cli evaluate --top-k 10 --folds 5 \
  --compare-settings "control:;penalty:popularity_penalty=0.2"
```

Add a learning-to-rank arm that re-ranks the ALS candidates with a lightweight
pointwise model trained on the training fold:

```bash
uv run python -m music_recommender.cli evaluate --top-k 10 --folds 5 --learn-to-rank
```

`--learn-to-rank` reports an additional `ltr` strategy alongside `als` (and any
baselines requested with `--compare-baseline`/`--compare-all`). The re-ranker is
a ridge regressor over interpretable per-candidate features — the ALS
collaborative score, the artist's log popularity and normalized popularity rank,
and the user's interaction count — trained on positive interactions paired with
sampled negatives, then used to re-order the served list. It only re-ranks
candidates the collaborative model already surfaced, so serving stays cheap.

Ablate each active knob of a champion ranking configuration to see its
per-metric contribution:

```bash
uv run python -m music_recommender.cli evaluate --top-k 10 --folds 5 \
  --ablations "popularity_penalty=0.2,diversity=0.5"
```

`--ablations` evaluates the champion config plus a `no_<knob>` arm for every
active knob and a fully neutral `no_ranking` arm on the same holdout, then
reports each arm's signed per-metric delta versus the champion and a knob
importance ranking by total absolute impact. It is an alternative to
`--compare-settings` (and the other compare/`--promote-winner` flags) and
cannot be combined with them.

The ablation result is also persisted as a JSON report (with the arm metrics,
signed deltas, and importance ranking under a stable schema) so runs over
different datasets can be compared side by side. It is written to `reports/`
(override with `--report-dir`):

```bash
uv run python -m music_recommender.cli evaluate --top-k 10 \
  --ablations "popularity_penalty=0.2,diversity=0.5" \
  --report-dir reports/round-1
```

Aggregate many persisted reports (e.g. one per dataset) to surface which knobs
stay important across runs:

```bash
uv run python -m music_recommender.cli ablation-summary --report-dir reports/
```

`ablation-summary` loads every generated report in the directory and prints,
per knob, the mean and standard deviation of the total impact across runs plus
how many reports contributed, ranked by mean impact. A small standard deviation
relative to the mean flags a stable knob, while a large one suggests the knob's
effect depends on the dataset.

The aggregated result is also written as a JSON report (default
`reports/ablation_summary.json`, override with `--summary-path`) so dashboards
and CI can consume the stable knob-importance summary deterministically:

```bash
uv run python -m music_recommender.cli ablation-summary \
  --report-dir reports/ --summary-path reports/ablation_summary.json
```

Spotify integration (optional):

```bash
uv sync --extra spotify
export SPOTIFY_CLIENT_ID=... SPOTIFY_CLIENT_SECRET=...
uv run python -m music_recommender.cli spotify-search-artists "Daft Punk"
uv run python -m music_recommender.cli spotify-artist <spotify_artist_id>
uv run python -m music_recommender.cli spotify-artist-top-tracks <spotify_artist_id>
uv run python -m music_recommender.cli spotify-related-artists <spotify_artist_id>
uv run python -m music_recommender.cli spotify-audio-features --ids <track_id_1>,<track_id_2>
```

Import a real track catalog from Spotify top tracks plus audio features into
the track metadata contract:

```bash
uv run python -m music_recommender.cli spotify-import-catalog \
  --artist-ids <spotify_artist_id_1>,<spotify_artist_id_2> \
  --output data/raw/spotify_track_metadata.csv
```

Track-level recommendations with audio-feature similarity:

```bash
uv run python -m music_recommender.cli prepare-track-data
uv run python -m music_recommender.cli track-recommendations --user-id user_1 --top-k 10
uv run python -m music_recommender.cli similar-tracks --track-id track_1 --top-k 10
uv run python -m music_recommender.cli popular-tracks --top-k 10
```

Tune track recommendations with a popularity penalty or audio-feature
diversity, matching the artist-side knobs, show why each track was
recommended, or blend collaborative artist taste into the ranking:

```bash
uv run python -m music_recommender.cli track-recommendations --user-id user_1 --top-k 10 --popularity-penalty 0.3 --diversity 0.5 --novelty-weight 0.2 --explain
uv run python -m music_recommender.cli track-recommendations --user-id user_1 --top-k 10 --method hybrid --content-weight 0.5
uv run python -m music_recommender.cli track-recommendations --user-id user_1 --top-k 10 --ltr
```

Users with a profile but no track history get popularity fallbacks so track
recommendations never come back empty. Hybrid hits include
`score_components` showing the content, collaborative, and blended scores.

Evaluate track similarity with repeated per-user holdouts, optionally with
the hybrid arm that trains the artist-taste model on each fold:

```bash
uv run python -m music_recommender.cli evaluate-tracks --top-k 10 --folds 2
uv run python -m music_recommender.cli evaluate-tracks --top-k 10 --folds 2 --method hybrid --content-weight 0.5
```

Track evaluation reports precision, recall, MAP, NDCG, catalog coverage,
average popularity, novelty, serendipity, and explanation coverage over the
held-out tracks. Compare similarity against a global-popularity baseline on
the same holdouts:

```bash
uv run python -m music_recommender.cli evaluate-tracks --top-k 10 --folds 2 --compare-baseline
```

A/B test the same track-ranking knobs on identical holdouts, mirroring the
artist-side `evaluate --compare-settings` harness. Each semicolon-separated
label is `label:key=value,...`; an empty value list is the control. The
command prints one metric row per label, the winners-by-metric list, and the
overall best setting:

```bash
uv run python -m music_recommender.cli evaluate-tracks --top-k 10 --folds 2 \
  --compare-settings "control:;penalty:popularity_penalty=0.3;diverse:popularity_penalty=0.3,diversity=0.5"
```

Ablate each active knob of a champion track ranking configuration to measure
per-metric impact and rank knob importance across holdouts, mirroring the
artist-side `--ablations` harness. The report is printed to stdout and saved
to `reports/track_ablation_importance.json` (override with `--report-dir` or `--report-name`):

```bash
uv run python -m music_recommender.cli evaluate-tracks --top-k 10 --folds 2 \
  --ablations "popularity_penalty=0.3,diversity=0.5"
```

Track ablation reports adhere to the same schema as artist ablation reports and
can be aggregated alongside artist reports using `ablation-summary` and viewed
in the Streamlit dashboard:

```bash
uv run python -m music_recommender.cli ablation-summary --report-dir reports/
```

Tune the evaluated recommender with the same ranking knobs, and persist the
run for later comparison:

```bash
uv run python -m music_recommender.cli evaluate-tracks --top-k 10 --folds 2 --popularity-penalty 0.3 --diversity 0.5 --report-name track_tuned
```

Re-rank candidate track recommendations with a lightweight pointwise Ridge model
trained per fold on held-in interactions (`--learn-to-rank`), reporting the `LTR` arm
alongside `Similarity`:

```bash
uv run python -m music_recommender.cli evaluate-tracks --top-k 10 --folds 2 --learn-to-rank
```

Compare artist-level and track-level recommendations side by side on equivalent
holdout splits using cross-surface parity evaluation:

```bash
uv run python -m music_recommender.cli evaluate-surfaces --top-k 10 --folds 2
uv run python -m music_recommender.cli evaluate-surfaces --top-k 10 --folds 2 --compare-all
```

`evaluate-surfaces` evaluates both the artist ALS pipeline and the track audio-feature
similarity pipeline, prints side-by-side metric comparison tables with per-metric deltas,
and saves a persistent standardized report to `reports/surface_comparison.json`
(override with `--report-dir` or `--report-name`).

Sweep multi-objective ranking configurations across holdouts and identify the
non-dominated Pareto frontier balancing relevance, diversity, and novelty:

```bash
uv run python -m music_recommender.cli evaluate --pareto-frontier
uv run python -m music_recommender.cli evaluate --pareto-frontier --report-dir reports/
```

`--pareto-frontier` evaluates configurations across holdouts, displays formatted
comparison tables with Pareto-optimal annotations, prints the best balanced
configuration, and persists the results to `reports/pareto_frontier.json`.

Simulate an online cold-start exploration bandit to decide which cold-start
strategy should serve new users (LinUCB contextual multi-armed bandit):

```bash
uv run python -m music_recommender.cli simulate-bandit --top-k 10 --rounds 100
uv run python -m music_recommender.cli simulate-bandit --top-k 10 --rounds 100 \
  --policy-type thompson_sampling --alpha 1.0 --alpha-decay 0.01 --gamma 0.95 \
  --arms popular,balanced,long_tail --holdout-ratio 0.25
```

`simulate-bandit` splits users into warm/cold pools, learns catalog popularity from
the warm pool, and per round serves top-k artists to a cold-start user using the
bandit's chosen strategy (LinUCB or Thompson Sampling with dynamic exploration cooling),
rewarded by precision@k against the user's held-out engagements. It prints per-arm selection
and reward tables alongside cumulative reward, regret, and the always-popular control (the
current production fallback), persisting results to `reports/bandit_simulation.json` (override
with `--report-dir` or `--report-name`).

Turn a bandit simulation into a live serving policy and serve unknown users by it:

```bash
uv run python -m music_recommender.cli bandit-policy --report-path reports/bandit_simulation.json
uv run python -m music_recommender.cli recommend-user --user-id new_user
```

`bandit-policy` derives per-arm serving weights (softmax over the bandit's learned
mean rewards) and writes them to `reports/cold_start_policy.json`. When that file
exists, `recommend-user` (and the default `RecommenderService.from_artifacts()`
auto-load used by the API and dashboard) serves unknown users with strategy
`bandit_fallback`, ranking cold-start artists by a policy-weighted blend of the
arm rankings; without a policy file, the previous `popular_fallback` behavior is
preserved. Pass `--cold-start-policy-path` to serve with an explicit policy file.

### Online bandit feedback loop

The contextual bandit engine's learned state is a persisted, mergeable prior, so live
feedback keeps accumulating across runs with customizable recency discounting ($\gamma$):

```bash
# persist the trained engine state alongside the report
uv run python -m music_recommender.cli simulate-bandit --top-k 10 --rounds 100 \
  --policy-type thompson_sampling --alpha 0.5 --write-state reports/bandit_state.json

# resume a later simulation from accumulated experience
uv run python -m music_recommender.cli simulate-bandit --top-k 10 --rounds 100 \
  --policy-type thompson_sampling --alpha 0.5 --from-state reports/bandit_state.json

# record the reward observed for a served request that used the bandit
uv run python -m music_recommender.cli record-bandit-feedback \
  --context 0.72,0.10,0.18 --arm popular --reward 0.5 --user-id new_user

# fold live feedback into the prior with gamma discount factor (e.g. gamma=0.9)
uv run python -m music_recommender.cli bandit-update \
  --state-path reports/bandit_state.json --journal-path reports/bandit_feedback.json --gamma 0.9
```

`simulate-bandit --write-state` writes `reports/bandit_state.json` by default and
`--from-state` resumes learning from it. `record-bandit-feedback` appends
`{context, arm, reward}` observations to `reports/bandit_feedback.json`, and
`bandit-update` folds a feedback journal (or a simulation report via
`--report-path`) into a prior state by replaying the engine's additive ridge
update — the state then serves as the next simulation's prior and the report
derived from it feeds `bandit-policy`.

Journal folding is **idempotent**: `bandit-update` records a fold watermark in
the state and folds only the journal records not yet folded, so rerunning it
(or scheduling it nightly, e.g. from a cron job) will never double-count
already-folded feedback. Inspect the full lifecycle — state, per-arm stats,
active policy, journal length/pending count, and last fold — read-only with:

```bash
uv run python -m music_recommender.cli bandit-status
```

### Configuring the bandit context features

The cold-start bandit learns on a per-user context vector whose components are
the **context features** in the engine's feature registry (built-in:
`log_plays`, `log_unique_artists`, `mean_popularity_rank`). The active set is
resolved in one place — engine, service, CLI, API, and dashboard all agree —
via a fixed precedence, and every consumer validates the vector it receives
against that set:

1. an explicit `--context-features` value (CLI) / `context_features` argument
   (service) wins over everything else;
2. otherwise a comma-separated `MUSIC_RECOMMENDER_CONTEXT_FEATURES` env var;
3. otherwise `reports/bandit_context_features.json` if it exists (a JSON list
   of supported names);
4. otherwise the full registry default.

`bandit-context` prints the effective set and its source, and `--set` persists
a new set to the config file so all later runs share it:

```bash
uv run python -m music_recommender.cli bandit-context
uv run python -m music_recommender.cli bandit-context \
  --set log_plays,mean_popularity_rank
```

`simulate-bandit --context-features log_plays,mean_popularity_rank` overrides
the set for one run; the chosen set is recorded in the generated report and in
any persisted state, so `bandit-status`, the API, and the dashboard report the
exact features the state learned on. `bandit-update --context-features ...`,
the API's `POST /bandit/update` body, and serve-time user contexts are all
cross-checked against the state's recorded feature set (a mismatch is an
error). The serve examples below assume the full default set.

### Serving the learned bandit policy with online feedback

`recommend-user` serves unknown users through the learned cold-start policy
when `reports/cold_start_policy.json` exists (see above). Pass
`--record-feedback` to journal every such serve — the served context (neutral
for a brand-new user unless `--context` supplies the observed observation
window), and one serve-fidelity reward per positive-weight policy arm (each
arm's precision@k of the blended response against that arm's own ranking) are
appended to the feedback journal so live traffic folds back into the next
prior via `bandit-update`:

```bash
# serve an unknown user, recording the bandit's own serve feedback
uv run python -m music_recommender.cli recommend-user --user-id new_user \
  --record-feedback

# serve the same user carrying the context your system observed about them
# (log_plays, log_unique_artists, mean_popularity_rank)
uv run python -m music_recommender.cli recommend-user --user-id new_user \
  --record-feedback --context 0.72,0.10,0.18

# fold the served observations into the next simulation prior (idempotent,
# safe to rerun or schedule so live traffic always folds back into the state)
uv run python -m music_recommender.cli bandit-update \
  --state-path reports/bandit_state.json --journal-path reports/bandit_feedback.json
```

The API equivalent is
`GET /recommend/user/{user_id}?record_feedback=true` (plus an optional
`context=a,b,c` query parameter), and `--feedback-path` overrides the journal
used by the CLI. Crediting every arm (not just the dominant one) lets
`bandit-update` fold feedback influence across the whole policy. Known users
and the plain `popular_fallback` branch never record. The same lifecycle is
exposed over the API (`GET /bandit/status`, `POST /bandit/update`) and as a
"Cold-Start Bandit" tab in the dashboard with a one-click fold action.

### Real-Time Streaming Feedback Ingestion and Non-Blocking Buffering

In high-throughput environments, appending feedback synchronously to disk during request serving introduces I/O latency and contention. The system provides `StreamingFeedbackQueue` to decouple feedback collection from the request serving thread:

1. **Non-Blocking Ingestion**: Served feedback records are validated and pushed onto an in-memory bounded queue without blocking the calling thread.
2. **Backpressure Strategies**: Under burst traffic, configurable backpressure policies protect system memory:
   - `drop_oldest`: Evicts the oldest unwritten feedback items when queue reaches `max_queue_size`.
   - `reject`: Rejects new records without modifying existing queue items (with optional `FeedbackQueueFullError`).
   - `block`: Pauses enqueueing threads up to `enqueue_timeout` before rejecting.
3. **Background Batch Flusher**: A daemon worker flushes accumulated records to disk atomically in chunks (`batch_size`) or when `flush_interval_seconds` elapses.
4. **Service Integration**: Enable via `RecommenderService(enable_streaming_feedback=True)` or pass a custom `feedback_queue`. When active, `recommend_user` returns `"queued": True` along with real-time `"queue_depth"`, and metrics are exposed in `bandit_status()["streaming_queue"]`.

```python
from music_recommender.bandit import BackpressureStrategy, StreamingFeedbackQueue
from music_recommender.service import RecommenderService

# Run service with non-blocking streaming feedback queue
with StreamingFeedbackQueue(
    max_queue_size=10_000,
    batch_size=50,
    flush_interval_seconds=1.0,
    backpressure=BackpressureStrategy.DROP_OLDEST,
) as feedback_queue:
    service = RecommenderService.from_artifacts(feedback_queue=feedback_queue)
    response = service.recommend_user("unknown_user", top_k=5, record_feedback=True)
    # response["feedback"]["queued"] is True
    # response["feedback"]["queue_depth"] reports current buffered records
```

### Asynchronous Background Maintenance Daemon and Policy Hot-Reloading

For continuous online learning without manual operator intervention or external cron jobs, `BanditMaintenanceWorker` runs as an integrated background daemon thread inside `RecommenderService`:

1. **Periodic Sweeping**: Automatically wakes up at a configured interval (`interval_seconds` or `MUSIC_RECOMMENDER_BANDIT_MAINTENANCE_INTERVAL`, default `60.0`s) to check pending feedback in the journal. When pending records reach `min_pending_records` (default `50`), it folds them into `reports/bandit_state.json`.
2. **Streaming Queue Coordination**: If `StreamingFeedbackQueue` is configured, the maintenance worker flushes pending in-memory records to disk before inspecting the journal, ensuring zero record lag.
3. **Automated Snapshot Rotation**: With `snapshot_on_sweep=True` (or `MUSIC_RECOMMENDER_BANDIT_SNAPSHOT_ON_SWEEP=1`), each successful sweep creates a timestamped state snapshot and prunes older snapshots to retain the latest `N` (default `10`).
4. **Dynamic Policy Hot-Reloading**: With `auto_update_policy=True` (or `MUSIC_RECOMMENDER_BANDIT_AUTO_UPDATE_POLICY=1`, default `True`), the worker derives an updated cold-start policy vector from folded bandit states and dynamically hot-reloads `service.cold_start_policy` in-memory without service restart or downtime.
5. **Thread Safety & Lifecycle**: Uses reentrant locking to synchronize sweeps with serving threads. Shuts down cleanly during service context exit, `service.close()`, or FastAPI lifespan termination.
6. **Telemetry & Observability**: Real-time worker metrics (`sweeps_count`, `records_folded_count`, `last_sweep_duration_seconds`, `last_error`, `is_running`) are exposed in `service.maintenance_status()` and `service.bandit_status()["maintenance_worker"]`.

```python
from music_recommender.service import RecommenderService

# Enable background maintenance worker with automatic snapshotting
with RecommenderService.from_artifacts(
    enable_maintenance=True,
    maintenance_interval_seconds=30.0,
    snapshot_on_sweep=True,
    auto_update_policy=True,
) as service:
    # Trigger an immediate manual sweep on demand
    sweep_outcome = service.trigger_maintenance_sweep()

    # Inspect worker status and telemetry
    metrics = service.maintenance_status()
    # {"is_running": True, "sweeps_count": 1, "records_folded_count": 52, ...}
```

### Automated Online Sweeping, State Snapshots, and Policy Drift

To operationalize the cold-start bandit in production environments:

1. **Automated Online Sweeping**: Configure `auto_sweep_threshold` (or `MUSIC_RECOMMENDER_BANDIT_AUTO_SWEEP_THRESHOLD` environment variable). When serving requests with `--record-feedback`, the service tracks pending feedback impressions and automatically folds them into `reports/bandit_state.json` when the threshold is reached. Alternatively, run the background worker CLI:
   ```bash
   # One-shot sweep if pending feedback reaches threshold (default: 50)
   uv run python -m music_recommender.cli bandit-sweep --threshold 50 --snapshot-on-sweep

   # Daemon worker checking every 30s
   uv run python -m music_recommender.cli bandit-sweep --loop --interval 30 --snapshot-on-sweep
   ```

2. **State Snapshot Management**: Create and manage timestamped copies of `reports/bandit_state.json` in `reports/bandit_snapshots/`:
   ```bash
   # Create a snapshot with an optional label
   uv run python -m music_recommender.cli bandit-snapshot --create --label baseline

   # List all persisted snapshots
   uv run python -m music_recommender.cli bandit-snapshot --list

   # Restore a snapshot to active state
   uv run python -m music_recommender.cli bandit-snapshot --restore bandit_state_20260927T000000Z_baseline.json

   # Prune older snapshots, keeping only the 5 newest
   uv run python -m music_recommender.cli bandit-snapshot --prune 5
   ```

3. **Policy Parameter Drift Tracking**: Compute Ridge regression weight deltas ($\Delta\theta = A^{-1}b$), $L_2$ drift norms, cosine similarity, selection growth, and dominant arm changes between states or snapshots:
   ```bash
   # Compare current state against the latest snapshot
   uv run python -m music_recommender.cli bandit-drift

   # Compare against a specific reference snapshot
   uv run python -m music_recommender.cli bandit-drift --reference bandit_state_20260927T000000Z_baseline.json
   ```

4. **Automated Drift Guardrails, Champion Pinning, and Rollback**:
   Protect live serving from model divergence, sudden reward drops, and unintended arm flipping:
   - **Champion Snapshot Tagging**: Mark stable, verified snapshots as champions to protect them from pruning eviction and designate them as automated rollback targets (`bandit-snapshot --tag-champion <name>`).
   - **Drift Safety Thresholds**: Compare candidate states against reference or champion snapshots with configurable guardrails for maximum $L_2$ parameter drift, minimum cosine similarity, maximum mean reward drop, and dominant arm changes (`bandit-drift --check-safety`).
   - **Automated Rollback & Hot-Reloading**: Atomically restore active state to champion or target snapshots upon safety violations (`bandit-rollback`), immediately hot-reloading serving policy weights in memory without service interruption.
   - **Daemon Worker Guardrails**: Enable automatic drift safety checking and rollback on periodic sweeps (`bandit-sweep --enable-guardrails --auto-rollback` or environment variables `MUSIC_RECOMMENDER_BANDIT_DRIFT_*`).

   ```bash
   # Create a snapshot and tag it as champion
   uv run python -m music_recommender.cli bandit-snapshot --create --label prod_champion --tag-champion

   # Evaluate drift safety against the champion snapshot
   uv run python -m music_recommender.cli bandit-drift --check-safety --max-l2 2.5 --min-cosine 0.8 --max-reward-drop 0.1

   # Rollback active state to the champion snapshot
   uv run python -m music_recommender.cli bandit-rollback --reason "Sudden reward drop detected"

   # Run automated sweeping with drift safety guardrails and auto-rollback enabled
uv run python -m music_recommender.cli bandit-sweep --threshold 50 --enable-guardrails --auto-rollback
    ```

    In Python via `RecommenderService`:
    ```python
    # Tag a champion snapshot
    service.tag_champion_snapshot("bandit_state_20261006T200000Z_prod.json")

    # Evaluate drift safety
    safety = service.evaluate_drift_safety(
        max_l2_drift=2.5,
        min_cosine_similarity=0.8,
        max_reward_drop=0.1,
    )
    if not safety["is_safe"]:
        service.rollback_bandit_state(reason="Drift guardrail threshold exceeded")
    ```

5. **Maintenance Daemon for Scheduled Feedback Folding**:
    Run a dedicated maintenance worker that periodically sweeps pending feedback into the bandit state, with Prometheus telemetry and health checks:
    ```bash
    # Start the maintenance daemon (default: 1 hour interval, threshold=1)
    uv run python -m music_recommender.cli maintenance-daemon

    # Custom interval (e.g., 30 minutes)
    uv run python -m music_recommender.cli maintenance-daemon --interval 1800 --threshold 10

    # Write a JSON heartbeat every cycle so external health checks can verify
    # loop liveness (epoch timestamp + worker metrics; no HTTP endpoint served)
    uv run python -m music_recommender.cli maintenance-daemon --interval 1800 \
      --heartbeat-path reports/maintenance_heartbeat.json

    # With drift guardrails and auto-rollback
    uv run python -m music_recommender.cli maintenance-daemon --interval 1800 --enable-guardrails --auto-rollback --max-l2 2.5

    # Check maintenance worker status
    uv run python -m music_recommender.cli maintenance-status

    # Trigger an immediate manual fold
    uv run python -m music_recommender.cli trigger-fold
    ```

    In Python via `RecommenderService`:
    ```python
    # Start/stop the maintenance worker
    service = RecommenderService.from_artifacts(enable_maintenance=True, maintenance_interval_seconds=3600)
    service.start_maintenance()

    # Get worker status and metrics
    status = service.maintenance_status()
    print(f"Sweeps: {status['sweeps_count']}, Records folded: {status['records_folded_count']}")

    # Trigger immediate sweep
    result = service.trigger_maintenance_sweep()
    print(f"Folded {result['records_folded_count']} records")

    service.stop_maintenance()
    ```

    Via REST API:
    ```bash
    # Get maintenance worker status
    curl http://localhost:8000/maintenance/status

    # Trigger immediate fold
    curl -X POST http://localhost:8000/maintenance/trigger
    ```

    The maintenance worker can also be deployed as a standalone container via Docker Compose:
    ```bash
    docker compose --profile maintenance up -d maintenance
    ```

    In containerized deployments the daemon writes `/tmp/maintenance_heartbeat.json`
    and the compose healthcheck considers the container healthy only while that
    heartbeat is fresh (timestamp within 2x the sweep interval) and reports
    `"running": true` — so a wedged or exited daemon loop turns the container
    unhealthy for Orchestrator restarts without the worker serving any HTTP
    endpoint.


### Multi-Policy Benchmarking, State Derivation, and Off-Policy Evaluation (OPE)

1. **Comparative Multi-Policy Benchmarking**:
   Benchmark LinUCB, Thompson Sampling, and Epsilon-Greedy policies side-by-side across identical user holdouts:
   ```bash
   uv run python -m music_recommender.cli simulate-bandit --compare-policies --rounds 50
   ```

2. **State-Driven Policy Derivation with Temperature Annealing**:
   Derive serving softmax weights directly from a learned state snapshot:
   ```bash
   uv run python -m music_recommender.cli bandit-policy --from-state reports/bandit_state.json --temperature 1.2 --temperature-decay 0.01 --min-temperature 0.05
   ```

3. **Offline Policy Evaluation (OPE)**:
   Evaluate candidate policies counterfactually using Inverse Propensity Scoring (IPS), SnIPS, Direct Method (DM), and Doubly Robust (DR) estimation on logged feedback journals:
   ```bash
   uv run python -m music_recommender.cli bandit-eval-offline --feedback-path data/bandit_feedback.jsonl --policy-type epsilon_greedy --alpha 0.1 --write-report
   ```

Track evaluation reports land in `reports/` as JSON (`track_evaluation.json`
by default), recording the run configuration and per-arm metrics. Specify
`--report-dir` to customize the output directory.

### Streaming & Bandit Observability, Health Diagnostics, and Operator Tooling

Production deployments require real-time visibility into ingestion queue saturation, background sweep latencies, drift safety guardrails, and offline policy evaluation. The system provides granular telemetry instrumentation across the CLI, Python Service, and REST API:

1. **Queue Capacity and Saturation Telemetry**:
   `StreamingQueueMetrics` reports real-time queue depth (`buffered_events`), capacity limit (`max_queue_size`), buffer saturation percentage (`utilization_pct`), active backpressure mode (`backpressure`), and batch flush metrics (`total_flushed_batches`, `flush_errors`).

2. **Maintenance Sweep Latency Profiling**:
   `BanditMaintenanceWorker` instruments execution timings across all automated sweep cycles:
   - `total_sweep_duration_seconds`: Cumulative wall-clock seconds spent folding feedback.
   - `avg_sweep_duration_seconds`: Average latency per sweep cycle.
   - `min_sweep_duration_seconds`: Fastest observed sweep cycle.
   - `max_sweep_duration_seconds`: Peak sweep latency spike.

3. **Off-Policy Evaluation (OPE) Confidence Intervals**:
   `compute_off_policy_evaluation` computes 95% normal-distribution confidence intervals (`ci_95`) for `ips`, `direct_method`, and `doubly_robust` value estimators based on standard error:
   $$[\hat{V} - 1.96 \cdot \text{SE}, \hat{V} + 1.96 \cdot \text{SE}]$$

4. **Automated Health Evaluation**:
   `service.streaming_health()` grades pipeline health as `healthy`, `degraded`, or `unhealthy` by evaluating:
   - Daemon thread liveness for ingestion queue and maintenance worker.
   - Unhandled flush errors or maintenance exceptions.
   - Buffer saturation thresholds (warning at $\ge 80\%$, critical backpressure alert at $100\%$).
   - Active drift guardrail safety breaches.

5. **Operator CLI Tooling**:
   - `bandit-observability`: Renders visual diagnostics tables or machine-readable JSON (`--json`), with optional on-demand OPE evaluation (`--include-ope`):
     ```bash
     # Human-readable operator diagnostics table
     uv run python -m music_recommender.cli bandit-observability

     # Machine-readable telemetry with off-policy confidence intervals
     uv run python -m music_recommender.cli bandit-observability --include-ope --json
     ```
   - `bandit-status --json`: Emits structured JSON state and journal metrics for monitoring agents:
     ```bash
     uv run python -m music_recommender.cli bandit-status --json
     ```

### Prometheus Metrics Scraping & OpenTelemetry Collector Integration

The service provides standard, pure-Python Prometheus text exposition (version 0.0.4) metrics at `/metrics` for direct scraping by Prometheus or OpenTelemetry collectors:

1. **Exposition Endpoint**: `GET /metrics` returns `Content-Type: text/plain; version=0.0.4; charset=utf-8`.
2. **Key Metric Families**:
   - `music_recommender_info`: System version, python version, and environment labels.
   - `music_recommender_up`: Service operational readiness (1=running, 0=unavailable).
   - `music_recommender_artifact_*`: Active indexed users, artists, and interaction counts.
   - `music_recommender_bandit_arm_weight{arm="..."}`: Cold-start policy serving weights.
   - `music_recommender_streaming_queue_*`: Queue size, capacity, utilization ratio, records enqueued/flushed/dropped, flush errors.
   - `music_recommender_maintenance_*`: Background worker liveness, cycle count, sweeps, records folded, sweep latencies (last/min/max/avg/total), drift evaluations, drift violations, rollbacks.
   - `music_recommender_streaming_health{status="..."}`: Real-time health classification flags.
   - `music_recommender_http_requests_total{endpoint="...",method="...",status="..."}`: Handled HTTP request counts.
   - `music_recommender_http_request_duration_seconds`: Request latency histogram buckets, sum, and count.

3. **Prometheus Scrape Configuration**:
   A ready-to-use scrape job is provided in [`configs/prometheus.yml`](configs/prometheus.yml):
   ```yaml
   scrape_configs:
     - job_name: "music_recommender"
       scrape_interval: 10s
       metrics_path: "/metrics"
       static_configs:
         - targets: ["localhost:8000"]
   ```

4. **OpenTelemetry Collector Configuration**:
   An OpenTelemetry Collector pipeline template is provided in [`configs/otel-collector-config.yaml`](configs/otel-collector-config.yaml), configuring Prometheus metrics scraping, batch processing, memory limiting, and forwarding via OTLP and Prometheus exporters.

5. **CLI Metrics Export Tooling**:
   The recommender metrics can be exported directly from the command line for offline evaluation, debugging, ingestion pipelines, or cron-based scraping:
   ```bash
   # Export Prometheus 0.0.4 text format to stdout
   uv run python -m music_recommender.cli export-metrics

   # Export formatted JSON to stdout
   uv run python -m music_recommender.cli export-metrics --format json

   # Export InfluxDB Line Protocol 2.0 format to stdout or file
   uv run python -m music_recommender.cli export-metrics --format influxdb

   # Push metrics to external collector (InfluxDB v2, VictoriaMetrics, or Telegraf)
   uv run python -m music_recommender.cli push-metrics \
     --endpoint-url http://localhost:8086/api/v2/write \
     --protocol influxdb \
     --dry-run

   # Correlate active alert incidents and attribute root causes
   uv run python -m music_recommender.cli alert-correlate

   # Export to a file with custom monitoring labels and timestamps
   uv run python -m music_recommender.cli export-metrics \
     --format prometheus \
     -o /var/log/metrics/recommender.prom \
     -l env=production \
     -l region=us-east-1 \
     --include-timestamps
   ```

### Alerting Rules & Webhook Notifications

Threshold alerts over the metrics above are declared once in `music_recommender.alerting.DEFAULT_ALERT_RULES` (service down, degraded/unhealthy streaming health, queue utilization ≥ 80%, dropped records, flush errors, stopped maintenance worker, sweep errors, drift violations, automatic rollbacks) and reused in two places:

1. **Prometheus** — [`configs/alert-rules.yml`](configs/alert-rules.yml) is generated from the same definitions and loaded through `rule_files` in [`configs/prometheus.yml`](configs/prometheus.yml). Regenerate after changing rules with:

    ```bash
    uv run python -m music_recommender.alerting configs/alert-rules.yml
    ```

    A test fails if the checked-in file drifts from the generator.

2. **In-process evaluation with webhook dispatch** — `RecommenderService.evaluate_alerts()` (also `GET /alerts`) evaluates the rules against live metrics, tracks `pending → firing → resolved` state (rules can require several consecutive breaches via `for_evaluations`; counter rules compare growth between evaluations), and POSTs one JSON payload per firing/resolved transition to the webhook configured by `MUSIC_RECOMMENDER_ALERT_WEBHOOK_URL` (or `RecommenderService(alert_webhook_url=...)`). Deliveries are retried with exponential backoff; final failures are logged and never raised into request handling. An invalid (non-`http(s)`) URL is rejected at startup.

    ```bash
    export MUSIC_RECOMMENDER_ALERT_WEBHOOK_URL=https://hooks.example.com/alerts
    curl "http://localhost:8000/alerts"                 # evaluate, notify, return states
    curl "http://localhost:8000/alerts?dispatch=false"  # evaluate without notifying
    ```

    Evaluation runs when `GET /alerts` is called (for example from a cron job or uptime probe); there is no built-in background scheduler. When artifacts are not loaded, `/alerts` still returns HTTP 200 and reports `ServiceDown` as firing.

3. **Alertmanager & multi-tier routing** — [`configs/alertmanager.yml`](configs/alertmanager.yml) routes alerts by severity (`critical` with 1h repeat interval vs `warning` with 4h repeat interval) and applies inhibition rules (e.g. `ServiceDown` inhibits component warning alerts during total service outages). Regenerate with:

    ```bash
    uv run python -m music_recommender.alerting --alertmanager configs/alertmanager.yml
    ```

4. **Operator alert tooling CLI** — Check live alert states, dispatch test notifications, or inspect received alert history directly from the terminal:

    ```bash
    uv run music-recommender check-alerts               # formatted status table
    uv run music-recommender check-alerts --format json # structured JSON payload
    uv run music-recommender check-alerts --firing-only # filter to firing rules
    uv run music-recommender check-alerts --fail-on-critical # exit code 1 if critical alerts fire
    uv run music-recommender test-alert --dry-run      # preview synthetic notification payload
    uv run music-recommender test-alert --webhook-url http://localhost:8000/alerts/webhook # test delivery
    uv run music-recommender alert-history              # inspect recent alert notification history
    uv run music-recommender alert-history --include-spillover # include disk spillover records
    uv run music-recommender alert-history --format json # structured JSON audit trail
    uv run music-recommender alert-history --channel alertmanager --status firing # filter notifications
    uv run music-recommender alert-dlq                  # inspect dead-letter queue records
    uv run music-recommender alert-dlq --purge          # clear dead-letter queue
    uv run music-recommender replay-alerts events.jsonl --dry-run # preview alert sequence replay
    uv run music-recommender replay-alerts events.jsonl --target-url http://localhost:8000/alerts/webhook
    uv run music-recommender rotate-alerts --max-backups 5 --max-age-days 30 # rotate logs & prune
    uv run music-recommender retry-dlq --dry-run        # simulate DLQ retry with backoff
    uv run music-recommender archive-alerts backup.tar.gz --format tar.gz    # export archive bundle
    uv run music-recommender throttle-stats             # inspect notification rate-limiting & suppression
    uv run music-recommender throttle-stats --reset     # reset alert throttling state
    uv run music-recommender test-gateway pagerduty --routing-key $KEY # test PagerDuty integration
    uv run music-recommender test-gateway opsgenie --api-key $KEY     # test Opsgenie integration
    uv run music-recommender remediation-history        # inspect automated self-healing actions
    uv run music-recommender trigger-action flush_feedback_queue --dry-run # preview self-healing execution
    uv run music-recommender circuit-stats              # inspect outbound circuit breaker states
    uv run music-recommender circuit-stats --reset      # reset circuit breakers to CLOSED
    uv run music-recommender silence-alert HighLatency -d 3600  # silence alert rule for 1 hour
    uv run music-recommender list-silences              # list active alert silences
    uv run music-recommender schedule-maintenance -n "DB Upgrade" -d 7200 # schedule maintenance window
    uv run music-recommender list-maintenance           # inspect scheduled maintenance windows
    uv run music-recommender alert-analytics            # display MTTD, MTTR, and SLO compliance
    uv run music-recommender alert-analytics --json     # structured JSON telemetry payload
    uv run music-recommender incident-history           # display historical incident lifecycles
    uv run music-recommender incident-history --active-only # filter to ongoing incidents
    ```

5. **Alertmanager webhook ingestion & history buffer** — The API provides a webhook receiver at `POST /alerts/webhook` that parses standard Prometheus/Alertmanager v4 webhook payloads as well as internal transitions, recording them in a thread-safe in-memory ring buffer (default capacity 500 events). Query recent events at `GET /alerts/history` or inspect them in the Streamlit dashboard sidebar.

6. **Dead-Letter Queue (DLQ) & alert replay engine** — Malformed or unparseable alert webhook payloads are captured automatically into persistent dead-letter queue files (`alerts_dlq.jsonl`) with error context and headers, queryable via `GET /alerts/dlq` and `music-recommender alert-dlq`. Evicted alerts spill to `alerts_spillover.jsonl` without dropping incident history. Historical alert sequences can be replayed against local or staging endpoints via `POST /alerts/replay` or the `music-recommender replay-alerts` CLI command.

7. **Storage size rotation, retention pruning & archive bundles** — Persistent spillover and DLQ files support automatic and on-demand size-capped rotation (`.1`, `.2`, etc.) and age-based retention pruning (`rotate-alerts`, `POST /alerts/rotate`). Failed notifications in the DLQ can be retried with exponential backoff (`retry-dlq`, `POST /alerts/dlq/retry`), and complete storage snapshots can be exported as compressed `.tar.gz` or `.zip` archive bundles (`archive-alerts`, `GET /alerts/archive`).

8. **Notification throttling, escalation policies & incident gateways** — Sliding-window deduplication and rate limiting prevent notification storms during catastrophic failure cascades (`throttle-stats`, `GET /alerts/throttling/stats`, `POST /alerts/throttling/reset`). Multi-tier escalation policies route persistent unacknowledged alerts to elevated responder channels based on firing duration. Native PagerDuty Events API v2 and Opsgenie Alert API v2 gateways deliver rich incident context without vendor SDK dependencies (`test-gateway`, `POST /alerts/gateway/test`).

9. **Automated Incident Remediation & Outbound Circuit Breaking** — Self-healing runner executes targeted remediation actions (`remediation-history`, `trigger-action`, `GET /alerts/remediation/rules`, `POST /alerts/remediation/trigger`) upon alert triggers with cooldown suppression, attempt bounding, and execution profiling. Resilient three-state circuit breakers (`circuit-stats`, `GET /alerts/circuit-breaker/stats`, `POST /alerts/circuit-breaker/reset`) guard outbound webhook and gateway calls, failing fast without thread or socket exhaustion during remote provider degradation.

10. **Alert Silencing, Maintenance Windows & Chat Adapters** — Dynamic silence rules and scheduled maintenance windows suppress notification dispatch while preserving transition logs (`silence-alert`, `list-silences`, `schedule-maintenance`, `list-maintenance`, `/alerts/silences/*`, `/alerts/maintenance/*`). First-class Slack Block Kit and Microsoft Teams Adaptive Card adapters deliver formatted status indicators and interactive dashboard action buttons.

11. **Alert Incident Analytics, MTTD/MTTR Telemetry & Prometheus Exporter** — Comprehensive incident lifecycle tracking and quantitative reliability telemetry (`alert-analytics`, `incident-history`, `/alerts/analytics/*`). Evaluates Mean Time to Detect (MTTD), Mean Time to Resolve (MTTR), Mean Time Between Failures (MTBF), and Service Level Objective (SLO) availability compliance percentages per alert rule. Native Prometheus gauges export live alert status, MTTD, MTTR, active silence counts, maintenance window states, and circuit breaker health (`music_recommender_alert_active`, `music_recommender_alert_mttd_seconds`, `music_recommender_alert_mttr_seconds`, `music_recommender_alert_silences_active`, `music_recommender_alert_maintenance_active`, `music_recommender_alert_circuit_breaker_state`).

12. **Distributed Tracing, W3C Trace Context & OpenTelemetry Interop** — Ambient trace context propagation across coroutines and threads via `contextvars.ContextVar`, adhering to W3C `traceparent` and `tracestate` standards. Operators can inspect buffered spans, timeline breakdowns, and OpenTelemetry OTLP JSON exports:

    ```bash
    uv run music-recommender list-traces                      # display recent buffered execution spans
    uv run music-recommender list-traces --status error        # filter to failing spans
    uv run music-recommender trace-inspect <trace_id>          # inspect complete span timeline breakdown
    uv run music-recommender trace-inspect <trace_id> --otlp   # export canonical OpenTelemetry JSON payload
    ```

13. **Distributed Rate Limiting, Token-Bucket Throttling & Tenant Quotas** — Multi-tenant rate limiting (`free`, `pro`, `enterprise`) combining token-bucket burst smoothing, sliding-window caps, daily quotas, abuse quarantine, and state snapshot synchronization:

    ```bash
    uv run music-recommender ratelimit-stats                         # inspect aggregate limiter stats & tenant quotas
    uv run music-recommender tenant-quota acme --set-tier pro        # upgrade tenant quota tier
    uv run music-recommender tenant-quota acme --unblock --json      # lift quarantine and emit JSON snapshot
    ```

14. **Model Shadow Deployment, Canary Traffic Splitting & Online A/B Guardrails** — Deterministic sticky bucketing, sampled shadow mirroring with Jaccard overlap comparison, two-proportion z-test CTR significance, and automated rollback:

    ```bash
    uv run music-recommender canary-status                           # inspect active canary/shadow policy and arm metrics
    uv run music-recommender canary-configure --weight 0.2 --shadow  # route 20% canary traffic with shadow mirroring
    uv run music-recommender canary-configure --evaluate --json      # evaluate A/B guardrails and emit JSON report
    ```

15. **Feature Store Drift Monitoring & Embedding Staleness Detection** — Population Stability Index (PSI), mean z-shift checks, embedding freshness/cosine retention monitoring, and cooldown-guarded retraining triggers:

    ```bash
    uv run music-recommender drift-status                            # inspect registered baselines & embedding age
    uv run music-recommender drift-evaluate --json                   # evaluate feature drift & retrain decision
    uv run music-recommender drift-evaluate --acknowledge-retrain    # mark retraining complete & start cooldown
    ```

16. **Multi-Region Model Replication, Edge Caching & Geo-Failover Routing** — SHA-256 artifact manifests, edge cache synchronization, regional health scoring, and automatic geo-failover routing:

    ```bash
    uv run music-recommender replication-status                      # inspect regional health & edge cache sync
    uv run music-recommender replication-sync --publish-version v2   # publish manifest & sync all healthy regions
    ```

17. **Interactive Explainability Graph, Counterfactual Recourse & User Preference Controls** — 3-layer `user -> factor -> artist` explanation graphs, actionable counterfactual recourse, and user preference overrides (genre boosts/mutes, mood boosts, artist blocks):

    ```bash
    uv run music-recommender explain-graph user_1 --top-k 5          # generate user explanation graph
    uv run music-recommender user-preferences user_1 --boost-genre jazz:0.5 --mute-genre metal
    ```

18. **Federated Privacy-Preserving Personalization, DP Noise Budgets & Consent Ledger** — Per-user epsilon/delta budget accounting, L2 clipping, Gaussian DP noise injection, and consent-gated federated update aggregation:

    ```bash
    uv run music-recommender privacy-status                          # inspect consent ledger & epsilon spent
    uv run music-recommender privacy-consent user_1 --grant personalization,federated_updates
    ```

19. **Automated Incident Postmortems, Root-Cause Runbooks & SLA Reporting** — Structured incident postmortem generation with Markdown export, symptom-to-runbook matching, and rolling SLA error-budget burn reporting:

    ```bash
    uv run music-recommender postmortem-generate inc-001 --title "Latency Spike" --severity sev2 --duration 12 --symptoms latency,p99
    uv run music-recommender sla-report                              # inspect rolling SLA & error-budget burn
    ```

20. **Cross-Platform Cold-Start Metadata Transfer & Semantic Artist Onboarding** — Project zero-interaction external artists into the collaborative embedding space using weighted metadata similarity to catalog anchors:

    ```bash
    uv run music-recommender onboarding-status                       # inspect catalog anchors & onboarding confidence
    uv run music-recommender onboard-artist ext_001 --name "Nova Synth" --platform spotify --genres synthwave,electronic --moods energetic
    ```

21. **Real-Time Listening Session Mood Trajectory & Adaptive Playlist Sequencing** — Order session playlists along smooth energy/valence arcs (`warm_up`, `cool_down`, `peak_arc`, `steady_vibe`, `mood_lift`) with transition smoothness scoring:

    ```bash
    uv run music-recommender trajectory-status                       # inspect active sessions & smoothness scores
    uv run music-recommender trajectory-sequence sess_01 --arc warm_up --top-k 5
    ```

22. **Multi-Tenant Cost Attribution, Serving SLO Budgeting & Capacity Forecasting** — Attribute per-tenant serving/training USD costs and forecast replica capacity via linear trend extrapolation:

    ```bash
    uv run music-recommender cost-status                             # inspect multi-tenant USD spend & budget alerts
    uv run music-recommender capacity-forecast --samples 100000,120000,140000 --horizon-days 30
    ```

23. **Automated Model Card Generation, Bias & Fairness Auditing & Compliance Export** — Audit recommendation exposure Gini, long-tail share, catalog coverage, and group disparity, and export structured Markdown/JSON compliance model cards:

    ```bash
    uv run music-recommender fairness-audit                          # run exposure & long-tail fairness audit
    uv run music-recommender model-card --model-version 0.53.0       # export Markdown compliance model card
    ```

24. **Multi-Modal Audio/Lyrics Semantic Vector Index & Hybrid ANN Recall Evaluator** — Fuse collaborative, audio, and lyrics embeddings into an LSH-ANN index and benchmark Recall@K vs exact cosine search:

    ```bash
    uv run music-recommender vector-index-status                     # inspect indexed items, LSH buckets, and recall
    uv run music-recommender vector-index-benchmark --top-k 5        # run hybrid ANN Recall@K benchmark
    ```

25. **Automated Canary Rollback Playbooks & Chaos Fault-Injection Harness** — Simulate latency/error blast radius and execute automated or manual canary rollback playbooks:

    ```bash
    uv run music-recommender chaos-status                            # inspect active fault rules and rollback runs
    uv run music-recommender chaos-simulate --fault-type latency_spike --latency-ms 450
    uv run music-recommender chaos-rollback --playbook-id default-latency-rollback --dry-run
    uv run music-recommender graph-status                            # inspect listening graph & collaborative playlists
    uv run music-recommender graph-communities --max-iterations 20
    uv run music-recommender co-author-playlist --users user_1,user_2 --strategy borda --top-k 5
    ```

## API Reference

Train before starting the API:

```bash
uv run python -m music_recommender.cli train
```

Run FastAPI:

```bash
uv run uvicorn api.main:app --reload
```

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Basic API message |
| `GET` | `/health` | Artifact and service health (including `streaming_status`) |
| `GET` | `/health/streaming` | Real-time streaming queue and maintenance health (200 OK or 503 Service Unavailable) |
| `GET` | `/metrics` | Prometheus 0.0.4 text exposition metrics for Prometheus and OpenTelemetry collectors |
| `GET` | `/alerts?dispatch=true` | Evaluate alert rules on live metrics, notify the webhook on state changes, and return rule states |
| `POST` | `/alerts/webhook?channel=alertmanager` | Ingest external Prometheus/Alertmanager or internal webhook notifications into the ring buffer |
| `GET` | `/metrics/influxdb?measurement=music_recommender` | Real-time service metrics formatted in InfluxDB Line Protocol 2.0 |
| `POST` | `/metrics/push` | Push current service metrics to a remote telemetry collector endpoint |
| `GET` | `/alerts/history?limit=50&channel=alertmanager&include_spillover=true` | Query received alert notification history and audit log |
| `GET` | `/alerts/dlq?limit=50` | Query captured dead-letter queue records for unparseable or rejected alerts |
| `DELETE` | `/alerts/dlq` | Purge captured dead-letter queue records |
| `GET` | `/alerts/storage/stats` | Storage disk usage, file sizes, and rotated backup counts |
| `POST` | `/alerts/rotate?max_backups=5&max_age_days=30` | Trigger size-capped rotation and retention pruning |
| `POST` | `/alerts/dlq/retry?max_retries=3&dry_run=false` | Retry dead-letter queue records with exponential backoff |
| `GET` | `/alerts/archive?format=tar.gz` | Download compressed snapshot archive bundle of alert storage |
| `GET` | `/alerts/throttling/stats` | Return notification rate-limiting and deduplication metrics |
| `POST` | `/alerts/throttling/reset` | Reset in-memory alert throttling state and suppression counters |
| `POST` | `/alerts/gateway/test` | Test dispatching synthetic alert to PagerDuty, Opsgenie, or Webhook |
| `POST` | `/alerts/replay?dry_run=false` | Replay serialized alert notification sequence into the service |
| `GET` | `/alerts/correlation?limit=50&window_seconds=300` | Incident root-cause correlation analysis of active alert notifications |
| `POST` | `/alerts/correlate` | Analyze an arbitrary batch of alert events and attribute root causes and symptoms |
| `GET` | `/alerts/remediation/rules` | Inspect configured automated self-healing remediation rules |
| `GET` | `/alerts/remediation/history?limit=50` | Query executed self-healing remediation actions |
| `POST` | `/alerts/remediation/trigger` | Trigger a self-healing action on demand with optional dry-run |
| `GET` | `/alerts/circuit-breaker/stats` | Inspect health states and trip counters for outbound circuit breakers |
| `POST` | `/alerts/circuit-breaker/reset` | Reset all outbound circuit breakers back to CLOSED |
| `GET` | `/alerts/silences?active_only=false` | Query active or all alert silence rules |
| `POST` | `/alerts/silences` | Create a temporary alert silence rule with matchers |
| `DELETE` | `/alerts/silences/{silence_id}` | Cancel or delete an alert silence rule |
| `GET` | `/alerts/maintenance?active_only=false` | Query scheduled maintenance windows |
| `POST` | `/alerts/maintenance` | Schedule a maintenance window for alert suppression |
| `DELETE` | `/alerts/maintenance/{window_id}` | Cancel a scheduled maintenance window |
| `GET` | `/alerts/analytics?window_seconds=86400&slo_target_pct=99.9` | Quantitative incident telemetry summary (MTTD, MTTR, MTBF, and SLO availability) |
| `GET` | `/alerts/analytics/incidents?limit=50&active_only=false` | Paginated historical or active incident lifecycle records |
| `GET` | `/alerts/analytics/slo?window_seconds=86400&slo_target_pct=99.9` | Service Level Objective (SLO) compliance audit per alert rule |
| `GET` | `/metadata` | Training config, dataset fingerprint, artifact metadata |
| `GET` | `/evaluation/ablation-summary` | Persisted aggregated knob-importance summary |
| `GET` | `/catalog/artists?query=pop&limit=25` | Search and page through artists and metadata |
| `GET` | `/popular-artists?top_k=10` | Popular artist recommendations |
| `GET` | `/recommend/user/{user_id}?top_k=10&content_weight=0.25&explain=true&novelty_weight=0.1` | Hybrid personalized or fallback recommendations |
| `GET` | `/recommend/user/{user_id}/ltr?top_k=10&diversity=0.2&popularity_penalty=0.1&novelty_weight=0.1` | LTR re-ranked personalized recommendations |
| `GET` | `/tracks/recommend/{user_id}?top_k=10&popularity_penalty=0.1&diversity=0.2&novelty_weight=0.1&explain=true&method=hybrid&content_weight=0.5` | Track recommendations with audio-feature similarity, optional hybrid artist-taste blend, ranking knobs, and explanations |
| `GET` | `/tracks/recommend/{user_id}/ltr?top_k=10&popularity_penalty=0.1&diversity=0.2&novelty_weight=0.1` | LTR re-ranked track recommendations |
| `GET` | `/tracks/similar/{track_id}?top_k=10` | Tracks similar to a selected track by audio features |
| `GET` | `/tracks/popular?top_k=10` | Popular track recommendations |
| `GET` | `/tracks/catalog?query=hit&artist=Drake&limit=25` | Search and page through the track catalog |
| `GET` | `/bandit/status` | Cold-start bandit lifecycle snapshot (state, policy, journal, context features, auto-sweep threshold, snapshots count) |
| `GET` | `/bandit/observability` | Consolidated bandit telemetry (queue, sweep latency, snapshots, optional OPE `?include_ope=true`) |
| `POST` | `/bandit/update` | Fold pending served feedback into the persisted bandit state (optional `{"context_features": [...]}` body cross-checked against the state) |
| `GET` | `/bandit/snapshots` | List persisted bandit state snapshots sorted newest first |
| `POST` | `/bandit/snapshots` | Create a timestamped bandit state snapshot (optional `{"label": "..."}` body) |
| `GET` | `/bandit/snapshots/champion` | Retrieve the active champion snapshot metadata |
| `POST` | `/bandit/snapshots/champion` | Tag a designated snapshot as champion to protect it and designate rollback target |
| `GET` | `/bandit/drift` | Parameter and reward drift between current state and reference snapshot (optional `?reference=...`) |
| `POST` | `/bandit/drift/safety` | Evaluate parameter and reward drift safety against reference or champion snapshot |
| `POST` | `/bandit/rollback` | Rollback active bandit state to a target or champion snapshot and hot-reload policy |
| `POST` | `/bandit/evaluate/off-policy` | Offline policy evaluation (IPS, SnIPS, DM, DR) on logged feedback |
| `POST` | `/bandit/evaluate/compare` | Multi-policy comparative simulation benchmarking |
| `POST` | `/bandit/policy/derive` | Cold-start policy derivation from state or report with temperature annealing |
| `POST` | `/recommend/profile` | Onboarding recommendations from artists, genres, and moods |
| `POST` | `/recommend/session` | Short-term session recommendations from seeds, exclusions, and optional user taste |
| `GET` | `/similar-artists/{artist_id}?method=hybrid&top_k=10` | ALS, content, or hybrid similar artists |
| `GET` | `/content-similar-artists/{artist_id}?top_k=10` | Metadata-only similar artists |
| `GET` | `/traces?limit=100&status=error` | Query buffered execution spans with optional status and name filtering |
| `GET` | `/traces/{trace_id}` | Retrieve all execution spans belonging to a trace, ordered chronologically |
| `GET` | `/traces/export/otlp?trace_id=...` | Export trace spans in canonical OpenTelemetry JSON format |
| `POST` | `/traces/correlate/alert` | Correlate an alert or incident with candidate traces and error spans |
| `GET` | `/ratelimit/stats` | Return aggregate rate-limiter telemetry and active tenant quotas |
| `GET` | `/ratelimit/tenants/{tenant_id}` | Return detailed token-bucket, sliding-window, and daily quota usage for a tenant |
| `POST` | `/ratelimit/tenants/{tenant_id}/tier` | Assign a rate-limit tier (`free`, `pro`, `enterprise`) to a tenant |
| `POST` | `/ratelimit/tenants/{tenant_id}/unblock` | Lift an active quarantine block and clear recent violations |
| `GET` | `/canary/status` | Return active shadow/canary policy, arm metrics, shadow overlap, and last guardrail evaluation |
| `POST` | `/canary/configure` | Update canary traffic weight, shadow sampling rate, candidate version, or deployment mode |
| `POST` | `/canary/evaluate` | Evaluate online A/B statistical and reliability guardrails with optional auto-rollback |
| `POST` | `/canary/rollback` | Immediately roll back canary and shadow traffic to the champion model |
| `POST` | `/canary/promote` | Promote the canary candidate model to 100% serving traffic |
| `GET` | `/drift/status` | Return registered feature baselines, observation counts, and embedding freshness |
| `POST` | `/drift/baseline` | Register a reference baseline distribution for a monitored feature |
| `POST` | `/drift/observe` | Record recent feature observations for drift monitoring |
| `POST` | `/drift/evaluate` | Evaluate PSI/z-shift drift, embedding staleness, and retrain recommendation |
| `POST` | `/drift/acknowledge-retrain` | Acknowledge retraining completion and start the cooldown window |
| `GET` | `/replication/status` | Return active artifact manifest, regional health, and edge cache sync counts |
| `POST` | `/replication/regions` | Register or update a regional serving endpoint |
| `POST` | `/replication/sync` | Publish an optional manifest version and sync regional edge caches |
| `POST` | `/replication/route` | Select optimal healthy serving region with automatic geo-failover |
| `GET` | `/explain/preferences/{user_id}` | Return a user's preference override profile |
| `POST` | `/explain/preferences/{user_id}` | Create or update genre boosts, mutes, mood boosts, and artist blocks |
| `GET` | `/explain/graph/{user_id}?top_k=5` | Generate an interactive user-to-factor-to-artist explanation graph |
| `POST` | `/explain/counterfactual` | Generate counterfactual recourse suggestions for a target artist |
| `GET` | `/privacy/status` | Return federated privacy consent ledger and DP budget telemetry |
| `POST` | `/privacy/consent/{user_id}` | Grant or replace privacy consent scopes for a user |
| `GET` | `/privacy/budget/{user_id}` | Return differential privacy epsilon/delta budget state for a user |
| `POST` | `/privacy/federated/aggregate` | Aggregate consented user updates with L2 clipping and DP noise |
| `GET` | `/postmortem/status` | Return incident postmortem engine status and SLA compliance summary |
| `POST` | `/postmortem/generate` | Generate a structured incident postmortem and match root-cause runbooks |
| `GET` | `/postmortem/sla` | Return rolling SLA compliance and error-budget burn report |
| `GET` | `/postmortem/runbooks` | List root-cause runbooks or match runbooks by comma-separated symptoms |
| `GET` | `/onboarding/status` | Return cold-start metadata transfer and onboarding telemetry |
| `POST` | `/onboarding/artists` | Project and onboard a zero-interaction external artist |
| `GET` | `/onboarding/artists` | List all onboarded cold-start artists |
| `GET` | `/onboarding/artists/{artist_id}` | Retrieve a specific onboarded cold-start artist record |
| `GET` | `/trajectory/status` | Return real-time mood trajectory engine telemetry |
| `POST` | `/trajectory/sequence` | Adaptively sequence a session playlist along a target mood arc |
| `GET` | `/trajectory/sessions/{session_id}` | Retrieve a previously sequenced listening session playlist |
| `GET` | `/cost/status` | Return multi-tenant cost attribution and budget status |
| `POST` | `/cost/usage` | Record billable resource usage for a tenant |
| `GET` | `/cost/tenants/{tenant_id}` | Return attributed USD cost summary for a tenant |
| `POST` | `/cost/forecast` | Forecast future serving demand, replicas, headroom, and monthly cost |
| `GET` | `/governance/status` | Return fairness auditing and compliance model card telemetry |
| `POST` | `/governance/fairness/audit` | Run popularity/exposure fairness audit across recommendations |
| `POST` | `/governance/model-card` | Generate a structured Markdown/JSON compliance model card |
| `GET` | `/governance/model-card/latest` | Retrieve the most recently generated compliance model card |
| `GET` | `/vector-index/status` | Return multi-modal vector index and LSH-ANN benchmark status |
| `POST` | `/vector-index/search` | Search similar items via LSH-ANN or exact multi-modal cosine search |
| `POST` | `/vector-index/benchmark` | Evaluate LSH-ANN Recall@K and speedup against exact search |
| `GET` | `/chaos/status` | Return active chaos fault rules, injection counters, and rollback history |
| `GET` | `/chaos/playbooks` | List registered automated canary rollback playbooks |
| `POST` | `/chaos/faults` | Register or update a deterministic chaos fault-injection rule |
| `POST` | `/chaos/simulate` | Simulate latency and error-rate blast radius for a fault scenario |
| `POST` | `/chaos/rollback` | Execute a canary rollback playbook (supports `dry_run`) |
| `GET` | `/graph/status` | Return listening graph node/edge counts, communities, modularity, and playlist stats |
| `POST` | `/graph/communities/detect` | Run deterministic bipartite Label Propagation community detection |
| `GET` | `/graph/communities` | List detected listening graph communities |
| `POST` | `/graph/overlap` | Compute pairwise Jaccard & weighted cosine taste-cluster overlap |
| `POST` | `/graph/playlists/co-author` | Co-author a consensus collaborative playlist across multiple users |
| `GET` | `/graph/playlists` | List all co-authored collaborative playlists |

Example requests:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/health/streaming
curl "http://127.0.0.1:8000/bandit/observability?include_ope=true"
curl http://127.0.0.1:8000/metadata
curl http://127.0.0.1:8000/evaluation/ablation-summary
curl "http://127.0.0.1:8000/catalog/artists?genre=pop&country=Canada&limit=25"
curl "http://127.0.0.1:8000/popular-artists?top_k=10"
curl "http://127.0.0.1:8000/recommend/user/user_1?top_k=10&content_weight=0.25&explain=true"
curl "http://127.0.0.1:8000/recommend/user/user_1?top_k=10&diversity=0.2&popularity_penalty=0.1"
curl "http://127.0.0.1:8000/recommend/user/user_1/ltr?top_k=10&diversity=0.2&popularity_penalty=0.1"
curl "http://127.0.0.1:8000/tracks/recommend/user_1?top_k=10&popularity_penalty=0.1&diversity=0.2&explain=true&method=hybrid&content_weight=0.5"
curl "http://127.0.0.1:8000/tracks/similar/track_1?top_k=10"
curl "http://127.0.0.1:8000/tracks/popular?top_k=10"
curl "http://127.0.0.1:8000/tracks/catalog?query=hit&artist=Drake&limit=25"
curl "http://127.0.0.1:8000/similar-artists/artist_2?method=hybrid&top_k=10&explain=true"
curl "http://127.0.0.1:8000/content-similar-artists/artist_2?top_k=10&explain=true"
curl -X POST http://127.0.0.1:8000/recommend/profile \
  -H "Content-Type: application/json" \
  -d '{"artist_ids":["artist_1","artist_6"],"genres":["pop","electronic"],"top_k":10,"explain":true}'
curl -X POST http://127.0.0.1:8000/recommend/session \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user_1","artist_ids":["artist_1","artist_6"],"genres":["pop","electronic"],"mood_tags":["bright"],"exclude_artist_ids":["artist_2"],"top_k":10,"content_weight":0.35,"explain":true}'
curl -X POST http://127.0.0.1:8000/bandit/drift/safety \
  -H "Content-Type: application/json" \
  -d '{"max_l2_drift":2.5,"min_cosine_similarity":0.8}'
curl -X POST http://127.0.0.1:8000/bandit/snapshots/champion \
  -H "Content-Type: application/json" \
  -d '{"snapshot_name":"bandit_state_20261006T200000Z_prod.json"}'
curl http://127.0.0.1:8000/bandit/snapshots/champion
curl -X POST http://127.0.0.1:8000/bandit/rollback \
  -H "Content-Type: application/json" \
  -d '{"reason":"Drift guardrail violation"}'
```

Catalog discovery accepts a free-text `query`, exact `genre`, `mood_tag`,
`country`, and `era` filters, plus `offset` and `limit` pagination. API result
counts are capped at 100 items per request. Request bodies are limited to 64
KiB before JSON parsing to bound server resource use. Every API response
includes an `X-Request-ID` correlation header and an `X-Process-Time` header in
seconds; a valid client-supplied `X-Request-ID` is echoed back.

## Dashboard

Install the optional dashboard dependencies:

```bash
uv sync --extra dashboard
```

Train the model if an artifact is not already available, then launch Streamlit:

```bash
uv run python -m music_recommender.cli train --no-use-gpu
uv run --extra dashboard streamlit run streamlit_app.py
```

Open the dashboard at:

```text
http://127.0.0.1:8501
```

The dashboard provides nine workflows:

- personalized hybrid recommendations for known listeners (with optional LTR re-ranking);
- cold-start recommendations from favorite artists, genres, and moods;
- session mixes that blend long-term taste with short-term intent;
- ALS, metadata, and hybrid artist similarity;
- track recommendations, audio-feature track similarity, and searchable track catalog table;
- responsive catalog search over artist metadata and popularity statistics;
- aggregated ablation-importance summary for ranking knob analysis;
- cold-start bandit operations: streaming health status, queue metrics & flush controls, maintenance daemon telemetry & sweep profiling, champion snapshot tagging & rollback, automated drift guardrail verification, policy derivation with temperature annealing, counterfactual OPE with 95% confidence intervals, and comparative benchmarking;
- distributed tracing & OpenTelemetry explorer: live span inspection, trace timeline hierarchy, latency bottlenecks, and alert incident-to-trace root cause correlation.

The trained `RecommenderService` is cached as a shared Streamlit resource, so
widget reruns do not reload the model artifact. Catalog search uses the same
service contract as the API and bounds rendered results for larger datasets.

## Docker Deployment

Build and run both the API and dashboard with Docker Compose:

```bash
docker compose up --build
```

The images install only their required runtime dependencies, train the bundled
sample dataset on CPU during the build, and run as a non-root user. Compose also
enables read-only root filesystems and temporary `/tmp` mounts.

Verify the running services:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8501/_stcore/health
```

The API is available at `http://127.0.0.1:8000` and the dashboard at
`http://127.0.0.1:8501`.

Stop the service:

```bash
docker compose down
```

To build and run without Compose:

```bash
docker build --tag music-recommender-api .
docker run --rm --publish 8000:8000 music-recommender-api
```

Build and run only the dashboard:

```bash
docker build --target dashboard-runtime --tag music-recommender-dashboard .
docker run --rm --publish 8501:8501 music-recommender-dashboard
```

Version tags that match `pyproject.toml`, for example `v0.13.0`, run the complete
quality gate and publish both images to GitHub Container Registry:

```bash
docker pull ghcr.io/mohamed-ahmed-shokry/music-recommender-api:0.13.0
docker pull ghcr.io/mohamed-ahmed-shokry/music-recommender-dashboard:0.13.0
```

Published images receive full, major/minor, major, and stable `latest` tags.
Each image also includes OCI metadata and a GitHub artifact provenance
attestation. Release actions are pinned to immutable commits and publishing
uses only tag-scoped source plus the repository `GITHUB_TOKEN`.

For non-editable or packaged deployments, set `MUSIC_RECOMMENDER_ROOT` to the
directory that contains the `data/` and `artifacts/` directories. The container
sets this to `/app` automatically.

Known-user response:

```json
{
  "user_id": "user_1",
  "strategy": "hybrid_personalized",
  "content_weight": 0.25,
  "recommendations": [
    {
      "artist_id": "artist_7",
      "artist_name": "Taylor Swift",
      "score": 0.3357,
      "popularity_rank": 5,
      "score_components": {
        "collaborative_score": 0.4287,
        "content_score": 0.1543,
        "hybrid_score": 0.3357
      },
      "matched_metadata": {
        "genres": ["pop", "singer-songwriter"],
        "mood_tags": ["bright", "romantic", "anthemic"]
      },
      "reasons": [
        "Shares 2010s, pop with The Weeknd"
      ]
    }
  ]
}
```

LTR re-ranked response:

```json
{
  "user_id": "user_1",
  "strategy": "ltr_personalized",
  "recommendations": [
    {
      "artist_id": "artist_7",
      "artist_name": "Taylor Swift",
      "score": 0.8921,
      "popularity_rank": 5,
      "score_components": {
        "collaborative_score": 0.4287,
        "content_score": 0.1543,
        "hybrid_score": 0.3357,
        "ltr_score": 0.8921
      },
      "matched_metadata": {
        "genres": ["pop", "singer-songwriter"],
        "mood_tags": ["bright", "romantic", "anthemic"]
      },
      "reasons": [
        "Shares 2010s, pop with The Weeknd"
      ]
    }
  ]
}
```

Unknown-user response:

```json
{
  "user_id": "new_user",
  "strategy": "popular_fallback",
  "message": "Unknown user_id 'new_user'. Returning popular artists.",
  "recommendations": [
    {
      "artist_id": "artist_2",
      "artist_name": "Drake",
      "score": 174.0,
      "popularity_rank": 1
    }
  ]
}
```

Session response:

```json
{
  "user_id": "user_1",
  "strategy": "session_hybrid",
  "content_weight": 0.35,
  "seed_artist_ids": ["artist_1", "artist_6"],
  "genres": ["pop", "electronic"],
  "mood_tags": ["bright"],
  "excluded_artist_ids": ["artist_1", "artist_2", "artist_6"],
  "recommendations": [
    {
      "artist_id": "artist_7",
      "artist_name": "Taylor Swift",
      "score": 0.4421,
      "score_components": {
        "collaborative_score": 0.4287,
        "session_content_score": 0.6242,
        "hybrid_score": 0.4421
      },
      "reasons": [
        "Matches your selected preferences: bright, pop"
      ]
    }
  ]
}
```

## Evaluation

The project reports ranking quality, catalog behavior, and popularity bias:

| Metric | Meaning |
| --- | --- |
| `Precision@K` | Share of recommended artists that are relevant |
| `Recall@K` | Share of relevant artists recovered by recommendations |
| `MAP@K` | Ranking-sensitive precision across users |
| `NDCG@K` | Ranking quality with higher weight for top positions |
| Catalog coverage | Share of the artist catalog recommended at least once |
| Average popularity | Average total plays of recommended artists |
| Novelty@K | Average inverse popularity rank of recommended artists |
| Unexpectedness@K | Share of recommended artists from the popularity long tail (serendipity proxy) |
| Serendipity@K | Share of relevant top-K recommendations that are also from the popularity long tail |
| Explanation coverage | Share of recommendations with non-empty reasons |
| Intra-list diversity | Average dissimilarity within each recommendation list |

Run the full v4 comparison:

```bash
uv run python -m music_recommender.cli evaluate --top-k 5 --folds 2 --compare-all --no-use-gpu
```

Example output:

```text
Evaluation over 2 fold(s):
ALS:
  Precision@5: 0.2167
  Recall@5: 0.5417
  MAP@5: 0.3132
  NDCG@5: 0.4013
  Catalog coverage: 0.9444
  Average popularity: 93.2417
  Novelty@5: 0.4520
  Unexpectedness@5: 0.3611
  Serendipity@5: 0.2333
  Explanation coverage: 0.0000
  Intra-list diversity: 0.5004
Popularity:
  Precision@5: 0.1500
  Recall@5: 0.3750
  MAP@5: 0.2295
  NDCG@5: 0.3089
  Catalog coverage: 0.5833
  Average popularity: 110.9250
  Novelty@5: 0.2387
  Unexpectedness@5: 0.0833
  Serendipity@5: 0.0500
  Explanation coverage: 0.0000
  Intra-list diversity: 0.4357
Content:
  Precision@5: 0.3000
  Recall@5: 0.7500
  MAP@5: 0.6236
  NDCG@5: 0.7000
  Catalog coverage: 0.9722
  Average popularity: 86.1667
  Novelty@5: 0.5265
  Unexpectedness@5: 0.7222
  Serendipity@5: 0.6667
  Explanation coverage: 1.0000
  Intra-list diversity: 0.9009
Hybrid:
  Precision@5: 0.2417
  Recall@5: 0.6042
  MAP@5: 0.3726
  NDCG@5: 0.4651
  Catalog coverage: 0.9444
  Average popularity: 91.9250
  Novelty@5: 0.4647
  Unexpectedness@5: 0.5833
  Serendipity@5: 0.4833
  Explanation coverage: 1.0000
  Intra-list diversity: 0.9196
```

The comparison is useful because a recommender can look strong by recommending
only globally popular artists. The baseline makes that tradeoff visible, and the
long-tail unexpectedness metric makes the tradeoff explicit: content-only and
hybrid strategies surface more hard-to-discover artists, while the popularity
baseline almost never does. Serendipity@K adds the relevance dimension, so a
strategy earns credit only when it is surprising and useful at the same time.

### A/B testing reranking settings

The same ALS pipeline can be A/B tested under different reranking settings on
identical holdouts, so tuning `popularity_penalty`, `diversity`, and
`include_listened` happens against a control in one command:

```bash
uv run python -m music_recommender.cli evaluate \
  --top-k 5 --folds 2 --no-use-gpu \
  --compare-settings "control:;penalty:popularity_penalty=0.2;diverse:popularity_penalty=0.2,diversity=0.5"
```

Each semicolon-separated setting is `label:key=value,...`; an empty value list
is the control. Values are parsed as booleans, integers, or floats. The harness
prints one full metric row per label, then a batting-average style summary that
names the winner of each quality metric and ranks the settings by metrics won
(ties broken by NDCG@K):

```text
Winners by metric:
  precision_at_k: penalty
  recall_at_k: control
  ...
Overall: penalty won 6 of 10 metrics.
```

The labeled metrics are written to `evaluation/metrics.json`, and the tracking
run is tagged with the labels being compared.

### Promoting the winner into serving

Reranking knobs are training-time settings, so the winning A/B configuration can
be packaged with the model. Ask the compare command to promote the winner
directly — it retrains with the winning setting's ranking parameters and saves
the new artifact:

```bash
uv run python -m music_recommender.cli evaluate --no-use-gpu \
  --compare-settings "control:;diversity:popularity_penalty=0.2,diversity=0.5" \
  --top-k 10 --promote-winner
```

After ranking the labels by metrics won, the command retrains the model, stores
the winning `popularity_penalty`, `diversity`, and `include_listened` on the
artifact, and prints which setting was promoted. (Promotion can also be done by
hand — see below.) `inspect-artifacts` shows the stored settings, and the serving
service uses them as defaults: `recommend_user`, `recommend_user_als`, and
`recommend_session` fall back to the champion settings whenever a reranking knob
is not explicitly provided, so a fresh deployment immediately serves the
configuration that won the comparison. Callers that pass their own knobs (the
dashboard sliders, for example) still override it. Legacy artifact bundles
without a ranking configuration default to neutral settings (`penalty=0`,
`diversity=0`, no listened items).

To promote manually, train with the champion settings and the artifact records
them as its ranking configuration:

```bash
uv run python -m music_recommender.cli train --no-use-gpu \
  --popularity-penalty 0.2 --diversity 0.5 --include-listened
```

### CI quality gate for auto-promotion

For continuous integration pipelines, you can add a quality gate that only promotes
the winning setting if it meets minimum metric thresholds. This prevents promoting
a setting that wins the A/B test but doesn't meet your quality bar:

```bash
uv run python -m music_recommender.cli evaluate --no-use-gpu \
  --compare-settings "control:;diversity:popularity_penalty=0.2,diversity=0.5" \
  --top-k 10 --promote-winner \
  --min-quality-threshold "ndcg_at_k=0.4,precision_at_k=0.2"
```

The `--min-quality-threshold` option accepts comma-separated `metric=value` pairs.
All specified thresholds must be met by the winning setting for promotion to proceed.
If any threshold is not met, the promotion is skipped with a warning. Available
metrics include `precision_at_k`, `recall_at_k`, `map_at_k`, `ndcg_at_k`,
`catalog_coverage`, `average_popularity`, `novelty_at_k`, `unexpectedness_at_k`,
`serendipity_at_k`, `explanation_coverage`, and `intra_list_diversity`.

This is useful in CI/CD pipelines where you want to automatically promote winning
configurations only when they meet your quality standards.

For a hard gate that fails the pipeline when the winner misses the bar, add
`--fail-on-quality-gate` (exits non-zero instead of skipping promotion with a
warning):

```bash
uv run python -m music_recommender.cli evaluate --no-use-gpu \
  --compare-settings "control:;diversity:popularity_penalty=0.2,diversity=0.5" \
  --top-k 10 --promote-winner \
  --min-quality-threshold "ndcg_at_k=0.4,precision_at_k=0.2" \
  --fail-on-quality-gate
```

The scheduled `quality-gate` workflow (`.github/workflows/quality-gate.yml`)
runs this gated A/B promotion plus a knob ablation every Monday and on demand,
uploading the ablation reports as a workflow artifact for review.

## Experiment Tracking

The optional tracking integration uses `mlflow-skinny` in the project and a
separate MLflow server process. This keeps the recommender's modern data stack
isolated from the full server dependency set.

Install the tracking client:

```bash
uv sync --extra tracking
```

Start a local MLflow server in another terminal:

```bash
uvx --from "mlflow==3.14.0" mlflow server --host 127.0.0.1 --port 5000
```

Track a training run:

```bash
uv run --extra tracking music-recommender train --no-use-gpu --track --tracking-uri http://127.0.0.1:5000 --run-name als-baseline
```

Training records the input and model configuration, dataset dimensions and
density, the actual training device, GPU fallback details, and the versioned
serving artifact.

Track a full strategy comparison:

```bash
uv run --extra tracking music-recommender evaluate --top-k 5 --folds 2 --compare-all --no-use-gpu --track --tracking-uri http://127.0.0.1:5000 --run-name v4-comparison
```

Evaluation records the run configuration, every nested ranking metric, strategy
tags, and the complete metrics document as a JSON artifact. Open
`http://127.0.0.1:5000` to compare runs.

`--tracking-uri` can be omitted when `MLFLOW_TRACKING_URI` is set. Tracking is
opt-in, so the default train and evaluate workflows do not require MLflow.

## Observability & Monitoring

The system includes a production-grade Prometheus telemetry, alerting, and Grafana observability stack:

- **Prometheus Text Exposition**: Scrape `/metrics` on FastAPI service (Content-Type `text/plain; version=0.0.4; charset=utf-8`).
- **Telemetry Subsystems Tracked**:
  - Service liveness (`music_recommender_up`) and environment info (`music_recommender_info`).
  - Active model artifact metrics (indexed users, artists, interactions count).
  - Contextual bandit exploration arm weights and champion snapshot indicator.
  - Real-time streaming feedback queue depth, capacity, utilization ratio, and dropped records.
  - Asynchronous maintenance worker daemon status, sweep cycles, duration profiling, and drift rollbacks.
  - HTTP request rate counters and latency distribution histograms (p50, p95, p99).
- **Automated Threshold Alerting**: Evaluates 10 default operational threshold rules with pending/firing/resolved debouncing and webhook dispatch. Inspected live via `GET /alerts` and defined for Prometheus in `configs/alert-rules.yml`.
- **Operator Metrics Exporter CLI**: Export telemetry directly from the terminal or cron jobs in Prometheus text or structured JSON format:
  ```bash
  uv run music-recommender export-metrics
  uv run music-recommender export-metrics --format json --output metrics.json
  ```
- **Grafana Dashboard Templates**: Shipped in `configs/grafana/dashboards/music-recommender-overview.json` with automated provisioning configurations. Validate dashboards against known metric schemas:
  ```bash
  uv run music-recommender validate-dashboard
  ```
- **Alertmanager Multi-Tier Routing & Storm Inhibition**: Prometheus routes alerts to Alertmanager on port 9093 with tiered severity notification intervals (critical vs warning) and storm-prevention inhibition rules configured in configs/alertmanager.yml.
- **Full Docker Observability Stack**: Spin up API, dashboard, Prometheus, Alertmanager, and Grafana in one command:
  ```bash
  docker compose --profile observability up -d
  ```
  Access Grafana at `http://localhost:3000` (default credentials: `admin` / `admin`).

## Artifact Bundle

Training creates a versioned artifact bundle at:

```text
artifacts/recommender_artifact.joblib
```

The bundle contains:

| Field | Purpose |
| --- | --- |
| model | Trained ALS model |
| mappings | User and artist ID mappings |
| user-item matrix | Filtered sparse interaction matrix for serving |
| artist stats | Total plays, listener count, interaction count, popularity rank |
| content artifacts | Metadata dataframe, TF-IDF vectorizer, content matrix, feature names |
| metadata | Created time, training device, dataset fingerprints, dimensions |
| training config | ALS factors, regularization, iterations, alpha, GPU flag |
| hybrid config | Default content weight and serving-time hybrid settings |
| track bundle | Track interactions, audio-feature matrix, similarity, and lookup (optional; legacy bundles load without it and fall back to CSVs) |

Inspect it with:

```bash
uv run python -m music_recommender.cli artifact-info
```

Model, mapping, and serving-bundle writes use atomic replacement, so an
interrupted retraining run does not overwrite the last healthy file with a
partial artifact. On load, the service verifies the artifact version, mappings,
matrix and factor dimensions, content alignment, statistics, and metadata. An
invalid bundle leaves the API liveness route available while `/health` returns
`503` with an actionable retraining message.

## Data Contract

Input CSV files must include:

| Column | Type | Description |
| --- | --- | --- |
| `user_id` | string | Original user identifier |
| `artist_id` | string | Original artist identifier |
| `artist_name` | string | Display name for the artist |
| `play_count` | numeric | Positive implicit feedback signal |

Interaction identifiers are loaded as text, so values such as `001` retain
leading zeroes. Boundary whitespace is trimmed and repeated rows for the same
user and artist are combined by summing `play_count` before filtering or
training. Validation rejects empty data, missing required columns, blank IDs or
names, conflicting names for one artist ID, and non-numeric, non-finite, or
non-positive play counts.

Artist metadata CSV files must include:

| Column | Type | Description |
| --- | --- | --- |
| `artist_id` | string | Must match interaction artist IDs |
| `artist_name` | string | Display name |
| `genres` | string | Semicolon-separated genre labels |
| `mood_tags` | string | Semicolon-separated mood or style tags |
| `country` | string | Artist country or market |
| `era` | string | Main listening or release era |

Metadata validation rejects missing columns, duplicate artist IDs, empty genre or
mood fields, and interaction artists that are not covered by metadata.

## Logging

The CLI and the API configure single-line structured logging on startup (see
`music_recommender.logging_setup.configure_logging`). Library modules only emit
through `logging.getLogger(__name__)`, so operators can filter by component:

| Record prefix | Emitted by | Meaning |
| --- | --- | --- |
| `request method=… path=… status=… request_id=…` | API middleware | One line per HTTP response, including rejections |
| `service_loaded users=…` / `service_unavailable reason=…` | API startup | Whether the artifact bundle loaded for serving |
| `trained_als model device=… users=… items=…` | `train_als_model` | ALS fit summary with device, shape, and duration |
| `training_complete users=… artists=…` | `train_and_save_model` | End of the persisted training pipeline |
| `loaded_artifact version=… users=… artists=… tracks=… ltr=…` | `load_artifact` | Bundle summary whenever serving state loads |

Correlate API requests with the `X-Request-Id` response header (echoed when the
client sends one, generated otherwise) alongside `X-Process-Time`.

## Development

Use the Makefile for common workflows:

```bash
make install   # uv sync with dashboard + tracking + dev
make ci        # lint + typecheck + tests
make coverage  # run tests with the statement coverage report
make train     # train on CPU
make api       # run FastAPI with reload
make dashboard # run Streamlit
```

Or run the underlying commands directly:

Run tests:

```bash
uv run --extra dashboard --extra tracking --extra spotify pytest --cov
```

Run linting:

```bash
uv run ruff check .
```

Run strict static type checks:

```bash
uv run mypy
```

Format code:

```bash
uv run ruff format .
```

Check formatting:

```bash
uv run ruff format --check .
```

Enable pre-commit hooks:

```bash
uv run pre-commit install
uv run pre-commit run --all-files
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for workflow and disclosure details.

Every push to `main` and every pull request runs the same locked dashboard,
tracking, Spotify, and development install, formatting, lint, test, and
package-build checks in GitHub Actions. CI also builds both Docker targets,
starts each container, and verifies the API and Streamlit health endpoints. A
weekly `quality-gate` workflow re-runs the gated A/B promotion and knob
ablation, uploading the reports as workflow artifacts.

Release tags repeat the quality gate without reusable dependency caches before
publishing the API and dashboard images, then attach registry provenance.

The pytest configuration treats warnings as errors and enforces at least 75%
statement coverage across the application package and API. The current suite
covers roughly 96% of statements; long-tail gaps concentrate in
Spotify-unavailable branches (mocked in CI), one defensive middleware branch,
and the artifact-version migration shim.

Current coverage focus:

- data validation;
- preprocessing and sparse matrix creation;
- ALS training and persistence;
- recommendation behavior;
- session recommendation behavior;
- content vectorization and content recommendations;
- artifact bundles;
- service-layer behavior;
- artist catalog search, filters, and pagination;
- FastAPI route behavior;
- Streamlit dashboard rendering and interaction;
- MLflow tracking lifecycle and CLI integration;
- ranking controls;
- evaluation metrics;
- track validation, audio-feature similarity, and holdout evaluation;
- Spotify integration and catalog import.

## Model Card

| Section | Details |
| --- | --- |
| Intended use | Learning, portfolio demonstration, small-scale artist recommendation experiments |
| Model type | Hybrid implicit-feedback ALS plus content-based metadata similarity |
| Training signal | Positive play counts and artist metadata |
| Prediction target | Artist- and track-level recommendations |
| Cold start | Unknown users receive popular artists or profile/session-based recommendations |
| Serving | Local artifact bundle loaded by the CLI, API, or Streamlit dashboard |
| Bias controls | Popularity baseline, popularity penalty, catalog coverage, diversity and novelty metrics |
| Explainability | Score components, matched metadata, and human-readable reasons |
| Reproducibility | Versioned artifacts, locked dependencies, deterministic splits, and optional MLflow run tracking |
| Main limitation | Small synthetic sample dataset; no real streaming events yet (Spotify catalog import available) |

## Roadmap

See [PLAN.md](PLAN.md) for the full phased plan.

- Add Spotify API integration. ✓ (module + CLI, optional `spotify` extra)
- Add track-level recommendations. ✓ (CLI + sample data; API serving next)
- Add audio-feature content similarity. ✓ (track content matrix; artist
  audio-feature blending next)
- Expose the learning-to-rank re-ranked recommendations through the API and
  dashboard with a configurable toggle. ✓
- Add a CI quality gate that auto-promotes the winning setting when the A/B run
  passes a minimum quality threshold. ✓
- Render the aggregated ablation summary in the Streamlit dashboard. ✓
- Explain the collaborative driver behind hybrid track hits (`Artist affinity`
  reasons) and surface blended score components in the dashboard. ✓ (0.13.0)
- Structured request/training/serving logs (`configure_logging`) across the
  CLI, API, training pipeline, and artifact loading. ✓ (0.13.0)
- Quality sweep: fixed the Spotify duplicate init/docstring, redundant CLI
  exception tuples, and the misleading `evaluate-tracks --report-path` option
  (now `--report-name`); removed the unused `PROCESSED_DATA_DIR` config;
  covered the LTR route, LTR dashboard branch, ablation rendering,
  quality-threshold parsing, and track validator branches. ✓ (0.13.0)
- Track evaluation parity: added `unexpectedness_at_k` and
  `intra_list_diversity` metrics, and `--compare-all` for multi-strategy
  comparison in a single pass. ✓ (0.14.0)
- Notebook walkthroughs: data exploration, API serving, and evaluation
  under `notebooks/`. ✓ (0.14.0)
- Code-quality and hardening sweep: replaced the production `assert` with a
  runtime guard, narrowed the taste-model fallback exception and logged it at
  warning level, lazily imported numpy in the CLI, removed `noqa: E501`
  suppressions, and added dedicated baselines/config unit tests. ✓ (0.15.0)
- Track-side A/B parity: `evaluate-tracks --compare-settings` mirroring the
  artist-side harness, with labeled metric rows and a winners leaderboard.
  ✓ (0.15.0)
- Track-side ablation suite: ablate champion ranking knobs on track holdouts
  via `evaluate-tracks --ablations`, report per-metric deltas, and persist
  standardized ablation reports for dashboard/summary aggregation. ✓ (0.16.0)
- Track evaluation learning-to-rank parity: train a pointwise ridge ranker per
  fold and re-rank candidate tracks via `evaluate-tracks --learn-to-rank`. ✓ (0.17.0)
- Cross-surface evaluation parity reporting: evaluate artist and track
  recommendation surfaces on equivalent holdouts side by side via `evaluate-surfaces`. ✓ (0.17.0)
- Track LTR model serving parity: bundle track LTR ranker into artifact bundle,
  serve via `RecommenderService.recommend_tracks_ltr`, and expose via
  `GET /recommend/tracks/{user_id}/ltr`, `track-recommendations --ltr`, and Streamlit UI toggle. ✓ (0.18.0)
- Multi-objective re-ranking and Pareto frontier engine: scalarized re-ranking
  balancing relevance, diversity, and novelty, with non-dominated Pareto frontier extraction (`multi_objective.py`). ✓ (0.18.0)
- Global novelty weight control: configurable `novelty_weight` exposed across artist
  and track recommendation services, FastAPI endpoints, CLI flags, and dashboard sliders. ✓ (0.18.0)
- Multi-objective Pareto frontier evaluation: grid sweep, Pareto frontier identification,
  and `evaluate --pareto-frontier` CLI command with persistent reports. ✓ (0.18.0)
- Cold-start exploration bandit simulation: LinUCB contextual multi-armed bandit
  (`bandit.py`) deciding which cold-start strategy to serve per user context with
  precision@k rewards, regret reporting, and the `simulate-bandit` CLI. ✓ (0.19.0)
- Live cold-start bandit serving: `bandit-policy` derives per-arm serving weights
  from a bandit report; `RecommenderService` auto-loads
  `reports/cold_start_policy.json` and serves unknown users via `bandit_fallback`
  (policy-weighted arm blend) instead of pure `popular_fallback`. ✓ (0.20.0)
- Online bandit feedback loop: the LinUCB engine's learned state is a persisted,
  mergeable prior (`--write-state` / `--from-state`); `record-bandit-feedback`
  journals per-request observations and `bandit-update` folds them (or an offline
  report) into the prior that seeds the next simulation. ✓ (0.21.0)
- Online served feedback: `recommend-user --record-feedback` (and the API's
  `record_feedback=true`) journals the served context, dominant policy arm, and
  a serve-fidelity reward for the cold-start bandit branch, so live traffic
  folds back into the next prior — closing the loop from serving. ✓ (0.22.0)
- Configurable bandit context features: a single feature registry and a fixed
  precedence (flag > `MUSIC_RECOMMENDER_CONTEXT_FEATURES` env var >
  `reports/bandit_context_features.json` > default) resolve the engine's
  context feature set everywhere; `simulate-bandit --context-features` and
  `bandit-context --set` control it, and the chosen set is recorded in reports,
  state, and service metadata, cross-checked on fold and serve, and shown in
  the CLI, API, and dashboard. ✓ (0.25.0)
- Automated online bandit sweeping, state snapshotting, and policy drift
  tracking: automated background sweeping in service serving and via `bandit-sweep`
  worker; timestamped snapshot management (`bandit-snapshot`, `reports/bandit_snapshots/`,
  `GET/POST /bandit/snapshots`); and Ridge regression parameter drift tracking
  (`bandit-drift`, `GET /bandit/drift`, dashboard drift view). ✓ (0.26.0)
- Bandit Exponential Reward Discounting and Thompson Sampling Arm Policies:
  `ThompsonSamplingContextualBandit` alongside `LinUCBContextualBandit`,
  exponential recency reward discounting ($\gamma \in (0, 1]$), dynamic exploration cooling
  schedules ($\alpha(t) = \alpha_0 / (1 + \lambda t)$), and comprehensive CLI, service, API,
  and dashboard policy controls. ✓ (0.27.0)
- Contextual Bandit Off-Policy Evaluation (OPE), Epsilon-Greedy Exploration, and Multi-Policy Comparative Benchmarking:
  `EpsilonGreedyContextualBandit` contextual exploration policy with dynamic cooling schedules,
  OPE counterfactual evaluation engine (IPS, SnIPS, DM, DR, ESS), multi-policy comparative simulation
  benchmarking (`simulate-bandit --compare-policies`), state-driven cold-start policy derivation with
  dynamic temperature annealing $\tau(t) = \max(\tau_{\min}, \tau_0 / (1 + \lambda t))$, and end-to-end
  CLI (`bandit-eval-offline`, `bandit-policy --from-state`), API, and dashboard integrations. ✓ (0.28.0)
- Real-Time Streaming Feedback Ingestion and Asynchronous Policy Maintenance Worker:
  `StreamingFeedbackQueue` non-blocking in-memory ingestion with configurable backpressure
  strategies (`drop_oldest`, `reject`, `block`) and background batch disk flusher;
  `BanditMaintenanceWorker` background daemon within `RecommenderService` for automatic
  periodic feedback sweeping, snapshot rotation, and thread-safe serving policy hot-reloading. ✓ (0.29.0)
- Automated Drift Guardrails, Champion Pinning, and Rollback:
  drift safety evaluation engine (`evaluate_drift_safety`, `DriftSafetyThresholds`),
  champion snapshot pinning and prune eviction protection, automated state rollback
  (`rollback_bandit_state`) with dynamic policy hot-reloading in `RecommenderService`
  and background `BanditMaintenanceWorker`, plus CLI commands (`bandit-rollback`,
  `bandit-drift --check-safety`, `bandit-sweep --enable-guardrails --auto-rollback`)
  and API endpoints (`POST /bandit/drift/safety`, `POST /bandit/rollback`,
  `GET/POST /bandit/snapshots/champion`). ✓ (0.29.0)
- Observability Tooling, Queue Depth & Sweep Telemetry CLI/API Instrumentation:
  Comprehensive telemetry metrics across streaming feedback ingestion (queue capacity, utilization, backpressure, batch flushes) and background maintenance sweeps (sweep duration min/max/avg profiling); off-policy evaluation 95% confidence intervals; streaming health status evaluation (healthy, degraded, unhealthy); operator CLI diagnostics (`bandit-observability`, `bandit-status --json`); and REST API telemetry endpoints (`GET /health/streaming`, `GET /bandit/observability`, and `streaming_status` in `GET /health`). ✓ (0.29.0)
- Production Telemetry Exporters & Prometheus Scraping:
  Standard Prometheus text exposition endpoint (`/metrics`), pure-Python metric
  formatter, and OpenTelemetry collector configurations in `configs/`. ✓ (0.30.0)
- Alerting Rule Definitions & Automated Webhook Dispatch:
  Threshold rules over Prometheus metric families, pending/firing/resolved evaluator,
  webhook notifications, generated Prometheus rules (`configs/alert-rules.yml`),
  and `GET /alerts` endpoint. ✓ (0.30.0)
- Operator CLI Metrics Export Tooling:
  `music-recommender export-metrics` CLI command supporting Prometheus 0.0.4 text
  and structured JSON format, stdout or file output destinations, custom labels,
  timestamp inclusion, and uninitialized fallback handling. ✓ (0.30.0)
- Grafana Dashboard Templates & Observability Parity:
  Production-grade Grafana dashboard templates (`configs/grafana/dashboards/music-recommender-overview.json`),
  automated datasource and dashboard provisioning, dashboard Prometheus metric validator
  (`music-recommender validate-dashboard`), end-to-end integration test suite,
  and Docker Compose observability stack. ✓ (0.30.0)
- Next: Distributed multi-node model training and serving orchestration.
- Deferred: two-tower neural candidate retrieval (PyTorch / ONNX runtime) until
  a real-scale catalog is available; the sample dataset cannot validate a
  neural retrieval model.


## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
Release notes are maintained in [CHANGELOG.md](CHANGELOG.md).
