# Pitch-prob

Pitch-prob is a Premier League match forecasting and goalscorer probability system. It models match outcomes and exact scorelines with a regularized, time-decayed Dixon-Coles bivariate Poisson engine, and projects anytime goalscorer probabilities through empirical-Bayes player position priors, minute-based start/appearance models, and per-team lineup overrides.

The system is deliberately analytical: it produces probabilities and diagnostics. It does not place bets.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Data Ingestion (src/data/)"]
        APIFB["API-Football v3<br/>(2022-2024 fixtures)"]
        FD["Football-Data.org v4<br/>(2025-2026 matches, squads, top scorers)"]
        RAW[("data/raw/*.json<br/>(tracked cached snapshot)")]
        APIFB --> RAW
        FD --> RAW
    end

    subgraph Details ["Match details (on demand, rate-limited)"]
        FD -.-> MD["data/raw/match_details/*.json<br/>(git-ignored cache)"]
    end

    subgraph Preprocessing ["2. Harmonization (src/data/clean_data.py)"]
        RAW --> CLEAN["clean_data.py<br/>• Canonical team name mapping<br/>• UTC timestamp standardization<br/>• Finished vs upcoming split"]
        MD --> CLEAN
        CLEAN --> FIN[("data/processed/matches_finished.csv")]
        CLEAN --> UP[("data/processed/matches_upcoming.csv")]
    end

    subgraph Modeling ["3. Statistical engines (src/models/)"]
        FIN --> DCM["Engine 1 & 2: DixonColesModel<br/>• SLSQP maximum likelihood<br/>• exponential time decay (xi=0.0018)<br>• L2 shrinkage (reg_strength=1.5)<br>• robust multi-start fitting + provenance"]
        DCM --> SAVED[("saved_models/dixon_coles.joblib<br/>diagnostics + rating uncertainty + provenance")]
        RAW --> SCM["Engine 3: GoalScorerModel<br/>• per-90 rates (match details when available)<br/>• empirical-Bayes position priors<br/>• start probabilities / expected minutes<br>• per-team lineup overrides"]
        MD --> SCM
        SCM --> PLY[("data/processed/players_2026.csv")]
    end

    subgraph Evaluation ["4. Evaluation & tracking (src/training/, src/predictions/)"]
        FIN --> EVAL["evaluate.py<br/>tune 2022-24, test 2025-26<br/>baselines, bootstrap CIs, ablations,<br/>calibration"]
        MD --> EVAL
        SAVED --> PRED["PitchProbPredictor (predict.py)"]
        PLY --> PRED
        PRED --> TRACK["tracker.py<br/>PENDING -> GRADED/VOID<br/>scorer hit grading"]
        TRACK --> LOG[("data/processed/prediction_log.csv")]
    end

    subgraph Serving ["5. Interactive dashboard (app/)"]
        PRED --> UI["Streamlit: Match Forecast, Club Power Rankings, Track Record"]
        LOG --> UI
        UP --> UI
    end
```

Generated artifacts (`data/processed/`, `saved_models/`, `reports/`, and the match-detail cache) are git-ignored; rebuild them with `make data && make train`.

---

## Methodology

### 1. Match outcome & scoreline engine (`src/models/score_model.py`)

The match engine implements the Dixon-Coles (1997) bivariate Poisson formulation with two enhancements: exponential time decay and L2 parameter regularization.

* Goal expectancies: $\lambda = \exp(\alpha_i + \beta_j + \gamma)$ for the home team and $\mu = \exp(\alpha_j + \beta_i)$ for the away team.
* Time decay: weights $w_k = \exp(-\xi \Delta t_k)$ with $\xi = 0.0018$ (half-life ≈ 385 days).
* Low-score dependency: the Dixon-Coles $\tau$ adjustment corrects 0-0, 1-0, 0-1 and 1-1 scorelines.
* Regularization: an L2 penalty on team parameters prevents promoted clubs with few matches from producing extreme ratings.
* Fitting is hardened: required columns are validated, non-FINISHED rows are dropped, several SLSQP restarts are attempted, and the best result is kept. With `strict=True` (default) a fit that never converges raises. Each fit records diagnostics (optimizer success, restarts, attempts, objective) and provenance (fit time, training cutoff, data hash, git SHA).
* Club rating uncertainty: attack/defense standard errors are estimated from the Poisson Fisher information (approximation that ignores the tau coupling). These are stored in `rating_std_` and drive the dashboard's +/-95% bands.

Predictions return 1X2 probabilities (normalized to sum to 1), the top-5 exact scorelines, over-2.5 and BTTS probabilities, and model-implied expected goals.

### 2. Anytime goalscorer engine (`src/models/scorer_model.py`)

1. **Per-90 rates.** Player rates are estimated from match-detail minutes (starts, minutes played, goals, penalties) when `data/raw/match_details/` has been fetched; otherwise the model falls back to the top-100 goalscorer feed only, with an explicit warning.
2. **Empirical-Bayes position priors.** Position prior rates are combined with observed goals using pseudo-count weight $M_0 = 6.0$: $\lambda_{\text{base},p} = (g_p + M_0 r_{\text{pos}}) / (m_p + M_0)$.
3. **Starts & minutes model.** Starting probability comes from starts / team matches (clipped to [0.35, 0.95]); expected minutes are derived from start probability and bench minutes; confirmed starters get $P(\text{Start}) = 0.99$, named bench players get bench minutes, and ruled-out players are removed.
4. **Lineup integration.** A confirmed XI boosts its members to starter status; bench and injured/suspended selections are applied per team only (a lineup for one club never changes the other club's probabilities).
5. **Team xG allocation.** Each team's model-implied expected goals are split across its squad by open-play minute weights; penalties are allocated by penalty share. The anytime goalscorer probability is $P(\text{Goals} \ge 1) = 1 - \exp(-xG_p)$.

### 3. Backtest protocol (`src/training/evaluate.py`)

* Hyperparameters are tuned on **2022-24** walk-forward windows only (candidates: xi in {0.0005, 0.0018, 0.0035}, reg_strength in {1.0, 1.5, 2.0}).
* The tuned model is evaluated with rolling-origin predictions on **2025-26** (weekly matchweek bins, 380-match minimum training burn-in, each week refit on strictly earlier matches).
* Every headline number reports a bootstrap 95% confidence interval, and results are compared against baselines: home-rate prior, always-home, rolling Elo, independent Poisson, and market odds (when available).
* Ablations remove time decay, rho, L2 shrinkage, and the promoted-team prior to show what each component contributes.
* A calibration table reports observed vs confidence by probability bin.
* Run with `python -m src.training.evaluate`; writes `reports/backtest.md`.

### 4. Scorer validation (`src/training/evaluate_scorers.py`)

Compares the goalscorer model (per-90 EB baseline, prior-only baseline, per-appearance baseline, and top-scorer ranking) against actual scorers from graded match details. Run with `python -m src.training.evaluate_scorers` after building player stats.

### 5. Prediction tracking (`src/predictions/tracker.py`)

Upcoming fixtures are locked as PENDING predictions. When the result is known, rows are graded by `match_id` (1X2 hit, exact scoreline hit, match log loss, actual scorers and top-scorer hit). Rows with no result 48 hours after kickoff are marked VOID.

---

## Project Structure

```
pitch-prob/
├── requirements.txt                   # Pinned production dependencies
├── pyproject.toml                     # Project metadata, lint/test config
├── Makefile                           # install / data / train / backtest / app / test / lint / docker / compose
├── Dockerfile                         # Streamlit image
├── docker-compose.yml                  # Compose service
├── .dockerignore
├── .env.example                       # Template for API credentials
├── .github/workflows/ci.yml           # Lint + test CI
├── app/
│   ├── main.py                        # Streamlit entry point (thin)
│   ├── components/data.py             # Cached loaders, setup status, error states
│   └── views/
│       ├── forecast.py                # Match Forecast tab
│       ├── rankings.py                # Club Power Rankings with uncertainty bands
│       └── track_record.py           # Track Record with aggregated metrics + calibration
├── data/
│   ├── raw/                           # Tracked cached API snapshot (JSON)
│   │   ├── pl_fixtures_apifb_*.json   # API-Football fixtures (2022-2024)
│   │   ├── pl_matches_fd_*.json       # Football-Data matches (2025-2026)
│   │   ├── pl_teams_squads_2026.json
│   │   └── pl_scorers_2026.json
│   ├── processed/                     # Git-ignored; rebuild with `make data`/`make train`
│   │   ├── matches_finished.csv
│   │   ├── matches_upcoming.csv
│   │   ├── players_2026.csv
│   │   └── player_match_stats.csv / player_season_stats.csv
│   └── features/
├── saved_models/                       # Git-ignored
│   └── dixon_coles.joblib
├── reports/                           # Git-ignored backtest output
├── tests/
└── src/
    ├── data/
    │   ├── api_client.py             # retry/backoff, rate limiter, validation, atomic writes
    │   ├── fetch_data.py
    │   ├── fetch_players.py
    │   ├── clean_data.py
    │   ├── fetch_match_details.py
    │   ├── build_player_stats.py
    │   └── refresh.py
    ├── models/
    │   ├── score_model.py
    │   └── scorer_model.py
    ├── predictions/
    │   ├── predict.py
    │   ├── tracker.py
    │   └── lineup.py                 # lineup conflict validation
    ├── team_names.py
    └── training/
        ├── evaluate.py
        └── evaluate_scorers.py
```

---

## Setup & Local Execution

### 1. Environment Configuration

```bash
git clone https://github.com/azmil666/pitch-prob.git
cd pitch-prob
make install          # creates venv/ and installs pinned + dev dependencies
source venv/bin/activate
```

### 2. API Keys

```bash
cp .env.example .env
```

```env
FOOTBALL_DATA_ORG_KEY="your_football_data_org_api_token"
API_FOOTBALL_KEY="your_api_football_api_token"
```

* `FOOTBALL_DATA_ORG_KEY`: Required for current-season fixtures, rosters, and live matchweek refreshes (football-data.org).
* `API_FOOTBALL_KEY`: Used for historical 2022-2024 backfill ingestion (api-football.com).

### 3. Data, Model, Backtest

```bash
make data       # raw ingestion + clean + match-detail fetch + player stats build
make train      # fit Dixon-Coles and rebuild the scorer player table
make backtest   # tune on 2022-24, evaluate on 2025-26, write reports/backtest.md
```

Match details are fetched on demand at ~6 requests/minute. To fetch them manually:

```bash
python -m src.data.fetch_match_details
python -m src.data.build_player_stats
```

This is a one-off, rate-limited backfill (a few hundred calls). Note: on the free tier the match-detail payloads contain no lineups, bench or goal events (verified across all 514 cached payloads - those fields are a paid-plan feature), so this step currently caches score summaries only and the scorer model falls back to the top-100 goalscorer feed with a warning. The minutes-based parser and validation harness are implemented and unit-tested; they activate automatically if a lineup-capable source is wired in.

### 4. Dashboard

```bash
make app        # streamlit run app/main.py
```

The dashboard opens at `http://localhost:8501`. If generated artifacts are missing it stops and explains what to run.

Dashboard tabs:

1. **Match Forecast:** 1X2 probabilities, top scorelines, scoreline matrix, model-implied goals, over 2.5, BTTS, and top anytime scorers with start likelihood and expected minutes. Sidebar lineup controls (confirmed XI, bench, injured/suspended) apply per-team overrides and conflict validation is reported.
2. **Club Power Rankings:** latent attack vs defensive solidity with +/-95% uncertainty bands (Poisson Fisher information) and annotations for promoted/unseen clubs.
3. **Track Record:** locked vs graded predictions, aggregated mean log loss, mean Brier, exact-score hit rate, top-scorer hit rate, a calibration gap chart, and a "data as of" banner.

### 5. Docker

```bash
make docker    # docker build -t pitch-prob .
make compose   # docker compose up -d
```

The image contains the code and dependencies; generated artifacts are not baked in. Run `make data && make train` inside the container (or bind-mount a volume) to populate `data/processed/` and `saved_models/`.

---

## Backtest results (as of the current cached data)

The backtest (`make backtest`, 514 matches on 2025-26) reports:

| Metric | Estimate | 95% CI |
| --- | ---: | ---: |
| Log loss | 1.0274 | 0.9940 - 1.0613 |
| Brier | 0.6162 | 0.5928 - 0.6406 |
| Accuracy | 47.7% | 43.2% - 51.9% |
| ECE | 0.0318 | — |

Baselines on the same matches: home-rate prior 1.0837 log loss / 0.6558 Brier; rolling Elo 1.0262 log loss / 0.6167 Brier; independent Poisson 1.0416 / 0.6221; always-home 15.8045 / 1.1440; market odds unavailable on the current API plan. The tuned Dixon-Coles model does not beat rolling Elo on log loss, so treat it as a transparent analytical baseline, not evidence of a betting edge. Ablations and the full report (calibration bins, provenance) are written to `reports/backtest.md`.

---

## Known Limitations (current state)

These are tracked explicitly rather than hidden:

* **"xG" means model-implied expected goals.** The Poisson rate $\lambda$ is derived from observed goals and team strength, not shot data.
* **Match-detail stats cannot be ingested on the free API tier.** The backfill ran for all 514 finished matches with zero failures, but football-data.org free-tier payloads include no lineups, substitutions or goal events. The scorer model therefore falls back to the top-100 goalscorer feed only (with an explicit warning); its minutes-based rates, parser and scorer validation harness are implemented and unit-tested synthetically, and activate as soon as a lineup-capable source (paid tier or another provider) is connected. Scorer hit grading is likewise inactive until then.
* **Position priors are hand-set** for the fallback path; the pseudo-count smoothing weight $M_0 = 6.0$ is fixed.
* **Validation protocol is two-stage.** Hyperparameters are chosen on 2022-24 walk-forward windows; the 2025-26 window is never used to tune.
* **Club rating uncertainty ignores tau coupling** (an approximation).
* **Small samples** (514 test matches) mean all headline numbers carry bootstrap CIs; differences between baselines are within noise.
* **Market odds are unavailable** on the current API plan, so no market baseline is reported.
* **Track record** covers matches locked by the refresh job; scorer hit rates require graded match details.
* **Generated artifacts are git-ignored.** Run `make data && make train` to rebuild `data/processed/` and `saved_models/` from the tracked raw snapshot.

See the curated improvement roadmap in the project plan for the phased fixes.

## Development

```bash
make test    # pytest
make lint    # ruff check . && mypy src
```
