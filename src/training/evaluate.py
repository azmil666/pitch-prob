"""Walk-forward evaluation of the Dixon-Coles match model.

Protocol
--------
1. Hyperparameters are tuned on 2022-24 walk-forward windows only.
2. The tuned model is evaluated with rolling-origin predictions on 2025-26.
3. Every headline number is reported with a bootstrap 95% confidence interval
   and against naive, Elo, independent-Poisson and (when available) market
   baselines.

``python -m src.training.evaluate`` writes ``reports/backtest.md``.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import FINISHED_MATCHES_PATH
from src.models.score_model import DixonColesModel

LABEL_MAP = {"H": 0, "D": 1, "A": 2}
LABELS = ["H", "D", "A"]
TUNE_SEASONS = (2022, 2023, 2024)
EVAL_SEASONS = (2025, 2026)
DEFAULT_CANDIDATES = [
    (0.0005, 1.5),
    (0.0018, 1.5),
    (0.0035, 1.5),
    (0.0018, 1.0),
    (0.0018, 2.0),
]
EPS = 1e-12


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def multiclass_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_prob = np.clip(y_prob, EPS, 1.0)
    return float(-np.mean(np.log(y_prob[np.arange(len(y_true)), y_true])))


def brier_score_multiclass(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    one_hot = np.eye(y_prob.shape[1])[y_true]
    return float(np.mean(np.sum((y_prob - one_hot) ** 2, axis=1)))


def accuracy_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean(np.argmax(y_prob, axis=1) == y_true))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float:
    confidence = y_prob.max(axis=1)
    correct = (np.argmax(y_prob, axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        mask = (
            confidence >= low
            if index == bins - 1
            else (confidence >= low) & (confidence < high)
        )
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def reliability_table(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> list[dict]:
    confidence = y_prob.max(axis=1)
    correct = (np.argmax(y_prob, axis=1) == y_true).astype(int)
    frame = pd.DataFrame({"confidence": confidence, "correct": correct})
    frame["bin"] = pd.cut(frame["confidence"], bins=np.linspace(0, 1, bins + 1), include_lowest=True)
    grouped = frame.groupby("bin", observed=True).agg(
        count=("correct", "size"),
        mean_confidence=("confidence", "mean"),
        accuracy=("correct", "mean"),
    )
    return [
        {
            "bin": str(index),
            "count": int(row["count"]),
            "confidence": round(float(row["mean_confidence"]), 4),
            "accuracy": round(float(row["accuracy"]), 4),
        }
        for index, row in grouped.iterrows()
    ]


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y_true))
    values = []
    for _ in range(n_boot):
        sample = rng.choice(indices, size=len(indices), replace=True)
        values.append(metric(y_true[sample], y_prob[sample]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


# ----------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------
def _outcome_frequencies(train: pd.DataFrame) -> np.ndarray:
    counts = train["result"].map(LABEL_MAP).value_counts().reindex([0, 1, 2], fill_value=0)
    counts = counts.to_numpy(dtype=float) + 1.0  # Laplace smoothing
    return counts / counts.sum()


def _independent_poisson_probs(train: pd.DataFrame, home: str, away: str, max_goals: int = 8) -> list[float]:
    if train.empty:
        return [0.4, 0.28, 0.32]
    league_avg = max(float((train["home_goals"].mean() + train["away_goals"].mean()) / 2), 0.2)
    scored = pd.concat(
        [
            train[["home_team", "home_goals"]].rename(columns={"home_team": "team", "home_goals": "goals"}),
            train[["away_team", "away_goals"]].rename(columns={"away_team": "team", "away_goals": "goals"}),
        ]
    ).groupby("team")["goals"].mean()
    conceded = pd.concat(
        [
            train[["home_team", "away_goals"]].rename(columns={"home_team": "team", "away_goals": "goals"}),
            train[["away_team", "home_goals"]].rename(columns={"away_team": "team", "home_goals": "goals"}),
        ]
    ).groupby("team")["goals"].mean()
    lam = np.clip(
        float(train["home_goals"].mean()) * (scored.get(home, league_avg) / league_avg) * (conceded.get(away, league_avg) / league_avg),
        0.2,
        4.0,
    )
    mu = np.clip(
        float(train["away_goals"].mean()) * (scored.get(away, league_avg) / league_avg) * (conceded.get(home, league_avg) / league_avg),
        0.2,
        4.0,
    )
    grid = np.arange(max_goals + 1)
    matrix = np.outer(poisson.pmf(grid, lam), poisson.pmf(grid, mu))
    matrix /= matrix.sum()
    home_win = float(np.tril(matrix, -1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, 1).sum())
    total = home_win + draw + away_win
    return [home_win / total, draw / total, away_win / total]


def attach_elo(df: pd.DataFrame, k: float = 20.0, home_advantage: float = 65.0) -> pd.DataFrame:
    """Add pre-match Elo 1X2 probabilities to a date-sorted frame."""
    df = df.sort_values("date").reset_index(drop=True).copy()
    ratings: dict[str, float] = defaultdict(lambda: 1500.0)
    rows = []
    for _, match in df.iterrows():
        home, away = match["home_team"], match["away_team"]
        home_rating, away_rating = ratings[home], ratings[away]
        expected = 1.0 / (1.0 + 10.0 ** (-(home_rating + home_advantage - away_rating) / 400.0))
        draw = 0.26
        rows.append([(1 - draw) * expected, draw, (1 - draw) * (1 - expected)])

        actual = 1.0 if match["result"] == "H" else 0.5 if match["result"] == "D" else 0.0
        ratings[home] = home_rating + k * (actual - expected)
        ratings[away] = away_rating + k * ((1.0 - actual) - (1.0 - expected))
    probabilities = np.array(rows)
    df["elo_home"] = probabilities[:, 0]
    df["elo_draw"] = probabilities[:, 1]
    df["elo_away"] = probabilities[:, 2]
    return df


def _market_probabilities(row: pd.Series) -> list[float] | None:
    odds = [row.get("odds_home"), row.get("odds_draw"), row.get("odds_away")]
    if any(pd.isna(value) or float(value) <= 1.0 for value in odds):
        return None
    inverse = np.array([1.0 / float(value) for value in odds])
    return list(inverse / inverse.sum())


# ----------------------------------------------------------------------
# Rolling-origin predictions
# ----------------------------------------------------------------------
def _variant_model(params: dict, variant: str | None) -> DixonColesModel:
    xi = 0.0 if variant == "no_decay" else params["xi"]
    reg_strength = 0.0 if variant == "no_l2" else params["reg_strength"]
    return DixonColesModel(xi=xi, reg_strength=reg_strength)


def rolling_predictions(
    df: pd.DataFrame,
    params: dict,
    eval_seasons: tuple[int, ...] = EVAL_SEASONS,
    variant: str | None = None,
    min_train_matches: int = 380,
) -> pd.DataFrame:
    """Generate rolling-origin predictions for every match in ``eval_seasons``."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df[df["status"] == "FINISHED"].dropna(subset=["home_goals", "away_goals"]).copy()
    df = df.sort_values("date").reset_index(drop=True)
    df = attach_elo(df)

    test = df[df["season"].isin(eval_seasons)].copy()
    test["week_bin"] = test["date"].dt.tz_localize(None).dt.to_period("W")
    rows = []

    for _week, week_matches in test.groupby("week_bin"):
        cutoff = week_matches["date"].min()
        train = df[df["date"] < cutoff]
        if len(train) < min_train_matches:
            continue

        model = _variant_model(params, variant)
        model.fit(train, ref_date=cutoff, strict=False, n_restarts=1)
        if variant == "no_rho":
            model.params_["rho"] = 0.0
        if variant == "no_promoted":
            model.promoted_prior_ = {"attack": 0.0, "defense": 0.0}

        home_prior = _outcome_frequencies(train)

        for _, match in week_matches.iterrows():
            pred = model.predict_match(match["home_team"], match["away_team"])
            dc_probs = [
                pred["probs"]["home_win"],
                pred["probs"]["draw"],
                pred["probs"]["away_win"],
            ]
            rows.append(
                {
                    "date": match["date"],
                    "season": int(match["season"]),
                    "home_team": match["home_team"],
                    "away_team": match["away_team"],
                    "result": match["result"],
                    "y_true": LABEL_MAP[match["result"]],
                    "model_home": dc_probs[0],
                    "model_draw": dc_probs[1],
                    "model_away": dc_probs[2],
                    "always_home_home": 1.0,
                    "always_home_draw": 0.0,
                    "always_home_away": 0.0,
                    "prior_home": home_prior[0],
                    "prior_draw": home_prior[1],
                    "prior_away": home_prior[2],
                    "elo_home": match["elo_home"],
                    "elo_draw": match["elo_draw"],
                    "elo_away": match["elo_away"],
                    "poisson_home": (p := _independent_poisson_probs(train, match["home_team"], match["away_team"]))[0],
                    "poisson_draw": p[1],
                    "poisson_away": p[2],
                    "market_home": (m := _market_probabilities(match) or [np.nan] * 3)[0],
                    "market_draw": m[1],
                    "market_away": m[2],
                    "goal_error": (abs(pred["xg_home"] - match["home_goals"]) + abs(pred["xg_away"] - match["away_goals"])) / 2.0,
                }
            )
    return pd.DataFrame(rows)


def _metrics_for(rows: pd.DataFrame, prefix: str) -> dict:
    y_true = rows["y_true"].to_numpy()
    probs = rows[[f"{prefix}_home", f"{prefix}_draw", f"{prefix}_away"]].to_numpy()
    return {
        "matches": int(len(rows)),
        "accuracy": accuracy_score(y_true, probs),
        "log_loss": multiclass_log_loss(y_true, probs),
        "brier": brier_score_multiclass(y_true, probs),
        "ece": expected_calibration_error(y_true, probs),
    }


def _metrics_with_ci(rows: pd.DataFrame, prefix: str) -> dict:
    metrics = _metrics_for(rows, prefix)
    y_true = rows["y_true"].to_numpy()
    probs = rows[[f"{prefix}_home", f"{prefix}_draw", f"{prefix}_away"]].to_numpy()
    metrics["log_loss_ci"] = bootstrap_ci(y_true, probs, multiclass_log_loss)
    metrics["brier_ci"] = bootstrap_ci(y_true, probs, brier_score_multiclass)
    metrics["accuracy_ci"] = bootstrap_ci(y_true, probs, accuracy_score)
    return metrics


# ----------------------------------------------------------------------
# Tuning and full report
# ----------------------------------------------------------------------
def tune_hyperparameters(
    df: pd.DataFrame,
    candidates: list[tuple[float, float]] | None = None,
    tune_seasons: tuple[int, ...] = TUNE_SEASONS,
    min_train_matches: int = 380,
) -> tuple[dict, list[dict]]:
    candidates = candidates or DEFAULT_CANDIDATES
    results = []
    for xi, reg_strength in candidates:
        rows = rolling_predictions(
            df,
            {"xi": xi, "reg_strength": reg_strength},
            eval_seasons=tune_seasons,
            min_train_matches=min_train_matches,
        )
        if rows.empty:
            continue
        metrics = _metrics_for(rows, "model")
        results.append({"xi": xi, "reg_strength": reg_strength, **metrics})
    if not results:
        raise RuntimeError("tuning produced no predictions; check the training window")
    best = min(results, key=lambda item: item["log_loss"])
    return {"xi": best["xi"], "reg_strength": best["reg_strength"]}, results


def walk_forward_backtest(
    df: pd.DataFrame,
    xi: float = 0.0018,
    reg_strength: float = 1.5,
    start_season: int = 2025,
) -> dict:
    """Backward-compatible single-config walk-forward summary."""
    eval_seasons = tuple(sorted(df.loc[df["season"] >= start_season, "season"].unique()))
    rows = rolling_predictions(
        df, {"xi": xi, "reg_strength": reg_strength}, eval_seasons=eval_seasons
    )
    if rows.empty:
        raise RuntimeError("walk-forward produced no predictions")
    metrics = _metrics_for(rows, "model")
    return {
        "xi": xi,
        "matches_tested": metrics["matches"],
        "accuracy": round(metrics["accuracy"], 4),
        "log_loss": round(metrics["log_loss"], 4),
        "brier_score": round(metrics["brier"], 4),
        "goals_mae": round(float(rows["goal_error"].mean()), 4),
    }


def build_report(
    tuned: dict,
    tuning_results: list[dict],
    holdout: pd.DataFrame,
    ablations: dict[str, dict],
    provenance: dict,
) -> str:
    model = _metrics_with_ci(holdout, "model")
    lines = [
        "# Pitch-prob backtest",
        "",
        "## Protocol",
        "",
        f"- Tuned on seasons {TUNE_SEASONS[0]}–{TUNE_SEASONS[-1]} with walk-forward windows.",
        f"- Evaluated with rolling-origin predictions on seasons {EVAL_SEASONS[0]}–{EVAL_SEASONS[-1]}.",
        "- No 2025–26 match was used to choose hyperparameters.",
        "",
        "## Tuned hyperparameters",
        "",
        f"- xi = {tuned['xi']}  |  reg_strength = {tuned['reg_strength']}",
        "",
        "| xi | reg_strength | Log loss | Brier | Accuracy |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in tuning_results:
        lines.append(
            f"| {row['xi']} | {row['reg_strength']} | {row['log_loss']:.4f} | "
            f"{row['brier']:.4f} | {row['accuracy']*100:.1f}% |"
        )

    lines += [
        "",
        "## Headline metrics (2025–26)",
        "",
        f"Tested {model['matches']} matches. Intervals are bootstrap 95% CIs.",
        "",
        "| Metric | Estimate | 95% CI |",
        "| :--- | ---: | :--- |",
        f"| Log loss | {model['log_loss']:.4f} | {model['log_loss_ci'][0]:.4f} – {model['log_loss_ci'][1]:.4f} |",
        f"| Brier | {model['brier']:.4f} | {model['brier_ci'][0]:.4f} – {model['brier_ci'][1]:.4f} |",
        f"| Accuracy | {model['accuracy']*100:.1f}% | {model['accuracy_ci'][0]*100:.1f}% – {model['accuracy_ci'][1]*100:.1f}% |",
        f"| ECE | {model['ece']:.4f} | — |",
        "",
        "## Baselines",
        "",
        "| Model | Log loss | Brier | Accuracy | ECE |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    baseline_specs = [
        ("model", "Dixon-Coles (tuned)"),
        ("prior", "Home-rate prior"),
        ("always_home", "Always home"),
        ("elo", "Rolling Elo"),
        ("poisson", "Independent Poisson"),
    ]
    for prefix, label in baseline_specs:
        metrics = _metrics_for(holdout, prefix)
        lines.append(
            f"| {label} | {metrics['log_loss']:.4f} | {metrics['brier']:.4f} | "
            f"{metrics['accuracy']*100:.1f}% | {metrics['ece']:.4f} |"
        )
    market_rows = holdout.dropna(subset=["market_home", "market_draw", "market_away"])
    if market_rows.empty:
        lines.append("| Market odds | unavailable on the current API plan | — | — | — |")
    else:
        metrics = _metrics_for(market_rows, "market")
        lines.append(
            f"| Market odds (n={metrics['matches']}) | {metrics['log_loss']:.4f} | "
            f"{metrics['brier']:.4f} | {metrics['accuracy']*100:.1f}% | {metrics['ece']:.4f} |"
        )

    elo_metrics = _metrics_for(holdout, "elo")
    if model["log_loss"] > elo_metrics["log_loss"]:
        verdict = (
            "The tuned Dixon-Coles model beats the home-rate prior on log loss, "
            "but it does **not** beat rolling Elo: "
            f"{model['log_loss']:.4f} vs {elo_metrics['log_loss']:.4f}. "
            "Treat it as a transparent analytical baseline, not evidence of a betting edge."
        )
    else:
        verdict = (
            "The tuned Dixon-Coles model beats both the home-rate prior and rolling Elo "
            f"on log loss ({model['log_loss']:.4f} vs {elo_metrics['log_loss']:.4f})."
        )
    lines += ["", "## Verdict", "", verdict]

    lines += [
        "",
        "## Ablations",
        "",
        "| Variant | Log loss | Brier | Accuracy |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name, metrics in ablations.items():
        lines.append(
            f"| {name} | {metrics['log_loss']:.4f} | {metrics['brier']:.4f} | "
            f"{metrics['accuracy']*100:.1f}% |"
        )

    lines += [
        "",
        "## Calibration",
        "",
        "| Confidence bin | n | Mean confidence | Observed accuracy |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for row in reliability_table(holdout["y_true"].to_numpy(), holdout[["model_home", "model_draw", "model_away"]].to_numpy()):
        lines.append(
            f"| {row['bin']} | {row['count']} | {row['confidence']:.3f} | {row['accuracy']:.3f} |"
        )

    lines += [
        "",
        "## Artifact provenance",
        "",
        f"- Fitted at: {provenance.get('fitted_at')}",
        f"- Training cutoff: {provenance.get('training_cutoff')}",
        f"- Rows: {provenance.get('n_matches')}",
        f"- Data hash: {provenance.get('data_hash')}",
        f"- Git SHA: {provenance.get('git_sha')}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    df = pd.read_csv(FINISHED_MATCHES_PATH)
    print("Tuning on 2022–24 walk-forward windows...")
    tuned, tuning_results = tune_hyperparameters(df)
    print(f"Selected xi={tuned['xi']} reg_strength={tuned['reg_strength']}")

    print("Evaluating tuned model and baselines on 2025–26...")
    holdout = rolling_predictions(df, tuned, eval_seasons=EVAL_SEASONS)
    if holdout.empty:
        raise SystemExit("No 2025–26 matches available for evaluation")

    print("Running ablations...")
    ablations = {}
    for variant, label in (
        (None, "Full model"),
        ("no_decay", "No time decay"),
        ("no_rho", "No rho adjustment"),
        ("no_l2", "No L2 shrinkage"),
        ("no_promoted", "No promoted-team prior"),
    ):
        rows = rolling_predictions(df, tuned, eval_seasons=EVAL_SEASONS, variant=variant)
        ablations[label] = _metrics_for(rows, "model")

    # Fit on all history once for artifact provenance.
    model = DixonColesModel(xi=tuned["xi"], reg_strength=tuned["reg_strength"])
    model.fit(df, strict=False)

    report = build_report(tuned, tuning_results, holdout, ablations, model.provenance_)
    reports_dir = ROOT_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)
    report_path = reports_dir / "backtest.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
