"""Validate the goalscorer allocation model against actual scorers.

The evaluation is deliberately conditional on team strength estimated from
training matches: player rates come only from the training period, and team
expected goals are projected from each side's historical scoring/conceding
rates. That keeps the test set out of the player model while still exercising
the full allocation path.

Run with ``python -m src.training.evaluate_scorers`` after building match
details and player stats.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import FINISHED_MATCHES_PATH, PLAYER_MATCH_STATS_PATH
from src.models.scorer_model import POSITION_PRIOR_G90, GoalScorerModel

EPS = 1e-6


def _binary_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    probs = np.clip(probs, EPS, 1 - EPS)
    return {
        "brier": float(np.mean((probs - labels) ** 2)),
        "log_loss": float(-np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))),
    }


def _reliability(labels: np.ndarray, probs: np.ndarray, bins: int = 10) -> list[dict]:
    frame = pd.DataFrame({"label": labels, "prob": probs})
    frame["bin"] = pd.cut(frame["prob"], bins=np.linspace(0, 1, bins + 1), include_lowest=True)
    grouped = frame.groupby("bin", observed=True).agg(
        count=("label", "size"),
        mean_prob=("prob", "mean"),
        observed=("label", "mean"),
    )
    return [
        {
            "bin": str(index),
            "count": int(row["count"]),
            "mean_prob": round(float(row["mean_prob"]), 4),
            "observed": round(float(row["observed"]), 4),
        }
        for index, row in grouped.iterrows()
    ]


def _team_xg_function(train_matches: pd.DataFrame):
    league_home = float(train_matches["home_goals"].mean())
    league_away = float(train_matches["away_goals"].mean())
    league_avg = max(float(train_matches["home_goals"].mean() + train_matches["away_goals"].mean()) / 2, 0.2)

    scored = pd.concat(
        [
            train_matches[["home_team", "home_goals"]].rename(
                columns={"home_team": "team", "home_goals": "goals"}
            ),
            train_matches[["away_team", "away_goals"]].rename(
                columns={"away_team": "team", "away_goals": "goals"}
            ),
        ]
    ).groupby("team")["goals"].mean()
    conceded = pd.concat(
        [
            train_matches[["home_team", "away_goals"]].rename(
                columns={"home_team": "team", "away_goals": "goals"}
            ),
            train_matches[["away_team", "home_goals"]].rename(
                columns={"away_team": "team", "home_goals": "goals"}
            ),
        ]
    ).groupby("team")["goals"].mean()

    def expected_goals(home_team: str, away_team: str) -> tuple[float, float]:
        home_attack = scored.get(home_team, league_avg) / league_avg
        away_defense = conceded.get(away_team, league_avg) / league_avg
        away_attack = scored.get(away_team, league_avg) / league_avg
        home_defense = conceded.get(home_team, league_avg) / league_avg
        lam = float(np.clip(league_home * home_attack * away_defense, 0.2, 4.0))
        mu = float(np.clip(league_away * away_attack * home_defense, 0.2, 4.0))
        return lam, mu

    return expected_goals


def _baseline_table(table: pd.DataFrame, mode: str) -> pd.DataFrame:
    baseline = table.copy()
    if mode == "prior_only":
        baseline["open_play_rate"] = baseline["position"].map(POSITION_PRIOR_G90).fillna(0.14)
        baseline["base_goal_rate"] = baseline["open_play_rate"]
        baseline["penalty_share"] = 0.0
        baseline["team_penalty_rate"] = 0.0
    elif mode == "per_appearance":
        appearances = baseline["appearances"].replace(0, np.nan)
        per_app = (baseline["goals"] / appearances).fillna(
            baseline["position"].map(POSITION_PRIOR_G90).fillna(0.14)
        )
        baseline["open_play_rate"] = per_app
        baseline["base_goal_rate"] = per_app
    else:
        raise ValueError(f"unknown baseline mode: {mode}")
    return baseline


def _collect_predictions(
    model: GoalScorerModel,
    fixtures: pd.DataFrame,
    match_stats: pd.DataFrame,
    expected_goals,
) -> dict:
    labels: list[int] = []
    probs: list[float] = []
    top1_hits = 0
    top1_attempts = 0
    top_scorer_hits = 0

    actual_by_match_team = (
        match_stats[match_stats["goals"] > 0]
        .groupby(["source_match_id", "team"])["player_name"]
        .apply(set)
        .to_dict()
    )
    participants = match_stats.groupby(["source_match_id", "team"])["player_name"].apply(set).to_dict()

    # Ranking baseline: each club's top scorer across the training table.
    top_scorer_by_team = (
        model.players_df.sort_values("goals", ascending=False)
        .groupby("team")["player_name"]
        .first()
        .to_dict()
    )

    for _, fixture in fixtures.iterrows():
        match_id = fixture["source_match_id"]
        home_team = fixture["home_team"]
        away_team = fixture["away_team"]
        lam, mu = expected_goals(home_team, away_team)
        predicted = model.predict_match_scorers(
            home_team, away_team, xg_home=lam, xg_away=mu, top_n=200
        )

        for team in (home_team, away_team):
            actual = actual_by_match_team.get((match_id, team), set())
            squad_players = participants.get((match_id, team), set())
            team_pred = predicted[predicted["team"] == team]

            for _, row in team_pred.iterrows():
                labels.append(int(row["player_name"] in actual))
                probs.append(float(row["anytime_scorer_prob"]))

            # Players who appeared but were not in the model table count as 0.
            missing = squad_players - set(team_pred["player_name"])
            for _ in missing:
                labels.append(0)
                probs.append(0.0)

            if not team_pred.empty:
                top1_attempts += 1
                if team_pred.iloc[0]["player_name"] in actual:
                    top1_hits += 1

            baseline_top = top_scorer_by_team.get(team)
            if baseline_top in actual:
                top_scorer_hits += 1

    return {
        "labels": np.array(labels),
        "probs": np.array(probs),
        "top1_hits": top1_hits,
        "top1_attempts": top1_attempts,
        "top_scorer_hits": top_scorer_hits,
    }


def evaluate_scorers(
    match_stats: pd.DataFrame,
    finished_matches: pd.DataFrame,
    train_fraction: float = 0.7,
) -> dict:
    """Evaluate allocation quality on a chronological train/test split."""
    if match_stats.empty:
        return {"error": "no match-detail player stats available"}

    stats = match_stats.copy()
    stats["date"] = pd.to_datetime(stats["date"], utc=True, errors="coerce")
    stats = stats.dropna(subset=["date", "source_match_id"])
    if stats.empty:
        return {"error": "player stats have no usable dates"}

    match_ids = (
        stats[["source_match_id", "date"]]
        .drop_duplicates("source_match_id")
        .sort_values("date")
    )
    split = max(1, int(len(match_ids) * train_fraction))
    train_ids = set(match_ids.iloc[:split]["source_match_id"])
    test_ids = set(match_ids.iloc[split:]["source_match_id"])
    if not test_ids:
        return {"error": "not enough matches for a train/test split"}

    train_stats = stats[stats["source_match_id"].isin(train_ids)]
    test_stats = stats[stats["source_match_id"].isin(test_ids)]

    finished = finished_matches.copy()
    finished["date"] = pd.to_datetime(finished["date"], utc=True, errors="coerce")
    if "source_match_id" not in finished.columns:
        return {"error": "finished matches are missing source_match_id"}
    train_matches = finished[finished["source_match_id"].isin(train_ids)]
    test_matches = finished[finished["source_match_id"].isin(test_ids)]
    if train_matches.empty or test_matches.empty:
        return {"error": "could not join player stats to finished match results"}

    expected_goals = _team_xg_function(train_matches)

    base_model = GoalScorerModel()
    base_model.players_df = base_model.build_from_match_stats(train_stats)
    if base_model.players_df.empty:
        return {"error": "training slice produced an empty player table"}

    results: dict = {"matches_tested": int(len(test_matches))}
    for name, mode in (("per_90_eb", None), ("prior_only", "prior_only"), ("per_appearance", "per_appearance")):
        if mode is None:
            model = base_model
        else:
            model = GoalScorerModel()
            model.players_df = _baseline_table(base_model.players_df, mode)
        collected = _collect_predictions(model, test_matches, test_stats, expected_goals)
        metrics = _binary_metrics(collected["labels"], collected["probs"])
        metrics["top1_hit_rate"] = (
            collected["top1_hits"] / collected["top1_attempts"]
            if collected["top1_attempts"]
            else float("nan")
        )
        metrics["players_evaluated"] = int(len(collected["labels"]))
        results[name] = metrics

    top_scorer_collected = _collect_predictions(
        base_model, test_matches, test_stats, expected_goals
    )
    results["top_scorer_ranking"] = {
        "top1_hit_rate": (
            top_scorer_collected["top_scorer_hits"] / (2 * len(test_matches))
            if len(test_matches)
            else float("nan")
        )
    }
    results["reliability"] = _reliability(
        top_scorer_collected["labels"], top_scorer_collected["probs"]
    )
    return results


def _print_report(results: dict) -> None:
    if "error" in results:
        print(f"Scorer evaluation unavailable: {results['error']}")
        return
    print(f"Scorer evaluation on {results['matches_tested']} held-out matches\n")
    for name in ("per_90_eb", "prior_only", "per_appearance"):
        metrics = results[name]
        print(
            f"{name:15s} Brier={metrics['brier']:.4f}  LogLoss={metrics['log_loss']:.4f}  "
            f"Top-1 hit={metrics['top1_hit_rate']*100:.1f}%  n={metrics['players_evaluated']}"
        )
    print(
        f"{'top_scorer':15s} Top-1 hit="
        f"{results['top_scorer_ranking']['top1_hit_rate']*100:.1f}%"
    )
    print("\nReliability (predicted vs observed):")
    for row in results["reliability"]:
        print(
            f"  {row['bin']}: n={row['count']:4d} pred={row['mean_prob']:.3f} "
            f"obs={row['observed']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    args = parser.parse_args()

    if not PLAYER_MATCH_STATS_PATH.exists():
        raise SystemExit(
            f"{PLAYER_MATCH_STATS_PATH} not found. Run `make data` (or the "
            "fetch_match_details + build_player_stats modules) first."
        )
    results = evaluate_scorers(
        pd.read_csv(PLAYER_MATCH_STATS_PATH),
        pd.read_csv(FINISHED_MATCHES_PATH),
        train_fraction=args.train_fraction,
    )
    _print_report(results)


if __name__ == "__main__":
    main()
