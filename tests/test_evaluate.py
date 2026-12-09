from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.training import evaluate

TEAMS = ["Alpha", "Beta", "Gamma", "Delta"]


def _synthetic_matches() -> pd.DataFrame:
    rows = []
    start = datetime(2024, 8, 1, 15, 0, tzinfo=UTC)
    for season_offset, season in enumerate((2024, 2025)):
        for round_index in range(6):
            for home_index, home in enumerate(TEAMS):
                away = TEAMS[(home_index + 1 + round_index) % len(TEAMS)]
                if home == away:
                    continue
                home_goals = (round_index + home_index) % 3
                away_goals = (round_index + home_index + 1) % 2
                result = "H" if home_goals > away_goals else "A" if home_goals < away_goals else "D"
                rows.append(
                    {
                        "source_match_id": 1000 * season + round_index * 10 + home_index,
                        "season": season,
                        "date": start
                        + timedelta(days=365 * season_offset + 7 * round_index + home_index),
                        "status": "FINISHED",
                        "home_team": home,
                        "away_team": away,
                        "home_goals": home_goals,
                        "away_goals": away_goals,
                        "result": result,
                        "odds_home": pd.NA,
                        "odds_draw": pd.NA,
                        "odds_away": pd.NA,
                    }
                )
    return pd.DataFrame(rows)


def test_metrics_are_perfect_for_correct_one_hot_predictions():
    y_true = np.array([0, 1, 2, 0])
    probs = np.eye(3)[y_true]
    assert evaluate.multiclass_log_loss(y_true, probs) == pytest.approx(0.0, abs=1e-9)
    assert evaluate.brier_score_multiclass(y_true, probs) == pytest.approx(0.0, abs=1e-9)
    assert evaluate.accuracy_score(y_true, probs) == pytest.approx(1.0)
    assert evaluate.expected_calibration_error(y_true, probs) == pytest.approx(0.0)


def test_bootstrap_ci_bounds_are_ordered():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    probs = np.full((6, 3), 1 / 3)
    low, high = evaluate.bootstrap_ci(y_true, probs, evaluate.multiclass_log_loss, n_boot=50)
    assert low <= high


def test_attach_elo_adds_normalised_probabilities():
    df = evaluate.attach_elo(_synthetic_matches())
    probabilities = df[["elo_home", "elo_draw", "elo_away"]].sum(axis=1)
    assert np.allclose(probabilities, 1.0)


def test_rolling_predictions_includes_model_and_baselines():
    df = _synthetic_matches()
    rows = evaluate.rolling_predictions(
        df, {"xi": 0.0018, "reg_strength": 1.5}, eval_seasons=(2025,), min_train_matches=20
    )

    assert not rows.empty
    assert np.allclose(rows[["model_home", "model_draw", "model_away"]].sum(axis=1), 1.0)
    for column in ("prior_home", "elo_home", "poisson_home", "market_home"):
        assert column in rows.columns
    metrics = evaluate._metrics_for(rows, "model")
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["log_loss"] > 0.0


def test_tune_hyperparameters_selects_best_candidate():
    df = _synthetic_matches()
    tuned, results = evaluate.tune_hyperparameters(
        df,
        candidates=[(0.0018, 1.5), (0.0035, 1.5)],
        tune_seasons=(2024,),
        min_train_matches=10,
    )
    assert tuned["xi"] in {0.0018, 0.0035}
    assert len(results) == 2
    assert min(results, key=lambda row: row["log_loss"])["xi"] == tuned["xi"]
