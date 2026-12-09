from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.models import scorer_model
from src.training import evaluate_scorers as ev

TEAMS = ["Alpha", "Beta", "Gamma", "Delta"]


def _synthetic_data(matches: int = 10):
    start = datetime(2026, 8, 1, 15, 0, tzinfo=UTC)
    stats_rows = []
    finished_rows = []
    for i in range(matches):
        date = (start + timedelta(days=7 * i)).isoformat()
        home = TEAMS[i % len(TEAMS)]
        away = TEAMS[(i + 1) % len(TEAMS)]
        home_goals = 0
        away_goals = 0
        for side, team, base_id in (("home", home, 0), ("away", away, 50)):
            for slot in range(3):
                player_id = base_id + TEAMS.index(team) * 10 + slot
                goals = 0
                if slot == 0 and (i + (side == "away")) % 2 == 0:
                    goals = 1
                if side == "home":
                    home_goals += goals
                else:
                    away_goals += goals
                stats_rows.append(
                    {
                        "source_match_id": 1000 + i,
                        "date": date,
                        "team": team,
                        "player_id": player_id,
                        "player_name": f"{team} Player {slot}",
                        "started": slot == 0,
                        "minutes": 90.0 if slot == 0 else 20.0,
                        "goals": goals,
                        "penalties": 0,
                        "assists": 0,
                    }
                )
        finished_rows.append(
            {
                "source_match_id": 1000 + i,
                "date": date,
                "home_team": home,
                "away_team": away,
                "home_goals": home_goals,
                "away_goals": away_goals,
            }
        )
    return pd.DataFrame(stats_rows), pd.DataFrame(finished_rows)


@pytest.fixture(autouse=True)
def _positions(monkeypatch):
    monkeypatch.setattr(
        scorer_model,
        "_load_positions",
        lambda: {1000 + i: "Centre-Forward" for i in range(100)},
    )


def test_binary_metrics_are_zero_for_perfect_predictions():
    labels = np.array([1, 0, 1, 0])
    probs = np.array([1.0, 0.0, 1.0, 0.0])
    metrics = ev._binary_metrics(labels, probs)
    assert metrics["brier"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["log_loss"] < 1e-4


def test_evaluate_scorers_returns_all_baselines():
    stats, finished = _synthetic_data()
    results = ev.evaluate_scorers(stats, finished, train_fraction=0.6)

    assert "error" not in results
    assert results["matches_tested"] == 4
    for name in ("per_90_eb", "prior_only", "per_appearance"):
        assert 0.0 <= results[name]["brier"] <= 1.0
        assert results[name]["log_loss"] >= 0.0
        assert 0.0 <= results[name]["top1_hit_rate"] <= 1.0
    assert 0.0 <= results["top_scorer_ranking"]["top1_hit_rate"] <= 1.0
    assert results["reliability"]


def test_evaluate_scorers_reports_missing_data():
    results = ev.evaluate_scorers(pd.DataFrame(), pd.DataFrame())
    assert "error" in results
