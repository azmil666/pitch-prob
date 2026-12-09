from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from src.models import scorer_model
from src.models.scorer_model import GoalScorerModel


def _synthetic_match_stats() -> pd.DataFrame:
    """Four Arsenal matches; striker starts all, sub appears twice, defender starts."""
    rows = []
    start = datetime(2026, 8, 1, 15, 0, tzinfo=UTC)
    for i in range(4):
        date = (start + timedelta(days=7 * i)).isoformat()
        match_id = 100 + i
        rows.extend(
            [
                {
                    "source_match_id": match_id,
                    "date": date,
                    "team": "Arsenal FC",
                    "player_id": 1,
                    "player_name": "Striker",
                    "started": True,
                    "minutes": 90.0,
                    "goals": 0,
                    "penalties": 0,
                    "assists": 0,
                },
                {
                    "source_match_id": match_id,
                    "date": date,
                    "team": "Arsenal FC",
                    "player_id": 2,
                    "player_name": "Sub",
                    "started": False,
                    "minutes": 30.0 if i < 2 else 0.0,
                    "goals": 0,
                    "penalties": 0,
                    "assists": 0,
                },
                {
                    "source_match_id": match_id,
                    "date": date,
                    "team": "Arsenal FC",
                    "player_id": 3,
                    "player_name": "Defender",
                    "started": True,
                    "minutes": 90.0,
                    "goals": 0,
                    "penalties": 0,
                    "assists": 0,
                },
            ]
        )
    # Add goals/penalties to the striker in the first two matches.
    rows[0]["goals"] = 1
    rows[0]["penalties"] = 1
    rows[3]["goals"] = 1
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def _positions(monkeypatch):
    monkeypatch.setattr(
        scorer_model,
        "_load_positions",
        lambda: {1: "Centre-Forward", 2: "Centre-Forward", 3: "Centre-Back"},
    )


def test_build_from_match_stats_computes_starts_and_minutes():
    model = GoalScorerModel()
    table = model.build_from_match_stats(_synthetic_match_stats())
    striker = table[table["player_id"] == 1].iloc[0]
    sub = table[table["player_id"] == 2].iloc[0]

    assert striker["start_prob"] == pytest.approx(1.0)
    assert striker["expected_minutes"] == pytest.approx(85.0)
    assert sub["start_prob"] == pytest.approx(0.0)
    assert 0 < sub["bench_prob"] <= 1.0
    assert 0 < sub["expected_minutes"] < 20.0
    assert striker["data_source"] == "match_details"
    assert striker["team_matches"] == 4


def test_build_from_match_stats_uses_per_90_not_per_appearance():
    model = GoalScorerModel()
    table = model.build_from_match_stats(_synthetic_match_stats())
    striker = table[table["player_id"] == 1].iloc[0]

    # Two goals in 360 minutes is 0.5 per 90 before smoothing.
    assert striker["base_goal_rate"] == pytest.approx(0.5, abs=0.15)
    assert striker["open_play_rate"] < striker["base_goal_rate"]


def test_empirical_bayes_shrinks_small_samples_toward_prior():
    model = GoalScorerModel(prior_matches=6.0)
    # One goal in one 90-minute appearance should be pulled down toward the prior.
    stats = pd.DataFrame(
        [
            {
                "source_match_id": 1,
                "date": "2026-08-01T15:00:00Z",
                "team": "Chelsea FC",
                "player_id": 9,
                "player_name": "Unknown",
                "started": True,
                "minutes": 90.0,
                "goals": 1,
                "penalties": 0,
                "assists": 0,
            }
        ]
    )
    table = model.build_from_match_stats(stats)
    unknown = table[table["player_id"] == 9].iloc[0]
    assert 0.0 < unknown["base_goal_rate"] < 1.0


def test_penalty_expected_goals_are_allocated_to_the_penalty_taker():
    model = GoalScorerModel()
    model.players_df = model.build_from_match_stats(_synthetic_match_stats())

    result = model.predict_match_scorers(
        "Arsenal", "Chelsea", xg_home=2.0, xg_away=0.0, top_n=10
    )

    assert result["expected_goals"].sum() == pytest.approx(2.0)
    striker = result[result["player_name"] == "Striker"].iloc[0]
    assert striker["expected_goals"] > result[result["player_name"] == "Defender"].iloc[0][
        "expected_goals"
    ]
    assert result["anytime_scorer_prob"].is_monotonic_decreasing


def test_confirmed_bench_gets_twenty_minutes():
    model = GoalScorerModel()
    model.players_df = model.build_from_match_stats(_synthetic_match_stats())

    result = model.predict_match_scorers(
        "Arsenal",
        "Chelsea",
        xg_home=1.5,
        xg_away=0.0,
        home_bench=["Sub"],
        top_n=10,
    )
    sub = result[result["player_name"] == "Sub"].iloc[0]
    assert sub["expected_minutes"] == pytest.approx(scorer_model.BENCH_MINUTES)
