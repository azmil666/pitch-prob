import pandas as pd
import pytest

from src.models.scorer_model import GoalScorerModel


def _squad():
    return pd.DataFrame(
        [
            {"player_name": "Striker", "team": "Home", "position": "Centre-Forward", "goals": 8,
             "start_prob": 0.9, "base_goal_rate": 0.5},
            {"player_name": "Winger", "team": "Home", "position": "Right Winger", "goals": 3,
             "start_prob": 0.8, "base_goal_rate": 0.3},
            {"player_name": "Defender", "team": "Home", "position": "Centre-Back", "goals": 0,
             "start_prob": 0.9, "base_goal_rate": 0.05},
            {"player_name": "Away Striker", "team": "Away", "position": "Centre-Forward", "goals": 5,
             "start_prob": 0.9, "base_goal_rate": 0.45},
            {"player_name": "Away Keeper", "team": "Away", "position": "Goalkeeper", "goals": 0,
             "start_prob": 0.95, "base_goal_rate": 0.001},
        ]
    )


def _model():
    model = GoalScorerModel()
    model.players_df = _squad()
    return model


def test_team_xg_is_fully_allocated():
    model = _model()
    result = model.predict_match_scorers("Home", "Away", xg_home=1.7, xg_away=1.1, top_n=10)

    for team, xg in (("Home", 1.7), ("Away", 1.1)):
        allocated = result.loc[result["team"] == team, "expected_goals"].sum()
        assert allocated == pytest.approx(xg, abs=1e-9)


def test_anytime_probability_is_bounded():
    model = _model()
    result = model.predict_match_scorers("Home", "Away", xg_home=2.0, xg_away=1.0, top_n=10)

    assert ((result["anytime_scorer_prob"] >= 0) & (result["anytime_scorer_prob"] <= 1)).all()
    assert result["anytime_scorer_prob"].is_monotonic_decreasing


def test_confirmed_starters_boost_listed_player():
    model = _model()
    base = model.predict_match_scorers("Home", "Away", xg_home=1.5, xg_away=1.0, top_n=10)
    boosted = model.predict_match_scorers(
        "Home", "Away", xg_home=1.5, xg_away=1.0, home_starters=["Striker"], top_n=10
    )

    base_prob = base.loc[base["player_name"] == "Striker", "anytime_scorer_prob"].iloc[0]
    boosted_prob = boosted.loc[boosted["player_name"] == "Striker", "anytime_scorer_prob"].iloc[0]
    assert boosted_prob > base_prob


def test_home_lineup_does_not_change_away_probabilities():
    model = _model()
    base = model.predict_match_scorers("Home", "Away", xg_home=1.5, xg_away=1.0, top_n=10)
    with_home_xi = model.predict_match_scorers(
        "Home", "Away", xg_home=1.5, xg_away=1.0, home_starters=["Striker"], top_n=10
    )

    base_away = base.loc[base["player_name"] == "Away Striker", "anytime_scorer_prob"].iloc[0]
    treated_away = with_home_xi.loc[
        with_home_xi["player_name"] == "Away Striker", "anytime_scorer_prob"
    ].iloc[0]
    assert treated_away == pytest.approx(base_away)


def test_ruled_out_players_are_removed():
    model = _model()
    result = model.predict_match_scorers(
        "Home", "Away", xg_home=1.5, xg_away=1.0, home_out=["Striker"], top_n=10
    )
    assert "Striker" not in set(result["player_name"])
