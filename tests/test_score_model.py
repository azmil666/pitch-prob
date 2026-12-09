import numpy as np
import pandas as pd
import pytest

from src.models.score_model import DixonColesModel, _data_hash


def _fitted_params():
    return {
        "attack": {"Home": 0.25, "Away": -0.10},
        "defense": {"Home": -0.20, "Away": 0.15},
        "home_adv": 0.22,
        "rho": -0.05,
    }


def test_tau_low_score_adjustments():
    lam, mu, rho = 1.5, 1.1, -0.1
    assert DixonColesModel._tau(0, 0, lam, mu, rho) == pytest.approx(1 - lam * mu * rho)
    assert DixonColesModel._tau(0, 1, lam, mu, rho) == pytest.approx(1 + lam * rho)
    assert DixonColesModel._tau(1, 0, lam, mu, rho) == pytest.approx(1 + mu * rho)
    assert DixonColesModel._tau(1, 1, lam, mu, rho) == pytest.approx(1 - rho)
    assert DixonColesModel._tau(2, 0, lam, mu, rho) == 1.0
    assert DixonColesModel._tau(0, 3, lam, mu, rho) == 1.0


def test_score_matrix_sums_to_one():
    model = DixonColesModel()
    model.params_ = _fitted_params()

    pred = model.predict_match("Home", "Away")

    assert pred["matrix"].shape == (model.max_goals + 1, model.max_goals + 1)
    assert pred["matrix"].sum() == pytest.approx(1.0)
    assert sum(pred["probs"].values()) == pytest.approx(1.0)
    assert 0.0 <= pred["over_2_5"] <= 1.0
    assert 0.0 <= pred["btts"] <= 1.0


def test_derived_markets_match_matrix():
    model = DixonColesModel()
    model.params_ = _fitted_params()
    pred = model.predict_match("Home", "Away")

    matrix = pred["matrix"]
    grid = np.arange(model.max_goals + 1)
    home_goals, away_goals = np.meshgrid(grid, grid, indexing="ij")

    assert pred["probs"]["home_win"] == pytest.approx(matrix[home_goals > away_goals].sum(), abs=1e-6)
    assert pred["probs"]["draw"] == pytest.approx(matrix[home_goals == away_goals].sum(), abs=1e-6)
    assert pred["over_2_5"] == pytest.approx(matrix[(home_goals + away_goals) > 2].sum(), abs=1e-6)


def test_top_scorelines_sorted_descending():
    model = DixonColesModel()
    model.params_ = _fitted_params()
    pred = model.predict_match("Home", "Away")

    probs = [item["prob"] for item in pred["top_scorelines"]]
    assert probs == sorted(probs, reverse=True)
    assert len(pred["top_scorelines"]) == 5


def test_unknown_team_uses_explicit_promoted_prior():
    model = DixonColesModel()
    model.params_ = _fitted_params()
    model.promoted_prior_ = {"attack": -0.20, "defense": 0.20}

    pred = model.predict_match("Home", "Newly Promoted")

    assert pred["home_unknown"] is False
    assert pred["away_unknown"] is True
    expected_mu = np.exp(model.promoted_prior_["attack"] + model.params_["defense"]["Home"])
    assert pred["xg_away"] == pytest.approx(round(expected_mu, 2))


def test_known_teams_are_not_flagged_unknown():
    model = DixonColesModel()
    model.params_ = _fitted_params()
    pred = model.predict_match("Home", "Away")
    assert pred["home_unknown"] is False
    assert pred["away_unknown"] is False


def _synthetic_matches() -> pd.DataFrame:
    teams = ["A", "B", "C", "D"]
    rows = []
    for matchday in range(8):
        for home, away in (("A", "B"), ("C", "D")):
            rows.append(
                {
                    "date": pd.Timestamp("2026-01-01", tz="UTC")
                    + pd.Timedelta(days=7 * matchday + teams.index(home)),
                    "home_team": home,
                    "away_team": away,
                    "home_goals": 1 + (matchday + teams.index(home)) % 3,
                    "away_goals": (matchday + teams.index(away)) % 2,
                    "status": "FINISHED",
                }
            )
    return pd.DataFrame(rows)


def test_fit_records_provenance_and_diagnostics():
    df = _synthetic_matches()
    model = DixonColesModel().fit(df, strict=False)

    assert model.diagnostics_["n_matches"] == len(df)
    assert model.diagnostics_["restarts"] >= 1
    assert model.provenance_["n_matches"] == len(df)
    assert model.provenance_["data_hash"] == _data_hash(
        df.sort_values("date").reset_index(drop=True)
    )
    assert model.provenance_["training_cutoff"].startswith("2026-")
    assert model.provenance_["git_sha"]


def test_fit_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        DixonColesModel().fit(pd.DataFrame({"date": []}))


def test_data_hash_changes_with_scores():
    df = _synthetic_matches()
    changed = df.copy()
    changed.loc[0, "home_goals"] += 1
    assert _data_hash(df) != _data_hash(changed)


def test_fit_estimates_rating_uncertainty():
    df = _synthetic_matches()
    model = DixonColesModel().fit(df, strict=False)

    assert set(model.rating_std_["attack"]) == set(model.teams_)
    assert model.rating_std_["method"]
    for team in model.teams_:
        assert model.rating_std_["attack"][team] >= 0.0
        assert model.rating_std_["defense"][team] >= 0.0
        assert model.rating_std_["net"][team] >= 0.0

