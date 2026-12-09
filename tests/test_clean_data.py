import json

import pandas as pd
import pytest

from src.data import clean_data


@pytest.fixture()
def raw_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(clean_data, "RAW_DIR", tmp_path)
    monkeypatch.setattr(clean_data, "PROCESSED_DIR", tmp_path)
    return tmp_path


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_parse_api_football_maps_status_and_teams(raw_dir):
    _write(
        raw_dir / "pl_fixtures_apifb_2024.json",
        {
            "response": [
                {
                    "fixture": {
                        "id": 111,
                        "date": "2024-08-16T19:00:00+00:00",
                        "status": {"short": "FT"},
                    },
                    "league": {"round": "Regular Season - 1"},
                    "teams": {
                        "home": {"name": "Manchester United FC"},
                        "away": {"name": "Fulham FC"},
                    },
                    "goals": {"home": 1, "away": 0},
                }
            ]
        },
    )
    df = clean_data.parse_api_football(seasons=(2024,))
    assert len(df) == 1
    row = df.iloc[0]
    assert row["source"] == "api_football"
    assert row["source_match_id"] == 111
    assert row["status"] == "FINISHED"
    assert row["home_team"] == "Manchester United"
    assert row["away_team"] == "Fulham"
    assert row["home_goals"] == 1


def test_parse_api_football_skips_missing_season_files(raw_dir):
    df = clean_data.parse_api_football(seasons=(1999,))
    assert df.empty


def test_parse_football_data_extracts_odds_and_status(raw_dir):
    _write(
        raw_dir / "pl_matches_fd_2025.json",
        {
            "matches": [
                {
                    "id": 222,
                    "utcDate": "2025-08-15T19:00:00Z",
                    "matchday": 1,
                    "status": "FINISHED",
                    "homeTeam": {"name": "Liverpool FC"},
                    "awayTeam": {"name": "AFC Bournemouth"},
                    "score": {"fullTime": {"home": 4, "away": 2}},
                    "odds": {"homeWin": 1.4, "draw": 4.5, "awayWin": 7.0},
                },
                {
                    "id": 333,
                    "utcDate": "2025-08-16T14:00:00Z",
                    "matchday": 1,
                    "status": "TIMED",
                    "homeTeam": {"name": "Arsenal FC"},
                    "awayTeam": {"name": "Chelsea FC"},
                    "score": {"fullTime": {"home": None, "away": None}},
                    "odds": {"msg": "Activate Odds-Package"},
                },
            ]
        },
    )
    df = clean_data.parse_football_data(seasons=(2025,))
    assert len(df) == 2
    finished = df[df["source_match_id"] == 222].iloc[0]
    assert finished["home_team"] == "Liverpool"
    assert finished["odds_home"] == 1.4
    timed = df[df["source_match_id"] == 333].iloc[0]
    assert timed["status"] == "TIMED"
    assert pd.isna(timed["odds_home"])


def test_build_clean_dataset_dedupes_and_splits(raw_dir):
    _write(
        raw_dir / "pl_fixtures_apifb_2024.json",
        {
            "response": [
                {
                    "fixture": {
                        "id": 111,
                        "date": "2024-08-16T19:00:00+00:00",
                        "status": {"short": "FT"},
                    },
                    "league": {"round": "Regular Season - 1"},
                    "teams": {
                        "home": {"name": "Manchester United FC"},
                        "away": {"name": "Fulham FC"},
                    },
                    "goals": {"home": 1, "away": 0},
                }
            ]
        },
    )
    _write(
        raw_dir / "pl_matches_fd_2025.json",
        {
            "matches": [
                {
                    "id": 444,
                    "utcDate": "2025-08-15T19:00:00Z",
                    "matchday": 1,
                    "status": "TIMED",
                    "homeTeam": {"name": "Arsenal FC"},
                    "awayTeam": {"name": "Leeds United FC"},
                    "score": {"fullTime": {"home": None, "away": None}},
                }
            ]
        },
    )
    clean_data.build_clean_dataset()

    finished = pd.read_csv(raw_dir / "matches_finished.csv")
    upcoming = pd.read_csv(raw_dir / "matches_upcoming.csv")
    assert len(finished) == 1
    assert finished.iloc[0]["result"] == "H"
    assert len(upcoming) == 1
    assert pd.isna(upcoming.iloc[0]["result"])
