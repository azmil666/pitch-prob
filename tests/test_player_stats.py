import json

import pandas as pd
import pytest

from src.data import build_player_stats as bps

MATCH = {
    "id": 555,
    "utcDate": "2026-11-21T15:00:00Z",
    "homeTeam": {
        "name": "Arsenal FC",
        "lineup": [{"id": 1, "name": "Striker A"}, {"id": 2, "name": "Defender A"}],
        "bench": [{"id": 3, "name": "Sub A"}],
    },
    "awayTeam": {
        "name": "Chelsea FC",
        "lineup": [{"id": 10, "name": "Striker B"}],
        "bench": [],
    },
    "substitutions": [
        {
            "minute": 60,
            "team": {"name": "Arsenal FC"},
            "playerOut": {"id": 1, "name": "Striker A"},
            "playerIn": {"id": 3, "name": "Sub A"},
        }
    ],
    "goals": [
        {
            "type": "REGULAR",
            "team": {"name": "Arsenal FC"},
            "scorer": {"id": 2, "name": "Defender A"},
            "assist": {"id": 1, "name": "Striker A"},
        },
        {
            "type": "PENALTY",
            "team": {"name": "Arsenal FC"},
            "scorer": {"id": 3, "name": "Sub A"},
            "assist": None,
        },
        {
            "type": "OWN",
            "team": {"name": "Chelsea FC"},
            "scorer": {"id": 10, "name": "Striker B"},
            "assist": None,
        },
    ],
}


def _rows_by_id():
    rows = bps.extract_match_players(MATCH)
    return {row["player_id"]: row for row in rows}


def test_extracts_minutes_and_team_names():
    rows = _rows_by_id()
    assert rows[1]["team"] == "Arsenal"
    assert rows[1]["started"] is True
    assert rows[1]["minutes"] == 60.0
    assert rows[3]["started"] is False
    assert rows[3]["minutes"] == 30.0


def test_penalties_count_and_own_goals_do_not():
    rows = _rows_by_id()
    assert rows[2]["goals"] == 1
    assert rows[3]["goals"] == 1
    assert rows[3]["penalties"] == 1
    assert rows[10]["goals"] == 0
    assert rows[1]["assists"] == 1


def test_season_aggregation():
    match_stats = pd.DataFrame(bps.extract_match_players(MATCH), columns=bps.MATCH_COLUMNS)
    season = bps.aggregate_season_stats(match_stats)
    sub = season[season["player_id"] == 3].iloc[0]

    assert sub["team"] == "Arsenal"
    assert sub["starts"] == 0
    assert sub["appearances"] == 1
    assert sub["minutes"] == 30.0
    assert sub["goals"] == 1
    assert sub["penalties"] == 1
    assert sub["open_play_goals"] == 0
    assert sub["goals_per_90"] == pytest.approx(3.0)
    assert sub["team_matches"] == 1


def test_build_player_stats_writes_outputs(tmp_path, monkeypatch):
    details_dir = tmp_path / "details"
    details_dir.mkdir()
    (details_dir / "555.json").write_text(json.dumps(MATCH))

    match_path = tmp_path / "player_match_stats.csv"
    season_path = tmp_path / "player_season_stats.csv"
    monkeypatch.setattr(bps, "MATCH_DETAILS_DIR", details_dir)
    monkeypatch.setattr(bps, "PLAYER_MATCH_STATS_PATH", match_path)
    monkeypatch.setattr(bps, "PLAYER_SEASON_STATS_PATH", season_path)

    match_stats, season_stats = bps.build_player_stats()

    assert len(match_stats) == 4
    assert len(season_stats) == 4
    assert match_path.exists() and season_path.exists()
