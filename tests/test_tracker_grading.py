import json
import math
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from src.predictions import tracker


def _write_finished(path, rows):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def _write_log(path, rows):
    df = pd.DataFrame(rows, columns=tracker.LOG_COLUMNS)
    df.to_csv(path, index=False)


def _log_row(match_id, kickoff, home, away, pred_home=0.5):
    return {
        "match_id": match_id,
        "date": kickoff.isoformat(),
        "home_team": home,
        "away_team": away,
        "logged_at": (kickoff - timedelta(days=1)).isoformat(),
        "status": "PENDING",
        "pred_home_prob": pred_home,
        "pred_draw_prob": 0.25,
        "pred_away_prob": 0.25,
        "pred_outcome": "H",
        "pred_scoreline": "2-1",
        "pred_xg_home": 1.8,
        "pred_xg_away": 1.1,
        "pred_top_scorer": "Some Player",
        "pred_scorer_prob": 0.4,
    }


def _finished_row(kickoff, home, away, home_goals, away_goals):
    result = "H" if home_goals > away_goals else "A" if home_goals < away_goals else "D"
    return {
        "source": "football_data",
        "source_match_id": 12345,
        "season": kickoff.year,
        "date": kickoff.isoformat(),
        "matchday": "Regular Season - 1",
        "status": "FINISHED",
        "home_team": home,
        "away_team": away,
        "home_goals": home_goals,
        "away_goals": away_goals,
        "result": result,
    }


@pytest.fixture
def tracker_paths(tmp_path, monkeypatch):
    log_path = tmp_path / "prediction_log.csv"
    finished_path = tmp_path / "matches_finished.csv"
    details_dir = tmp_path / "details"
    details_dir.mkdir()
    monkeypatch.setattr(tracker, "LOG_PATH", log_path)
    monkeypatch.setattr(tracker, "FINISHED_MATCHES_PATH", finished_path)
    monkeypatch.setattr(tracker, "MATCH_DETAILS_DIR", details_dir)
    return log_path, finished_path, details_dir


def test_grades_by_match_id(tracker_paths):
    log_path, finished_path, _details_dir = tracker_paths
    kickoff = datetime.now(UTC) - timedelta(days=1)
    match_id = tracker._make_match_id(kickoff, "Arsenal", "Chelsea")

    _write_finished(finished_path, [_finished_row(kickoff, "Arsenal", "Chelsea", 2, 1)])
    _write_log(log_path, [_log_row(match_id, kickoff, "Arsenal", "Chelsea", pred_home=0.5)])

    tracker.grade_completed_predictions()

    graded = pd.read_csv(log_path)
    assert graded.loc[0, "status"] == "GRADED"
    assert bool(graded.loc[0, "outcome_hit"]) is True
    assert bool(graded.loc[0, "scoreline_hit"]) is True
    assert graded.loc[0, "match_log_loss"] == pytest.approx(-math.log(0.5), abs=1e-4)


def test_grades_scorer_hit_from_match_detail(tracker_paths):
    log_path, finished_path, details_dir = tracker_paths
    kickoff = datetime.now(UTC) - timedelta(days=1)
    match_id = tracker._make_match_id(kickoff, "Arsenal", "Chelsea")

    (details_dir / "12345.json").write_text(
        json.dumps(
            {
                "goals": [
                    {"type": "REGULAR", "scorer": {"name": "Some Player"}},
                    {"type": "OWN", "scorer": {"name": "Own Goal Guy"}},
                ]
            }
        )
    )
    _write_finished(finished_path, [_finished_row(kickoff, "Arsenal", "Chelsea", 2, 1)])
    _write_log(log_path, [_log_row(match_id, kickoff, "Arsenal", "Chelsea")])

    tracker.grade_completed_predictions()

    row = pd.read_csv(log_path).iloc[0]
    assert row["actual_scorers"] == "Some Player"
    assert bool(row["scorer_hit"]) is True


def test_does_not_grade_old_season_fixture_with_same_teams(tracker_paths):
    log_path, finished_path, _details_dir = tracker_paths
    old_stale = datetime.now(UTC) - timedelta(days=30)

    _write_finished(finished_path, [_finished_row(old_stale - timedelta(days=300), "Arsenal", "Chelsea", 2, 1)])
    _write_log(
        log_path,
        [_log_row("stale-id", old_stale, "Arsenal", "Chelsea")],
    )

    tracker.grade_completed_predictions()

    row = pd.read_csv(log_path).iloc[0]
    assert row["status"] == "VOID"
    assert pd.isna(row["actual_result"])


def test_rescheduled_fixture_within_window_is_graded(tracker_paths):
    log_path, finished_path, _details_dir = tracker_paths
    logged_kickoff = datetime.now(UTC) - timedelta(days=3)
    actual_kickoff = logged_kickoff + timedelta(days=2)

    _write_finished(finished_path, [_finished_row(actual_kickoff, "Arsenal", "Chelsea", 1, 1)])
    _write_log(
        log_path,
        [_log_row("old-scheduled-id", logged_kickoff, "Arsenal", "Chelsea")],
    )

    tracker.grade_completed_predictions()

    row = pd.read_csv(log_path).iloc[0]
    assert row["status"] == "GRADED"
    assert row["actual_result"] == "D"
