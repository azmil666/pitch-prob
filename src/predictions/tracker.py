import contextlib
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import (
    FINISHED_MATCHES_PATH,
    MATCH_DETAILS_DIR,
    PREDICTION_LOG_PATH,
    UPCOMING_MATCHES_PATH,
)
from src.predictions.predict import PitchProbPredictor

LOG_PATH = PREDICTION_LOG_PATH

LOG_COLUMNS = [
    "match_id",
    "date",
    "home_team",
    "away_team",
    "logged_at",
    "status",
    "pred_home_prob",
    "pred_draw_prob",
    "pred_away_prob",
    "pred_outcome",
    "pred_scoreline",
    "pred_xg_home",
    "pred_xg_away",
    "pred_top_scorer",
    "pred_scorer_prob",
    "actual_home_goals",
    "actual_away_goals",
    "actual_result",
    "outcome_hit",
    "scoreline_hit",
    "match_log_loss",
    "actual_scorers",
    "scorer_hit",
]

LOG_DTYPES = {
    "match_id": "object",
    "date": "object",
    "home_team": "object",
    "away_team": "object",
    "logged_at": "object",
    "status": "object",
    "pred_home_prob": "float64",
    "pred_draw_prob": "float64",
    "pred_away_prob": "float64",
    "pred_outcome": "object",
    "pred_scoreline": "object",
    "pred_xg_home": "float64",
    "pred_xg_away": "float64",
    "pred_top_scorer": "object",
    "pred_scorer_prob": "float64",
    "actual_home_goals": "Int64",
    "actual_away_goals": "Int64",
    "actual_result": "object",
    "outcome_hit": "boolean",
    "scoreline_hit": "boolean",
    "match_log_loss": "float64",
    "actual_scorers": "object",
    "scorer_hit": "boolean",
}


def load_prediction_log() -> pd.DataFrame:
    """Load or initialize the prediction log ensuring correct dtypes for all columns."""
    if not LOG_PATH.exists():
        df = pd.DataFrame(columns=LOG_COLUMNS)
    else:
        try:
            df = pd.read_csv(LOG_PATH, dtype=LOG_DTYPES)
        except Exception:
            df = pd.read_csv(LOG_PATH)

    for col in LOG_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    for col, dt in LOG_DTYPES.items():
        if col in df.columns and df[col].dtype != dt:
            with contextlib.suppress(Exception):
                df[col] = df[col].astype(dt)

    return df


def _make_match_id(date_str: str, home: str, away: str) -> str:
    day = pd.to_datetime(date_str).strftime("%Y-%m-%d")
    return f"{day}_{home}_vs_{away}"


def log_upcoming_matchweek(days_ahead: int = 8):
    """Snapshot pre-match predictions for fixtures kicking off in the next `days_ahead` days."""
    upcoming_path = UPCOMING_MATCHES_PATH
    if not upcoming_path.exists():
        print("No upcoming matches found.")
        return

    upcoming = pd.read_csv(upcoming_path)
    upcoming["date"] = pd.to_datetime(upcoming["date"], utc=True)

    now = datetime.now(UTC)
    window_end = now + timedelta(days=days_ahead)
    target_fixtures = upcoming[(upcoming["date"] >= now) & (upcoming["date"] <= window_end)]

    log_df = load_prediction_log()

    existing_ids = set(log_df["match_id"].tolist())
    predictor = PitchProbPredictor()
    new_rows = []

    for _, row in target_fixtures.iterrows():
        mid = _make_match_id(row["date"], row["home_team"], row["away_team"])
        if mid in existing_ids:
            continue  # Never overwrite an already-locked pre-match prediction

        pred = predictor.predict_fixture(row["home_team"], row["away_team"], top_scorers_n=1)
        probs = pred["probs"]
        outcome_map = {"H": probs["home_win"], "D": probs["draw"], "A": probs["away_win"]}
        best_outcome = max(outcome_map, key=lambda outcome: outcome_map[outcome])
        top_score = pred["top_scorelines"][0]["score"]
        top_scorer = pred["top_scorers"].iloc[0]

        new_rows.append({
            "match_id": mid,
            "date": row["date"].isoformat(),
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "logged_at": now.isoformat(),
            "status": "PENDING",
            "pred_home_prob": round(probs["home_win"], 4),
            "pred_draw_prob": round(probs["draw"], 4),
            "pred_away_prob": round(probs["away_win"], 4),
            "pred_outcome": best_outcome,
            "pred_scoreline": top_score,
            "pred_xg_home": pred["xg_home"],
            "pred_xg_away": pred["xg_away"],
            "pred_top_scorer": top_scorer["player_name"],
            "pred_scorer_prob": round(float(top_scorer["anytime_scorer_prob"]), 4),
            "actual_home_goals": pd.NA,
            "actual_away_goals": pd.NA,
            "actual_result": pd.NA,
            "outcome_hit": pd.NA,
            "scoreline_hit": pd.NA,
            "match_log_loss": np.nan,
        })

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        for col, dt in LOG_DTYPES.items():
            if col in new_df.columns:
                with contextlib.suppress(Exception):
                    new_df[col] = new_df[col].astype(dt)
        log_df = pd.concat([log_df, new_df], ignore_index=True)
        log_df.to_csv(LOG_PATH, index=False)
        print(f"Logged {len(new_rows)} new pre-match predictions -> {LOG_PATH}")
    else:
        print("All upcoming fixtures in window are already logged.")


VOID_AFTER = timedelta(hours=48)
RESCHEDULE_WINDOW = timedelta(days=7)


def _to_utc(value) -> datetime | None:
    """Parse a value to a timezone-aware UTC datetime, returning None if invalid."""
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return None
    return timestamp.to_pydatetime()


def _load_actual_scorers(source_match_id) -> list[str]:
    """Read scorer names from the cached match-detail payload, if present."""
    if pd.isna(source_match_id):
        return []
    path = MATCH_DETAILS_DIR / f"{int(source_match_id)}.json"
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    names = []
    for goal in payload.get("goals") or []:
        if goal.get("type") == "OWN":
            continue
        scorer = (goal.get("scorer") or {}).get("name")
        if scorer:
            names.append(scorer)
    return names


def grade_completed_predictions():
    """Compare PENDING predictions in prediction_log.csv against matches_finished.csv.

    Grading is keyed by ``match_id`` (kickoff day + teams), with a narrow
    reschedule fallback. Pending rows whose kickoff is more than 48 hours in the
    past and still have no result are marked VOID instead of lingering forever.
    """
    if not LOG_PATH.exists():
        print("No prediction log found yet.")
        return

    log_df = load_prediction_log()
    finished_df = pd.read_csv(FINISHED_MATCHES_PATH)
    finished_df["date"] = pd.to_datetime(finished_df["date"], utc=True, errors="coerce")
    finished_df = finished_df[
        (finished_df["status"] == "FINISHED")
        & finished_df["home_goals"].notna()
        & finished_df["away_goals"].notna()
    ]

    by_id = {}
    by_pair = {}
    for _, match in finished_df.iterrows():
        record = {
            "match_id": _make_match_id(match["date"], match["home_team"], match["away_team"]),
            "source_match_id": match.get("source_match_id"),
            "date": match["date"].to_pydatetime(),
            "home_goals": int(match["home_goals"]),
            "away_goals": int(match["away_goals"]),
            "result": match["result"],
        }
        by_id[record["match_id"]] = record
        by_pair.setdefault((match["home_team"], match["away_team"]), []).append(record)

    for records in by_pair.values():
        records.sort(key=lambda record: record["date"])

    now = datetime.now(UTC)
    graded_count = 0
    voided_count = 0

    for idx, row in log_df.iterrows():
        if row["status"] != "PENDING":
            continue

        actual = by_id.get(row["match_id"])
        kickoff = _to_utc(row["date"])

        # Fallback for rescheduled fixtures: same pairing, kickoff within 7 days.
        if actual is None and kickoff is not None:
            candidates = [
                record
                for record in by_pair.get((row["home_team"], row["away_team"]), [])
                if abs((record["date"] - kickoff).total_seconds())
                <= RESCHEDULE_WINDOW.total_seconds()
            ]
            if candidates:
                actual = min(
                    candidates,
                    key=lambda record: abs((record["date"] - kickoff).total_seconds()),
                )

        if actual is None:
            if kickoff is not None and now - kickoff > VOID_AFTER:
                log_df.at[idx, "status"] = "VOID"
                voided_count += 1
            continue

        actual_score = f"{actual['home_goals']}-{actual['away_goals']}"
        actual_res = actual["result"]

        prob_for_actual = {
            "H": row["pred_home_prob"],
            "D": row["pred_draw_prob"],
            "A": row["pred_away_prob"],
        }[actual_res]

        log_df.at[idx, "status"] = "GRADED"
        log_df.at[idx, "actual_home_goals"] = actual["home_goals"]
        log_df.at[idx, "actual_away_goals"] = actual["away_goals"]
        log_df.at[idx, "actual_result"] = actual_res
        log_df.at[idx, "outcome_hit"] = bool(row["pred_outcome"] == actual_res)
        log_df.at[idx, "scoreline_hit"] = bool(row["pred_scoreline"] == actual_score)
        log_df.at[idx, "match_log_loss"] = round(-float(np.log(max(prob_for_actual, 1e-6))), 4)

        actual_scorers = _load_actual_scorers(actual.get("source_match_id"))
        if actual_scorers:
            log_df.at[idx, "actual_scorers"] = "; ".join(actual_scorers)
            predicted = row.get("pred_top_scorer")
            if pd.notna(predicted):
                log_df.at[idx, "scorer_hit"] = bool(predicted in actual_scorers)

        graded_count += 1

    log_df.to_csv(LOG_PATH, index=False)
    print(
        f"Graded {graded_count} completed matches and voided {voided_count} stale rows "
        f"in {LOG_PATH}"
    )


if __name__ == "__main__":
    grade_completed_predictions()
    log_upcoming_matchweek(days_ahead=14)