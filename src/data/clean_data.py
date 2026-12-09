import json
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import PROCESSED_DIR, RAW_DIR, ensure_dirs
from src.team_names import normalize_team

ensure_dirs()


def parse_api_football(seasons=(2022, 2023, 2024)) -> pd.DataFrame:
    rows = []
    for season in seasons:
        path = RAW_DIR / f"pl_fixtures_apifb_{season}.json"
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)

        for item in data.get("response", []):
            fixture = item["fixture"]
            teams = item["teams"]
            goals = item["goals"]
            status = fixture["status"]["short"]

            rows.append({
                "source": "api_football",
                "source_match_id": fixture["id"],
                "season": season,
                "date": pd.to_datetime(fixture["date"]).tz_convert("UTC"),
                "matchday": item["league"].get("round"),
                "status": "FINISHED" if status in ("FT", "AET", "PEN") else status,
                "home_team": normalize_team(teams["home"]["name"]),
                "away_team": normalize_team(teams["away"]["name"]),
                "home_goals": goals["home"],
                "away_goals": goals["away"],
                "odds_home": pd.NA,
                "odds_draw": pd.NA,
                "odds_away": pd.NA,
            })
    return pd.DataFrame(rows)


def parse_football_data(seasons=(2025, 2026)) -> pd.DataFrame:
    """Use 2025 and 2026 from football-data.org (2024 is already covered by API-Football)."""
    rows = []
    for season in seasons:
        path = RAW_DIR / f"pl_matches_fd_{season}.json"
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)

        for m in data.get("matches", []):
            ft = m["score"]["fullTime"]
            odds = m.get("odds") or {}
            rows.append({
                "source": "football_data",
                "source_match_id": m["id"],
                "season": season,
                "date": pd.to_datetime(m["utcDate"]).tz_convert("UTC"),
                "matchday": f"Regular Season - {m.get('matchday')}",
                "status": m["status"],  # FINISHED, TIMED, SCHEDULED, etc.
                "home_team": normalize_team(m["homeTeam"]["name"]),
                "away_team": normalize_team(m["awayTeam"]["name"]),
                "home_goals": ft["home"],
                "away_goals": ft["away"],
                "odds_home": odds.get("homeWin"),
                "odds_draw": odds.get("draw"),
                "odds_away": odds.get("awayWin"),
            })
    return pd.DataFrame(rows)


def build_clean_dataset():
    df_apifb = parse_api_football(seasons=(2022, 2023, 2024))
    df_fd = parse_football_data(seasons=(2025, 2026))

    df = pd.concat([df_apifb, df_fd], ignore_index=True)

    # One row per source fixture; fall back to date/teams when an id is missing.
    before = len(df)
    df = df.drop_duplicates(subset=["source", "source_match_id", "date", "home_team", "away_team"])
    df = df.drop_duplicates(subset=["date", "home_team", "away_team"], keep="last")
    if len(df) != before:
        print(f"[dedupe] Removed {before - len(df)} duplicate fixture rows")

    df = df.sort_values("date").reset_index(drop=True)

    # Add match outcome label (H = Home win, D = Draw, A = Away win) for finished matches
    def get_result(row):
        if row["status"] != "FINISHED" or pd.isna(row["home_goals"]):
            return pd.NA
        if row["home_goals"] > row["away_goals"]:
            return "H"
        elif row["home_goals"] < row["away_goals"]:
            return "A"
        return "D"

    df["result"] = df.apply(get_result, axis=1)

    # Separate completed historical matches from upcoming fixtures
    finished_df = df[df["status"] == "FINISHED"].copy()
    upcoming_df = df[df["status"] != "FINISHED"].copy()

    finished_df.to_csv(PROCESSED_DIR / "matches_finished.csv", index=False)
    upcoming_df.to_csv(PROCESSED_DIR / "matches_upcoming.csv", index=False)

    print("=== Dataset Summary ===")
    print(f"Total finished matches : {len(finished_df)}")
    print(f"Total upcoming fixtures: {len(upcoming_df)}")
    print(f"Unique teams ({finished_df['home_team'].nunique()}): {sorted(finished_df['home_team'].unique())}")
    print("\nMatches per season (Finished):")
    print(finished_df["season"].value_counts().sort_index())


if __name__ == "__main__":
    build_clean_dataset()