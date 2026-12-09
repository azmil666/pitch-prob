"""Build player match and season statistics from cached match details.

Turns football-data.org match-detail JSON (lineups, substitutions, goal events)
into minutes/starts/goals tables. This replaces the top-100-scorers proxy used
by the earlier goalscorer model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import (
    MATCH_DETAILS_DIR,
    PLAYER_MATCH_STATS_PATH,
    PLAYER_SEASON_STATS_PATH,
    ensure_dirs,
)
from src.data.api_client import read_json
from src.team_names import normalize_team

MATCH_COLUMNS = [
    "source_match_id",
    "season",
    "date",
    "team",
    "player_id",
    "player_name",
    "started",
    "minutes",
    "goals",
    "penalties",
    "assists",
]

SEASON_COLUMNS = [
    "season",
    "team",
    "player_id",
    "player_name",
    "team_matches",
    "starts",
    "appearances",
    "minutes",
    "minutes_per_team_match",
    "starts_per_team_match",
    "goals",
    "open_play_goals",
    "penalties",
    "assists",
    "goals_per_90",
]


def _season_from_date(value) -> int | None:
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return None
    return int(timestamp.year if timestamp.month >= 7 else timestamp.year - 1)


def _empty_player(team: str, player_id: int, name: str, started: bool, minutes: float) -> dict:
    return {
        "player_id": player_id,
        "player_name": name,
        "team": team,
        "started": started,
        "minutes": minutes,
        "goals": 0,
        "penalties": 0,
        "assists": 0,
    }


def extract_match_players(match: dict) -> list[dict]:
    """Extract one row per player for a single match-detail payload."""
    players: dict[int, dict] = {}

    for side in ("homeTeam", "awayTeam"):
        team = match.get(side) or {}
        team_name = normalize_team(team.get("name", ""))
        for player in team.get("lineup") or []:
            players[player["id"]] = _empty_player(
                team_name, player["id"], player.get("name", ""), True, 90.0
            )
        for player in team.get("bench") or []:
            players.setdefault(
                player["id"],
                _empty_player(team_name, player["id"], player.get("name", ""), False, 0.0),
            )

    for substitution in match.get("substitutions") or []:
        minute = int(substitution.get("minute") or 90)
        team_name = normalize_team((substitution.get("team") or {}).get("name", ""))
        player_out = (substitution.get("playerOut") or {}).get("id")
        player_in = (substitution.get("playerIn") or {}).get("id")

        if player_out in players:
            players[player_out]["minutes"] = float(min(minute, 90))
        if player_in is not None:
            if player_in not in players:
                player_name = (substitution.get("playerIn") or {}).get("name", "")
                players[player_in] = _empty_player(team_name, player_in, player_name, False, 0.0)
            players[player_in]["minutes"] = float(max(0, 90 - minute))

    for goal in match.get("goals") or []:
        goal_type = goal.get("type")
        scorer = goal.get("scorer") or {}
        player_id = scorer.get("id")
        if player_id is None:
            continue
        team_name = normalize_team((goal.get("team") or {}).get("name", ""))
        if player_id not in players:
            players[player_id] = _empty_player(
                team_name, player_id, scorer.get("name", ""), False, 0.0
            )

        # Own goals are recorded against the scorer but must not count for them.
        if goal_type != "OWN":
            players[player_id]["goals"] += 1
            if goal_type == "PENALTY":
                players[player_id]["penalties"] += 1

            assist = goal.get("assist") or {}
            assist_id = assist.get("id")
            if assist_id is not None:
                if assist_id not in players:
                    players[assist_id] = _empty_player(
                        team_name, assist_id, assist.get("name", ""), False, 0.0
                    )
                players[assist_id]["assists"] += 1

    season = _season_from_date(match.get("utcDate"))
    rows = []
    for player in players.values():
        rows.append(
            {
                "source_match_id": match.get("id"),
                "season": season,
                "date": match.get("utcDate"),
                "team": player["team"],
                "player_id": player["player_id"],
                "player_name": player["player_name"],
                "started": player["started"],
                "minutes": round(player["minutes"], 1),
                "goals": player["goals"],
                "penalties": player["penalties"],
                "assists": player["assists"],
            }
        )
    return rows


def aggregate_season_stats(match_stats: pd.DataFrame) -> pd.DataFrame:
    if match_stats.empty:
        return pd.DataFrame(columns=SEASON_COLUMNS)

    team_matches = (
        match_stats.groupby(["season", "team"])["source_match_id"]
        .nunique()
        .rename("team_matches")
        .reset_index()
    )

    season_stats = match_stats.groupby(
        ["season", "team", "player_id", "player_name"], as_index=False
    ).agg(
        starts=("started", "sum"),
        appearances=("minutes", lambda values: int((values > 0).sum())),
        minutes=("minutes", "sum"),
        goals=("goals", "sum"),
        penalties=("penalties", "sum"),
        assists=("assists", "sum"),
    )

    season_stats["open_play_goals"] = (
        season_stats["goals"] - season_stats["penalties"]
    ).clip(lower=0)
    season_stats = season_stats.merge(team_matches, on=["season", "team"], how="left")
    season_stats["team_matches"] = season_stats["team_matches"].fillna(0).astype(int)

    with np.errstate(divide="ignore", invalid="ignore"):
        season_stats["goals_per_90"] = np.where(
            season_stats["minutes"] > 0,
            season_stats["goals"] * 90.0 / season_stats["minutes"],
            0.0,
        )
        season_stats["starts_per_team_match"] = np.where(
            season_stats["team_matches"] > 0,
            season_stats["starts"] / season_stats["team_matches"],
            0.0,
        )
        season_stats["minutes_per_team_match"] = np.where(
            season_stats["team_matches"] > 0,
            season_stats["minutes"] / season_stats["team_matches"],
            0.0,
        )

    season_stats["starts_per_team_match"] = season_stats["starts_per_team_match"].clip(0, 1)
    return season_stats[SEASON_COLUMNS].sort_values(
        ["season", "goals", "minutes"], ascending=[False, False, False]
    )


def build_player_stats(season: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse all cached match details and write match/season player tables."""
    ensure_dirs()
    rows: list[dict] = []
    for path in sorted(MATCH_DETAILS_DIR.glob("*.json")):
        match = read_json(path)
        if season is not None and _season_from_date(match.get("utcDate")) != season:
            continue
        rows.extend(extract_match_players(match))

    match_stats = pd.DataFrame(rows, columns=MATCH_COLUMNS)
    season_stats = aggregate_season_stats(match_stats)

    match_stats.to_csv(PLAYER_MATCH_STATS_PATH, index=False)
    season_stats.to_csv(PLAYER_SEASON_STATS_PATH, index=False)

    print(
        f"Player stats: {len(match_stats)} player-match rows, "
        f"{len(season_stats)} player-season rows -> {PLAYER_SEASON_STATS_PATH}"
    )
    return match_stats, season_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=None, help="Filter by season start year")
    args = parser.parse_args()
    build_player_stats(season=args.season)


if __name__ == "__main__":
    main()
