"""Goalscorer allocation model.

The scorer engine converts a team's expected goals into per-player scoring
probabilities. It prefers match-detail derived statistics (starts, minutes,
open-play goals) and falls back to the season top-scorer feed only when the
match-detail cache has not been built yet.

Rates are expressed per 90 minutes. Position priors and the strength of the
empirical-Bayes shrinkage are estimated from the available player seasons, with
the hard-coded table used only when there is not enough data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import (
    FINISHED_MATCHES_PATH,
    PLAYER_MATCH_STATS_PATH,
    PLAYERS_PATH,
    RAW_DIR,
    ensure_dirs,
)
from src.team_names import normalize_team

ensure_dirs()

# Fallback prior expected goals per 90 by position when there is not enough data.
POSITION_PRIOR_G90 = {
    "Centre-Forward": 0.42,
    "Left Winger": 0.30,
    "Right Winger": 0.30,
    "Offence": 0.32,
    "Attacking Midfield": 0.24,
    "Central Midfield": 0.12,
    "Left Midfield": 0.16,
    "Right Midfield": 0.16,
    "Defensive Midfield": 0.07,
    "Midfield": 0.14,
    "Left-Back": 0.06,
    "Right-Back": 0.06,
    "Centre-Back": 0.05,
    "Defence": 0.05,
    "Goalkeeper": 0.001,
}

DEFAULT_PRIOR_RATE = 0.14
DEFAULT_PRIOR_90S = 6.0
MIN_PLAYERS_FOR_EB = 8
RECENCY_HALF_LIFE_DAYS = 180.0
STARTER_MINUTES = 85.0
BENCH_MINUTES = 20.0

PLAYER_COLUMNS = [
    "player_id",
    "player_name",
    "team",
    "position",
    "goals",
    "open_play_goals",
    "assists",
    "penalties",
    "appearances",
    "starts",
    "team_matches",
    "minutes",
    "start_prob",
    "bench_prob",
    "expected_minutes",
    "base_goal_rate",
    "open_play_rate",
    "penalty_share",
    "team_penalty_rate",
    "data_source",
]


def _load_positions() -> dict[int, str]:
    """Map football-data player id to squad position from the cached roster."""
    path = RAW_DIR / "pl_teams_squads_2026.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    positions = {}
    for team in payload.get("teams", []):
        for member in team.get("squad", []):
            positions[member["id"]] = member.get("position") or "Midfield"
    return positions


def _position_prior(position: str) -> float:
    return POSITION_PRIOR_G90.get(position, DEFAULT_PRIOR_RATE)


def _estimate_eb_priors(
    player_table: pd.DataFrame, prior_goals_col: str, minutes_col: str
) -> tuple[dict[str, float], float]:
    """Estimate per-position prior rates and a pooled pseudo-exposure.

    Uses a gamma-Poisson method-of-moments estimate. ``beta`` is the prior
    pseudo-exposure in units of 90 minutes, so a posterior rate is
    ``(goals + mean * beta) / (exposure + beta)``.
    """
    priors = dict(POSITION_PRIOR_G90)
    usable = player_table[player_table[minutes_col] >= 180].copy()
    if usable.empty:
        return priors, DEFAULT_PRIOR_90S

    usable["exposure"] = usable[minutes_col] / 90.0
    usable["rate"] = usable[prior_goals_col] / usable["exposure"]

    # Pooled shrinkage strength across positions reduces estimation noise.
    pooled_mean = usable[prior_goals_col].sum() / usable["exposure"].sum()
    observed_var = float(usable["rate"].var(ddof=1))
    sampling_var = float((usable[prior_goals_col] / usable["exposure"]).mean())
    between_var = max(observed_var - sampling_var, pooled_mean * 0.02)
    beta = float(np.clip(pooled_mean / between_var, 1.0, 60.0))

    for position, group in usable.groupby(usable["position"]):
        if len(group) < MIN_PLAYERS_FOR_EB:
            continue
        goals = float(group[prior_goals_col].sum())
        exposure = float(group["exposure"].sum())
        if exposure > 0:
            priors[position] = goals / exposure

    return priors, beta


def _empty_player_table() -> pd.DataFrame:
    return pd.DataFrame(columns=PLAYER_COLUMNS)


class GoalScorerModel:
    def __init__(
        self,
        prior_matches: float = DEFAULT_PRIOR_90S,
        recency_half_life_days: float = RECENCY_HALF_LIFE_DAYS,
    ):
        """``prior_matches`` is the fallback prior pseudo-exposure in 90s."""
        self.prior_matches = prior_matches
        self.recency_half_life_days = recency_half_life_days
        self.players_df = pd.DataFrame()
        self.position_priors_: dict[str, float] = dict(POSITION_PRIOR_G90)
        self.prior_exposure_: float = prior_matches
        self.data_source_ = "unbuilt"

    # ------------------------------------------------------------------
    # Data construction
    # ------------------------------------------------------------------
    def build_player_table(self) -> pd.DataFrame:
        """Build per-player rates and minutes from the best available source."""
        if PLAYER_MATCH_STATS_PATH.exists():
            table = self.build_from_match_stats(pd.read_csv(PLAYER_MATCH_STATS_PATH))
            if not table.empty:
                self.data_source_ = "match_details"
                self.players_df = table
                self.players_df.to_csv(PLAYERS_PATH, index=False)
                return self.players_df

        print(
            "WARNING: match-detail player stats not found or empty; falling back to "
            "the top-100 scorer feed. Run `python -m src.data.fetch_match_details` "
            "and `python -m src.data.build_player_stats` to unlock minutes-based rates."
        )
        table = self.build_from_season_scorers()
        self.data_source_ = "season_scorers_fallback"
        self.players_df = table
        self.players_df.to_csv(PLAYERS_PATH, index=False)
        return self.players_df

    def build_from_match_stats(self, match_stats: pd.DataFrame) -> pd.DataFrame:
        """Aggregate player-match rows into recency-weighted season rates."""
        required = {
            "source_match_id",
            "date",
            "team",
            "player_id",
            "player_name",
            "started",
            "minutes",
            "goals",
            "penalties",
        }
        if match_stats.empty or not required.issubset(match_stats.columns):
            return _empty_player_table()

        df = match_stats.copy()
        df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
        df = df.dropna(subset=["date", "team", "player_id"])
        if df.empty:
            return _empty_player_table()

        df["team"] = df["team"].map(normalize_team)
        reference_date = df["date"].max()
        age_days = (reference_date - df["date"]).dt.total_seconds() / 86400.0
        df["weight"] = 0.5 ** (age_days.clip(lower=0) / self.recency_half_life_days)

        per_match = df.drop_duplicates(subset=["team", "source_match_id"])
        team_match_weights = per_match.groupby("team")["weight"].sum().rename(
            "team_match_weight"
        )
        team_match_counts = per_match.groupby("team")["source_match_id"].nunique().rename(
            "team_match_count"
        )

        df["started_w"] = df["weight"] * df["started"].astype(float)
        df["appeared_w"] = df["weight"] * (df["minutes"] > 0).astype(float)
        df["minutes_w"] = df["weight"] * df["minutes"].astype(float)
        df["goals_w"] = df["weight"] * df["goals"].astype(float)
        df["penalties_w"] = df["weight"] * df["penalties"].astype(float)
        df["open_goals_w"] = df["goals_w"] - df["penalties_w"]

        grouped = (
            df.groupby(["team", "player_id", "player_name"], as_index=False)
            .agg(
                starts_w=("started_w", "sum"),
                appeared_w=("appeared_w", "sum"),
                minutes_w=("minutes_w", "sum"),
                goals_w=("goals_w", "sum"),
                penalties_w=("penalties_w", "sum"),
                open_goals_w=("open_goals_w", "sum"),
                goals=("goals", "sum"),
                penalties=("penalties", "sum"),
                assists=("assists", "sum"),
                starts=("started", "sum"),
                minutes=("minutes", "sum"),
                appearances=("minutes", lambda values: int((values > 0).sum())),
            )
            .merge(team_match_weights, on="team", how="left")
            .merge(team_match_counts, on="team", how="left")
        )

        grouped["team_match_weight"] = grouped["team_match_weight"].replace(0, np.nan)
        grouped["start_prob"] = (
            grouped["starts_w"] / grouped["team_match_weight"]
        ).fillna(0.0).clip(0.0, 1.0)
        p_appear = (grouped["appeared_w"] / grouped["team_match_weight"]).fillna(0.0)
        grouped["bench_prob"] = (p_appear - grouped["start_prob"]).clip(lower=0.0)
        grouped["expected_minutes"] = (
            grouped["start_prob"] * STARTER_MINUTES
            + grouped["bench_prob"] * BENCH_MINUTES
        ).clip(0.0, 90.0)

        # Raw per-90 rates, then empirical-Bayes smoothing toward position priors.
        grouped["exposure"] = grouped["minutes_w"] / 90.0
        grouped["raw_rate"] = np.where(
            grouped["exposure"] > 0,
            grouped["goals_w"] / grouped["exposure"],
            0.0,
        )
        grouped["raw_open_rate"] = np.where(
            grouped["exposure"] > 0,
            grouped["open_goals_w"] / grouped["exposure"],
            0.0,
        )

        positions = _load_positions()
        grouped["position"] = grouped["player_id"].map(positions).fillna("Midfield")

        self.position_priors_, self.prior_exposure_ = _estimate_eb_priors(
            grouped.assign(position=grouped["position"]), "goals_w", "minutes_w"
        )
        if self.prior_exposure_ <= 0:
            self.prior_exposure_ = self.prior_matches

        grouped["prior_rate"] = grouped["position"].map(self.position_priors_)
        grouped["base_goal_rate"] = (
            grouped["goals_w"] + grouped["prior_rate"] * self.prior_exposure_
        ) / (grouped["exposure"] + self.prior_exposure_)

        open_priors = {
            position: rate
            * (
                1.0
                - min(
                    0.18,
                    grouped.loc[
                        grouped["position"] == position, "penalties_w"
                    ].sum()
                    / max(grouped.loc[grouped["position"] == position, "goals_w"].sum(), 1e-9),
                )
            )
            for position, rate in self.position_priors_.items()
        }
        grouped["open_prior_rate"] = grouped["position"].map(open_priors).fillna(
            DEFAULT_PRIOR_RATE
        )
        grouped["open_play_rate"] = (
            grouped["open_goals_w"]
            + grouped["open_prior_rate"] * self.prior_exposure_
        ) / (grouped["exposure"] + self.prior_exposure_)

        team_penalties = grouped.groupby("team")["penalties_w"].transform("sum")
        team_pen_rate = np.where(
            grouped["team_match_weight"] > 0,
            team_penalties / grouped["team_match_weight"],
            0.0,
        )
        league_pen_rate = float(
            grouped["penalties_w"].sum() / max(grouped["team_match_weight"].sum(), 1e-9)
        )
        # Shrink each team's penalty rate toward the league rate.
        grouped["team_penalty_rate"] = (
            team_pen_rate * grouped["team_match_weight"] + league_pen_rate * 4.0
        ) / (grouped["team_match_weight"] + 4.0)

        grouped["penalty_share"] = grouped["penalties_w"]
        grouped["team_matches"] = grouped["team_match_count"].fillna(0).astype(int)

        grouped["open_play_goals"] = (grouped["goals"] - grouped["penalties"]).clip(lower=0)
        grouped["data_source"] = "match_details"

        table = grouped.copy()
        table = table.sort_values(["team", "base_goal_rate"], ascending=[True, False])
        return table[PLAYER_COLUMNS].reset_index(drop=True)

    def build_from_season_scorers(self) -> pd.DataFrame:
        """Legacy fallback built from the top-100 scorer feed."""
        teams_path = RAW_DIR / "pl_teams_squads_2026.json"
        scorers_path = RAW_DIR / "pl_scorers_2026.json"
        if not teams_path.exists() or not scorers_path.exists():
            return _empty_player_table()

        teams_data = json.loads(teams_path.read_text(encoding="utf-8"))
        scorers_data = json.loads(scorers_path.read_text(encoding="utf-8"))

        finished_df = pd.read_csv(FINISHED_MATCHES_PATH)
        df_2026 = finished_df[finished_df["season"] == finished_df["season"].max()]
        team_matches = {}
        for team in set(df_2026["home_team"]).union(set(df_2026["away_team"])):
            played = ((df_2026["home_team"] == team) | (df_2026["away_team"] == team)).sum()
            team_matches[team] = max(int(played), 1)

        scorer_lookup = {}
        for item in scorers_data.get("scorers", []):
            player = item["player"]
            scorer_lookup[player["id"]] = {
                "goals": item.get("goals") or 0,
                "assists": item.get("assists") or 0,
                "penalties": item.get("penalties") or 0,
                "played_matches": item.get("playedMatches") or 0,
            }

        league_pen_rate = (
            sum(stats["penalties"] for stats in scorer_lookup.values())
            / max(sum(team_matches.values()), 1)
        )

        rows = []
        for team_obj in teams_data.get("teams", []):
            team_name = normalize_team(team_obj["name"])
            matches_played = team_matches.get(team_name, 10)
            for member in team_obj.get("squad", []):
                pid = member["id"]
                position = member.get("position") or "Midfield"
                stats = scorer_lookup.get(pid, {})
                goals = stats.get("goals", 0)
                penalties = stats.get("penalties", 0)
                appearances = stats.get("played_matches", 0)

                if appearances > 0:
                    start_prob = min(0.95, max(0.35, appearances / matches_played))
                    eff_matches = appearances
                else:
                    start_prob = 0.03 if position == "Goalkeeper" else 0.15
                    eff_matches = matches_played * start_prob

                prior_rate = _position_prior(position)
                smoothed_rate = (goals + self.prior_matches * prior_rate) / (
                    eff_matches + self.prior_matches
                )
                open_rate = (max(goals - penalties, 0) + self.prior_matches * prior_rate) / (
                    eff_matches + self.prior_matches
                )

                rows.append(
                    {
                        "player_id": pid,
                        "player_name": member["name"],
                        "team": team_name,
                        "position": position,
                        "goals": goals,
                        "open_play_goals": max(goals - penalties, 0),
                        "assists": stats.get("assists", 0),
                        "penalties": penalties,
                        "appearances": appearances,
                        "starts": np.nan,
                        "team_matches": matches_played,
                        "minutes": np.nan,
                        "start_prob": round(start_prob, 3),
                        "bench_prob": 0.0,
                        "expected_minutes": round(start_prob * STARTER_MINUTES, 1),
                        "base_goal_rate": round(smoothed_rate, 4),
                        "open_play_rate": round(open_rate, 4),
                        "penalty_share": float(penalties),
                        "team_penalty_rate": round(league_pen_rate, 4),
                        "data_source": "season_scorers_fallback",
                    }
                )

        return pd.DataFrame(rows, columns=PLAYER_COLUMNS)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def _ensure_schema(self, squad: pd.DataFrame) -> pd.DataFrame:
        """Fill optional columns so older cached player tables still work."""
        squad = squad.copy()
        if "start_prob" not in squad.columns:
            squad["start_prob"] = 0.1
        if "expected_minutes" not in squad.columns:
            squad["expected_minutes"] = squad["start_prob"] * STARTER_MINUTES
        if "open_play_rate" not in squad.columns:
            squad["open_play_rate"] = squad.get("base_goal_rate", 0.1)
        if "penalty_share" not in squad.columns:
            squad["penalty_share"] = 0.0
        if "team_penalty_rate" not in squad.columns:
            squad["team_penalty_rate"] = 0.0
        if "bench_prob" not in squad.columns:
            squad["bench_prob"] = 0.0
        return squad

    @staticmethod
    def _apply_lineup(
        squad: pd.DataFrame,
        starters: list[str] | None,
        bench: list[str] | None,
        ruled_out: list[str] | None,
    ) -> pd.DataFrame:
        if ruled_out:
            squad = squad[~squad["player_name"].isin(set(ruled_out))]
        starter_set = set(starters or [])
        bench_set = set(bench or [])

        if starter_set:
            squad["start_prob"] = np.where(
                squad["player_name"].isin(starter_set), 0.99, squad["start_prob"].clip(upper=0.1)
            )
            squad["expected_minutes"] = np.where(
                squad["player_name"].isin(starter_set),
                STARTER_MINUTES,
                squad["expected_minutes"].clip(upper=15.0),
            )
        if bench_set:
            squad["expected_minutes"] = np.where(
                squad["player_name"].isin(bench_set),
                BENCH_MINUTES,
                squad["expected_minutes"],
            )
        return squad

    def _allocate_team(self, squad: pd.DataFrame, team_xg: float) -> pd.DataFrame:
        open_weight = squad["open_play_rate"] * squad["expected_minutes"] / 90.0
        open_weight = open_weight.clip(lower=0.0)

        # Treat penalties separately so one penalty taker does not absorb a
        # disproportionate share of open-play expected goals.
        team_pen_rate = float(squad["team_penalty_rate"].iloc[0]) if len(squad) else 0.0
        penalty_xg = float(np.clip(team_pen_rate, 0.0, 0.5 * team_xg))
        open_xg = max(team_xg - penalty_xg, 0.0)

        open_total = float(open_weight.sum())
        if open_total > 0:
            squad["open_play_goals"] = open_xg * open_weight / open_total
        else:
            squad["open_play_goals"] = 0.0

        penalty_weight = squad["penalty_share"].clip(lower=0.0)
        penalty_total = float(penalty_weight.sum())
        if penalty_total > 0:
            squad["penalty_goals"] = penalty_xg * penalty_weight / penalty_total
        elif open_total > 0:
            squad["penalty_goals"] = penalty_xg * open_weight / open_total
        else:
            squad["penalty_goals"] = 0.0

        squad["expected_goals"] = squad["open_play_goals"] + squad["penalty_goals"]
        squad["anytime_scorer_prob"] = 1.0 - np.exp(-squad["expected_goals"])
        return squad

    def predict_match_scorers(
        self,
        home_team: str,
        away_team: str,
        xg_home: float,
        xg_away: float,
        home_starters: list[str] | None = None,
        away_starters: list[str] | None = None,
        home_bench: list[str] | None = None,
        away_bench: list[str] | None = None,
        home_out: list[str] | None = None,
        away_out: list[str] | None = None,
        top_n: int = 8,
    ) -> pd.DataFrame:
        """Allocate each team's xG across its own squad.

        Lineup information is scoped per team so confirming one team's XI never
        alters the other team's probabilities.
        """
        if self.players_df.empty:
            self.build_player_table()

        team_inputs = [
            (home_team, xg_home, home_starters, home_bench, home_out),
            (away_team, xg_away, away_starters, away_bench, away_out),
        ]

        results = []
        for team, team_xg, starters, bench, ruled_out in team_inputs:
            squad = self.players_df[self.players_df["team"] == team]
            if squad.empty:
                continue

            squad = self._ensure_schema(squad)
            squad = self._apply_lineup(squad, starters, bench, ruled_out)
            squad = self._allocate_team(squad, team_xg)
            results.append(squad)

        if not results:
            return pd.DataFrame(
                columns=[
                    "player_name",
                    "team",
                    "position",
                    "goals",
                    "expected_minutes",
                    "start_prob",
                    "expected_goals",
                    "anytime_scorer_prob",
                ]
            )

        combined = pd.concat(results, ignore_index=True)
        combined = combined.sort_values("anytime_scorer_prob", ascending=False).head(top_n)
        return combined[
            [
                "player_name",
                "team",
                "position",
                "goals",
                "expected_minutes",
                "start_prob",
                "expected_goals",
                "anytime_scorer_prob",
            ]
        ].reset_index(drop=True)


if __name__ == "__main__":
    table = GoalScorerModel().build_player_table()
    print(f"Built player table: {len(table)} players -> {PLAYERS_PATH}")
