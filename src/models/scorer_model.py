import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import FINISHED_MATCHES_PATH, PLAYERS_PATH, RAW_DIR, ensure_dirs
from src.team_names import normalize_team

ensure_dirs()

# Prior expected goals per 90 minutes by position when sample size is small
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


class GoalScorerModel:
    def __init__(self, prior_matches: float = 6.0):
        """
        prior_matches: Pseudo-count weight for empirical Bayes smoothing toward position prior.
        """
        self.prior_matches = prior_matches
        self.players_df = pd.DataFrame()

    def build_player_table(self) -> pd.DataFrame:
        with open(RAW_DIR / "pl_teams_squads_2026.json") as f:
            teams_data = json.load(f)
        with open(RAW_DIR / "pl_scorers_2026.json") as f:
            scorers_data = json.load(f)

        # Count how many 2026 matches each team has completed so far
        finished_df = pd.read_csv(FINISHED_MATCHES_PATH)
        df_2026 = finished_df[finished_df["season"] == 2026]
        team_matches = {}
        for team in set(df_2026["home_team"]).union(set(df_2026["away_team"])):
            played = ((df_2026["home_team"] == team) | (df_2026["away_team"] == team)).sum()
            team_matches[team] = max(int(played), 1)

        # Map player_id -> 2026/27 scorer stats
        scorer_lookup = {}
        for item in scorers_data.get("scorers", []):
            p = item["player"]
            scorer_lookup[p["id"]] = {
                "goals": item.get("goals") or 0,
                "assists": item.get("assists") or 0,
                "penalties": item.get("penalties") or 0,
                "played_matches": item.get("playedMatches") or 0,
            }

        rows = []
        for team_obj in teams_data.get("teams", []):
            team_name = normalize_team(team_obj["name"])
            matches_played_team = team_matches.get(team_name, 10)

            for member in team_obj.get("squad", []):
                pid = member["id"]
                pos = member.get("position") or "Midfield"
                stats = scorer_lookup.get(pid, {})

                goals = stats.get("goals", 0)
                assists = stats.get("assists", 0)
                penalties = stats.get("penalties", 0)
                appearances = stats.get("played_matches", 0)

                # Estimate starting/playing likelihood from appearances vs team matches
                if appearances > 0:
                    start_prob = min(0.95, max(0.35, appearances / matches_played_team))
                    eff_matches = appearances
                else:
                    # Conservative rotation weight for players without recorded goals yet
                    start_prob = 0.03 if pos == "Goalkeeper" else 0.15
                    eff_matches = matches_played_team * start_prob

                prior_rate = POSITION_PRIOR_G90.get(pos, 0.14)
                # Penalty goals are already included in `goals`; do not add a
                # second flat bonus for being a penalty taker.
                smoothed_rate = (goals + self.prior_matches * prior_rate) / (
                    eff_matches + self.prior_matches
                )

                rows.append({
                    "player_id": pid,
                    "player_name": member["name"],
                    "team": team_name,
                    "position": pos,
                    "goals": goals,
                    "open_play_goals": max(goals - penalties, 0),
                    "assists": assists,
                    "penalties": penalties,
                    "appearances": appearances,
                    "start_prob": round(start_prob, 3),
                    "base_goal_rate": round(smoothed_rate, 4),
                })

        self.players_df = pd.DataFrame(rows)
        self.players_df.to_csv(PLAYERS_PATH, index=False)
        return self.players_df

    def predict_match_scorers(
        self,
        home_team: str,
        away_team: str,
        xg_home: float,
        xg_away: float,
        home_starters: list[str] | None = None,
        away_starters: list[str] | None = None,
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
            (home_team, xg_home, home_starters, home_out),
            (away_team, xg_away, away_starters, away_out),
        ]

        results = []
        for team, team_xg, starters, ruled_out in team_inputs:
            squad = self.players_df[self.players_df["team"] == team].copy()
            if squad.empty:
                continue

            # Exclude injured/suspended players for this team only
            injured = set(ruled_out or [])
            squad = squad[~squad["player_name"].isin(injured)]

            # Apply lineup overrides only when this team's XI is known
            confirmed = set(starters or [])
            if confirmed:
                squad["adj_start_prob"] = np.where(
                    squad["player_name"].isin(confirmed),
                    0.95,
                    squad["start_prob"] * 0.25,
                )
            else:
                squad["adj_start_prob"] = squad["start_prob"]

            # Expected goal share weighted by base rate * expected minutes factor
            squad["raw_weight"] = squad["base_goal_rate"] * squad["adj_start_prob"]
            total_weight = squad["raw_weight"].sum()

            if total_weight > 0:
                squad["expected_goals"] = team_xg * (squad["raw_weight"] / total_weight)
            else:
                squad["expected_goals"] = 0.0

            # Poisson P(Goals >= 1) = 1 - exp(-lambda_p)
            squad["anytime_scorer_prob"] = 1.0 - np.exp(-squad["expected_goals"])
            results.append(squad)

        combined = pd.concat(results, ignore_index=True)
        combined = combined.sort_values("anytime_scorer_prob", ascending=False).head(top_n)
        return combined[
            [
                "player_name",
                "team",
                "position",
                "goals",
                "adj_start_prob",
                "expected_goals",
                "anytime_scorer_prob",
            ]
        ].reset_index(drop=True)


if __name__ == "__main__":
    table = GoalScorerModel().build_player_table()
    print(f"Built player table: {len(table)} players -> data/processed/players_2026.csv")