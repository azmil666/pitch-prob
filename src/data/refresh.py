import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import FINISHED_MATCHES_PATH, MODEL_PATH, RAW_DIR
from src.data.api_client import RateLimiter, build_session, get_json, write_json_atomic
from src.data.build_player_stats import build_player_stats
from src.data.clean_data import build_clean_dataset
from src.data.fetch_match_details import fetch_pending_match_details
from src.models.score_model import DixonColesModel
from src.models.scorer_model import GoalScorerModel
from src.predictions.tracker import grade_completed_predictions, log_upcoming_matchweek

load_dotenv()

FOOTBALL_DATA_KEY = os.getenv("FOOTBALL_DATA_ORG_KEY")


def get_current_pl_season() -> int:
    """European seasons start in August (Nov 2026 -> 2026; Mar 2027 -> 2026)."""
    now = datetime.now(UTC)
    return now.year if now.month >= 7 else now.year - 1


def refresh_matchweek_data(
    fetch_details: bool = True,
    details_limit: int | None = None,
) -> None:
    if not FOOTBALL_DATA_KEY:
        raise RuntimeError("FOOTBALL_DATA_ORG_KEY not found in .env")

    season = get_current_pl_season()
    headers = {"X-Auth-Token": FOOTBALL_DATA_KEY}
    session = build_session()
    limiter = RateLimiter(6.0)
    print(f"=== Refreshing Premier League Season {season}/{season + 1} ===")

    # 1. Refresh current season matches (completed + upcoming)
    limiter.wait()
    matches = get_json(
        session,
        "https://api.football-data.org/v4/competitions/PL/matches",
        headers=headers,
        params={"season": season},
    )
    write_json_atomic(RAW_DIR / f"pl_matches_fd_{season}.json", matches)
    print(f"[1/6] Updated pl_matches_fd_{season}.json")

    # 2. Refresh current season top scorers (fallback/player names)
    limiter.wait()
    scorers = get_json(
        session,
        "https://api.football-data.org/v4/competitions/PL/scorers",
        headers=headers,
        params={"season": season, "limit": 100},
    )
    write_json_atomic(RAW_DIR / f"pl_scorers_{season}.json", scorers)
    print(f"[2/6] Updated pl_scorers_{season}.json")

    # 3. Rebuild clean finished/upcoming match CSVs
    print("[3/6] Rebuilding clean match tables...")
    build_clean_dataset()

    # 4. Incrementally fetch match details, then rebuild player stat tables
    if fetch_details:
        print("[4/6] Fetching match details and rebuilding player stats...")
        fetch_pending_match_details(season=season, limit=details_limit)
        build_player_stats()
    else:
        print("[4/6] Skipped match-detail refresh (fetch_details=False).")

    # 5. Retrain Dixon-Coles & rebuild player projections
    print("[5/6] Retraining Dixon-Coles & updating player projections...")
    finished_df = pd.read_csv(FINISHED_MATCHES_PATH)
    dc_model = DixonColesModel(xi=0.0018, reg_strength=1.5).fit(finished_df)
    dc_model.save(MODEL_PATH)

    scorer_model = GoalScorerModel()
    scorer_model.build_player_table()

    # 6. Grade completed predictions & lock next matchweek forecasts
    print("[6/6] Grading completed predictions & locking next matchweek forecasts...")
    grade_completed_predictions()
    log_upcoming_matchweek(days_ahead=14)

    print("\nRefresh complete! All models and datasets are up to date.")


if __name__ == "__main__":
    refresh_matchweek_data()
