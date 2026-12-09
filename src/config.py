"""Single source of truth for project paths and runtime directories."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
MATCH_DETAILS_DIR = RAW_DIR / "match_details"

SAVED_MODELS_DIR = ROOT_DIR / "saved_models"
MODEL_PATH = SAVED_MODELS_DIR / "dixon_coles.joblib"

FINISHED_MATCHES_PATH = PROCESSED_DIR / "matches_finished.csv"
UPCOMING_MATCHES_PATH = PROCESSED_DIR / "matches_upcoming.csv"
PLAYERS_PATH = PROCESSED_DIR / "players_2026.csv"
PLAYER_MATCH_STATS_PATH = PROCESSED_DIR / "player_match_stats.csv"
PLAYER_SEASON_STATS_PATH = PROCESSED_DIR / "player_season_stats.csv"
PREDICTION_LOG_PATH = PROCESSED_DIR / "prediction_log.csv"

APP_DIR = ROOT_DIR / "app"


def ensure_dirs() -> None:
    """Create runtime directories that are git-ignored."""
    for directory in (
        RAW_DIR,
        PROCESSED_DIR,
        FEATURES_DIR,
        MATCH_DETAILS_DIR,
        SAVED_MODELS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
