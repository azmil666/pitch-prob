"""Cached data access for the Streamlit app.

All file loading happens inside cached functions so importing a view module has
no side effects, and missing artifacts produce a status object instead of an
uncaught exception.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import (
    FINISHED_MATCHES_PATH,
    MODEL_PATH,
    PLAYERS_PATH,
    PREDICTION_LOG_PATH,
    RAW_DIR,
    UPCOMING_MATCHES_PATH,
)
from src.data.clean_data import normalize_team
from src.predictions.predict import PitchProbPredictor


@st.cache_resource
def load_predictor() -> PitchProbPredictor:
    return PitchProbPredictor()


@st.cache_data
def load_upcoming() -> pd.DataFrame:
    if not UPCOMING_MATCHES_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(UPCOMING_MATCHES_PATH)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.sort_values("date")


@st.cache_data
def load_finished() -> pd.DataFrame:
    if not FINISHED_MATCHES_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(FINISHED_MATCHES_PATH)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    return df.sort_values("date")


@st.cache_data
def load_prediction_log() -> pd.DataFrame:
    if not PREDICTION_LOG_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(PREDICTION_LOG_PATH)


@st.cache_data
def load_team_crests() -> dict[str, str]:
    crests_path = RAW_DIR / "pl_teams_squads_2026.json"
    if not crests_path.exists():
        return {}
    payload = json.loads(crests_path.read_text(encoding="utf-8"))
    return {
        normalize_team(team["name"]): team.get("crest", "")
        for team in payload.get("teams", [])
        if team.get("crest")
    }


def setup_status() -> dict[str, bool | str]:
    """Report which artifacts are present, without loading them."""
    return {
        "finished": FINISHED_MATCHES_PATH.exists(),
        "upcoming": UPCOMING_MATCHES_PATH.exists(),
        "players": PLAYERS_PATH.exists(),
        "model": MODEL_PATH.exists(),
        "prediction_log": PREDICTION_LOG_PATH.exists(),
        "match_details": (RAW_DIR / "match_details").exists()
        and any((RAW_DIR / "match_details").glob("*.json")),
    }


def show_setup_message(status: dict[str, bool | str]) -> None:
    st.error("This dashboard needs generated data and model artifacts that are not present.")
    st.markdown(
        "Rebuild them from the tracked raw API snapshot:\n\n"
        "```bash\nmake data\nmake train\n```\n\n"
        "Match-detail based scorer stats additionally need a one-off (rate-limited) backfill:\n\n"
        "```bash\npython -m src.data.fetch_match_details\npython -m src.data.build_player_stats\n```"
    )
    st.json(status)
