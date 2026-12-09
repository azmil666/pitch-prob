"""Pitch-Prob Streamlit dashboard.

This module is intentionally thin: data loading lives in ``app/components`` and
each tab lives in ``app/views``. Importing the app has no network or model side
effects until the page actually renders.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from app.components.data import (  # noqa: E402
    load_predictor,
    load_team_crests,
    load_upcoming,
    setup_status,
    show_setup_message,
)
from app.views import forecast as forecast_view  # noqa: E402
from app.views import rankings as rankings_view  # noqa: E402
from app.views import track_record as track_view  # noqa: E402
from src.config import PREDICTION_LOG_PATH  # noqa: E402
from src.data.refresh import refresh_matchweek_data  # noqa: E402
from src.predictions.lineup import validate_lineup  # noqa: E402

st.set_page_config(
    page_title="Pitch-Prob | Premier League Analytics & Predictions",
    page_icon=":material/sports_soccer:",
    layout="wide",
)

status = setup_status()
required = ("finished", "upcoming", "players", "model")
if not all(status.get(key) for key in required):
    st.title(":material/sports_soccer: Pitch-Prob")
    show_setup_message(status)
    st.stop()

predictor = load_predictor()
upcoming_df = load_upcoming()
team_crests = load_team_crests()

players_df = predictor.scorer_model.players_df
teams_2026 = sorted(players_df["team"].unique())
if not teams_2026:
    st.error("No player table is available. Run `make data` to rebuild it.")
    st.stop()

# --- Sidebar: match, lineup and refresh controls ---
st.sidebar.title(":material/sports_soccer: Pitch-Prob Controls")

mode = st.sidebar.radio(
    "Fixture Selection Mode",
    ["Upcoming PL Fixtures", "Custom Matchup"],
)

if mode == "Upcoming PL Fixtures" and not upcoming_df.empty:
    upcoming_df = upcoming_df.copy()
    upcoming_df["label"] = (
        upcoming_df["date"].dt.strftime("%b %d")
        + " | "
        + upcoming_df["home_team"]
        + " vs "
        + upcoming_df["away_team"]
    )
    selected_label = st.sidebar.selectbox("Select Fixture", upcoming_df["label"].head(40))
    match_row = upcoming_df[upcoming_df["label"] == selected_label].iloc[0]
    home_team = match_row["home_team"]
    away_team = match_row["away_team"]
else:
    if mode == "Upcoming PL Fixtures":
        st.sidebar.info("No upcoming fixtures cached; choose a custom matchup.")
    home_team = st.sidebar.selectbox(
        "Home Team",
        teams_2026,
        index=teams_2026.index("Manchester City") if "Manchester City" in teams_2026 else 0,
    )
    away_options = [team for team in teams_2026 if team != home_team]
    away_team = st.sidebar.selectbox(
        "Away Team",
        away_options,
        index=away_options.index("Fulham") if "Fulham" in away_options else 0,
    )

st.sidebar.markdown("---")
st.sidebar.subheader("Lineup & Injury Adjustments")
st.sidebar.caption("Update when team news drops 30 mins before kickoff.")

home_squad = sorted(players_df[players_df["team"] == home_team]["player_name"].tolist())
away_squad = sorted(players_df[players_df["team"] == away_team]["player_name"].tolist())

home_starters = st.sidebar.multiselect(
    f"{home_team} Confirmed XI (Boosts Expected Minutes)",
    options=home_squad,
)
home_bench = st.sidebar.multiselect(
    f"{home_team} Bench (Substitutes, ~20 min expected)",
    options=home_squad,
)
home_out = st.sidebar.multiselect(
    f"{home_team} Injured / Suspended (Excluded)",
    options=home_squad,
)
away_starters = st.sidebar.multiselect(
    f"{away_team} Confirmed XI (Boosts Expected Minutes)",
    options=away_squad,
)
away_bench = st.sidebar.multiselect(
    f"{away_team} Bench (Substitutes, ~20 min expected)",
    options=away_squad,
)
away_out = st.sidebar.multiselect(
    f"{away_team} Injured / Suspended (Excluded)",
    options=away_squad,
)

for starters, bench, ruled_out in (
    (home_starters, home_bench, home_out),
    (away_starters, away_bench, away_out),
):
    for message in validate_lineup(starters, bench, ruled_out):
        st.sidebar.warning(message)

st.sidebar.markdown("---")
if st.sidebar.button("Refresh Matchweek Data", icon=":material/refresh:", use_container_width=True):
    if not os.getenv("FOOTBALL_DATA_ORG_KEY"):
        st.sidebar.warning("API key not configured in this environment. Using cached data.")
    else:
        with st.spinner("Fetching latest 2026/27 results and retraining models..."):
            refresh_matchweek_data()
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()

tab_forecast, tab_rankings, tab_history = st.tabs(
    [
        ":material/analytics: Match Forecast",
        ":material/leaderboard: Club Power Rankings",
        ":material/history: Track Record",
    ]
)

with tab_forecast:
    forecast_view.render(
        predictor=predictor,
        home_team=home_team,
        away_team=away_team,
        home_starters=home_starters,
        away_starters=away_starters,
        home_out=home_out,
        away_out=away_out,
        home_bench=home_bench,
        away_bench=away_bench,
        team_crests=team_crests,
    )

with tab_rankings:
    rankings_view.render(predictor, teams_2026, team_crests)

with tab_history:
    track_view.render(PREDICTION_LOG_PATH)
