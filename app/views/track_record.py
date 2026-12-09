"""Prediction track-record tab: aggregated accuracy, calibration and freshness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import PREDICTION_LOG_PATH
from src.predictions.tracker import load_prediction_log


def _coerce_numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _brier_and_logloss(graded: pd.DataFrame) -> tuple[float, float, int]:
    """Return (mean Brier, mean log loss, n) over rows with complete probabilities."""
    probability_columns = ["pred_home_prob", "pred_draw_prob", "pred_away_prob"]
    if not set(probability_columns).issubset(graded.columns):
        return float("nan"), float("nan"), 0
    probs = graded[probability_columns].to_numpy(dtype=float)
    outcomes = graded["actual_result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    mask = ~np.isnan(probs).any(axis=1) & ~pd.isna(outcomes)
    if mask.sum() == 0:
        return float("nan"), float("nan"), 0
    probs = probs[mask]
    outcomes = outcomes[mask].astype(int)
    one_hot = np.eye(3)[outcomes]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    log_loss = float(-np.mean(np.log(np.clip(probs[np.arange(len(outcomes)), outcomes], 1e-12, 1.0))))
    return brier, log_loss, int(mask.sum())


def _calibration_table(graded: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    probability_columns = ["pred_home_prob", "pred_draw_prob", "pred_away_prob"]
    if not set(probability_columns).issubset(graded.columns):
        return pd.DataFrame()
    probs = graded[probability_columns].to_numpy(dtype=float)
    outcomes = graded["actual_result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    mask = ~np.isnan(probs).any(axis=1) & ~pd.isna(outcomes)
    if mask.sum() == 0:
        return pd.DataFrame()
    probs = probs[mask]
    outcomes = outcomes[mask].astype(int)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == outcomes).astype(int)
    frame = pd.DataFrame({"confidence": confidence, "correct": correct})
    frame["bin"] = pd.cut(frame["confidence"], bins=np.linspace(0, 1, bins + 1), include_lowest=True)
    grouped = frame.groupby("bin", observed=True).agg(
        n=("correct", "size"),
        confidence=("confidence", "mean"),
        accuracy=("correct", "mean"),
    )
    return grouped.reset_index()


def _data_as_of(log_path: Path, log_df: pd.DataFrame) -> str:
    if "logged_at" in log_df.columns and log_df["logged_at"].notna().any():
        return str(pd.to_datetime(log_df["logged_at"], errors="coerce").max())
    if log_path.exists():
        return pd.Timestamp(log_path.stat().st_mtime, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    return "unknown"


def render(log_path: Path = PREDICTION_LOG_PATH) -> None:
    st.title("Pitch-Prob Prediction Track Record")
    st.caption("Pre-match forecasts locked before kickoff vs. actual full-time outcomes.")

    if not log_path.exists():
        st.info(
            "No predictions have been logged yet. Run "
            "`python -m src.predictions.tracker` to snapshot the upcoming matchweek."
        )
        return

    log_df = load_prediction_log()
    log_df = _coerce_numeric(
        log_df,
        ["pred_home_prob", "pred_draw_prob", "pred_away_prob", "match_log_loss"],
    )
    st.info(f"Data as of {_data_as_of(log_path, log_df)} - {len(log_df)} predictions logged.")

    graded = log_df[log_df["status"] == "GRADED"].copy()
    pending = log_df[log_df["status"] == "PENDING"]
    void = log_df[log_df["status"] == "VOID"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Locked", len(log_df))
    k2.metric("Graded", len(graded))
    k3.metric("Pending", len(pending))
    k4.metric("Void", len(void))
    if not graded.empty and graded["outcome_hit"].notna().any():
        k5.metric("1X2 Hit Rate", f"{graded['outcome_hit'].astype(float).mean()*100:.1f}%")
    else:
        k5.metric("1X2 Hit Rate", "Awaiting FT")

    if graded.empty:
        st.markdown("---")
        st.dataframe(log_df, use_container_width=True, hide_index=True)
        return

    st.markdown("---")
    st.subheader("Aggregated performance")
    brier, log_loss, n = _brier_and_logloss(graded)
    scorer_rows = graded[graded["scorer_hit"].notna()]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean log loss", f"{log_loss:.4f}" if n else "-", help=f"n={n} graded matches")
    m2.metric("Mean Brier", f"{brier:.4f}" if n else "-")
    if graded["scoreline_hit"].notna().any():
        m3.metric(
            "Exact score hit rate",
            f"{graded['scoreline_hit'].astype(float).mean()*100:.1f}%",
        )
    else:
        m3.metric("Exact score hit rate", "Awaiting FT")
    if not scorer_rows.empty:
        m4.metric(
            "Top-scorer hit rate",
            f"{scorer_rows['scorer_hit'].astype(float).mean()*100:.1f}%",
            help=f"n={len(scorer_rows)} matches with scorer data",
        )
    else:
        m4.metric("Top-scorer hit rate", "No data")

    st.caption(
        "Baseline context: a home-rate prior scores about 1.08 log loss and 0.66 Brier "
        "on 2025-26; lower is better. Small samples are noisy - treat these numbers as "
        "a sanity check, not proof of skill."
    )

    st.markdown("---")
    st.subheader("Calibration")
    calibration = _calibration_table(graded)
    if calibration.empty:
        st.info("Not enough graded rows with stored probabilities to build a calibration table.")
    else:
        calibration["gap"] = calibration["accuracy"] - calibration["confidence"]
        cal_left, cal_right = st.columns([1, 1.2])
        with cal_left:
            fig_cal = px.bar(
                calibration,
                x=calibration["bin"].astype(str),
                y="gap",
                labels={"x": "Confidence bin", "gap": "Accuracy - confidence"},
                title="Calibration gap (positive = under-confident)",
                color="gap",
                color_continuous_scale="RdBu",
            )
            fig_cal.update_layout(height=320, margin={"l": 10, "r": 10, "t": 40, "b": 10})
            st.plotly_chart(fig_cal, use_container_width=True)
        with cal_right:
            display = calibration.copy()
            display["bin"] = display["bin"].astype(str)
            display["confidence"] = display["confidence"].round(3)
            display["accuracy"] = display["accuracy"].round(3)
            display["gap"] = display["gap"].round(3)
            st.dataframe(display, hide_index=True, use_container_width=True, height=320)

    st.markdown("---")
    st.subheader("Prediction ledger")
    preferred = [
        "date",
        "home_team",
        "away_team",
        "status",
        "pred_outcome",
        "pred_scoreline",
        "pred_top_scorer",
        "actual_result",
        "outcome_hit",
        "scoreline_hit",
        "match_log_loss",
        "actual_scorers",
        "scorer_hit",
    ]
    display_cols = [column for column in preferred if column in log_df.columns]
    st.dataframe(log_df[display_cols], use_container_width=True, hide_index=True)
