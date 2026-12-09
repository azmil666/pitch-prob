"""Match forecast tab."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def _team_header(team: str, crest: str, align: str = "left") -> None:
    columns = st.columns([1, 3]) if align == "left" else st.columns([3, 1])
    image_col, name_col = (columns[0], columns[1]) if align == "left" else (columns[1], columns[0])
    with image_col:
        if crest:
            st.image(crest, width=44)
    with name_col:
        st.markdown(
            f"<div style='text-align: {align}; font-size: 1.6rem; font-weight: 700;'>{team}</div>",
            unsafe_allow_html=True,
        )


def render(
    predictor,
    home_team: str,
    away_team: str,
    home_starters: list[str],
    away_starters: list[str],
    home_out: list[str],
    away_out: list[str],
    team_crests: dict[str, str],
) -> None:
    forecast = predictor.predict_fixture(
        home_team=home_team,
        away_team=away_team,
        home_starters=home_starters,
        away_starters=away_starters,
        home_out=home_out,
        away_out=away_out,
        top_scorers_n=10,
    )

    if forecast.get("home_unknown") or forecast.get("away_unknown"):
        st.warning(
            "At least one club has no top-flight history in the training window. "
            "Its ratings come from the explicit promoted-team prior."
        )

    left, middle, right = st.columns([1, 1, 1])
    with left:
        _team_header(home_team, team_crests.get(home_team, ""), align="left")
    with middle:
        st.markdown(
            "<div style='text-align: center; color: #888; font-size: 1.1rem; padding-top: 0.7rem;'>vs</div>",
            unsafe_allow_html=True,
        )
    with right:
        _team_header(away_team, team_crests.get(away_team, ""), align="right")
    st.caption(
        "Premier League 2026/27 • regularized Dixon-Coles scoreline engine "
        "+ minutes-based scorer allocation"
    )

    probs = forecast["probs"]
    top_score = forecast["top_scorelines"][0]
    top_scorers = forecast["top_scorers"]
    top_scorer = top_scorers.iloc[0] if not top_scorers.empty else None

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(f"{home_team} Win", f"{probs['home_win']*100:.1f}%")
    col2.metric("Draw", f"{probs['draw']*100:.1f}%")
    col3.metric(f"{away_team} Win", f"{probs['away_win']*100:.1f}%")
    col4.metric("Most Likely Score", top_score["score"], f"{top_score['prob']*100:.1f}% prob")
    if top_scorer is not None:
        col5.metric(
            "Top Anytime Scorer",
            top_scorer["player_name"],
            f"{top_scorer['anytime_scorer_prob']*100:.1f}% prob",
        )
    else:
        col5.metric("Top Anytime Scorer", "Unavailable")

    st.markdown("---")
    left_col, right_col = st.columns([1.1, 1.2])

    with left_col:
        st.subheader("Engine 1: Match Outcome & Goal Markets")
        fig_1x2 = go.Figure(
            go.Bar(
                x=[probs["home_win"] * 100, probs["draw"] * 100, probs["away_win"] * 100],
                y=[f"{home_team} Win", "Draw", f"{away_team} Win"],
                orientation="h",
                text=[
                    f"{probs['home_win']*100:.1f}%",
                    f"{probs['draw']*100:.1f}%",
                    f"{probs['away_win']*100:.1f}%",
                ],
                textposition="auto",
                marker_color=["#1f77b4", "#7f7f7f", "#d62728"],
            )
        )
        fig_1x2.update_layout(
            height=230,
            margin={"l": 10, "r": 10, "t": 10, "b": 10},
            xaxis={"range": [0, 100], "title": "Probability (%)"},
            yaxis={"autorange": "reversed"},
        )
        st.plotly_chart(fig_1x2, use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Model-Implied Goals", f"{forecast['xg_home']} – {forecast['xg_away']}")
        m2.metric("Over 2.5 Goals", f"{forecast['over_2_5']*100:.1f}%")
        m3.metric("Both Teams To Score", f"{forecast['btts']*100:.1f}%")

        st.markdown("**Top 5 Exact Scorelines**")
        scores_df = pd.DataFrame(forecast["top_scorelines"])
        scores_df["Probability"] = (scores_df["prob"] * 100).round(1).astype(str) + "%"
        st.dataframe(
            scores_df[["score", "Probability"]].rename(columns={"score": "Scoreline"}),
            hide_index=True,
            use_container_width=True,
        )

    with right_col:
        st.subheader("Engine 2: Scoreline Probability Matrix")
        matrix_6x6 = forecast["matrix"][:6, :6] * 100
        fig_heat = px.imshow(
            matrix_6x6,
            labels={"x": f"{away_team} Goals", "y": f"{home_team} Goals", "color": "Prob (%)"},
            x=[str(i) for i in range(6)],
            y=[str(i) for i in range(6)],
            text_auto=".1f",
            color_continuous_scale="Blues",
        )
        fig_heat.update_layout(height=420, margin={"l": 10, "r": 10, "t": 20, "b": 10})
        st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown("---")
    st.subheader("Engine 3: Anytime Goal Scorer Probabilities")

    if top_scorers.empty:
        st.info("No player table is available for these clubs.")
        return

    scorers_display = top_scorers.copy()
    scorers_display["Badge"] = scorers_display["team"].map(team_crests).fillna("")
    scorers_display["Prob (%)"] = (scorers_display["anytime_scorer_prob"] * 100).round(1)
    scorers_display["Start Likelihood"] = (
        (scorers_display["start_prob"] * 100).round(0).astype(int).astype(str) + "%"
    )
    scorers_display["Expected Goals"] = scorers_display["expected_goals"].round(2)

    sc_col1, sc_col2 = st.columns([1.2, 1])
    with sc_col1:
        fig_scorers = px.bar(
            scorers_display.iloc[::-1],
            x="Prob (%)",
            y="player_name",
            color="team",
            orientation="h",
            text="Prob (%)",
            labels={"player_name": "", "team": "Club"},
        )
        fig_scorers.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_scorers.update_layout(
            height=380,
            margin={"l": 10, "r": 30, "t": 10, "b": 10},
            xaxis={"range": [0, max(65, scorers_display["Prob (%)"].max() + 10)]},
        )
        st.plotly_chart(fig_scorers, use_container_width=True)

    with sc_col2:
        st.dataframe(
            scorers_display[
                [
                    "Badge",
                    "player_name",
                    "team",
                    "position",
                    "goals",
                    "Start Likelihood",
                    "Expected Goals",
                    "Prob (%)",
                ]
            ].rename(
                columns={
                    "player_name": "Player",
                    "team": "Club",
                    "position": "Position",
                    "goals": "Current Goals",
                }
            ),
            column_config={
                "Badge": st.column_config.ImageColumn("Badge", help="Club badge"),
            },
            hide_index=True,
            use_container_width=True,
            height=380,
        )
