"""Club power-rankings tab with uncertainty bands."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

Z_95 = 1.96


def _ranking_frame(predictor, teams: list[str], team_crests: dict[str, str]) -> pd.DataFrame:
    params = predictor.score_model.params_
    std = getattr(predictor.score_model, "rating_std_", {})
    attack_std = std.get("attack", {})
    net_std = std.get("net", {})

    rows = []
    for team in teams:
        attack = params["attack"].get(team, 0.0)
        defense_solidity = -params["defense"].get(team, 0.0)
        net = attack + defense_solidity
        attack_err = Z_95 * attack_std.get(team, 0.0)
        net_err = Z_95 * net_std.get(team, 0.0)
        rows.append(
            {
                "Badge": team_crests.get(team, ""),
                "Club": team,
                "Status": "Established" if team in params["attack"] else "Promoted*/unseen",
                "Attack Rating": round(attack, 3),
                "Attack +/-95%": round(attack_err, 3),
                "Defense Solidity": round(defense_solidity, 3),
                "Overall Power": round(net, 3),
                "Power +/-95%": round(net_err, 3),
            }
        )
    return pd.DataFrame(rows).sort_values("Overall Power", ascending=False).reset_index(drop=True)


def render(predictor, teams: list[str], team_crests: dict[str, str]) -> None:
    st.title("Premier League 2026/27 Club Strength Ratings")
    st.caption(
        "Latent attack & defense parameters from the time-decayed Dixon-Coles model. "
        "Bands are +/-95% from the Poisson Fisher information and widen for clubs with "
        "few recent matches."
    )

    rank_df = _ranking_frame(predictor, teams, team_crests)
    if rank_df.empty:
        st.info("No club ratings are available. Run `make train` first.")
        return

    has_bands = bool(getattr(predictor.score_model, "rating_std_", {}))
    if not has_bands:
        st.warning(
            "This model artifact predates uncertainty bands. Re-run `make train` to "
            "populate them."
        )

    promoted = rank_df[rank_df["Status"] != "Established"]
    if not promoted.empty:
        st.info(
            "Clubs marked *Promoted*/unseen have no top-flight history in the training "
            "window and use the explicit promoted-team prior: "
            f"attack {predictor.score_model.promoted_prior_['attack']:+.2f}, "
            f"defense {predictor.score_model.promoted_prior_['defense']:+.2f}."
        )

    left, right = st.columns([1.3, 1])

    with left:
        scatter_frame = rank_df.assign(
            net_low=rank_df["Overall Power"] - rank_df["Power +/-95%"],
            net_high=rank_df["Overall Power"] + rank_df["Power +/-95%"],
        )
        fig_scatter = px.scatter(
            scatter_frame,
            x="Attack Rating",
            y="Defense Solidity",
            text="Club",
            color="Overall Power",
            color_continuous_scale="RdYlGn",
            size=np.clip(scatter_frame["Power +/-95%"], 0.05, None),
            error_x="Attack +/-95%",
            error_y=None,
            title="Attack Strength vs. Defensive Solidity (Top-Right = Title Contenders)",
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        fig_scatter.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
        fig_scatter.update_layout(height=520, margin={"l": 10, "r": 10, "t": 40, "b": 10})
        st.plotly_chart(fig_scatter, use_container_width=True)

    with right:
        st.subheader("Power Index Table")
        st.dataframe(
            rank_df[
                [
                    "Badge",
                    "Club",
                    "Status",
                    "Attack Rating",
                    "Attack +/-95%",
                    "Defense Solidity",
                    "Overall Power",
                    "Power +/-95%",
                ]
            ],
            column_config={
                "Badge": st.column_config.ImageColumn("Badge", help="Club badge"),
            },
            hide_index=True,
            use_container_width=True,
            height=520,
        )
