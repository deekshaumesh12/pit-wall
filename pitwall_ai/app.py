"""Interactive dashboard for lap forecasts and strategy scenarios."""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from pitwall.config import CANONICAL_DATA, METRICS_PATH
from pitwall.model import load_model, predict_next_lap
from pitwall.simulator import RaceState, recommend_window, simulate, undercut_overcut

st.set_page_config(page_title="PitWall AI", page_icon="🏁", layout="wide")
st.title("🏁 PitWall AI")
st.caption("F1 race pace prediction · tyre degradation · pit strategy simulation")

if CANONICAL_DATA.exists():
    df = pd.read_csv(CANONICAL_DATA)
    synthetic = "Synthetic demo" in set(df.get("source", pd.Series(dtype=str)).dropna().astype(str))
else:
    df, synthetic = pd.DataFrame(), False
if df.empty:
    st.warning("No lap table found. Run `python scripts/make_demo_data.py` for the walkthrough, or collect real sessions with `pitwall collect` and `pitwall prepare`.")
    st.stop()
if synthetic:
    st.info("Demo data is synthetic and is labeled for interface walkthrough only. Collect real sessions and retrain before interpreting model performance.")

bundle = load_model()
metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None

with st.sidebar:
    st.header("Race state")
    seasons = sorted(pd.to_numeric(df.season, errors="coerce").dropna().unique().tolist())
    season = st.selectbox("Season", seasons, index=len(seasons)-1)
    season_df = df[df.season.eq(season)]
    events = sorted(season_df.event.astype(str).unique())
    event = st.selectbox("Race", events)
    race_df = season_df[season_df.event.astype(str).eq(event)]
    drivers = sorted(race_df.driver.astype(str).unique())
    driver = st.selectbox("Driver", drivers)
    driver_df = race_df[race_df.driver.astype(str).eq(driver)].sort_values("lap_number")
    max_lap = int(driver_df.lap_number.max())
    row = driver_df.iloc[-1]
    current_lap = st.slider("Current lap", 1, max(2, max_lap), min(int(row.lap_number), max(2, max_lap)))
    row_at_lap = driver_df[driver_df.lap_number.le(current_lap)].iloc[-1]
    total_laps = st.number_input("Total race laps", min_value=current_lap+1, max_value=100, value=max(current_lap+1, max_lap))
    pit_loss = st.slider("Pit-lane time loss (s)", 12.0, 35.0, 22.0, 0.5)
    traffic = st.slider("Traffic penalty per lap (s)", 0.0, 2.0, 0.25, 0.05)

state = RaceState(
    lap=int(current_lap), total_laps=int(total_laps), tyre_age=float(row_at_lap.get("tyre_age", 1)),
    compound=str(row_at_lap.get("compound", "MEDIUM")), current_lap_time_s=float(row_at_lap.get("lap_time_s", 90)),
    rolling_pace_s=float(row_at_lap.get("rolling_pace_s", row_at_lap.get("lap_time_s", 90))),
    position=float(row_at_lap.get("position", np.nan)), gap_to_ahead=float(row_at_lap.get("gap_to_ahead", np.nan)),
    gap_to_leader=float(row_at_lap.get("gap_to_leader", np.nan)), track_temp=float(row_at_lap.get("track_temp", np.nan)),
    air_temp=float(row_at_lap.get("air_temp", np.nan)), rainfall=float(row_at_lap.get("rainfall", 0) or 0),
    track_status=float(row_at_lap.get("track_status", 1)), pit_loss_s=float(pit_loss), traffic_penalty_s=float(traffic))

tab1, tab2, tab3, tab4 = st.tabs(["Race view", "Strategy simulator", "Model & explanations", "Data notes"])
with tab1:
    left, right = st.columns(2)
    with left:
        fig = px.line(driver_df, x="lap_number", y="lap_time_s", color="compound", markers=True, title=f"{driver} lap times and compounds")
        fig.add_vline(x=current_lap, line_dash="dash", line_color="red")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.scatter(driver_df, x="tyre_age", y="lap_time_s", color="compound", trendline="lowess", title="Tyre age vs lap time")
        st.plotly_chart(fig, use_container_width=True)
    next_time, uncertainty = predict_next_lap({"lap_number": current_lap, "tyre_age": state.tyre_age, "compound": state.compound, "driver": driver,
        "stint": row_at_lap.get("stint", 1), "track_temp": state.track_temp, "air_temp": state.air_temp, "rainfall": state.rainfall,
        "position": state.position, "gap_to_ahead": state.gap_to_ahead, "gap_to_leader": state.gap_to_leader,
        "track_status": state.track_status, "lap_time_s": state.current_lap_time_s, "rolling_pace_s": state.rolling_pace_s}, bundle)
    st.metric("Predicted next lap", f"{next_time:.3f} s", help=f"Approximate uncertainty ±{uncertainty:.1f}s")
    st.metric("Forecast pace change", f"{next_time - state.rolling_pace_s:+.3f} s", help="Predicted lap time minus the recent three-lap pace baseline")
with tab2:
    recommendation = recommend_window(state, bundle)
    st.subheader(f"Recommended scenario: {recommendation['strategy']}")
    st.write(f"Projected remaining race time: **{recommendation['projected_remaining_s']:.1f} s**")
    for reason in recommendation["rationale"]:
        st.write(f"• {reason}")
    scenarios = simulate(state, bundle=bundle)
    st.plotly_chart(px.bar(scenarios.sort_values("projected_remaining_s"), x="strategy", y="delta_to_best_s", color="stops", title="Projected time behind best scenario (seconds)"), use_container_width=True)
    st.dataframe(scenarios, use_container_width=True, hide_index=True)
    oo = undercut_overcut(state, bundle)
    a, b, c = st.columns(3)
    a.metric("Undercut potential", f"{oo['undercut_gain_s']:.1f}s")
    b.metric("Overcut potential", f"{oo['overcut_gain_s']:.1f}s")
    c.metric("Read", oo["interpretation"])
with tab3:
    if metrics:
        st.write(f"Selected model: **{metrics['selected_model']}** · split: {metrics['split_method']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Test MAE", f"{metrics['test']['mae_s']:.3f}s")
        c2.metric("Test RMSE", f"{metrics['test']['rmse_s']:.3f}s")
        c3.metric("Test R²", f"{metrics['test']['r2']:.3f}")
        st.caption(f"Test rows: {metrics['test']['rows']} · validation comparison: {metrics['validation_mae_by_model_s']}")
        imp = pd.DataFrame(list(metrics.get("permutation_importance", {}).items()), columns=["feature", "importance"])
        if not imp.empty:
            st.plotly_chart(px.bar(imp.head(12).sort_values("importance"), x="importance", y="feature", orientation="h", title="Permutation importance on held-out test data"), use_container_width=True)
        st.caption(metrics.get("caveat", ""))
    else:
        st.info("No trained model artifact found. Forecasts use the transparent tyre-age baseline. Run `pitwall train` to compare models and enable learned predictions.")
with tab4:
    st.markdown("""
    **What the simulator uses:** current pace, compound, tyre age, remaining laps, available position/gap/weather fields, pit loss and traffic penalty. It compares immediate, +3-lap and +5-lap one-stop windows with a two-stop alternative.

    **What public data does not provide reliably:** fuel load, tyre carcass temperature, exact tyre state, setup, team-specific pit loss, competitor intent and dynamic traffic forecasts. The selected scenario is conditional on the assumptions shown in the simulator.

    Train/test evaluation is grouped by season where possible. Synthetic demo data must not be interpreted as a model result for real F1 races.
    """)
