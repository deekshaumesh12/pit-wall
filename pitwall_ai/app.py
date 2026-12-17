"""PitWall AI race dashboard, styled as a compact F1 pit-wall interface."""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pitwall.config import CANONICAL_DATA, METRICS_PATH
from pitwall.model import load_model, predict_next_lap
from pitwall.simulator import RaceState, recommend_window, simulate, undercut_overcut

st.set_page_config(page_title="PitWall AI | Race Control", page_icon="🏁", layout="wide", initial_sidebar_state="expanded")

st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@400;500;600;700;800;900&family=Inter:wght@400;500;600;700;800&display=swap');
:root { --red:#e21b3c; --red2:#f04458; --ink:#171717; --muted:#777; --paper:#f2f2f2; --line:#e5e5e5; }
html, body, [class*="css"] { font-family:Inter,Arial,sans-serif; }
body, .stApp, [data-testid="stAppViewContainer"] { background:#111 !important; }
[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer { visibility:hidden; height:0; }
[data-testid="stSidebar"] { background:#101010 !important; border-right:1px solid #252525; min-width:142px !important; max-width:142px !important; }
[data-testid="stSidebar"] > div:first-child { padding:15px 11px 14px 13px; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#8f8f8f; }
[data-testid="stMain"] { background:#f0f0f0 !important; }
section.main > div { padding:12px 13px 24px !important; max-width:1450px; }
.block-container { padding-top:0 !important; }
h1,h2,h3,h4,p { margin-top:0; }
.brand-mark { display:flex; align-items:center; gap:9px; padding:4px 1px 18px; color:white; }
.shield { width:39px;height:43px;background:#f4cf31;clip-path:polygon(8% 0,92% 0,86% 72%,50% 100%,14% 72%);display:flex;align-items:center;justify-content:center;color:#191919;font:900 11px 'Barlow Condensed';letter-spacing:.4px; }
.brand-name { font:800 16px 'Barlow Condensed'; letter-spacing:1.2px; line-height:1; }
.brand-sub { color:#777;font-size:7px;letter-spacing:.7px;margin-top:4px;text-transform:uppercase; }
.nav-label { color:#585858;font:600 8px Inter;text-transform:uppercase;letter-spacing:1.3px;margin:13px 0 6px 4px; }
[data-testid="stSidebar"] [data-testid="stButton"] button { border:0;background:transparent;color:#929292;text-align:left;border-radius:8px;padding:7px 9px;height:32px;font-size:10px;font-weight:600; }
[data-testid="stSidebar"] [data-testid="stButton"] button:hover { color:#fff;background:#242424; }
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] { color:#fff;background:var(--red); }
.sidebar-foot { position:relative;margin-top:21px;padding:12px 4px;border-top:1px solid #292929;color:#747474;font-size:9px; }
.topbar { display:flex;justify-content:space-between;align-items:center;background:#fafafa;border-radius:13px 13px 0 0;padding:10px 18px;min-height:45px;border-bottom:1px solid #ececec; }
.series-logo { display:flex;align-items:center;gap:10px; }
.series-f1 { color:var(--red);font:italic 900 24px 'Barlow Condensed';letter-spacing:-2px; }
.series-copy { color:#393939;font:700 8px 'Barlow Condensed';line-height:1.1;letter-spacing:.2px; }
.top-meta { color:#888;font-size:11px;display:flex;align-items:center;gap:17px; }
.top-avatar { background:#232323;color:white;border-radius:50%;width:28px;height:28px;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:800; }
.main-sheet { background:var(--paper);padding:11px 13px 15px;border-radius:0 0 13px 13px; }
.driver-strip { display:flex;justify-content:space-between;align-items:center;margin-bottom:9px; }
.driver-pill { font:600 10px Inter;background:#fff;border:1px solid #dedede;padding:6px 12px;border-radius:20px;color:#5e5e5e; }
.driver-pill.active { background:var(--red);border-color:var(--red);color:#fff; }
.event-tag { font:800 12px 'Barlow Condensed';letter-spacing:.7px;color:#444;text-transform:uppercase; }
.event-sub { display:block;text-align:right;color:#999;font:500 8px Inter;margin-top:2px; }
.metric-card { height:70px;background:#fff;border:1px solid #e8e8e8;border-radius:11px;padding:10px 11px;box-shadow:0 2px 8px #00000008;display:flex;flex-direction:column;justify-content:center; }
.metric-kicker { color:#8c8c8c;font-size:8px;font-weight:700;text-transform:uppercase;letter-spacing:.8px;margin-bottom:4px; }
.metric-value { color:#242424;font:700 16px 'Barlow Condensed';line-height:1.05; }
.metric-note { color:#999;font-size:8px;margin-top:4px; }
.metric-accent { color:var(--red); }
.panel { height:100%;background:#fff;border:1px solid #e8e8e8;border-radius:12px;padding:12px 13px;box-shadow:0 2px 8px #00000008; }
.panel-title { color:#262626;font:700 12px 'Barlow Condensed';letter-spacing:.45px;text-transform:uppercase;margin-bottom:8px; }
.panel-sub { color:#969696;font-size:8px;margin-top:-5px;margin-bottom:7px; }
.race-panel { min-height:191px; }
.position { color:var(--red);font:800 34px 'Barlow Condensed';line-height:1; }
.position-note { color:#888;font-size:9px; }
.track-wrap { width:100%;height:135px;margin-top:5px; }
.profile-card { min-height:191px;display:flex;overflow:hidden;padding:0; }
.profile-art { min-width:44%;background:linear-gradient(145deg,#e91d32,#9f0015);display:flex;align-items:center;justify-content:center;position:relative;overflow:hidden; }
.profile-art:after { content:'';position:absolute;width:150px;height:150px;border:1px solid #ffffff32;border-radius:50%;right:-66px;top:-34px;box-shadow:0 0 0 18px #ffffff10,0 0 0 38px #ffffff08; }
.profile-copy { padding:13px 12px;flex:1;min-width:0; }
.driver-name { color:#242424;font:800 16px 'Barlow Condensed';line-height:1.05;margin:3px 0 10px; }
.profile-stat { display:flex;justify-content:space-between;gap:5px;border-bottom:1px solid #f0f0f0;padding:4px 0;color:#818181;font-size:8px; }
.profile-stat b { color:#444;font-weight:700;text-align:right; }
.data-label {color:#929292;font-size:8px;font-weight:700;text-transform:uppercase;letter-spacing:.7px;}
.telemetry-row {display:flex;justify-content:space-between;align-items:center;margin:9px 0 4px;color:#555;font-size:9px;}
.bar {height:6px;border-radius:8px;background:#ececec;overflow:hidden;}
.bar > i {display:block;height:100%;border-radius:8px;background:linear-gradient(90deg,#ec183a,#f56c78);}
.gauge-grid {display:grid;grid-template-columns:1fr 1fr;gap:8px 7px;margin-top:8px;}
.gauge {display:flex;align-items:center;gap:7px;min-width:0;}
.gauge-ring {height:42px;width:42px;border-radius:50%;display:flex;align-items:center;justify-content:center;flex:none;background:conic-gradient(var(--red) var(--pct),#ededed 0);position:relative;}
.gauge-ring:before {content:'';position:absolute;inset:5px;background:#fff;border-radius:50%;}
.gauge-ring span {position:relative;z-index:1;font:700 8px 'Barlow Condensed';color:#444;text-align:center;line-height:1.1;}
.gauge-copy {font-size:8px;color:#777;line-height:1.35;}.gauge-copy b{display:block;color:#373737;font-size:9px;}
.live-panel {padding:0;overflow:hidden;min-height:145px;position:relative;background:#202828;}
.live-scene {height:100%;min-height:145px;position:relative;background:linear-gradient(180deg,#53656a 0%,#bac4c3 31%,#4b6256 32%,#1e2c25 100%);overflow:hidden;}
.live-scene:before {content:'';position:absolute;width:140%;height:62px;background:#3e4442;transform:rotate(-10deg);left:-14%;top:59px;border-top:5px solid #ecebe4;border-bottom:4px solid #d62643;box-shadow:0 0 0 5px #1e2923;}
.live-scene:after {content:'';position:absolute;width:122%;height:1px;border-top:2px dashed #dad8c8;transform:rotate(-10deg);left:-10%;top:91px;opacity:.65;}
.scene-grandstand {position:absolute;top:23px;left:0;width:100%;height:18px;background:repeating-linear-gradient(90deg,#454e4c 0 11px,#69716f 11px 14px);opacity:.75;}
.scene-car {position:absolute;z-index:2;top:71px;left:47%;transform:rotate(-8deg);width:42px;height:15px;border-radius:9px 12px 5px 5px;background:#d91936;box-shadow:0 5px 3px #10101077;}
.scene-car:before {content:'';position:absolute;left:13px;top:-5px;width:18px;height:8px;border-radius:10px 10px 0 0;background:#17191a;}
.scene-car:after {content:'';position:absolute;left:7px;top:12px;width:8px;height:5px;border-radius:50%;background:#101010;box-shadow:24px 0 #101010;}
.live-label {position:absolute;z-index:3;left:11px;top:9px;color:#fff;font-size:8px;font-weight:800;text-transform:uppercase;letter-spacing:.8px;text-shadow:0 1px 3px #000;}
.live-badge {position:absolute;z-index:3;right:10px;top:8px;color:white;font-size:8px;text-shadow:0 1px 3px #000;}
.scene-footer {position:absolute;z-index:3;bottom:7px;left:9px;color:#fff;font-size:8px;text-shadow:0 1px 3px #000;}
.section-title {font:800 16px 'Barlow Condensed';color:#fff;letter-spacing:.6px;margin:6px 0 3px;}
.section-sub {font-size:10px;color:#858585;margin:0 0 13px;}
div[data-testid="stVerticalBlockBorderWrapper"] { background:#fff;border:1px solid #e8e8e8;border-radius:12px;box-shadow:0 2px 8px #00000008; }
.stSelectbox label,.stSlider label,.stNumberInput label {font-size:9px !important;color:#777 !important;}
.stSelectbox div[data-baseweb="select"] > div {border-radius:8px!important;min-height:32px!important;font-size:10px!important;}
[data-testid="stMetric"] {background:#fff;border:1px solid #e7e7e7;border-radius:10px;padding:9px 11px;}
[data-testid="stMetricLabel"] {font-size:9px!important;color:#888!important;}
[data-testid="stMetricValue"] {font:700 20px 'Barlow Condensed'!important;color:#262626!important;}
[data-testid="stDataFrame"] {border-radius:10px;overflow:hidden;}
div[data-testid="stPlotlyChart"] {margin:0!important;}
@media(max-width:950px){[data-testid="stSidebar"]{min-width:118px!important;max-width:118px!important}section.main>div{padding:7px!important}.metric-card{height:62px;padding:7px}.profile-art{min-width:36%}}
</style>
""", unsafe_allow_html=True)


def demo_frame():
    """Small in-memory UI preview; never presented as real race data."""
    rng = np.random.default_rng(11)
    rows = []
    for number, driver in enumerate(("LEC", "SAI", "VER", "HAM")):
        compound = ("SOFT", "MEDIUM", "HARD", "MEDIUM")[number]
        for lap in range(1, 54):
            age = lap if lap < 27 else lap - 26
            stint = 1 if lap < 27 else 2
            compound_now = compound if stint == 1 else ("MEDIUM" if compound == "SOFT" else "HARD")
            lap_time = 81.4 + number * .31 + .045 * age + .16 * np.sin(lap / 4) + rng.normal(0, .13)
            if lap in (26, 27):
                lap_time += 18
            rows.append({"season": 2023, "event": "Italian Grand Prix", "driver": driver, "lap_number": lap,
                         "lap_time_s": lap_time, "tyre_age": age, "compound": compound_now, "stint": stint,
                         "position": number + 1, "track_temp": 38.0 + 2*np.sin(lap/12), "air_temp": 24.0,
                         "rainfall": 0.0, "track_status": 1, "gap_to_ahead": 1.1 + number * .8,
                         "gap_to_leader": number * 2.3, "rolling_pace_s": lap_time - .12,
                         "next_lap_time_s": lap_time + .09, "next_lap_delta_s": .09,
                         "pit_in": lap in (26, 52), "pit_out": lap in (27, 53), "source": "Synthetic preview"})
    return pd.DataFrame(rows)


def safe_value(row, key, fallback=np.nan):
    value = row.get(key, fallback)
    if pd.isna(value):
        return fallback
    return value


def metric_card(label, value, note="", accent=False):
    color = "metric-accent" if accent else ""
    st.markdown(f"<div class='metric-card'><div class='metric-kicker'>{label}</div><div class='metric-value {color}'>{value}</div><div class='metric-note'>{note}</div></div>", unsafe_allow_html=True)


def pace_chart(frame, driver, current_lap):
    chart = px.line(frame, x="lap_number", y="lap_time_s", color="compound", markers=True)
    chart.add_vline(x=current_lap, line_dash="dash", line_color="#e21b3c", line_width=1)
    chart.update_layout(height=214, margin=dict(l=4, r=5, t=4, b=3), showlegend=True,
                        legend=dict(orientation="h", y=1.13, x=0, font=dict(size=8)),
                        xaxis_title="Lap", yaxis_title="Lap time (s)", font=dict(size=9, color="#666"),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fff")
    chart.update_xaxes(showgrid=False, zeroline=False, tickfont=dict(size=8), title_font=dict(size=8))
    chart.update_yaxes(gridcolor="#efefef", zeroline=False, tickfont=dict(size=8), title_font=dict(size=8))
    return chart


if CANONICAL_DATA.exists():
    df = pd.read_csv(CANONICAL_DATA)
    synthetic = "Synthetic demo" in set(df.get("source", pd.Series(dtype=str)).dropna().astype(str))
else:
    df, synthetic = demo_frame(), True
if df.empty:
    df, synthetic = demo_frame(), True

bundle = load_model()
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None

with st.sidebar:
    st.markdown("<div class='brand-mark'><div class='shield'>PW</div><div><div class='brand-name'>PITWALL AI</div><div class='brand-sub'>Race Intelligence</div></div></div>", unsafe_allow_html=True)
    st.markdown("<div class='nav-label'>Race Control</div>", unsafe_allow_html=True)
    nav_items = [("DASHBOARD", "▦"), ("CARS", "◉"), ("WEATHER", "☁"), ("TRACK", "⌁"), ("GRID", "☷"), ("DRIVERS", "♙"), ("CONSTRUCTORS", "⚑"), ("RACES", "▤")]
    if "page" not in st.session_state:
        st.session_state.page = "DASHBOARD"
    for title, icon in nav_items:
        is_active = st.session_state.page == title
        if st.button(f"{icon}   {title}", key=f"nav_{title}", type="primary" if is_active else "secondary", use_container_width=True):
            st.session_state.page = title
    st.markdown("<div class='sidebar-foot'>LIGHT <span style='float:right;color:#d7d7d7'>● DARK</span><br><span style='font-size:8px'>PITWALL AI · PUBLIC DATA</span></div>", unsafe_allow_html=True)

# Header shell
st.markdown("""
<div class="topbar"><div class="series-logo"><div class="series-f1">F1</div><div class="series-copy">PITWALL AI<br><span style="font-weight:500;color:#999">RACE STRATEGY SYSTEM</span></div></div>
<div class="top-meta"><span>⌕</span><span>◧</span><b style="color:#555">RACE ENGINEER</b><div class="top-avatar">PW</div></div></div>
""", unsafe_allow_html=True)
seasons = sorted(pd.to_numeric(df.get("season", pd.Series([2023])), errors="coerce").dropna().unique().tolist())
if not seasons:
    seasons = [2023]
race_filter = df.copy()
control1, control2, control3, control4 = st.columns([1.0, 1.0, 1.1, 1.0], gap="small")
with control1:
    season = st.selectbox("SEASON", seasons, index=len(seasons)-1, label_visibility="collapsed", key="season")
season_df = df[pd.to_numeric(df.season, errors="coerce").eq(season)] if "season" in df else df
events = sorted(season_df.get("event", pd.Series(["Race weekend"])).dropna().astype(str).unique().tolist()) or ["Race weekend"]
with control2:
    event = st.selectbox("RACE", events, label_visibility="collapsed", key="event")
race_filter = season_df[season_df.event.astype(str).eq(event)] if "event" in season_df else season_df
drivers = sorted(race_filter.get("driver", pd.Series(["LEC"])).dropna().astype(str).unique().tolist()) or ["LEC"]
with control3:
    driver = st.selectbox("DRIVER", drivers, index=drivers.index("LEC") if "LEC" in drivers else 0, label_visibility="collapsed", key="driver")
driver_df = race_filter[race_filter.driver.astype(str).eq(driver)].sort_values("lap_number") if "driver" in race_filter else race_filter.sort_values("lap_number")
current_max = max(2, int(pd.to_numeric(driver_df.lap_number, errors="coerce").max()))
with control4:
    current_lap = st.slider("LAP", 1, current_max, min(current_max, max(1, current_max-1)), label_visibility="collapsed", key="lap")
row_at_lap = driver_df[pd.to_numeric(driver_df.lap_number, errors="coerce").le(current_lap)].iloc[-1] if (pd.to_numeric(driver_df.lap_number, errors="coerce").le(current_lap)).any() else driver_df.iloc[0]
remaining_field = int(pd.to_numeric(driver_df.lap_number, errors="coerce").max())
total_laps = max(current_lap+1, remaining_field)
current_lap_time = float(safe_value(row_at_lap, "lap_time_s", 90.0))
rolling_pace = float(safe_value(row_at_lap, "rolling_pace_s", current_lap_time))
state = RaceState(
    lap=int(current_lap), total_laps=int(total_laps), tyre_age=float(safe_value(row_at_lap, "tyre_age", 1)),
    compound=str(safe_value(row_at_lap, "compound", "MEDIUM")), current_lap_time_s=current_lap_time,
    rolling_pace_s=rolling_pace, position=float(safe_value(row_at_lap, "position", np.nan)),
    gap_to_ahead=float(safe_value(row_at_lap, "gap_to_ahead", np.nan)), gap_to_leader=float(safe_value(row_at_lap, "gap_to_leader", np.nan)),
    track_temp=float(safe_value(row_at_lap, "track_temp", np.nan)), air_temp=float(safe_value(row_at_lap, "air_temp", np.nan)),
    rainfall=float(safe_value(row_at_lap, "rainfall", 0.0)), track_status=float(safe_value(row_at_lap, "track_status", 1)),
    pit_loss_s=22.0, traffic_penalty_s=0.25)

current_pit_rows = driver_df[(pd.to_numeric(driver_df.lap_number, errors="coerce") <= current_lap) & driver_df.get("pit_in", pd.Series(False, index=driver_df.index)).fillna(False).astype(bool)] if "pit_in" in driver_df else pd.DataFrame()
last_pit = f"Lap {int(current_pit_rows.lap_number.max())}" if not current_pit_rows.empty else "No stop yet"
recommendation = recommend_window(state, bundle)
predicted_time, forecast_error = predict_next_lap({
    "lap_number": current_lap, "tyre_age": state.tyre_age, "compound": state.compound, "driver": driver,
    "stint": safe_value(row_at_lap, "stint", 1), "track_temp": state.track_temp, "air_temp": state.air_temp,
    "rainfall": state.rainfall, "position": state.position, "gap_to_ahead": state.gap_to_ahead,
    "gap_to_leader": state.gap_to_leader, "track_status": state.track_status,
    "lap_time_s": state.current_lap_time_s, "rolling_pace_s": state.rolling_pace_s}, bundle)

st.markdown("<div class='driver-strip'><div style='display:flex;gap:6px'><span class='driver-pill active'>"+driver+"</span><span class='driver-pill'>"+event+"</span></div><div class='event-tag'>"+event+"<span class='event-sub'>"+str(season)+" · STRATEGY CONTROL</span></div></div>", unsafe_allow_html=True)

if synthetic:
    st.info("Synthetic preview mode · Collect race sessions to replace this display with historical timing data.", icon="ℹ️")

# Compact top row, matching the reference screen's status strip.
top = st.columns([1.25, .83, .83, 1.06, 1.24], gap="small")
weather_text = "DRY" if state.rainfall == 0 else "RAIN"
temperature_text = f"{state.track_temp:.0f}°C track" if np.isfinite(state.track_temp) else "Track temp unavailable"
top[0].markdown(f"<div class='metric-card'><div class='metric-kicker'>Weather · {weather_text}</div><div class='metric-value'>{temperature_text}</div><div class='metric-note'>Air {state.air_temp:.0f}°C · {'No rain detected' if state.rainfall == 0 else 'Rain reported'}</div></div>", unsafe_allow_html=True)
pit_lap = recommendation["pit_lap"]
top[1].markdown(f"<div class='metric-card'><div class='metric-kicker'>Next pit window</div><div class='metric-value metric-accent'>Lap {pit_lap}</div><div class='metric-note'>{recommendation['strategy']}</div></div>", unsafe_allow_html=True)
top[2].markdown(f"<div class='metric-card'><div class='metric-kicker'>Last pit stop</div><div class='metric-value'>{last_pit}</div><div class='metric-note'>From recorded pit-in lap</div></div>", unsafe_allow_html=True)
top[3].markdown(f"<div class='metric-card'><div class='metric-kicker'>Tyre condition</div><div class='metric-value metric-accent'>{state.compound} · {state.tyre_age:.0f} LAPS</div><div class='metric-note'>Forecast {predicted_time:.2f}s ±{forecast_error:.1f}s</div></div>", unsafe_allow_html=True)
gap_ahead = f"{state.gap_to_ahead:.1f}s" if np.isfinite(state.gap_to_ahead) else "N/A"
gap_leader = f"{state.gap_to_leader:.1f}s" if np.isfinite(state.gap_to_leader) else "N/A"
position_text = f"P{int(state.position)}" if np.isfinite(state.position) else "Position N/A"
top[4].markdown(f"<div class='metric-card'><div class='metric-kicker'>Track position · {position_text}</div><div class='metric-note' style='margin-top:2px'><b style='color:#d51f39'>AHEAD</b> {gap_ahead} <span style='margin-left:12px'><b style='color:#777'>LEADER GAP</b> {gap_leader}</span></div><div class='metric-note'>Gap data when source provides it</div></div>", unsafe_allow_html=True)

page = st.session_state.page
if page == "DASHBOARD":
    left, right = st.columns([1.68, 1.0], gap="small")
    with left:
        with st.container(border=True):
            st.markdown(f"<div class='panel-title'>QUALIFYING / RACE CONTROL <span style='color:#999;font-size:9px'> · LAP {current_lap}</span></div>", unsafe_allow_html=True)
            race_cols = st.columns([.48, 1.52], gap="small")
            with race_cols[0]:
                position_value = f"P{int(state.position)}" if np.isfinite(state.position) else "—"
                st.markdown(f"<div style='padding:12px 0'><div class='position'>{position_value}</div><div class='position-note'>Current position</div><br><div class='data-label'>Pace now</div><div style='font:700 15px Barlow Condensed;color:#333;margin-top:3px'>{rolling_pace:.3f}s</div><div class='data-label' style='margin-top:12px'>Forecast</div><div style='font:700 15px Barlow Condensed;color:#d51f39;margin-top:3px'>{predicted_time:.3f}s</div><div class='position-note'>± {forecast_error:.1f}s</div></div>", unsafe_allow_html=True)
            with race_cols[1]:
                st.markdown("<div class='data-label'>Circuit profile · schematic</div>", unsafe_allow_html=True)
                st.markdown("""
<div class="track-wrap"><svg viewBox="0 0 660 185" width="100%" height="100%" role="img" aria-label="Race circuit schematic">
<path d="M72 135 L50 102 L61 65 L120 42 L186 48 L205 28 L295 34 L311 58 L370 61 L398 43 L465 45 L499 68 L542 65 L585 85 L572 113 L530 126 L506 151 L447 146 L414 124 L366 132 L332 151 L280 147 L244 128 L190 135 L151 157 L97 153 Z" fill="none" stroke="#d8dadd" stroke-width="16" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M72 135 L50 102 L61 65 L120 42 L186 48 L205 28 L295 34 L311 58 L370 61 L398 43 L465 45 L499 68 L542 65 L585 85 L572 113 L530 126 L506 151 L447 146 L414 124 L366 132 L332 151 L280 147 L244 128 L190 135 L151 157 L97 153 Z" fill="none" stroke="#26292d" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M206 28 L221 30 M309 55 L324 58 M493 65 L508 69 M411 121 L426 128 M238 126 L253 133" stroke="#dc1e3a" stroke-width="10" stroke-linecap="round"/>
<circle cx="370" cy="61" r="7" fill="#e21b3c" stroke="white" stroke-width="3"/><text x="382" y="51" fill="#e21b3c" font-size="11" font-family="Arial" font-weight="bold">PIT WALL</text>
<circle cx="72" cy="135" r="6" fill="#2a9e51" stroke="white" stroke-width="2"/><text x="76" y="174" fill="#888" font-size="10" font-family="Arial">START / FINISH</text>
<g font-family="Arial" font-size="9" font-weight="bold"><rect x="102" y="20" rx="4" width="52" height="18" fill="#3ea94d"/><text x="111" y="33" fill="white">DRS ZONE</text><rect x="496" y="151" rx="4" width="52" height="18" fill="#3ea94d"/><text x="505" y="164" fill="white">DRS ZONE</text></g>
</svg></div>""", unsafe_allow_html=True)
            st.markdown(f"<div class='panel-sub'>Next lap prediction <b style='color:#d51f39'>{predicted_time:.3f}s</b> · projected pace change <b>{predicted_time-rolling_pace:+.3f}s</b> · current compound <b>{state.compound}</b></div>", unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            st.markdown("<div class='panel-title'>DRIVER PROFILE</div>", unsafe_allow_html=True)
            profile_cols = st.columns([.83, 1.17], gap="small")
            with profile_cols[0]:
                st.markdown("""<div class="profile-art"><svg width="140" height="175" viewBox="0 0 140 175" aria-label="Driver illustration">
<ellipse cx="74" cy="40" rx="25" ry="31" fill="#f0cbb0"/><path d="M48 34 Q49 3 79 8 Q104 14 100 43 L91 33 L77 28 L60 40 Z" fill="#151515"/><path d="M43 71 Q70 55 102 72 L129 158 L20 158 Z" fill="#eeeeee"/><path d="M39 82 L69 91 L61 160 L28 158 Z M101 81 L72 91 L81 160 L114 158 Z" fill="#c80f2f"/><path d="M57 101 L84 101 L80 137 L62 137 Z" fill="#f2f2f2"/><path d="M67 96 L75 96 L72 125 Z" fill="#171717"/><text x="70" y="151" text-anchor="middle" fill="#7b0018" font-family="Arial" font-size="9" font-weight="bold">PITWALL</text>
</svg></div>""", unsafe_allow_html=True)
            with profile_cols[1]:
                st.markdown(f"<div class='driver-name'>{driver}</div><div class='profile-stat'><span>Race</span><b>{event}</b></div><div class='profile-stat'><span>Season</span><b>{season}</b></div><div class='profile-stat'><span>Position</span><b>{position_text}</b></div><div class='profile-stat'><span>Tyre</span><b>{state.compound} · {state.tyre_age:.0f} laps</b></div><div class='profile-stat'><span>Next lap</span><b>{predicted_time:.3f}s</b></div><div class='profile-stat'><span>Best available</span><b>{driver_df.lap_time_s.min():.3f}s</b></div>", unsafe_allow_html=True)

    bottom = st.columns([1.0, 1.02, 1.13], gap="small")
    with bottom[0]:
        with st.container(border=True):
            st.markdown("<div class='panel-title'>RACE & DRIVER INPUTS</div><div class='panel-sub'>Values available from the selected lap</div>", unsafe_allow_html=True)
            progress = min(100, max(0, 100*state.tyre_age/35))
            st.markdown(f"<div class='telemetry-row'><span>TYRE AGE</span><b>{state.tyre_age:.0f} laps</b></div><div class='bar'><i style='width:{progress:.1f}%'></i></div><div class='telemetry-row'><span>RACE DISTANCE</span><b>{current_lap} / {total_laps} laps</b></div><div class='bar'><i style='width:{100*current_lap/total_laps:.1f}%'></i></div><div class='telemetry-row'><span>PACE CHANGE FORECAST</span><b>{predicted_time-rolling_pace:+.3f}s</b></div><div class='bar'><i style='width:{min(100,max(8,50+(predicted_time-rolling_pace)*15)):.1f}%'></i></div><div class='telemetry-row'><span>PIT LOSS ASSUMPTION</span><b>{state.pit_loss_s:.1f}s</b></div>", unsafe_allow_html=True)
    with bottom[1]:
        with st.container(border=True):
            st.markdown("<div class='panel-title'>TYRE & TRACK CONDITIONS</div><div class='panel-sub'>Public timing feed · pressure telemetry is not available</div>", unsafe_allow_html=True)
            temp = state.track_temp if np.isfinite(state.track_temp) else 0
            age_pct = min(100, state.tyre_age*4)
            air = state.air_temp if np.isfinite(state.air_temp) else 0
            gauges = [("TRACK", f"{temp:.0f}°C" if temp else "N/A", max(5,min(95,temp*1.5)) if temp else 8),
                      ("AIR", f"{air:.0f}°C" if air else "N/A", max(5,min(95,air*2)) if air else 8),
                      ("TYRE AGE", f"{state.tyre_age:.0f} laps", age_pct),
                      ("RAIN", "WET" if state.rainfall else "DRY", 72 if state.rainfall else 10)]
            html = "<div class='gauge-grid'>"
            for label, value, pct in gauges:
                html += f"<div class='gauge'><div class='gauge-ring' style='--pct:{pct}%'><span>{value}</span></div><div class='gauge-copy'><b>{label}</b>{'Public feed' if label in ('TRACK','AIR') else 'Current stint'}</div></div>"
            html += "</div>"
            st.markdown(html, unsafe_allow_html=True)
    with bottom[2]:
        with st.container(border=True):
            st.markdown(f"<div class='live-scene'><div class='scene-grandstand'></div><div class='scene-car'></div><div class='live-label'>STRATEGY PULSE · LAP {current_lap}</div><div class='live-badge'>● SIMULATION</div><div class='scene-footer'>{recommendation['strategy']} · {recommendation['projected_remaining_s']:.0f}s projected remaining</div></div>", unsafe_allow_html=True)
    with st.expander("Pit-wall rationale", expanded=False):
        for reason in recommendation["rationale"]:
            st.write("• " + reason)

elif page == "CARS":
    st.markdown("<div class='section-title'>CAR TIMING</div><div class='section-sub'>Lap pace, tyre age and track position from this race</div>", unsafe_allow_html=True)
    st.plotly_chart(pace_chart(driver_df, driver, current_lap), use_container_width=True)
    st.dataframe(race_filter.sort_values("position" if "position" in race_filter else "lap_number")[ [c for c in ("driver", "position", "lap_number", "compound", "tyre_age", "lap_time_s", "gap_to_ahead", "gap_to_leader") if c in race_filter] ].drop_duplicates("driver", keep="last"), use_container_width=True, hide_index=True)
elif page == "WEATHER":
    st.markdown("<div class='section-title'>WEATHER CONDITIONS</div><div class='section-sub'>Lap aligned public weather observations, when available</div>", unsafe_allow_html=True)
    if "track_temp" in driver_df and driver_df.track_temp.notna().any():
        st.plotly_chart(px.line(driver_df, x="lap_number", y=[c for c in ("track_temp", "air_temp") if c in driver_df], markers=True, title="Temperature by lap"), use_container_width=True)
    st.dataframe(driver_df[[c for c in ("lap_number", "track_temp", "air_temp", "rainfall") if c in driver_df]], use_container_width=True, hide_index=True)
elif page == "TRACK":
    st.markdown("<div class='section-title'>TRACK & TYRE PROFILE</div><div class='section-sub'>Stint evolution and circuit pace</div>", unsafe_allow_html=True)
    st.plotly_chart(pace_chart(driver_df, driver, current_lap), use_container_width=True)
    st.plotly_chart(px.scatter(driver_df, x="tyre_age", y="lap_time_s", color="compound", title="Lap pace against tyre age"), use_container_width=True)
elif page == "GRID":
    st.markdown("<div class='section-title'>STARTING GRID / RUNNING ORDER</div><div class='section-sub'>Current positions available in selected race data</div>", unsafe_allow_html=True)
    order = race_filter.sort_values("position") if "position" in race_filter else race_filter
    st.dataframe(order.drop_duplicates("driver", keep="last")[[c for c in ("position", "driver", "lap_number", "lap_time_s", "gap_to_ahead", "gap_to_leader") if c in order]], use_container_width=True, hide_index=True)
elif page == "DRIVERS":
    st.markdown("<div class='section-title'>DRIVER COMPARISON</div><div class='section-sub'>Lap-level pace and strategy context</div>", unsafe_allow_html=True)
    st.plotly_chart(px.line(race_filter, x="lap_number", y="lap_time_s", color="driver", title="Driver pace by lap"), use_container_width=True)
elif page == "CONSTRUCTORS":
    st.markdown("<div class='section-title'>CONSTRUCTOR VIEW</div><div class='section-sub'>Driver pace summary for this event</div>", unsafe_allow_html=True)
    summary = race_filter.groupby("driver", as_index=False).agg(laps=("lap_number", "max"), mean_pace=("lap_time_s", "mean"), best_lap=("lap_time_s", "min"))
    st.dataframe(summary.sort_values("mean_pace"), use_container_width=True, hide_index=True)
elif page == "RACES":
    st.markdown("<div class='section-title'>RACE STRATEGY SIMULATOR</div><div class='section-sub'>Compare immediate, +3 lap, +5 lap and two stop scenarios</div>", unsafe_allow_html=True)
    scenarios = simulate(state, bundle=bundle)
    st.dataframe(scenarios, use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(scenarios, x="strategy", y="delta_to_best_s", color="stops", title="Projected time behind best strategy"), use_container_width=True)
    undercut = undercut_overcut(state, bundle)
    a,b,c = st.columns(3)
    a.metric("Undercut potential", f"{undercut['undercut_gain_s']:.1f}s")
    b.metric("Overcut potential", f"{undercut['overcut_gain_s']:.1f}s")
    c.metric("Strategy read", undercut["interpretation"])

