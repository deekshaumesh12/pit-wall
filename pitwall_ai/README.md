# PitWall AI — F1 Race Strategy Prediction & Optimization System

PitWall AI is a modular, data-driven prototype for forecasting lap pace and tyre degradation, then comparing pit strategies under explicit race-condition assumptions. It includes FastF1, OpenF1 and Jolpica collection adapters, a leakage-aware model workflow, scenario simulator, and a Streamlit dashboard.

> **Scope:** strategy estimates are decision-support prototypes, not live team-grade simulations. Public timing data does not expose fuel load, full car setup, exact tyre state or team traffic models. The simulator makes these limitations visible.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e .
python scripts/make_demo_data.py
streamlit run app.py
```

The dashboard starts with a deterministic, clearly labeled synthetic dataset so its views and simulator work before downloading any race data. It is not used to claim real-world model performance.

## Collect and train

```bash
pitwall collect --source fastf1 --seasons 2023 2024 2025
pitwall collect --source openf1 --session-key 9158
pitwall collect --source jolpica --seasons 2023 2024 2025
pitwall prepare
pitwall train
```

FastF1 provides lap timing, tyre/stint, position, weather and track status for supported sessions. OpenF1 is an optional session-key-based source (primarily 2023 onward); configure `OPENF1_BASE_URL` only if using a compatible endpoint. Jolpica supplies historical race metadata/results and pit-stop records, not detailed per-lap weather or tyre telemetry. Adapters save raw CSV/JSON under `data/raw/`; the preparation step builds the canonical lap table under `data/processed/`.

## Modeling and validation

Each feature row represents information available at the end of lap *n*, and targets the following lap's time and the next-lap pace change. Lap 1 and pit/out/in laps are excluded from training. Imputation and categorical encoding are fitted inside each model pipeline. Validation and test are separated by season (latest available seasons are held out), which reduces race/session leakage. Random Forest and HistGradientBoosting are compared; XGBoost is used when installed. Metrics include MAE, RMSE and R². Feature importance is saved with the model; SHAP is optional.

## Dashboard

The dashboard includes event/driver selection, stint pace and tyre-age charts, forecast laps, a next-stop window, one/two-stop and pit-now/+3/+5 comparisons, undercut/overcut estimates, model metrics, and recommendation rationale. Scenarios use weather, track position/gaps when available, pit loss, tyre age, remaining distance and user-adjustable traffic/pit-loss assumptions. Missing race-specific inputs are surfaced and replaced with editable defaults.

## Data and attribution

- FastF1 documentation: https://docs.fastf1.dev/
- OpenF1 API documentation: https://openf1.org/docs/
- Jolpica-F1 API (Ergast-compatible): https://api.jolpi.ca/ergast/f1/

Respect each provider's terms, rate limits and caching guidance. Raw and processed race data are excluded from git by default; retain source attribution when redistributing derived data.

## Repository layout

```text
app.py                 Streamlit application
src/pitwall/           collection, preparation, modeling, simulation
scripts/               data/demo utilities
data/raw/              downloaded source data (gitignored)
data/processed/        canonical lap dataset (gitignored)
models/                trained artifact and metrics (gitignored)
```
