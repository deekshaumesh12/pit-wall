"""Leakage-aware next-lap pace model training, evaluation and inference."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import FEATURES, METRICS_PATH, MODEL_DIR, MODEL_PATH, TARGET_TIME

NUMERIC = ["lap_number", "tyre_age", "stint", "track_temp", "air_temp", "rainfall", "position", "gap_to_ahead", "gap_to_leader", "track_status", "lap_time_s", "rolling_pace_s"]
CATEGORICAL = ["compound", "driver"]


def _pipeline(estimator):
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), NUMERIC),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ], sparse_threshold=0.0)
    return Pipeline([("features", prep), ("model", estimator)])


def _split_by_season(frame: pd.DataFrame):
    years = sorted(pd.to_numeric(frame["season"], errors="coerce").dropna().unique())
    if len(years) >= 3:
        return frame[frame.season.isin(years[:-2])], frame[frame.season.eq(years[-2])], frame[frame.season.eq(years[-1])], "chronological season holdout"
    if len(years) == 2:
        return frame[frame.season.eq(years[0])], frame[frame.season.eq(years[1])], frame[frame.season.eq(years[1])], "two-season holdout (validation/test share year; interpret metrics cautiously)"
    events = sorted(frame.event.astype(str).unique())
    if len(events) >= 3:
        return frame[frame.event.isin(events[:-2])], frame[frame.event.eq(events[-2])], frame[frame.event.eq(events[-1])], "event-group holdout"
    drivers = sorted(frame.driver.astype(str).unique())
    if len(drivers) >= 3:
        return frame[frame.driver.isin(drivers[:-2])], frame[frame.driver.eq(drivers[-2])], frame[frame.driver.eq(drivers[-1])], "driver-group fallback"
    raise ValueError("Need at least three seasons, events, or drivers for a grouped validation/test split.")


def train_model(data_path: Path | None = None) -> dict:
    path = data_path or (MODEL_DIR.parent / "processed" / "laps.csv")
    data = pd.read_csv(path).dropna(subset=[TARGET_TIME]).copy()
    train, valid, test, split_method = _split_by_season(data)
    if min(len(train), len(valid), len(test)) < 10:
        raise ValueError(f"Not enough rows in grouped splits (train={len(train)}, validation={len(valid)}, test={len(test)}). Collect more data.")
    models = {
        "Random Forest": _pipeline(RandomForestRegressor(n_estimators=250, min_samples_leaf=3, max_features=0.85, n_jobs=-1, random_state=42)),
        "Extra Trees": _pipeline(ExtraTreesRegressor(n_estimators=250, min_samples_leaf=3, max_features=0.85, n_jobs=-1, random_state=42)),
        "Hist Gradient Boosting": _pipeline(HistGradientBoostingRegressor(max_iter=180, learning_rate=0.06, l2_regularization=1.0, random_state=42)),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = _pipeline(XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85, objective="reg:squarederror", n_jobs=-1, random_state=42))
    except ImportError:
        pass
    scores, fitted = {}, {}
    for name, pipeline in models.items():
        pipeline.fit(train[FEATURES], train[TARGET_TIME])
        scores[name] = float(mean_absolute_error(valid[TARGET_TIME], pipeline.predict(valid[FEATURES])))
        fitted[name] = pipeline
    chosen_name = min(scores, key=scores.get)
    selected = fitted[chosen_name]
    y_test = test[TARGET_TIME]
    pred_test = selected.predict(test[FEATURES])
    metrics = {
        "selected_model": chosen_name,
        "selection_metric": "validation MAE (seconds)",
        "validation_mae_by_model_s": scores,
        "test": {"mae_s": float(mean_absolute_error(y_test, pred_test)), "rmse_s": float(mean_squared_error(y_test, pred_test) ** 0.5), "r2": float(r2_score(y_test, pred_test)), "rows": int(len(test))},
        "split_method": split_method,
        "rows": {"train": int(len(train)), "validation": int(len(valid)), "test": int(len(test))},
        "test_season_or_group": sorted(test.event.astype(str).unique().tolist()) if split_method == "event-group holdout" else sorted(pd.to_numeric(test.season, errors="coerce").dropna().unique().tolist()),
        "features": FEATURES,
        "caveat": "Public-data next-lap prediction; results depend on season coverage, missingness and data-source scope.",
    }
    refit = _pipeline(models[chosen_name].named_steps["model"])
    refit.fit(pd.concat([train, valid])[FEATURES], pd.concat([train, valid])[TARGET_TIME])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": refit, "features": FEATURES, "model_name": chosen_name, "uncertainty_s": scores[chosen_name]}, MODEL_PATH)
    pi = permutation_importance(selected, test[FEATURES], y_test, n_repeats=4, random_state=42, scoring="neg_mean_absolute_error", n_jobs=-1)
    metrics["permutation_importance"] = dict(sorted(zip(FEATURES, pi.importances_mean.tolist()), key=lambda item: item[1], reverse=True))
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def load_model(path: Path | None = None):
    path = path or MODEL_PATH
    return joblib.load(path) if path.exists() else None


def predict_next_lap(state: dict, bundle=None) -> tuple[float, float]:
    """Return next-lap seconds and a rough uncertainty estimate in seconds."""
    bundle = bundle or load_model()
    if bundle is None:
        pace = float(state.get("rolling_pace_s", state.get("lap_time_s", 90.0)))
        slope = {"SOFT": 0.075, "MEDIUM": 0.045, "HARD": 0.025}.get(str(state.get("compound", "MEDIUM")).upper(), 0.05)
        return pace + slope * max(float(state.get("tyre_age", 1)) - 1, 0), 1.8
    row = {key: state.get(key, np.nan) for key in FEATURES}
    return float(bundle["pipeline"].predict(pd.DataFrame([row]))[0]), float(bundle.get("uncertainty_s", 1.0))
