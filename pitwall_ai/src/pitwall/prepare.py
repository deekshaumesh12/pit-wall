"""Normalize source-specific timing rows into a model-ready lap table."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CANONICAL_DATA, PROCESSED_DIR, RAW_DIR


def _seconds(series: pd.Series) -> pd.Series:
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds()
    return pd.to_timedelta(series, errors="coerce").dt.total_seconds()


def _fastf1_file(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False)
    def col(name, default=np.nan):
        return raw[name] if name in raw else pd.Series(default, index=raw.index)
    out = pd.DataFrame()
    out["season"] = pd.to_numeric(col("Season"), errors="coerce")
    out["event"] = col("EventName", path.stem)
    out["driver"] = col("Driver", "UNK").fillna("UNK").astype(str)
    out["lap_number"] = pd.to_numeric(col("LapNumber"), errors="coerce")
    out["lap_time_s"] = _seconds(col("LapTime"))
    out["tyre_age"] = pd.to_numeric(col("TyreLife"), errors="coerce")
    out["compound"] = col("Compound", "UNKNOWN").fillna("UNKNOWN").astype(str).str.upper()
    out["stint"] = pd.to_numeric(col("Stint"), errors="coerce")
    out["position"] = pd.to_numeric(col("Position"), errors="coerce")
    out["track_temp"] = pd.to_numeric(col("weather_TrackTemp"), errors="coerce")
    out["air_temp"] = pd.to_numeric(col("weather_AirTemp"), errors="coerce")
    out["rainfall"] = col("weather_Rainfall", False).map(
        lambda v: float(str(v).lower() in ("true", "1", "yes")) if pd.notna(v) else 0.0
    )
    out["track_status"] = pd.to_numeric(col("TrackStatus"), errors="coerce")
    out["gap_to_ahead"] = np.nan
    out["gap_to_leader"] = np.nan
    out["pit_in"] = col("PitInTime").notna()
    out["pit_out"] = col("PitOutTime").notna()
    out["source"] = "FastF1"
    return out


def _openf1_files() -> list[pd.DataFrame]:
    frames = []
    for laps_path in (RAW_DIR / "openf1").glob("*/laps.csv"):
        laps = pd.read_csv(laps_path)
        stints_path = laps_path.parent / "stints.csv"
        weather_path = laps_path.parent / "weather.csv"
        if "driver_number" not in laps or "lap_number" not in laps:
            continue
        laps["driver"] = laps["driver_number"].astype(str)
        laps["lap_time_s"] = pd.to_numeric(laps.get("lap_duration"), errors="coerce")
        if stints_path.exists():
            st = pd.read_csv(stints_path)
            if {"driver_number", "stint_number"}.issubset(st.columns):
                st = st.rename(columns={"driver_number": "driver"})
                st["driver"] = st["driver"].astype(str)
                laps["driver"] = laps["driver"].astype(str)
                laps = pd.merge_asof(
                    laps.sort_values("lap_number"), st.sort_values("lap_start"),
                    left_on="lap_number", right_on="lap_start", by="driver", direction="backward"
                )
                laps["compound"] = laps.get("compound", "UNKNOWN")
                laps["tyre_age"] = pd.to_numeric(laps.get("tyre_age_at_start"), errors="coerce") + (laps["lap_number"] - laps.get("lap_start", 0))
                laps["stint"] = laps.get("stint_number")
        # OpenF1 exposes running order and gaps as timestamped streams. Attach the
        # most recent observation before each lap start, never a future sample.
        laps["date_start"] = pd.to_datetime(laps.get("date_start"), errors="coerce", utc=True)
        for endpoint, mapping in (("position", {"position": "position"}),
                                  ("intervals", {"interval": "gap_to_ahead", "gap_to_leader": "gap_to_leader"})):
            stream_path = laps_path.parent / f"{endpoint}.csv"
            if not stream_path.exists() or "date_start" not in laps:
                continue
            stream = pd.read_csv(stream_path)
            if "date" not in stream or "driver_number" not in stream:
                continue
            stream["date"] = pd.to_datetime(stream["date"], errors="coerce", utc=True)
            stream["driver"] = stream["driver_number"].astype(str)
            stream = stream.rename(columns=mapping).dropna(subset=["date"])
            wanted = [c for c in mapping.values() if c in stream]
            if not wanted:
                continue
            left = laps.sort_values("date_start")
            right = stream[["date", "driver", *wanted]].sort_values("date")
            try:
                joined = pd.merge_asof(left, right, left_on="date_start", right_on="date", by="driver", direction="backward")
                for col in wanted:
                    if col in joined:
                        joined[col] = joined[col].combine_first(joined.get(f"{col}_y", pd.Series(index=joined.index, dtype=float)))
                laps = joined.drop(columns=[c for c in ("date_x", "date_y") if c in joined], errors="ignore")
            except (KeyError, ValueError):
                pass
        for col in ("track_temp", "air_temp"):
            laps[col] = np.nan
        if weather_path.exists():
            weather = pd.read_csv(weather_path)
            if not weather.empty and "track_temperature" in weather:
                laps["track_temp"] = weather["track_temperature"].iloc[0]
                laps["air_temp"] = weather.get("air_temperature", pd.Series([np.nan])).iloc[0]
        laps["season"] = pd.to_numeric(laps.get("meeting_key", np.nan), errors="coerce") * np.nan
        laps["event"] = f"OpenF1 session {laps_path.parent.name}"
        for col in ("position", "gap_to_ahead", "gap_to_leader"):
            if col not in laps:
                laps[col] = np.nan
        laps["track_status"] = np.nan
        laps["rainfall"] = 0.0
        laps["pit_in"] = False
        laps["pit_out"] = False
        laps["source"] = "OpenF1"
        frames.append(laps)
    return frames


def prepare_data() -> pd.DataFrame:
    frames = [_fastf1_file(p) for p in (RAW_DIR / "fastf1").glob("*_laps.csv")]
    frames.extend(_openf1_files())
    if not frames:
        raise FileNotFoundError("No FastF1/OpenF1 lap files found in data/raw. Collect data or run make_demo_data.py.")
    data = pd.concat(frames, ignore_index=True, sort=False)
    for col in ("lap_number", "lap_time_s", "tyre_age", "stint", "position", "track_temp", "air_temp", "rainfall", "track_status", "gap_to_ahead", "gap_to_leader"):
        if col not in data:
            data[col] = np.nan
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["event"] = data["event"].fillna("Unknown")
    data["driver"] = data["driver"].fillna("UNK").astype(str)
    data["compound"] = data.get("compound", pd.Series("UNKNOWN", index=data.index)).fillna("UNKNOWN").astype(str).str.upper()
    data["stint"] = data["stint"].fillna(1)
    data["tyre_age"] = data["tyre_age"].fillna(1)
    data = data.sort_values(["season", "event", "driver", "lap_number"], na_position="last")
    group = ["season", "event", "driver"]
    valid_pace = data["lap_time_s"].between(55, 220) & ~data["pit_in"].fillna(False) & ~data["pit_out"].fillna(False)
    data["clean_lap_time_s"] = data["lap_time_s"].where(valid_pace)
    # Rolling features only use current and prior laps, never future laps.
    data["rolling_pace_s"] = data.groupby(group, dropna=False)["clean_lap_time_s"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    data["next_lap_time_s"] = data.groupby(group, dropna=False)["clean_lap_time_s"].shift(-1)
    data["next_lap_delta_s"] = data["next_lap_time_s"] - data["rolling_pace_s"]
    data = data[data["clean_lap_time_s"].notna() & data["next_lap_time_s"].between(55, 220)]
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(CANONICAL_DATA, index=False)
    return data
