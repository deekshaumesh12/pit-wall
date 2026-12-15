from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
CANONICAL_DATA = PROCESSED_DIR / "laps.csv"
MODEL_PATH = MODEL_DIR / "pace_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

FEATURES = [
    "lap_number", "tyre_age", "stint", "compound", "driver",
    "track_temp", "air_temp", "rainfall", "position", "gap_to_ahead",
    "gap_to_leader", "track_status", "lap_time_s", "rolling_pace_s",
]
TARGET_TIME = "next_lap_time_s"
TARGET_DELTA = "next_lap_delta_s"
