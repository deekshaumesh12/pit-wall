"""Generate reproducible synthetic laps for an offline dashboard walkthrough."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pitwall.config import CANONICAL_DATA, PROCESSED_DIR

rng = np.random.default_rng(8)
rows = []
drivers = ["VER", "HAM", "LEC", "NOR", "ALO", "PIA"]
events = ["Bahrain", "Monaco", "Silverstone", "Monza"]
base = {driver: rng.uniform(88, 95) for driver in drivers}
records = []
for season in (2022, 2023, 2024, 2025):
    for event in events:
        for d_idx, driver in enumerate(drivers):
            compound = ["SOFT", "MEDIUM", "HARD"][d_idx % 3]
            stint = 1
            age = 0
            pace_base = base[driver] + rng.normal(0, 0.4)
            for lap in range(1, 53):
                if lap in (23, 24, 25):
                    stint += 1
                    compound = ["MEDIUM", "HARD", "SOFT"][d_idx % 3]
                    age = 0
                age += 1
                lap_time = pace_base + age * {"SOFT": .062, "MEDIUM": .038, "HARD": .024}[compound]
                lap_time += .10 * np.sin(lap / 4) + rng.normal(0, .20)
                records.append({"season": season, "event": event, "driver": driver, "lap_number": lap, "lap_time_s": lap_time,
                                "tyre_age": age, "compound": compound, "stint": stint,
                                "position": d_idx + 1, "track_temp": 32 + 8*np.sin(lap/52*np.pi), "air_temp": 27,
                                "rainfall": 0.0, "track_status": 1, "gap_to_ahead": 1.4 + d_idx*.4,
                                "gap_to_leader": d_idx*2.2, "pit_in": lap in (23, 24, 25), "pit_out": lap in (24, 25, 26), "source": "Synthetic demo"})
data = pd.DataFrame(records)
group = ["season", "event", "driver"]
clean = data.lap_time_s.where(~data.pit_in & ~data.pit_out)
data["rolling_pace_s"] = clean.groupby([data[c] for c in group]).transform(lambda x: x.rolling(3, min_periods=1).mean())
data["next_lap_time_s"] = clean.groupby([data[c] for c in group]).shift(-1)
data["next_lap_delta_s"] = data.next_lap_time_s - data.rolling_pace_s
data["clean_lap_time_s"] = clean
data = data[data.next_lap_time_s.notna() & data.clean_lap_time_s.notna()].copy()
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
data.to_csv(CANONICAL_DATA, index=False)
print(f"Wrote {len(data):,} synthetic rows to {CANONICAL_DATA}")
