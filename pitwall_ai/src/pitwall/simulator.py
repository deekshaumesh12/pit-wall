"""Race strategy scenario simulator using model forecasts and explicit assumptions."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model import predict_next_lap

PIT_LOSS_DEFAULT = 22.0


@dataclass
class RaceState:
    lap: int
    total_laps: int
    tyre_age: float
    compound: str
    current_lap_time_s: float
    rolling_pace_s: float
    position: float = np.nan
    gap_to_ahead: float = np.nan
    gap_to_leader: float = np.nan
    track_temp: float = np.nan
    air_temp: float = np.nan
    rainfall: float = 0.0
    track_status: float = 1.0
    pit_loss_s: float = PIT_LOSS_DEFAULT
    traffic_penalty_s: float = 0.0


def _features(state: RaceState, lap: int, age: float, compound: str, pace: float) -> dict:
    return {"lap_number": lap, "tyre_age": age, "stint": 1, "compound": compound, "driver": "selected", "track_temp": state.track_temp, "air_temp": state.air_temp, "rainfall": state.rainfall, "position": state.position, "gap_to_ahead": state.gap_to_ahead, "gap_to_leader": state.gap_to_leader, "track_status": state.track_status, "lap_time_s": pace, "rolling_pace_s": pace}


def _project_laps(state: RaceState, start_lap: int, compound: str, initial_age: int, traffic: float, bundle=None) -> list[float]:
    projected = []
    pace = state.rolling_pace_s
    age = initial_age
    for lap in range(start_lap, state.total_laps + 1):
        prediction, _ = predict_next_lap(_features(state, lap - 1, age, compound, pace), bundle)
        # Keep model path responsive to evolving tyre age and pace, with a bounded warm-up/deg curve.
        baseline = state.rolling_pace_s
        age_penalty = min(max(age - 1, 0) * {"SOFT": .055, "MEDIUM": .035, "HARD": .02}.get(compound.upper(), .04), 3.5)
        time_s = max(prediction, baseline + age_penalty) + traffic
        projected.append(float(time_s))
        pace = 0.72 * pace + 0.28 * time_s
        age += 1
    return projected


def simulate(state: RaceState, pit_offsets=(0, 3, 5), pit_loss_s=None, traffic_penalty_s=None, bundle=None) -> pd.DataFrame:
    """Compare one-stop windows and one/two-stop alternatives over remaining laps."""
    pit_loss = float(pit_loss_s if pit_loss_s is not None else state.pit_loss_s)
    traffic = float(traffic_penalty_s if traffic_penalty_s is not None else state.traffic_penalty_s)
    remaining = max(0, state.total_laps - state.lap)
    rows = []
    for offset in pit_offsets:
        pit_lap = min(state.total_laps, state.lap + int(offset))
        prefix = _project_laps(state, state.lap + 1, state.compound, int(state.tyre_age), traffic, bundle)[:max(0, pit_lap - state.lap)]
        post = _project_laps(state, pit_lap + 1, "HARD", 1, traffic, bundle)
        total = sum(prefix) + pit_loss + sum(post)
        rows.append({"strategy": f"One stop: pit in {offset} lap{'s' if offset != 1 else ''}", "pit_lap": pit_lap, "stops": 1, "projected_remaining_s": total, "delta_to_best_s": np.nan, "assumptions": f"{state.compound} until lap {pit_lap}, then HARD; pit loss {pit_loss:.1f}s; traffic {traffic:.1f}s/lap"})
    # Two-stop case: one stop now, second at roughly 65% of remaining distance.
    if remaining >= 12:
        first = max(state.lap + 1, state.lap + 1)
        second = state.lap + max(7, int(remaining * .58))
        first_segment = _project_laps(state, state.lap + 1, state.compound, int(state.tyre_age), traffic, bundle)[:first - state.lap]
        middle = _project_laps(state, first + 1, "MEDIUM", 1, traffic, bundle)[:max(0, second - first)]
        final = _project_laps(state, second + 1, "HARD", 1, traffic, bundle)
        rows.append({"strategy": "Two stops: MEDIUM then HARD", "pit_lap": first, "stops": 2, "projected_remaining_s": sum(first_segment) + sum(middle) + sum(final) + 2 * pit_loss, "delta_to_best_s": np.nan, "assumptions": f"MEDIUM at lap {first}, HARD at lap {second}; {2*pit_loss:.1f}s total pit loss; traffic {traffic:.1f}s/lap"})
    result = pd.DataFrame(rows)
    best = result.projected_remaining_s.min()
    result["delta_to_best_s"] = result.projected_remaining_s - best
    return result.sort_values("projected_remaining_s").reset_index(drop=True)


def recommend_window(state: RaceState, bundle=None) -> dict:
    scenarios = simulate(state, bundle=bundle)
    best = scenarios.iloc[0]
    rationale = [f"Lowest projected remaining time is {best.strategy} ({best.delta_to_best_s:.1f}s ahead of the next best scenario).", f"Pit-lane loss is modeled as {state.pit_loss_s:.1f}s; traffic penalty is {state.traffic_penalty_s:.1f}s per lap."]
    if state.tyre_age >= 20:
        rationale.append(f"Tyre age is high ({state.tyre_age:.0f} laps), increasing the value of an earlier stop.")
    if pd.notna(state.gap_to_ahead) and state.gap_to_ahead < state.pit_loss_s:
        rationale.append("The car ahead is within pit-loss range, so rejoining into traffic is a material undercut risk.")
    rationale.append("This is a scenario comparison, not a certainty: public data omits fuel load, exact tyre state and team traffic models.")
    return {"strategy": best.strategy, "pit_lap": int(best.pit_lap), "projected_remaining_s": float(best.projected_remaining_s), "scenarios": scenarios, "rationale": rationale}


def undercut_overcut(state: RaceState, bundle=None) -> dict:
    age = max(1, int(state.tyre_age))
    fresh, _ = predict_next_lap(_features(state, state.lap, 1, "MEDIUM", state.rolling_pace_s), bundle)
    worn, _ = predict_next_lap(_features(state, state.lap, age, state.compound, state.rolling_pace_s), bundle)
    undercut_gain = max(0.0, (worn - fresh) * 2.0 - state.pit_loss_s * 0.12 - state.traffic_penalty_s)
    overcut_gain = max(0.0, (fresh - worn) * 2.0 + (state.gap_to_ahead if pd.notna(state.gap_to_ahead) else 0) * 0.05)
    return {"undercut_gain_s": undercut_gain, "overcut_gain_s": overcut_gain, "interpretation": "Undercut favored" if undercut_gain > overcut_gain else "Overcut / track position favored"}
