"""Download optional public F1 data sources into data/raw."""
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

from .config import RAW_DIR


def _save(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def collect_fastf1(seasons: list[int]) -> int:
    """Collect supported race lap timing and weather using FastF1's cache."""
    import fastf1

    cache = RAW_DIR / "fastf1_cache"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    count = 0
    for year in seasons:
        try:
            schedule = fastf1.get_event_schedule(year, include_testing=False)
        except Exception as exc:
            print(f"{year}: schedule unavailable: {exc}")
            continue
        for _, event in schedule.iterrows():
            name = str(event.get("EventName", "event")).replace(" ", "_")
            try:
                session = fastf1.get_session(year, event["EventName"], "R")
                session.load(laps=True, telemetry=False, weather=True, messages=True)
                laps = session.laps.copy(deep=True)
                if laps.empty:
                    continue
                laps["EventName"] = event["EventName"]
                laps["Season"] = year
                # Weather values are aligned by FastF1 to the lap interval.
                try:
                    weather = session.laps.get_weather_data().reset_index(drop=True)
                    weather = weather.add_prefix("weather_")
                    laps = laps.reset_index(drop=True).join(weather)
                except Exception:
                    laps = laps.reset_index(drop=True)
                _save(laps, RAW_DIR / "fastf1" / f"{year}_{name}_laps.csv")
                count += len(laps)
                print(f"Saved {year} {event['EventName']}: {len(laps)} laps")
            except Exception as exc:
                print(f"Skipped {year} {event['EventName']}: {exc}")
    return count


def _openf1_get(endpoint: str, params: dict) -> list[dict]:
    base = os.getenv("OPENF1_BASE_URL", "https://api.openf1.org/v1").rstrip("/")
    response = requests.get(f"{base}/{endpoint}", params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def collect_openf1(session_key: int) -> int:
    """Collect an OpenF1 session's laps, stints, weather, pits and positions."""
    session_dir = RAW_DIR / "openf1" / str(session_key)
    rows = 0
    for endpoint in ("laps", "stints", "weather", "pit", "position", "intervals"):
        try:
            payload = _openf1_get(endpoint, {"session_key": session_key})
            _save(pd.DataFrame(payload), session_dir / f"{endpoint}.csv")
            rows += len(payload)
            print(f"OpenF1 {endpoint}: {len(payload)} rows")
            time.sleep(0.2)
        except requests.RequestException as exc:
            print(f"OpenF1 {endpoint} unavailable: {exc}")
    return rows


def collect_jolpica(seasons: list[int]) -> int:
    """Collect race metadata/results and pit-stop records from Jolpica."""
    base = "https://api.jolpi.ca/ergast/f1"
    total = 0
    for year in seasons:
        season_dir = RAW_DIR / "jolpica" / str(year)
        for endpoint in ("races", "pitstops"):
            url = f"{base}/{year}/{endpoint}.json?limit=1000"
            try:
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                races = response.json()["MRData"]["RaceTable"]["Races"]
                if endpoint == "pitstops":
                    payload = [{**stop, "season": year, "round": race.get("round"), "raceName": race.get("raceName"), "circuitId": race.get("Circuit", {}).get("circuitId")}
                               for race in races for stop in race.get("PitStops", [])]
                else:
                    payload = races
                _save(pd.json_normalize(payload), season_dir / f"{endpoint}.csv")
                total += len(payload)
                print(f"Jolpica {year} {endpoint}: {len(payload)} rows")
            except (requests.RequestException, KeyError, ValueError) as exc:
                print(f"Jolpica {year} {endpoint} unavailable: {exc}")
        time.sleep(0.15)
    return total


def write_collection_manifest(source: str, detail: dict) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = RAW_DIR / "collection_manifest.json"
    existing = json.loads(manifest.read_text()) if manifest.exists() else {}
    existing[source] = detail
    manifest.write_text(json.dumps(existing, indent=2))
