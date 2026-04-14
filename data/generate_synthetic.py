"""
generate_synthetic.py — Create synthetic OPW-style CSVs for smoke-testing.

Creates four CSV files under data_raw/ that match the schema expected by
preprocessing.py.  The data are physically plausible but entirely synthetic:
  - 70 stations, 15-min water level readings from 2017-01-01 to 2022-12-31
  - Hourly rainfall matched to each station
  - Random geology classes (karst / non_karst)
  - Random HydroSHEDS catchment descriptors

Usage
-----
python data/generate_synthetic.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

# Ensure project root is on path when run directly from data/ subdirectory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import (  # noqa: E402
    CATCHMENT_FILE,
    DATA_DIR,
    GEOLOGY_FILE,
    RAINFALL_FILE,
    SEED,
    WATER_LEVEL_FILE,
)

RNG = np.random.default_rng(SEED)
N_STATIONS = 70


def _station_ids(n: int = N_STATIONS) -> list[str]:
    return [f"ST{i:04d}" for i in range(1, n + 1)]


def _generate_water_levels(station_ids: list[str]) -> pd.DataFrame:
    """15-minute readings, 2017–2022, for each station."""
    times = pd.date_range("2017-01-01", "2022-12-31 23:45:00", freq="15min")
    rows = []
    for sid in station_ids:
        base_level = RNG.uniform(0.5, 4.0)
        seasonal   = 0.3 * np.sin(2 * np.pi * np.arange(len(times)) / (365.25 * 24 * 4))
        noise      = RNG.normal(0, 0.05, len(times))
        # Introduce ~5 % missing values
        level = base_level + seasonal + noise
        mask  = RNG.random(len(times)) < 0.05
        level[mask] = np.nan
        df = pd.DataFrame({
            "station_id":     sid,
            "datetime":       times,
            "water_level_m":  level,
        })
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def _generate_rainfall(station_ids: list[str]) -> pd.DataFrame:
    """Hourly rainfall, 2017–2022."""
    times = pd.date_range("2017-01-01", "2022-12-31 23:00:00", freq="h")
    rows = []
    for sid in station_ids:
        # Sparse positive rainfall with occasional heavy events
        rain = np.zeros(len(times))
        rain_mask = RNG.random(len(times)) < 0.15
        rain[rain_mask] = RNG.exponential(1.5, rain_mask.sum())
        df = pd.DataFrame({
            "station_id": sid,
            "datetime":   times,
            "rainfall_mm": rain,
        })
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def _generate_geology(station_ids: list[str]) -> pd.DataFrame:
    classes = RNG.choice(["karst", "non_karst"], size=len(station_ids), p=[0.3, 0.7])
    return pd.DataFrame({"station_id": station_ids, "geology_class": classes})


def _generate_catchment(station_ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "station_id":         station_ids,
        "catchment_area_km2": RNG.uniform(10, 2000, len(station_ids)),
        "mean_slope_deg":     RNG.uniform(0.5, 15.0, len(station_ids)),
        "baseflow_index":     RNG.uniform(0.1, 0.9,  len(station_ids)),
    })


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    ids = _station_ids()

    print(f"Generating synthetic data for {len(ids)} stations …")

    wl = _generate_water_levels(ids)
    wl.to_csv(WATER_LEVEL_FILE, index=False)
    print(f"  Water levels → {WATER_LEVEL_FILE}  ({len(wl):,} rows)")

    rain = _generate_rainfall(ids)
    rain.to_csv(RAINFALL_FILE, index=False)
    print(f"  Rainfall     → {RAINFALL_FILE}  ({len(rain):,} rows)")

    geo = _generate_geology(ids)
    geo.to_csv(GEOLOGY_FILE, index=False)
    print(f"  Geology      → {GEOLOGY_FILE}  ({len(geo)} rows)")

    catch = _generate_catchment(ids)
    catch.to_csv(CATCHMENT_FILE, index=False)
    print(f"  Catchment    → {CATCHMENT_FILE}  ({len(catch)} rows)")

    print("Done.")


if __name__ == "__main__":
    main()
