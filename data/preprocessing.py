"""
Data loading and preprocessing pipeline for the HYDRA-PINN experiment.

Responsibilities
----------------
- Load four CSV data sources (OPW stages, Met rainfall, GSI geology,
  HydroSHEDS catchment descriptors).
- Resample water level to hourly, merge with rainfall.
- Normalise both signals to [0, 1] with per-station min-max scalers.
- Split into train / val / test and flag data-sparse stations.
- Return a list of StationDataset objects consumed by the modelling code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from config import (
    CATCHMENT_FILE,
    DATA_SPARSE_THRESHOLD,
    GEOLOGY_FILE,
    RAINFALL_FILE,
    TRAIN_END,
    VAL_END,
    WATER_LEVEL_FILE,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Data container
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class StationDataset:
    """Holds all processed data and metadata for one gauging station."""

    station_id: str

    # Normalised DataFrames, each with columns [datetime, stage_norm, rain_norm]
    train: pd.DataFrame = field(repr=False)
    val:   pd.DataFrame = field(repr=False)
    test:  pd.DataFrame = field(repr=False)

    # Scalers for inverse-transforming predictions / observations
    stage_scaler: MinMaxScaler = field(repr=False)
    rain_scaler:  MinMaxScaler = field(repr=False)

    # Static metadata
    geology_class:      str   = "unknown"
    catchment_area_km2: float = np.nan
    mean_slope_deg:     float = np.nan
    baseflow_index:     float = np.nan
    data_sparse:        bool  = False

    def split_arrays(
        self, split: str = "train"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (X, y) arrays for the requested split.

        X shape: (N, 2)  — columns [time_norm, rain_norm]
        y shape: (N, 1)  — column  [stage_norm]

        time_norm is simply the fractional index within [0, 1] for the split,
        giving the network a smooth temporal coordinate.
        """
        df = {"train": self.train, "val": self.val, "test": self.test}[split]
        n = len(df)
        t_norm = np.linspace(0.0, 1.0, n, dtype=np.float32).reshape(-1, 1)
        rain   = df["rain_norm"].values.astype(np.float32).reshape(-1, 1)
        stage  = df["stage_norm"].values.astype(np.float32).reshape(-1, 1)
        X = np.hstack([t_norm, rain])
        return X, stage

    def inverse_stage(self, y_norm: np.ndarray) -> np.ndarray:
        """Inverse-transform a normalised stage array to physical units (m)."""
        return self.stage_scaler.inverse_transform(
            y_norm.reshape(-1, 1)
        ).ravel()


# ──────────────────────────────────────────────────────────────────────────────
# Raw data loaders
# ──────────────────────────────────────────────────────────────────────────────

def _load_water_levels() -> pd.DataFrame:
    """Load and parse OPW hourly stage CSV.

    Expected columns: station_id, datetime, water_level_m
    """
    df = pd.read_csv(WATER_LEVEL_FILE, parse_dates=["datetime"])
    df = df.rename(columns={"water_level_m": "stage"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.dropna(subset=["stage"])
    # Resample 15-min to hourly by averaging per station
    df = (
        df.set_index("datetime")
        .groupby("station_id")
        .resample("1h")["stage"]
        .mean()
        .reset_index()
    )
    return df


def _load_rainfall() -> pd.DataFrame:
    """Load Met Éireann hourly rainfall CSV.

    Expected columns: station_id, datetime, rainfall_mm
    """
    df = pd.read_csv(RAINFALL_FILE, parse_dates=["datetime"])
    df = df.rename(columns={"rainfall_mm": "rain"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df[["station_id", "datetime", "rain"]]


def _load_geology() -> pd.DataFrame:
    """Load GSI geology classification.

    Expected columns: station_id, geology_class  (karst | non_karst)
    """
    return pd.read_csv(GEOLOGY_FILE)[["station_id", "geology_class"]]


def _load_catchment() -> pd.DataFrame:
    """Load HydroSHEDS catchment descriptors.

    Expected columns: station_id, catchment_area_km2, mean_slope_deg,
                      baseflow_index
    """
    return pd.read_csv(CATCHMENT_FILE)[
        ["station_id", "catchment_area_km2", "mean_slope_deg", "baseflow_index"]
    ]


# ──────────────────────────────────────────────────────────────────────────────
# Per-station processing
# ──────────────────────────────────────────────────────────────────────────────

def _process_station(
    sid: str,
    merged: pd.DataFrame,
    geo_row: Optional[pd.Series],
    catch_row: Optional[pd.Series],
) -> StationDataset:
    """Normalise, split, and pack one station into a StationDataset."""

    df = merged.copy().sort_values("datetime").reset_index(drop=True)

    # ── Data-sparse check ────────────────────────────────────────────────────
    expected_hours = int(
        (df["datetime"].max() - df["datetime"].min()).total_seconds() / 3600
    ) + 1
    present_hours  = df["stage"].notna().sum()
    data_sparse    = (present_hours / max(expected_hours, 1)) < DATA_SPARSE_THRESHOLD

    # Fill small gaps (≤ 3 h) by linear interpolation
    df["stage"] = df["stage"].interpolate(method="linear", limit=3)
    df["rain"]  = df["rain"].fillna(0.0)
    df = df.dropna(subset=["stage"])

    # ── Train / val / test split ─────────────────────────────────────────────
    train_df = df[df["datetime"] <= TRAIN_END].copy()
    val_df   = df[(df["datetime"] > TRAIN_END) & (df["datetime"] <= VAL_END)].copy()
    test_df  = df[df["datetime"] > VAL_END].copy()

    # ── Min-max scalers fit on training data only ────────────────────────────
    stage_scaler = MinMaxScaler()
    rain_scaler  = MinMaxScaler()

    stage_scaler.fit(train_df[["stage"]])
    rain_scaler.fit(train_df[["rain"]])

    def _norm(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[["datetime"]].copy()
        out["stage_norm"] = stage_scaler.transform(frame[["stage"]]).ravel()
        out["rain_norm"]  = rain_scaler.transform(frame[["rain"]]).ravel()
        return out.reset_index(drop=True)

    # ── Static metadata ──────────────────────────────────────────────────────
    geology_class      = geo_row["geology_class"]   if geo_row is not None else "unknown"
    catchment_area_km2 = catch_row["catchment_area_km2"] if catch_row is not None else np.nan
    mean_slope_deg     = catch_row["mean_slope_deg"]     if catch_row is not None else np.nan
    baseflow_index     = catch_row["baseflow_index"]     if catch_row is not None else np.nan

    return StationDataset(
        station_id         = sid,
        train              = _norm(train_df),
        val                = _norm(val_df),
        test               = _norm(test_df),
        stage_scaler       = stage_scaler,
        rain_scaler        = rain_scaler,
        geology_class      = geology_class,
        catchment_area_km2 = catchment_area_km2,
        mean_slope_deg     = mean_slope_deg,
        baseflow_index     = baseflow_index,
        data_sparse        = data_sparse,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def load_all_stations() -> Dict[str, StationDataset]:
    """Load, merge, and preprocess all stations.

    Returns
    -------
    dict
        Mapping station_id → StationDataset, sorted by station_id.
    """
    logger.info("Loading raw data files …")
    wl    = _load_water_levels()
    rain  = _load_rainfall()
    geo   = _load_geology()
    catch = _load_catchment()

    # Index lookup tables for O(1) access
    geo_idx   = geo.set_index("station_id")
    catch_idx = catch.set_index("station_id")

    stations: Dict[str, StationDataset] = {}
    all_ids = sorted(wl["station_id"].unique())
    logger.info(f"Processing {len(all_ids)} stations …")

    for sid in all_ids:
        wl_s   = wl[wl["station_id"] == sid][["datetime", "stage"]]
        rain_s = rain[rain["station_id"] == sid][["datetime", "rain"]]

        if wl_s.empty:
            logger.warning(f"[{sid}] No water-level data — skipping.")
            continue

        merged = pd.merge(wl_s, rain_s, on="datetime", how="left")

        geo_row   = geo_idx.loc[sid]   if sid in geo_idx.index   else None
        catch_row = catch_idx.loc[sid] if sid in catch_idx.index else None

        try:
            ds = _process_station(sid, merged, geo_row, catch_row)
            stations[sid] = ds
            sparse_tag = " [sparse]" if ds.data_sparse else ""
            logger.debug(
                f"[{sid}] train={len(ds.train)} val={len(ds.val)} "
                f"test={len(ds.test)}{sparse_tag}"
            )
        except Exception as exc:
            logger.error(f"[{sid}] Processing failed: {exc}")

    logger.info(f"Loaded {len(stations)} stations successfully.")
    return stations
