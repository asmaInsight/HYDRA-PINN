"""
Leave-One-Station-Out (LOSO) experiment loop.

For each of the N stations:
  1. Train PINN on the remaining N-1 stations (pooled).
  2. Train per-station baselines (LSTM, XGBoost, Persistence) on that
     station's own training data only (they do not benefit from transfer).
  3. Evaluate all models on the held-out station's test set.
  4. Collect metrics and metadata.

Parallelisation note
--------------------
Set n_jobs > 1 to parallelise across held-out stations using joblib.
Each worker runs independently; GPU-based PINN training will contend if
n_jobs > number of GPUs, so CPU parallelism or single-GPU sequential is safer.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import LSTM_LOOKBACK, SEED
from data.preprocessing import StationDataset
from evaluation.metrics import compute_all_metrics
from models.lstm import LSTMModel, predict_lstm, train_lstm
from models.persistence import PersistenceModel
from models.pinn import PINNModel, train_pinn
from models.xgboost_model import XGBoostModel, train_xgboost

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Helper: pool multiple station datasets
# ──────────────────────────────────────────────────────────────────────────────

def _pool_stations(
    datasets: List[StationDataset], split: str = "train"
) -> tuple:
    """Concatenate X and y arrays across multiple StationDatasets."""
    Xs, ys = [], []
    for ds in datasets:
        X, y = ds.split_arrays(split)
        Xs.append(X)
        ys.append(y)
    return np.vstack(Xs), np.vstack(ys)


# ──────────────────────────────────────────────────────────────────────────────
# Single held-out station evaluation
# ──────────────────────────────────────────────────────────────────────────────

def _evaluate_one_station(
    held_out_id: str,
    all_datasets: Dict[str, StationDataset],
    pinn_epochs: int,
    device: str,
) -> List[dict]:
    """Train all models and compute test metrics for one held-out station."""
    np.random.seed(SEED)

    ds_held = all_datasets[held_out_id]
    train_pool = [ds for sid, ds in all_datasets.items() if sid != held_out_id]

    # ── Arrays ───────────────────────────────────────────────────────────────
    X_test,  y_test  = ds_held.split_arrays("test")
    X_train, y_train = ds_held.split_arrays("train")
    X_val,   y_val   = ds_held.split_arrays("val")

    test_stage_norm = y_test.ravel()

    # Inverse-transform for metric computation
    obs_physical = ds_held.inverse_stage(test_stage_norm)

    rows: List[dict] = []

    # ── Shared metadata ───────────────────────────────────────────────────────
    meta = {
        "station_id":         held_out_id,
        "geology_class":      ds_held.geology_class,
        "catchment_area_km2": ds_held.catchment_area_km2,
        "baseflow_index":     ds_held.baseflow_index,
        "data_sparse":        ds_held.data_sparse,
    }

    # ── 1. Persistence ────────────────────────────────────────────────────────
    logger.info(f"[{held_out_id}] Evaluating Persistence …")
    persist = PersistenceModel()
    pers_pred_norm = persist.predict(test_stage_norm)
    pers_pred_phys = ds_held.inverse_stage(pers_pred_norm)
    rows.append({
        **meta,
        "model": "Persistence",
        **compute_all_metrics(obs_physical, pers_pred_phys),
        "best_w_physics": np.nan,
    })

    # ── 2. LSTM (trained on held-out station's own data) ─────────────────────
    logger.info(f"[{held_out_id}] Training LSTM …")
    train_st  = ds_held.train["stage_norm"].values
    train_rn  = ds_held.train["rain_norm"].values
    val_st    = ds_held.val["stage_norm"].values
    val_rn    = ds_held.val["rain_norm"].values
    test_rn   = ds_held.test["rain_norm"].values

    lstm_model = train_lstm(
        station_id  = held_out_id,
        train_stage = train_st,
        train_rain  = train_rn,
        val_stage   = val_st,
        val_rain    = val_rn,
        device      = device,
    )
    lstm_pred_norm = predict_lstm(
        lstm_model, test_stage_norm, test_rn, device=device
    )
    lstm_pred_phys = ds_held.inverse_stage(lstm_pred_norm)
    rows.append({
        **meta,
        "model": "LSTM",
        **compute_all_metrics(obs_physical, lstm_pred_phys),
        "best_w_physics": np.nan,
    })

    # ── 3. XGBoost (own training data) ───────────────────────────────────────
    logger.info(f"[{held_out_id}] Training XGBoost …")
    xgb_model = train_xgboost(
        station_id  = held_out_id,
        train_stage = train_st,
        train_rain  = train_rn,
        val_stage   = val_st,
        val_rain    = val_rn,
    )
    xgb_pred_norm = xgb_model.predict(test_stage_norm, test_rn)
    xgb_pred_phys = ds_held.inverse_stage(xgb_pred_norm)
    rows.append({
        **meta,
        "model": "XGBoost",
        **compute_all_metrics(obs_physical, xgb_pred_phys),
        "best_w_physics": np.nan,
    })

    # ── 4. PINN (trained on all other stations, tested on held-out) ──────────
    logger.info(f"[{held_out_id}] Training PINN on {len(train_pool)} stations …")
    X_pool_train, y_pool_train = _pool_stations(train_pool, "train")
    X_pool_val,   y_pool_val   = _pool_stations(train_pool, "val")

    pinn_model, best_w, _ = train_pinn(
        station_id = held_out_id,
        X_train    = X_pool_train,
        y_train    = y_pool_train,
        X_val      = X_pool_val,
        y_val      = y_pool_val,
        X_test     = X_test,
        y_test     = y_test,
        epochs     = pinn_epochs,
    )

    pinn_pred_norm = pinn_model.predict(X_test)
    pinn_pred_phys = ds_held.inverse_stage(pinn_pred_norm)
    residuals      = pinn_model.physics_residual(X_test)

    rows.append({
        **meta,
        "model": "PINN",
        **compute_all_metrics(obs_physical, pinn_pred_phys, residuals),
        "best_w_physics": best_w,
    })

    logger.info(f"[{held_out_id}] Done.")
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Main LOSO loop
# ──────────────────────────────────────────────────────────────────────────────

def run_loso(
    all_datasets: Dict[str, StationDataset],
    pinn_epochs:  int = 10_000,
    n_jobs:       int = 1,
    device:       str = "cpu",
    station_ids:  Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Run the full LOSO evaluation loop.

    Parameters
    ----------
    all_datasets : dict from load_all_stations()
    pinn_epochs  : number of epochs for PINN training
    n_jobs       : joblib parallel workers (1 = sequential)
    device       : 'cpu' or 'cuda'
    station_ids  : subset of stations to evaluate (None = all)

    Returns
    -------
    DataFrame with one row per (station, model) pair.
    """
    ids = station_ids or sorted(all_datasets.keys())
    logger.info(f"LOSO loop: {len(ids)} held-out stations, n_jobs={n_jobs}")

    all_rows: List[dict] = []

    if n_jobs == 1:
        for i, sid in enumerate(ids, 1):
            logger.info(f"── LOSO {i}/{len(ids)}: held-out = {sid} ──")
            rows = _evaluate_one_station(
                sid, all_datasets, pinn_epochs, device
            )
            all_rows.extend(rows)
    else:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_evaluate_one_station)(
                sid, all_datasets, pinn_epochs, device
            )
            for sid in ids
        )
        for r in results:
            all_rows.extend(r)

    df = pd.DataFrame(all_rows)
    # Enforce column order
    col_order = [
        "station_id", "model",
        "mae", "nse", "kge", "prs",
        "best_w_physics",
        "geology_class", "catchment_area_km2", "baseflow_index",
        "data_sparse",
    ]
    df = df[[c for c in col_order if c in df.columns]]
    return df
