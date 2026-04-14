"""
XGBoost baseline for river stage forecasting.

Features: lagged stage (t-1 … t-24) + lagged rainfall (t … t-6).
Target: stage at t.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from config import CHECKPOINTS_DIR, SEED, XGB_LAG_RAIN, XGB_LAG_STAGE, XGB_PARAMS

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ──────────────────────────────────────────────────────────────────────────────

def _build_features(stage: np.ndarray, rain: np.ndarray) -> pd.DataFrame:
    """Construct lag-feature matrix from 1-D arrays."""
    df = pd.DataFrame({"stage": stage, "rain": rain})
    for lag in XGB_LAG_STAGE:
        df[f"stage_lag{lag}"] = df["stage"].shift(lag)
    for lag in XGB_LAG_RAIN:
        df[f"rain_lag{lag}"] = df["rain"].shift(lag)
    # Drop rows that have NaN due to lagging
    df = df.dropna()
    return df


def _split_xy(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c.startswith(("stage_lag", "rain_lag"))]
    return df[feature_cols].values, df["stage"].values


# ──────────────────────────────────────────────────────────────────────────────
# Model wrapper
# ──────────────────────────────────────────────────────────────────────────────

class XGBoostModel:
    """Thin wrapper around xgb.XGBRegressor with lag-feature construction."""

    name = "XGBoost"

    def __init__(self) -> None:
        params = {**XGB_PARAMS, "random_state": SEED}
        self._model = xgb.XGBRegressor(**params)
        self._max_lag = max(max(XGB_LAG_STAGE), max(XGB_LAG_RAIN))

    def fit(
        self,
        train_stage: np.ndarray,
        train_rain:  np.ndarray,
        val_stage:   Optional[np.ndarray] = None,
        val_rain:    Optional[np.ndarray] = None,
    ) -> "XGBoostModel":
        df_tr = _build_features(train_stage, train_rain)
        X_tr, y_tr = _split_xy(df_tr)

        eval_set = None
        if val_stage is not None and val_rain is not None:
            df_va = _build_features(val_stage, val_rain)
            X_va, y_va = _split_xy(df_va)
            eval_set = [(X_va, y_va)]

        self._model.fit(
            X_tr, y_tr,
            eval_set          = eval_set,
            verbose           = False,
        )
        return self

    def predict(self, stage: np.ndarray, rain: np.ndarray) -> np.ndarray:
        """Return predictions aligned with input length.

        Leading rows that cannot be computed (insufficient history) are NaN.
        """
        df = _build_features(stage, rain)
        X, _ = _split_xy(df)
        preds = self._model.predict(X).astype(np.float32)
        # Pad front with NaN
        full = np.full(len(stage), np.nan, dtype=np.float32)
        full[len(stage) - len(preds):] = preds
        return full

    def save(self, station_id: str) -> None:
        path = os.path.join(CHECKPOINTS_DIR, f"xgb_{station_id}.json")
        self._model.save_model(path)
        logger.debug(f"[XGBoost/{station_id}] Saved to {path}")

    def load(self, station_id: str) -> "XGBoostModel":
        path = os.path.join(CHECKPOINTS_DIR, f"xgb_{station_id}.json")
        self._model.load_model(path)
        return self


def train_xgboost(
    station_id: str,
    train_stage: np.ndarray,
    train_rain:  np.ndarray,
    val_stage:   np.ndarray,
    val_rain:    np.ndarray,
) -> XGBoostModel:
    """Convenience function: build, fit, save, and return an XGBoostModel."""
    model = XGBoostModel()
    model.fit(train_stage, train_rain, val_stage, val_rain)
    model.save(station_id)
    logger.info(f"[XGBoost/{station_id}] Training complete.")
    return model
