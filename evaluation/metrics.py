"""
Standard hydrology evaluation metrics.

All functions accept 1-D numpy arrays of **physical units** (i.e. after
inverse-transforming normalised predictions) unless noted otherwise.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Individual metrics
# ──────────────────────────────────────────────────────────────────────────────

def nse(obs: np.ndarray, pred: np.ndarray) -> float:
    """Nash-Sutcliffe Efficiency.

    NSE = 1 means perfect.  NSE < 0 means worse than the mean model.

    Parameters
    ----------
    obs  : observed values (physical units)
    pred : predicted values (physical units), same shape
    """
    obs  = np.asarray(obs,  dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    # Drop aligned NaN pairs
    mask = ~(np.isnan(obs) | np.isnan(pred))
    obs, pred = obs[mask], pred[mask]
    if len(obs) == 0:
        return np.nan
    denom = np.sum((obs - np.mean(obs)) ** 2)
    if denom == 0.0:
        return np.nan
    return float(1.0 - np.sum((obs - pred) ** 2) / denom)


def kge(obs: np.ndarray, pred: np.ndarray) -> float:
    """Kling-Gupta Efficiency.

    KGE = 1 means perfect.  Decomposes into correlation, variability, bias.
    """
    obs  = np.asarray(obs,  dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    mask = ~(np.isnan(obs) | np.isnan(pred))
    obs, pred = obs[mask], pred[mask]
    if len(obs) < 2:
        return np.nan
    r     = np.corrcoef(obs, pred)[0, 1]
    alpha = np.std(pred)  / (np.std(obs)  + 1e-12)
    beta  = np.mean(pred) / (np.mean(obs) + 1e-12)
    return float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def mae(obs: np.ndarray, pred: np.ndarray) -> float:
    """Mean Absolute Error (same units as input)."""
    obs  = np.asarray(obs,  dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    mask = ~(np.isnan(obs) | np.isnan(pred))
    obs, pred = obs[mask], pred[mask]
    if len(obs) == 0:
        return np.nan
    return float(np.mean(np.abs(obs - pred)))


def physics_residual_score(
    residuals: Optional[np.ndarray],
) -> float:
    """Mean absolute PDE residual on a set of test points.

    Parameters
    ----------
    residuals : 1-D array of PDE residual values (dimensionless, normalised
                space).  Pass None for non-PINN models (returns NaN).
    """
    if residuals is None:
        return np.nan
    r = np.asarray(residuals, dtype=np.float64).ravel()
    r = r[~np.isnan(r)]
    return float(np.mean(np.abs(r))) if len(r) > 0 else np.nan


# ──────────────────────────────────────────────────────────────────────────────
# Convenience wrapper
# ──────────────────────────────────────────────────────────────────────────────

def compute_all_metrics(
    obs:       np.ndarray,
    pred:      np.ndarray,
    residuals: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute all four metrics in one call.

    Returns a dict with keys: mae, nse, kge, prs.
    """
    return {
        "mae": mae(obs, pred),
        "nse": nse(obs, pred),
        "kge": kge(obs, pred),
        "prs": physics_residual_score(residuals),
    }
