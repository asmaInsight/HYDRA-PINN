"""
train.py — Single-station training entry point.

Usage examples
--------------
# Train all models for one station:
python train.py --station 25001 --device cpu

# PINN only:
python train.py --station 25001 --model pinn --epochs 5000

# All stations sequentially (quick smoke test):
python train.py --all --epochs 500
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
import torch

from config import PINN_EPOCHS, SEED
from data.preprocessing import load_all_stations
from models.lstm import predict_lstm, train_lstm
from models.persistence import PersistenceModel
from models.pinn import train_pinn
from models.xgboost_model import train_xgboost
from evaluation.metrics import compute_all_metrics

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt = "%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

torch.manual_seed(SEED)
np.random.seed(SEED)


# ──────────────────────────────────────────────────────────────────────────────

def _train_station(sid: str, datasets: dict, args: argparse.Namespace) -> None:
    """Train and evaluate all selected models for one station."""
    ds = datasets[sid]

    X_train, y_train = ds.split_arrays("train")
    X_val,   y_val   = ds.split_arrays("val")
    X_test,  y_test  = ds.split_arrays("test")

    train_st = ds.train["stage_norm"].values
    train_rn = ds.train["rain_norm"].values
    val_st   = ds.val["stage_norm"].values
    val_rn   = ds.val["rain_norm"].values
    test_st  = ds.test["stage_norm"].values
    test_rn  = ds.test["rain_norm"].values

    obs_phys = ds.inverse_stage(test_st)

    results = {}

    # ── Persistence ──────────────────────────────────────────────────────────
    if args.model in ("all", "persistence"):
        pers  = PersistenceModel()
        preds = ds.inverse_stage(pers.predict(test_st))
        results["Persistence"] = compute_all_metrics(obs_phys, preds)

    # ── XGBoost ───────────────────────────────────────────────────────────────
    if args.model in ("all", "xgboost"):
        xgb_m = train_xgboost(sid, train_st, train_rn, val_st, val_rn)
        preds  = ds.inverse_stage(xgb_m.predict(test_st, test_rn))
        results["XGBoost"] = compute_all_metrics(obs_phys, preds)

    # ── LSTM ──────────────────────────────────────────────────────────────────
    if args.model in ("all", "lstm"):
        lstm_m = train_lstm(
            sid, train_st, train_rn, val_st, val_rn, device=args.device
        )
        preds  = ds.inverse_stage(predict_lstm(lstm_m, test_st, test_rn, device=args.device))
        results["LSTM"] = compute_all_metrics(obs_phys, preds)

    # ── PINN ──────────────────────────────────────────────────────────────────
    if args.model in ("all", "pinn"):
        pinn_m, best_w, _ = train_pinn(
            sid, X_train, y_train, X_val, y_val, X_test, y_test,
            epochs=args.epochs,
        )
        preds     = ds.inverse_stage(pinn_m.predict(X_test))
        residuals = pinn_m.physics_residual(X_test)
        results["PINN"] = compute_all_metrics(obs_phys, preds, residuals)
        results["PINN"]["best_w_physics"] = best_w

    # ── Print summary ─────────────────────────────────────────────────────────
    logger.info(f"\n{'─'*55}")
    logger.info(f"  Station: {sid}  |  geology: {ds.geology_class}  "
                f"|  sparse: {ds.data_sparse}")
    logger.info(f"{'─'*55}")
    header = f"  {'Model':<14} {'MAE':>8} {'NSE':>8} {'KGE':>8} {'PRS':>8}"
    logger.info(header)
    for model_name, m in results.items():
        logger.info(
            f"  {model_name:<14} "
            f"{m.get('mae', float('nan')):8.4f} "
            f"{m.get('nse', float('nan')):8.4f} "
            f"{m.get('kge', float('nan')):8.4f} "
            f"{m.get('prs', float('nan')):8.4f}"
        )
    logger.info(f"{'─'*55}\n")


# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate models for one or all stations."
    )
    parser.add_argument("--station", type=str, default=None,
                        help="Station ID to train on (required unless --all).")
    parser.add_argument("--all", action="store_true",
                        help="Train on all available stations sequentially.")
    parser.add_argument("--model", type=str, default="all",
                        choices=["all", "persistence", "lstm", "xgboost", "pinn"],
                        help="Which model(s) to train.")
    parser.add_argument("--epochs", type=int, default=PINN_EPOCHS,
                        help="PINN training epochs.")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu",
                        help="PyTorch device.")
    args = parser.parse_args()

    if not args.station and not args.all:
        parser.error("Specify --station <id> or --all")

    logger.info("Loading datasets …")
    datasets = load_all_stations()

    if args.all:
        for sid in sorted(datasets.keys()):
            try:
                _train_station(sid, datasets, args)
            except Exception as exc:
                logger.error(f"[{sid}] Failed: {exc}", exc_info=True)
    else:
        if args.station not in datasets:
            logger.error(
                f"Station '{args.station}' not found. "
                f"Available: {sorted(datasets.keys())[:5]} …"
            )
            sys.exit(1)
        _train_station(args.station, datasets, args)


if __name__ == "__main__":
    main()
