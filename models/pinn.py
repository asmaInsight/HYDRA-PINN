"""
Physics-Informed Neural Network (PINN) for river stage forecasting.

Physics constraint: 1-D kinematic wave equation
    ∂h/∂t + c · ∂h/∂x = α · r(t)

where
  h = water stage (network output)
  c = wave celerity  (learnable, init 0.5)
  α = rainfall-runoff coefficient (learnable, init 0.3)
  r(t) = rainfall forcing (input column 1)

Input to FNN: [time_norm, rain_norm]   (2 features)
Output:       [stage_norm]             (1 value)

The "spatial" dimension x is proxied by the rainfall input column — this is a
compact 1-D formulation where spatial heterogeneity is encoded as a forcing
term rather than an explicit coordinate.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Tuple

import deepxde as dde
import numpy as np
import torch

from config import (
    CHECKPOINTS_DIR,
    PHYSICS_WEIGHTS,
    PINN_ACTIVATION,
    PINN_ALPHA_INIT,
    PINN_C_INIT,
    PINN_EPOCHS,
    PINN_INITIALIZER,
    PINN_LAYERS,
    PINN_LR,
    SEED,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# PINN model class
# ──────────────────────────────────────────────────────────────────────────────

class PINNModel:
    """Wraps a DeepXDE PINN for a single station or multi-station training."""

    name = "PINN"

    def __init__(self, w_physics: float = 0.01) -> None:
        self.w_physics = w_physics

        # Learnable physical parameters — stored as nn.Parameters inside a
        # small nn.Module so they are picked up by the optimiser.
        self._params = _PhysicsParams(
            c_init     = PINN_C_INIT,
            alpha_init = PINN_ALPHA_INIT,
        )

        self._net: dde.nn.FNN | None = None
        self._model: dde.Model | None = None

    # ── Properties for convenience ────────────────────────────────────────────

    @property
    def c(self) -> float:
        return float(self._params.c.item())

    @property
    def alpha(self) -> float:
        return float(self._params.alpha.item())

    # ── Build ─────────────────────────────────────────────────────────────────

    def _build_network(self) -> dde.nn.FNN:
        return dde.nn.FNN(PINN_LAYERS, PINN_ACTIVATION, PINN_INITIALIZER)

    def _pde_residual(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Kinematic wave PDE residual.

        x[:,0] = time coordinate
        x[:,1] = rainfall forcing r(t)
        """
        dh_dt = dde.grad.jacobian(h, x, i=0, j=0)  # ∂h/∂t
        dh_dx = dde.grad.jacobian(h, x, i=0, j=1)  # ∂h/∂x (proxy via rain)
        residual = (
            dh_dt
            + self._params.c * dh_dx
            - self._params.alpha * x[:, 1:2]
        )
        return residual

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   np.ndarray,
        y_val:   np.ndarray,
        epochs:  int = PINN_EPOCHS,
        lr:      float = PINN_LR,
    ) -> Dict[str, list]:
        """Train the PINN and return per-epoch loss history."""
        torch.manual_seed(SEED)
        np.random.seed(SEED)

        self._net = self._build_network()

        # Attach learnable physics params to the network so DeepXDE's optimiser
        # includes them.
        self._net.register_parameter("c",     self._params.c)
        self._net.register_parameter("alpha", self._params.alpha)

        # ── DeepXDE geometry and data ────────────────────────────────────────
        # We treat the problem as a data-driven PDE over the 2-D domain
        # (time, rain).  Collocation points = training inputs.
        domain = dde.geometry.Rectangle(
            xmin = X_train.min(axis=0),
            xmax = X_train.max(axis=0),
        )

        observe_pts  = dde.icbc.PointSetBC(X_train, y_train, component=0)
        pde_function = self._pde_residual

        data = dde.data.PDE(
            geometry          = domain,
            pde               = pde_function,
            bcs               = [observe_pts],
            num_domain        = len(X_train),
            num_boundary      = 0,
            anchors           = X_train,
        )

        # ── Build model and compile ──────────────────────────────────────────
        self._model = dde.Model(data, self._net)
        self._model.compile(
            optimizer    = "adam",
            lr           = lr,
            loss_weights = [self.w_physics, 1.0],   # [PDE, BC/data]
        )

        history, _ = self._model.train(
            epochs           = epochs,
            display_every    = max(epochs // 20, 100),
        )

        loss_history = {
            "physics_loss": [row[0] for row in history.loss_train],
            "data_loss":    [row[1] for row in history.loss_train],
        }
        return loss_history

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return normalised stage predictions for input X (N, 2)."""
        if self._model is None:
            raise RuntimeError("Model has not been trained yet.")
        return self._model.predict(X).ravel()

    def physics_residual(self, X: np.ndarray) -> np.ndarray:
        """Compute PDE residual at each point in X."""
        if self._model is None:
            raise RuntimeError("Model has not been trained yet.")
        return self._model.predict(X, operator=self._pde_residual).ravel()

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, station_id: str) -> None:
        path = os.path.join(CHECKPOINTS_DIR, f"pinn_{station_id}_wp{self.w_physics}")
        if self._model is not None:
            self._model.save(path, verbose=0)
            logger.debug(f"[PINN/{station_id}] Saved checkpoint to {path}*")

    def load(self, station_id: str, w_physics: float) -> "PINNModel":
        path = os.path.join(CHECKPOINTS_DIR, f"pinn_{station_id}_wp{w_physics}")
        self._net = self._build_network()
        restore_path = f"{path}-{PINN_EPOCHS}.pt"
        self._net.load_state_dict(torch.load(restore_path, map_location="cpu"))
        self._net.eval()
        return self


# ──────────────────────────────────────────────────────────────────────────────
# Learnable physics parameters
# ──────────────────────────────────────────────────────────────────────────────

class _PhysicsParams(torch.nn.Module):
    """Holds learnable scalar physics parameters c and alpha."""

    def __init__(self, c_init: float, alpha_init: float) -> None:
        super().__init__()
        self.c     = torch.nn.Parameter(torch.tensor(c_init,     dtype=torch.float32))
        self.alpha = torch.nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))


# ──────────────────────────────────────────────────────────────────────────────
# Convenience training function with lambda sweep
# ──────────────────────────────────────────────────────────────────────────────

def train_pinn(
    station_id: str,
    X_train:    np.ndarray,
    y_train:    np.ndarray,
    X_val:      np.ndarray,
    y_val:      np.ndarray,
    X_test:     np.ndarray,
    y_test:     np.ndarray,
    epochs:     int   = PINN_EPOCHS,
    lr:         float = PINN_LR,
) -> Tuple[PINNModel, float, Dict[str, Dict[str, list]]]:
    """
    Train one PINN per physics weight candidate, select the best on val MAE.

    Returns
    -------
    best_model   : PINNModel trained with optimal w_physics
    best_w       : the optimal w_physics value
    all_histories: mapping w_physics → loss dict, for logging
    """
    best_model:   PINNModel | None = None
    best_w:       float            = PHYSICS_WEIGHTS[0]
    best_val_mae: float            = float("inf")
    all_histories: Dict[str, Dict[str, list]] = {}

    for w in PHYSICS_WEIGHTS:
        logger.info(f"[PINN/{station_id}] Training with w_physics={w} …")
        model = PINNModel(w_physics=w)
        history = model.fit(
            X_train, y_train, X_val, y_val, epochs=epochs, lr=lr
        )
        all_histories[str(w)] = history

        # Evaluate on validation set
        val_preds = model.predict(X_val)
        val_mae   = float(np.mean(np.abs(val_preds - y_val.ravel())))
        logger.info(
            f"[PINN/{station_id}] w_physics={w}  val_MAE={val_mae:.6f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_model   = model
            best_w       = w

        model.save(station_id)

    logger.info(
        f"[PINN/{station_id}] Best w_physics={best_w} "
        f"(val_MAE={best_val_mae:.6f})"
    )
    return best_model, best_w, all_histories
