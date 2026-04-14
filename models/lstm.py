"""
LSTM baseline for river stage forecasting.

Architecture: 2-layer LSTM (hidden=64) with a lookback window of 24 hours.
Input features at each time step: [stage(t), rain(t)].
Output: stage(t+1) (single-step ahead forecast).
"""

from __future__ import annotations

import logging
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    CHECKPOINTS_DIR,
    LSTM_BATCH_SIZE,
    LSTM_EPOCHS,
    LSTM_HIDDEN,
    LSTM_LAYERS,
    LSTM_LOOKBACK,
    LSTM_LR,
    SEED,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset construction helpers
# ──────────────────────────────────────────────────────────────────────────────

def _make_sequences(
    stage: np.ndarray, rain: np.ndarray, lookback: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build sliding-window sequences.

    Returns
    -------
    X : shape (N-lookback, lookback, 2)   — [stage, rain] over lookback window
    y : shape (N-lookback,)               — stage one step ahead
    """
    X, y = [], []
    for i in range(lookback, len(stage)):
        X.append(np.stack([stage[i - lookback:i], rain[i - lookback:i]], axis=-1))
        y.append(stage[i])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────

class LSTMModel(nn.Module):
    """Two-layer LSTM for single-step river stage forecasting."""

    name = "LSTM"

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = LSTM_HIDDEN,
        num_layers: int = LSTM_LAYERS,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, input_size) → (batch,)"""
        out, _ = self.lstm(x)           # (batch, seq_len, hidden)
        out    = out[:, -1, :]          # last step
        return self.fc(out).squeeze(-1) # (batch,)


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────

def train_lstm(
    station_id: str,
    train_stage: np.ndarray,
    train_rain:  np.ndarray,
    val_stage:   np.ndarray,
    val_rain:    np.ndarray,
    lookback:    int = LSTM_LOOKBACK,
    epochs:      int = LSTM_EPOCHS,
    lr:          float = LSTM_LR,
    batch_size:  int = LSTM_BATCH_SIZE,
    device:      str = "cpu",
) -> LSTMModel:
    """Train an LSTMModel and return the best (lowest val loss) checkpoint."""

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    X_tr, y_tr = _make_sequences(train_stage, train_rain, lookback)
    X_va, y_va = _make_sequences(val_stage,   val_rain,   lookback)

    tr_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_tr), torch.from_numpy(y_tr)
        ),
        batch_size = batch_size,
        shuffle    = True,
    )

    model     = LSTMModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    ckpt_path     = os.path.join(CHECKPOINTS_DIR, f"lstm_{station_id}.pt")

    for epoch in range(1, epochs + 1):
        # ── Train ────────────────────────────────────────────────────────────
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # ── Validate ─────────────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(X_va).to(device)
            yv = torch.from_numpy(y_va).to(device)
            val_loss = criterion(model(xv), yv).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), ckpt_path)

        if epoch % 10 == 0:
            logger.debug(
                f"[LSTM/{station_id}] epoch {epoch}/{epochs}  "
                f"val_loss={val_loss:.6f}  best={best_val_loss:.6f}"
            )

    # Reload best weights
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    logger.info(
        f"[LSTM/{station_id}] Training complete. "
        f"Best val loss: {best_val_loss:.6f}"
    )
    return model


def predict_lstm(
    model:   LSTMModel,
    stage:   np.ndarray,
    rain:    np.ndarray,
    lookback: int = LSTM_LOOKBACK,
    device:  str = "cpu",
) -> np.ndarray:
    """Run inference and return predictions aligned with input length.

    The first `lookback` values are filled with NaN (no window available).
    """
    X, _ = _make_sequences(stage, rain, lookback)
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X).to(device)).cpu().numpy()
    # Pad to full length
    full = np.full(len(stage), np.nan, dtype=np.float32)
    full[lookback:] = preds
    return full
