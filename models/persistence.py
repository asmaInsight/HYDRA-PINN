"""
Persistence baseline: h(t) = h(t-1).

Zero-effort lower-bound model.  Requires no training.
"""

from __future__ import annotations

import numpy as np


class PersistenceModel:
    """Predict the most recent observation as the next value."""

    name = "Persistence"

    def predict(self, y_obs: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        y_obs : shape (N,) or (N, 1) — observed (normalised) stage values

        Returns
        -------
        preds : shape (N,)
            Shifted by one step; first value is repeated.
        """
        y = np.asarray(y_obs).ravel()
        preds = np.empty_like(y)
        preds[0]  = y[0]
        preds[1:] = y[:-1]
        return preds
