"""
Global configuration for the HYDRA-PINN river stage forecasting experiment.
"""

import os

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42

# ── DeepXDE backend ────────────────────────────────────────────────────────────
os.environ["DDE_BACKEND"] = "pytorch"

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_raw")          # raw input CSVs
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
CHECKPOINTS_DIR = os.path.join(RESULTS_DIR, "checkpoints")

for _d in (RESULTS_DIR, FIGURES_DIR, CHECKPOINTS_DIR):
    os.makedirs(_d, exist_ok=True)

# ── Data file names (place CSVs under DATA_DIR) ────────────────────────────────
WATER_LEVEL_FILE = os.path.join(DATA_DIR, "opw_water_levels.csv")
RAINFALL_FILE    = os.path.join(DATA_DIR, "met_rainfall.csv")
GEOLOGY_FILE     = os.path.join(DATA_DIR, "gsi_geology.csv")
CATCHMENT_FILE   = os.path.join(DATA_DIR, "hydrosheds_catchment.csv")

# ── Train / val / test splits ─────────────────────────────────────────────────
TRAIN_END = "2020-12-31 23:00:00"
VAL_END   = "2021-12-31 23:00:00"
# Test = 2022

# ── Data-sparse threshold ──────────────────────────────────────────────────────
DATA_SPARSE_THRESHOLD = 0.70   # fraction of expected hourly timestamps

# ── PINN architecture ──────────────────────────────────────────────────────────
PINN_LAYERS       = [2, 64, 64, 64, 1]
PINN_ACTIVATION   = "tanh"
PINN_INITIALIZER  = "Glorot uniform"
PINN_C_INIT       = 0.5    # initial wave celerity
PINN_ALPHA_INIT   = 0.3    # initial rainfall-runoff coefficient
PINN_EPOCHS       = 10_000
PINN_LR           = 1e-3

# Physics weight candidates — one run per lambda, best is kept
PHYSICS_WEIGHTS = [0.001, 0.01, 0.1]

# ── LSTM ───────────────────────────────────────────────────────────────────────
LSTM_LOOKBACK     = 24   # hours
LSTM_HIDDEN       = 64
LSTM_LAYERS       = 2
LSTM_EPOCHS       = 100
LSTM_LR           = 1e-3
LSTM_BATCH_SIZE   = 256

# ── XGBoost ───────────────────────────────────────────────────────────────────
XGB_LAG_STAGE    = list(range(1, 25))   # t-1 … t-24
XGB_LAG_RAIN     = list(range(0, 7))    # t … t-6
XGB_PARAMS       = {
    "n_estimators":   300,
    "max_depth":      6,
    "learning_rate":  0.05,
    "subsample":      0.8,
    "random_state":   SEED,
    "n_jobs":         -1,
}
