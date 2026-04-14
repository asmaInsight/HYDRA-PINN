"""
All result figures and summary tables for the HYDRA-PINN experiment.

Figure 1 — Boxplot of NSE scores per model across all stations
Figure 2 — Scatter: NSE improvement (PINN vs LSTM) vs baseflow index,
           coloured by karst / non-karst
Figure 3 — Example hydrographs for one karst and one non-karst station
           (observed vs PINN vs LSTM)

Tables    — Mean metrics per model (Table 1)
           PINN vs LSTM by catchment type (Table 2)
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from config import FIGURES_DIR, RESULTS_DIR

logger = logging.getLogger(__name__)

# ── Style ──────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
PALETTE = {"Persistence": "#aec6cf", "LSTM": "#77dd77", "XGBoost": "#ffb347", "PINN": "#d45f5f"}
MARKER  = {"karst": "^", "non_karst": "o", "unknown": "s"}


# ──────────────────────────────────────────────────────────────────────────────
# Figure 1 — NSE boxplot
# ──────────────────────────────────────────────────────────────────────────────

def plot_nse_boxplot(metrics_df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Boxplot of NSE scores per model across all stations."""
    fig, ax = plt.subplots(figsize=(8, 5))

    model_order = ["Persistence", "XGBoost", "LSTM", "PINN"]
    present     = [m for m in model_order if m in metrics_df["model"].unique()]

    data   = [metrics_df.loc[metrics_df["model"] == m, "nse"].dropna().values for m in present]
    colors = [PALETTE.get(m, "#bbbbbb") for m in present]

    bp = ax.boxplot(
        data,
        labels    = present,
        patch_artist = True,
        medianprops  = dict(color="black", linewidth=2),
        whiskerprops = dict(linewidth=1.2),
        capprops     = dict(linewidth=1.2),
        flierprops   = dict(marker="o", markersize=3, alpha=0.5),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)

    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8, label="NSE = 0 (mean model)")
    ax.set_ylabel("Nash-Sutcliffe Efficiency (NSE)")
    ax.set_title("NSE Distribution Across 70 Stations")
    ax.legend(fontsize=9)

    fig.tight_layout()
    if save:
        path = os.path.join(FIGURES_DIR, "fig1_boxplot_nse.png")
        fig.savefig(path, dpi=150)
        logger.info(f"Saved {path}")
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Figure 2 — NSE improvement scatter
# ──────────────────────────────────────────────────────────────────────────────

def plot_nse_improvement_scatter(
    metrics_df: pd.DataFrame, save: bool = True
) -> plt.Figure:
    """Scatter of (PINN NSE − LSTM NSE) vs baseflow index, by geology."""

    pinn_df = metrics_df[metrics_df["model"] == "PINN"].set_index("station_id")
    lstm_df = metrics_df[metrics_df["model"] == "LSTM"].set_index("station_id")
    shared  = pinn_df.index.intersection(lstm_df.index)

    if shared.empty:
        logger.warning("No shared stations between PINN and LSTM results — skipping Figure 2.")
        return plt.figure()

    df = pd.DataFrame({
        "nse_improvement": pinn_df.loc[shared, "nse"] - lstm_df.loc[shared, "nse"],
        "baseflow_index":  pinn_df.loc[shared, "baseflow_index"],
        "geology_class":   pinn_df.loc[shared, "geology_class"],
    }).dropna(subset=["baseflow_index", "nse_improvement"])

    fig, ax = plt.subplots(figsize=(8, 6))

    geology_types = df["geology_class"].unique()
    for geo in geology_types:
        sub = df[df["geology_class"] == geo]
        color = "#e06c75" if geo == "karst" else "#61afef"
        marker = MARKER.get(geo, "o")
        ax.scatter(
            sub["baseflow_index"],
            sub["nse_improvement"],
            label  = geo.replace("_", " ").title(),
            color  = color,
            marker = marker,
            alpha  = 0.75,
            s      = 60,
            edgecolors = "white",
            linewidths = 0.5,
        )

    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Baseflow Index")
    ax.set_ylabel("NSE Improvement (PINN − LSTM)")
    ax.set_title("PINN vs LSTM NSE Improvement by Catchment Type")
    ax.legend(title="Geology", framealpha=0.9)

    fig.tight_layout()
    if save:
        path = os.path.join(FIGURES_DIR, "fig2_scatter_improvement.png")
        fig.savefig(path, dpi=150)
        logger.info(f"Saved {path}")
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Figure 3 — Example hydrographs
# ──────────────────────────────────────────────────────────────────────────────

def plot_hydrographs(
    hydrograph_data: Dict[str, Dict[str, np.ndarray]],
    datetime_index:  Dict[str, np.ndarray],
    save:            bool = True,
) -> plt.Figure:
    """
    Plot observed vs PINN vs LSTM for two example stations.

    Parameters
    ----------
    hydrograph_data : {station_id: {"obs": arr, "PINN": arr, "LSTM": arr}}
    datetime_index  : {station_id: array of datetime64}
    """
    station_ids = list(hydrograph_data.keys())[:2]   # at most two panels

    n_panels = len(station_ids)
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 4 * n_panels), sharex=False)
    if n_panels == 1:
        axes = [axes]

    for ax, sid in zip(axes, station_ids):
        data = hydrograph_data[sid]
        dt   = datetime_index.get(sid, np.arange(len(data["obs"])))

        ax.plot(dt, data["obs"],  color="black",   linewidth=1.2,  label="Observed",  zorder=3)
        ax.plot(dt, data["LSTM"], color="#77dd77",  linewidth=1.0,  label="LSTM",      zorder=2, linestyle="--")
        ax.plot(dt, data["PINN"], color="#d45f5f",  linewidth=1.0,  label="PINN",      zorder=2, linestyle="-.")

        ax.set_ylabel("Water Stage (m)")
        ax.set_title(f"Station {sid}")
        ax.legend(loc="upper right", fontsize=9)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(8))
        fig.autofmt_xdate()

    fig.suptitle("Observed vs PINN vs LSTM — Test Period (2022)", y=1.01, fontsize=13)
    fig.tight_layout()
    if save:
        path = os.path.join(FIGURES_DIR, "fig3_hydrographs.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved {path}")
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Tables
# ──────────────────────────────────────────────────────────────────────────────

def save_results_tables(metrics_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute and save Table 1 (mean metrics per model) and
    Table 2 (PINN vs LSTM by catchment type).

    Returns both DataFrames.
    """
    # ── Table 1 ───────────────────────────────────────────────────────────────
    table1 = (
        metrics_df
        .groupby("model")[["mae", "nse", "kge", "prs"]]
        .mean()
        .round(4)
        .reset_index()
    )
    model_order = ["Persistence", "XGBoost", "LSTM", "PINN"]
    table1["_order"] = table1["model"].map(
        {m: i for i, m in enumerate(model_order)}
    ).fillna(99)
    table1 = table1.sort_values("_order").drop(columns="_order")
    table1.columns = ["Model", "MAE", "NSE", "KGE", "PRS"]

    t1_path = os.path.join(RESULTS_DIR, "table1_mean_metrics.csv")
    table1.to_csv(t1_path, index=False)
    logger.info(f"Saved {t1_path}")

    # ── Table 2 ───────────────────────────────────────────────────────────────
    pinn = metrics_df[metrics_df["model"] == "PINN"][
        ["station_id", "geology_class", "mae", "nse"]
    ].rename(columns={"mae": "pinn_mae", "nse": "pinn_nse"})

    lstm = metrics_df[metrics_df["model"] == "LSTM"][
        ["station_id", "mae", "nse"]
    ].rename(columns={"mae": "lstm_mae", "nse": "lstm_nse"})

    joined = pinn.merge(lstm, on="station_id")

    table2 = (
        joined
        .groupby("geology_class")[["pinn_mae", "lstm_mae", "pinn_nse", "lstm_nse"]]
        .mean()
        .round(4)
        .reset_index()
    )
    table2.columns = ["Catchment Type", "PINN MAE", "LSTM MAE", "PINN NSE", "LSTM NSE"]

    t2_path = os.path.join(RESULTS_DIR, "table2_pinn_vs_lstm_by_type.csv")
    table2.to_csv(t2_path, index=False)
    logger.info(f"Saved {t2_path}")

    return table1, table2
