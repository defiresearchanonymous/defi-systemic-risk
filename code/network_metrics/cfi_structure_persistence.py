import sys
from pathlib import Path
import os
from typing import List, Dict
import matplotlib as mpl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH, DATA_PATH

BASE_DIR = 
SRI_PATH = 
METRICS_PATH = 
NETWORK_TIMESERIES_PATH = 
OUTPUT_DIR = 

DATE_COL = "date"
COL_SRI = "CFI_PC1_z"
COL_AVG_STRENGTH = "avg_strength"
COL_LAMBDA_MAX = "lambda_max_net"
COL_STRONG_EDGE = "strong_edge_density_0p3"
COL_EIG_ENTROPY = "eig_entropy"
FORECAST_HORIZON =  

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.3,
})

def ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path)

def merge_sri_and_metrics(
    cfi_path: str,
    metrics_path: str,
    out_path: str,
    date_col: str = DATE_COL
) -> pd.DataFrame:

    cfi = pd.read_csv(cfi_path)
    if date_col not in cfi.columns:
        raise ValueError(f"WRONG.")

    cfi[date_col] = pd.to_datetime(cfi[date_col])
    cfi = cfi.sort_values(date_col).set_index(date_col)

    metrics = pd.read_csv(metrics_path)
    if date_col not in metrics.columns:
        raise ValueError(f"WRONG.")

    metrics[date_col] = pd.to_datetime(metrics[date_col])
    metrics = metrics.sort_values(date_col).set_index(date_col)

    df = metrics.join(cfi, how="inner")
    df.to_csv(out_path)
    return df

def add_future_columns(df: pd.DataFrame, cols: List[str], horizon: int) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[f"{c}_future_{horizon}d"] = out[c].shift(-horizon)
    return out

def run_ols(df: pd.DataFrame, y_col: str, x_cols: List[str], nw_lags: int = 5):
    y = df[y_col]
    X = sm.add_constant(df[x_cols])
    model = sm.OLS(y, X, missing="drop").fit(
        cov_type="HAC",
        cov_kwds={"maxlags": nw_lags},
    )
    return model

def plot_scatter(df: pd.DataFrame,
                 x_col: str,
                 y_col: str,
                 title: str,
                 outfile: str,
                 x_label: str = None,
                 y_label: str = None) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df[x_col], df[y_col], alpha=0.6)
    ax.set_xlabel(x_label or x_col)
    ax.set_ylabel(y_label or y_col)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outfile, dpi=200)
    plt.close(fig)

def main():
    ensure_dir(OUTPUT_DIR)
    combined = merge_cfi_and_metrics(
        cfi_path=CFI_PATH,
        metrics_path=METRICS_PATH,
        out_path=NETWORK_TIMESERIES_PATH,
        date_col=DATE_COL,
    )

    required_cols = [
        COL_SRI,
        COL_AVG_STRENGTH,
        COL_LAMBDA_MAX,
        COL_STRONG_EDGE,
        COL_EIG_ENTROPY,
    ]
    missing = [c for c in required_cols if c not in combined.columns]
    if missing:
        raise ValueError(f"Missing")

    core_cols = required_cols 
    panel = add_future_columns(combined, cols=core_cols + [COL_CFI], horizon=FORECAST_HORIZON)

    future_cols = [f"{c}_future_{FORECAST_HORIZON}d" for c in core_cols + [COL_CFI]]
    panel_reg = panel.dropna(subset=future_cols + [COL_CFI]).copy()

    panel_path = os.path.join(OUTPUT_DIR, f"panel_network_future_{FORECAST_HORIZON}d.csv")
    panel_reg.to_csv(panel_path)

    targets = {
        f"{COL_SRI}_future_{FORECAST_HORIZON}d":        "Future CFI",
        f"{COL_AVG_STRENGTH}_future_{FORECAST_HORIZON}d": "Future avg_strength",
        f"{COL_LAMBDA_MAX}_future_{FORECAST_HORIZON}d":   "Future lambda_max_net",
        f"{COL_STRONG_EDGE}_future_{FORECAST_HORIZON}d":  "Future strong_edge_density_0p3",
        f"{COL_EIG_ENTROPY}_future_{FORECAST_HORIZON}d":  "Future eig_entropy",
    }

    x_base = [COL_CFI]

    for y_col, label in targets.items():
        df_y = panel_reg.dropna(subset=[y_col, COL_CFI])

        model = run_ols(df_y, y_col=y_col, x_cols=x_base)
        print(model.summary())

        out_txt = os.path.join(
            OUTPUT_DIR,
            f"ols_{y_col}_on_CFI_{FORECAST_HORIZON}d.txt"
        )
        with open(out_txt, "w") as f:
            f.write(model.summary().as_text())

        out_fig = os.path.join(
            OUTPUT_DIR,
            f"fig_scatter_{y_col}_vs_CFI_{FORECAST_HORIZON}d.png"
        )
        plot_scatter(
            df=df_y,
            x_col=COL_CFI,
            y_col=y_col,
            title=f"{label} vs CFI_t (future {FORECAST_HORIZON}d)",
            outfile=out_fig,
            x_label="CFI_t",
            y_label=label,
        )

    extended_specs = {
        f"{COL_AVG_STRENGTH}_future_{FORECAST_HORIZON}d": COL_AVG_STRENGTH,
        f"{COL_LAMBDA_MAX}_future_{FORECAST_HORIZON}d":   COL_LAMBDA_MAX,
        f"{COL_STRONG_EDGE}_future_{FORECAST_HORIZON}d":  COL_STRONG_EDGE,
        f"{COL_EIG_ENTROPY}_future_{FORECAST_HORIZON}d":  COL_EIG_ENTROPY,
        f"{COL_SRI}_future_{FORECAST_HORIZON}d":          COL_SRI,
    }

    for y_col, own_col in extended_specs.items():
        if own_col == COL_CFI:
            x_cols = [COL_CFI]  
        else:
            x_cols = [own_col, COL_CFI]

        df_yx = panel_reg.dropna(subset=[y_col] + x_cols)

        model_ext = run_ols(df_yx, y_col=y_col, x_cols=x_cols)
        print(model_ext.summary())

        out_txt_ext = os.path.join(
            OUTPUT_DIR,
            f"ols_extended_{y_col}_on_{'_'.join(x_cols)}_{FORECAST_HORIZON}d.txt"
        )
        with open(out_txt_ext, "w") as f:
            f.write(model_ext.summary().as_text())

if __name__ == "__main__":
    main()
