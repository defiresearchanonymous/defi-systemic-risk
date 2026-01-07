import sys
import os
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import statsmodels.api as sm
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH, DATA_PATH
BASE_DIR = 

MARKET_XLSX_PATH = 
MARKET_DATE_COL =

TVL_PANEL_PATH =
TVL_DATE_COL =

SRI_PATH = 
SRI_DATE_COL = 
SRI_VALUE_COL = 

OUTPUT_DIR = 

TVL_VOL_WINDOW = 30

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 6,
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
        os.makedirs(path, exist_ok=True)

def load_market_data(path: str, date_col: str) -> pd.DataFrame:
    try:
            df = pd.read_excel(path, engine='openpyxl')
    except Exception as e:
        try:
            df = pd.read_excel(path, engine='xlrd')
        except Exception as e_xlrd:
            raise ValueError(f"WRONG: {e_xlrd}")
            
    if date_col not in df.columns:
        raise ValueError(f"market_data WRONG: '{date_col}'。")

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)

    required_cols = [
        "dlog_ETH_Price",
        "dlog_BTC_Price",
        "ethereum_Price_Vol_30d_annualized",
        "avg_gas_fee_eth_Ethereum",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    return df

def load_tvl_panel(path: str, date_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    required_cols = ["tvl", "dlog_TVL"]
    missing = [c for c in required_cols if c not in df.columns]
    return df

def load_sri(path: str,
             date_col: str = SRI_DATE_COL,
             sri_col: str = SRI_VALUE_COL) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".csv", ".txt"]:
        df = pd.read_csv(path)
    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        raise ValueError(f"No file: {ext}")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    df = df[[sri_col]].rename(columns={sri_col: "sri"})
    return df

def run_ols(df: pd.DataFrame, y_col: str, x_cols: List[str]):
    y = df[y_col]
    X = sm.add_constant(df[x_cols])
    model = sm.OLS(y, X).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": 5}
    )
    return model

def plot_timeseries_dual_axis(df: pd.DataFrame,
                              col_left: str,
                              col_right: str,
                              title: str,
                              left_label: str,
                              right_label: str,
                              outfile: str) -> None:
    fig, ax1 = plt.subplots(figsize=(3.5, 2.5), dpi=300)

    ax1.plot(df.index, df[col_left], label=left_label, color='navy', linestyle='-', linewidth=1.5)
    ax1.set_ylabel(left_label, color='navy')
    ax1.tick_params(axis="y", labelcolor='navy')
    ax1.tick_params(axis="x")

    ax2 = ax1.twinx()
    ax2.plot(df.index, df[col_right], label=right_label, color='darkred', linestyle='-', linewidth=1.0)
    ax2.set_ylabel(right_label, color='darkred')
    ax2.tick_params(axis="y", labelcolor='darkred')

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", fontsize=5.5)

    ax1.set_title(title, fontsize=7)
    ax1.set_xlabel("Date", fontsize=7)
    
    fig.tight_layout()
    fig.savefig(outfile, dpi=300, format='pdf', bbox_inches="tight")
    plt.close(fig)

def plot_scatter(df: pd.DataFrame,
                 x_col: str,
                 y_col: str,
                 title: str,
                 outfile: str,
                 x_label: str = None,
                 y_label: str = None) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=300)
    ax.scatter(df[x_col], df[y_col], alpha=0.6, color='gray', s=5)
    ax.set_xlabel(x_label or x_col)
    ax.set_ylabel(y_label or y_col)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outfile, dpi=300, format='pdf', bbox_inches="tight")
    plt.close(fig)

def main():
    ensure_dir(OUTPUT_DIR)
    market_df = load_market_data(MARKET_XLSX_PATH, MARKET_DATE_COL)
    tvl_df = load_tvl_panel(TVL_PANEL_PATH, TVL_DATE_COL)
    cfi_df = load_cfi
    tvl_df["tvl_rolling_vol_30d"] = tvl_df["dlog_TVL"].rolling(TVL_VOL_WINDOW).std()

    panel_market = market_df.join(cfi_df, how="inner")
    panel_tvl = tvl_df.join(cfi_df, how="inner")
    panel_tvl = panel_tvl.dropna(subset=["tvl_rolling_vol_30d", "cfi"])

    y_eth_vol = "ethereum_Price_Vol_30d_annualized"
    x_base = ["cfi"]
    panel_eth = panel_market.dropna(subset=[y_eth_vol, "cfi"]).copy()

    ols_eth_base = run_ols(panel_eth, y_col=y_eth_vol, x_cols=x_base)
    print(ols_eth_base.summary())
    with open(os.path.join(OUTPUT_DIR, "ols_eth_vol_cfi_baseline.txt"), "w") as f:
        f.write(ols_eth_base.summary().as_text())

    x_controls = ["cfi", "dlog_BTC_Price", "avg_gas_fee_eth_Ethereum"]
    panel_eth_ctrl = panel_eth.dropna(subset=x_controls).copy()
    if len(panel_eth_ctrl) > 0:
        ols_eth_ctrl = run_ols(panel_eth_ctrl, y_col=y_eth_vol, x_cols=x_controls)
        print(ols_eth_ctrl.summary())
        with open(os.path.join(OUTPUT_DIR, "ols_eth_vol_cfi_controls.txt"), "w") as f:
            f.write(ols_eth_ctrl.summary().as_text())

    plot_timeseries_dual_axis(
        df=panel_eth,
        col_left="cfi",
        col_right=y_eth_vol,
        title="CFI vs ETH 30d Realized Vol (Contemporaneous Monitoring)",
        left_label="CFI",
        right_label="ETH 30d Vol (annualized)",
        outfile=os.path.join(OUTPUT_DIR, "fig_cfi_vs_eth_vol.pdf"),
    )

    plot_scatter(
        df=panel_eth,
        x_col="sri",
        y_col=y_eth_vol,
        title="CFI vs ETH 30d Realized Vol (Scatter)",
        outfile=os.path.join(OUTPUT_DIR, "fig_scatter_cfi_eth_vol.pdf"),
        x_label="CFI",
        y_label="ETH 30d Vol (annualized)",
    )

    y_tvl_vol = "tvl_rolling_vol_30d"
    x_base_tvl = ["cfi"]
    panel_tvl_use = panel_tvl.dropna(subset=[y_tvl_vol, "cfi"]).copy()

    ols_tvl_base = run_ols(panel_tvl_use, y_col=y_tvl_vol, x_cols=x_base_tvl)
    print(ols_tvl_base.summary())
    with open(os.path.join(OUTPUT_DIR, "ols_tvl_vol_cfi_baseline.txt"), "w") as f:
        f.write(ols_tvl_base.summary().as_text())

    plot_timeseries_dual_axis(
        df=panel_tvl_use,
        col_left="cfi",
        col_right=y_tvl_vol,
        title="CFI vs TVL 30d Rolling Vol (Contemporaneous Monitoring)",
        left_label="CFI",
        right_label="TVL 30d Rolling Vol",
        outfile=
    )
  
    plot_scatter(
        df=panel_tvl_use,
        x_col="cfi",
        y_col=y_tvl_vol,
        title="CFI vs TVL 30d Rolling Vol (Scatter)",
        outfile=
        x_label="CFI",
        y_label="TVL 30d Rolling Vol",
    )

    combined = panel_eth[[y_eth_vol, "dlog_BTC_Price", "avg_gas_fee_eth_Ethereum", "cfi"]].join(
        panel_tvl_use[[y_tvl_vol, "tvl"]], how="inner", lsuffix="_eth", rsuffix="_tvl"
    )

    corr_cols = [
        "cfi",
        y_eth_vol,
        y_tvl_vol,
        "dlog_BTC_Price",
        "avg_gas_fee_eth_Ethereum",
    ]
    corr_cols = [c for c in corr_cols if c in combined.columns]

    corr_mat = combined[corr_cols].corr()
    corr_path = 
    corr_mat.to_csv(corr_path)

if __name__ == "__main__":
    main()
