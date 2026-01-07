import sys
import os
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import Logit

sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH, DATA_PATH

BASE_DIR = 

MARKET_XLSX_PATH = 
MARKET_DATE_COL = 

TVL_PANEL_PATH = 
TVL_DATE_COL =

CFI_PATH =
CFI_DATE_COL = 
CFI_VALUE_COL = 

OUTPUT_DIR = 
CRASH_THRESHOLD = 0.05  


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def load_market_data(path: Path, date_col: str) -> pd.DataFrame:
    try:
        df = pd.read_excel(path, engine='openpyxl')
    except Exception:
        df = pd.read_excel(path)
    df[date_col] = pd.to_datetime(df[date_col])
    return df.sort_values(date_col).set_index(date_col)

def load_tvl_panel(path: Path, date_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col])
    return df.sort_values(date_col).set_index(date_col)

def load_sri(path: Path, date_col: str, cfi_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    return df[[cfi_col]].rename(columns={sri_col: "cfi"})

def run_logit(df: pd.DataFrame, y_col: str, x_cols: List[str]):
    y = df[y_col]
    X = sm.add_constant(df[x_cols])
    model = Logit(y, X).fit()
    return model

def main():
    ensure_dir(OUTPUT_DIR)

    market_df = load_market_data(MARKET_XLSX_PATH, MARKET_DATE_COL)
    tvl_df = load_tvl_panel(TVL_PANEL_PATH, TVL_DATE_COL)
    cfi_df = load_sri(CFI_PATH, CFI_DATE_COL, CFI_VALUE_COL)

    panel_combined = tvl_df[["dlog_TVL"]].join(sri_df, how="inner")

    control_cols = ["ethereum_Price_Vol_30d_annualized", "avg_gas_fee_eth_Ethereum"]
    panel_combined = panel_combined.join(market_df[control_cols], how="inner")
    
    panel_combined = panel_combined.dropna().copy()
    dlog_tvl_series = panel_combined["dlog_TVL"]
    crash_threshold_value = dlog_tvl_series.quantile(CRASH_THRESHOLD)

    panel_combined["TVL_Crash"] = (dlog_tvl_series <= crash_threshold_value).astype(int)
    n_crash_events = panel_combined["TVL_Crash"].sum()
    y_crash = "TVL_Crash"
    x_base = ["cfi"]
    logit_base = run_logit(panel_combined, y_col=y_crash, x_cols=x_base)
    
    outfile_base = OUTPUT_DIR / "logit_tvl_crash_sri_baseline.txt"
    with open(outfile_base, "w") as f:
        f.write(logit_base.summary().as_text())

    x_controls = ["cfi"] + control_cols
    logit_ctrl = run_logit(panel_combined, y_col=y_crash, x_cols=x_controls)
    
    outfile_ctrl = OUTPUT_DIR / "logit_tvl_crash_cfi_controls.txt"
    with open(outfile_ctrl, "w") as f:
        f.write(logit_ctrl.summary().as_text())

if __name__ == "__main__":
    main()
