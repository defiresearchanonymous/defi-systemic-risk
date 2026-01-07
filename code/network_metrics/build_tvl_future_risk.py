import sys
import os
from pathlib import Path
from typing import List, Dict
import numpy as np
import pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH, DATA_PATH
BASE_DIR = 
TVL_FILE_PATH = 

TVL_DATE_COL = "date"
TVL_VALUE_COL = "Total_TVL"

FORECAST_HORIZONS = [30] 

CRASH_THRESHOLD = -0.15
SMALLEST_POSITIVE_TVL = 1e-6
OUTPUT_DIR = 
OUTPUT_FILE_NAME = 

def ensure_output_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def load_tvl_data(path: str,
                  date_col: str = TVL_DATE_COL,
                  tvl_col: str = TVL_VALUE_COL) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".csv", ".txt"]:
        df = pd.read_csv(path)
    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        raise ValueError(f"WRONG")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    df = df[[tvl_col]].rename(columns={tvl_col: "tvl"})    
    non_positive_count = (df["tvl"] <= 0).sum()
        df["tvl"] = np.maximum(df["tvl"], SMALLEST_POSITIVE_TVL)     
    df["log_TVL"] = np.log(df["tvl"])
    df["dlog_TVL"] = df["log_TVL"].diff()
    return df

def compute_future_risk_metrics(
    returns: pd.Series,
    horizon: int,
    crash_threshold: float
) -> pd.DataFrame:
    returns = returns.sort_index()
    r_values = returns.values
    n = len(returns)
    rv = np.full(n, np.nan)
    dd = np.full(n, np.nan)
    crash = np.full(n, np.nan)

    for i in range(n):
        start = i + 1
        end = i + 1 + horizon
        if end > n:
            continue

        window = r_values[start:end]  
        rv[i] = np.sqrt(np.sum(window ** 2))
        cum_lr = np.cumsum(window)
        price_rel = np.exp(cum_lr)
        dd[i] = price_rel.min() - 1.0
        crash[i] = 1 if dd[i] <= crash_threshold else 0

    out = pd.DataFrame(
        {
            f"TVL_rv_{horizon}d": rv,
            f"TVL_dd_{horizon}d": dd,
            f"TVL_crash_{horizon}d": crash,
        },
        index=returns.index,
    )
    return out

def build_tvl_future_risk_panel(
    tvl_df: pd.DataFrame,
    horizons: List[int],
    crash_threshold: float
) -> pd.DataFrame:
    panel = tvl_df.copy()

    for h in horizons:
        risk_h = compute_future_risk_metrics(
            returns=panel["dlog_TVL"],
            horizon=h,
            crash_threshold=crash_threshold,
        )
        panel = panel.join(risk_h, how="left")

    panel_clean = panel.dropna(subset=["dlog_TVL"])
    return panel_clean
  
def main():
    ensure_output_dir(OUTPUT_DIR)
    tvl_df = load_tvl_data(
        TVL_FILE_PATH,
        date_col=TVL_DATE_COL,
        tvl_col=TVL_VALUE_COL,
    )

    panel = build_tvl_future_risk_panel(
        tvl_df=tvl_df,
        horizons=FORECAST_HORIZONS,
        crash_threshold=CRASH_THRESHOLD,
    )
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE_NAME)
    panel.to_csv(out_path)

if __name__ == "__main__":
    main()
