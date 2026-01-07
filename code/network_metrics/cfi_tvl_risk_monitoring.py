import sys
import os
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import statsmodels.api as sm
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

TVL_VOL_WINDOW = 30 

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def load_market_data(path: Path, date_col: str) -> pd.DataFrame:
    try:
        df = pd.read_excel(path, engine='openpyxl')
    except Exception as e:
        df = pd.read_excel(path)
            
    if date_col not in df.columns:
        raise ValueError(f"Market data must contain date column '{date_col}'")
        
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    
    required_cols = ["ethereum_Price_Vol_30d_annualized", "avg_gas_fee_eth_Ethereum"]
    if any(c not in df.columns for c in required_cols):
        print(f"Warning: Market data missing some control columns: {[c for c in required_cols if c not in df.columns]}")      
    return df

def load_tvl_panel(path: Path, date_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if date_col not in df.columns:
        raise ValueError(f"TVL panel must contain date column '{date_col}'")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    return df

def load_sri(path: Path,
             date_col: str = CFI_DATE_COL,
             cfi_col: str = CFI_VALUE_COL) -> pd.DataFrame:
    df = pd.read_csv(path)
    if date_col not in df.columns or sri_col not in df.columns:
         raise ValueError(f"WRONG")
         
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    df = df[[cfi_col]].rename(columns={cfi_col: "cfi"})
    return df

def run_ols(df: pd.DataFrame, y_col: str, x_cols: List[str]):
    y = df[y_col]
    X = sm.add_constant(df[x_cols])
    model = sm.OLS(y, X).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": 5}
    )
    return model

def main():
    ensure_dir(OUTPUT_DIR)
    market_df = load_market_data(MARKET_XLSX_PATH, MARKET_DATE_COL)
    tvl_df = load_tvl_panel(TVL_PANEL_PATH, TVL_DATE_COL)
    cfi_df = load_sri(CFI_PATH, date_col=CFI_DATE_COL, sri_col=CFI_VALUE_COL)
    tvl_df["tvl_rolling_vol_30d"] = tvl_df["dlog_TVL"].rolling(TVL_VOL_WINDOW).std()
    y_tvl_vol = "tvl_rolling_vol_30d"
    control_cols = ["ethereum_Price_Vol_30d_annualized", "avg_gas_fee_eth_Ethereum"]
    panel_tvl = tvl_df.join(cfi_df, how="inner")
    panel_combined = panel_tvl.join(market_df[control_cols], how="inner")
    required_cols = [y_tvl_vol, "cfi"] + control_cols
    panel_combined = panel_combined.dropna(subset=required_cols).copy()

    x_tvl_ctrl = [
        "cfi", 
        "ethereum_Price_Vol_30d_annualized", 
        "avg_gas_fee_eth_Ethereum"
    ]
    
    ols_tvl_ctrl = run_ols(panel_combined, y_col=y_tvl_vol, x_cols=x_tvl_ctrl)
    
    outfile_name = 
    output_path = OUTPUT_DIR / outfile_name
    
    with open(output_path, "w") as f:
        f.write(ols_tvl_ctrl.summary().as_text())

if __name__ == "__main__":
    main()
