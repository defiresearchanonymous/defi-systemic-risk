import sys
import os
import json
import math
from typing import Dict, List, Tuple, Optional, Set
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1])) 
from constants import DATA_PATH
import pandas as pd
import numpy as np

NEW_INPUT_TVL_WIDE = Path(DATA_PATH) / "category_tvl_interpolated_wide.csv" 
OUT_DIR     = Path(DATA_PATH)                   
RETURN_TYPE   = "log"    
LOG_EPS       = 1e-11     
WINSOR_Q      = 0.005  

START_DATE = "2020-12-31"
END_DATE   = "2025-10-31"
YEARS_BACK    = 3        
MIN_DAYS_KEEP = 250   

OUT_RET_WIDE  = os.path.join(OUT_DIR, "category_returns_wide.csv")
OUT_RET_LONG  = os.path.join(OUT_DIR, "category_returns_long.csv")
OUT_META      = os.path.join(OUT_DIR, "returns_dataset_report.json")

def ensure_out_dir():
    os.makedirs(OUT_DIR, exist_ok=True)

def winsorize(s: pd.Series, q: float) -> pd.Series:
    if s.notna().sum() <= 1:
        return s
    low, high = s.quantile(q), s.quantile(1 - q)
    return s.clip(lower=low, upper=high)

def main():
    ensure_out_dir()
    lvl_wide = pd.read_csv(NEW_INPUT_TVL_WIDE, index_col=0)

    lvl_wide.index = pd.to_datetime(lvl_wide.index)
    lvl_wide.index.name = "date"
    
    if START_DATE is not None or END_DATE is not None:
        start = pd.Timestamp(START_DATE) if START_DATE else lvl_wide.index.min()
        end   = pd.Timestamp(END_DATE) if END_DATE else lvl_wide.index.max()
        lvl_wide = lvl_wide.loc[(lvl_wide.index >= start) & (lvl_wide.index <= end)]
    elif YEARS_BACK is not None:
        end = lvl_wide.index.max()
        start = end - pd.Timedelta(days=int(365.25 * YEARS_BACK))
        lvl_wide = lvl_wide.loc[lvl_wide.index >= start]

    if RETURN_TYPE == "log":
        lvl_wide_positive = lvl_wide.clip(lower=0).add(LOG_EPS)
        ret = np.log(lvl_wide_positive).diff()
    else:
        ret = lvl_wide.pct_change()
      
    ret = ret.iloc[1:].copy()

    ret = ret.fillna(method="ffill").fillna(method="bfill")

    ret = ret.apply(lambda s: winsorize(s, WINSOR_Q), axis=0)

    stds = ret.std(axis=0, ddof=1)
    keep_cols = stds[stds > 0].index.tolist()

    dropped_zero_var_categories = sorted(set(stds.index) - set(keep_cols))
    
    ret = ret[keep_cols]

    ret.to_csv(OUT_RET_WIDE, index=True) 
    ret_long = ret.reset_index().melt(id_vars="date", var_name="category", value_name="ret")
    ret_long.to_csv(OUT_RET_LONG, index=False)

    meta = {
        "n_days": int(ret.shape[0]),
        "n_categories": int(ret.shape[1]),
        "date_start": ret.index.min().strftime("%Y-%m-%d"),
        "date_end": ret.index.max().strftime("%Y-%m-%d"),
        "return_type": RETURN_TYPE,
        "winsor_quantile": WINSOR_Q,
        "years_back": YEARS_BACK,
        "dropped_zero_var_categories": dropped_zero_var_categories,
    }
    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
