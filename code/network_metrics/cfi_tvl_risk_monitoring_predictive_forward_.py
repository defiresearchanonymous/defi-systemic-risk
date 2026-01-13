import sys
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
import statsmodels.api as sm
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH, DATA_PATH 

BASE_DIR = 
MARKET_XLSX_PATH = 
MARKET_DATE_COL = "day"

TVL_PANEL_PATH = 
TVL_DATE_COL = "date"

CFI_PATH = 
CFI_DATE_COL = "date"
CFI_VALUE_COL = 
CFI_NAME_IN_DF = 

OUTPUT_DIR = BASE_DIR / "results_sri_risk_monitoring_predictive"

HORIZONS = [7, 14, 30]

CONTROL_COLS = [
    "ethereum_Price_Vol_30d_annualized",
    "avg_gas_fee_eth_Ethereum",
]

TVL_GROWTH_COL = "dlog_TVL"
HAC_LAG_MULTIPLIER = 2
RUN_LDV = True

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def load_market_data(path: Path, date_col: str) -> pd.DataFrame:
    try:
        df = pd.read_excel(path, engine="openpyxl")
    except Exception as e:
        df = pd.read_excel(path)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    missing = [c for c in CONTROL_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Market data missing required controls: {missing}")
    return df

def load_tvl_panel(path: Path, date_col: str) -> pd.DataFrame:
    print(f"Loading TVL panel from: {path}")
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    return df

def load_sri(path: Path, date_col: str, sri_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if date_col not in df.columns or sri_col not in df.columns:
        raise ValueError(f"CFI file must contain '{date_col}' and '{sri_col}'")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    df = df[[sri_col]].rename(columns={sri_col: SRI_NAME_IN_DF})
    return df

def compute_forward_realized_vol(g: pd.Series, h: int) -> pd.Series:
    return g.shift(-1).rolling(window=h).std()

def run_ols_hac(df: pd.DataFrame, y_col: str, x_cols: List[str], hac_lags: int):
    y = df[y_col]
    X = sm.add_constant(df[x_cols])
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    return model

def format_stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""

def main():
    ensure_dir(OUTPUT_DIR)

    market_df = load_market_data(MARKET_XLSX_PATH, MARKET_DATE_COL)
    tvl_df = load_tvl_panel(TVL_PANEL_PATH, TVL_DATE_COL)
    sri_df = load_sri(SRI_PATH, SRI_DATE_COL, SRI_VALUE_COL)

    for h in HORIZONS:
        y = f"tvl_fwd_vol_{h}d"
        tvl_df[y] = compute_forward_realized_vol(tvl_df[TVL_GROWTH_COL], h)

    panel = tvl_df.join(sri_df, how="inner")
    panel = panel.join(market_df[CONTROL_COLS], how="inner")

    summary_rows: List[Dict] = []
    x_cols_base = [SRI_NAME_IN_DF] + CONTROL_COLS

    for h in HORIZONS:
        y_col = f"tvl_fwd_vol_{h}d"
        needed = [y_col] + x_cols_base
        df_h = panel.dropna(subset=needed).copy()
        hac_lags = int(HAC_LAG_MULTIPLIER * h)
        model = run_ols_hac(df_h, y_col=y_col, x_cols=x_cols_base, hac_lags=hac_lags)
        print(model.summary())

        out_txt = OUTPUT_DIR / f"ols_tvl_fwdvol_{h}d_sri_controls.txt"
        with open(out_txt, "w") as f:
            f.write(model.summary().as_text())

        summary_rows.append({
            "horizon_days": h,
            "n_obs": int(model.nobs),
            "beta_cfi": float(model.params.get(CFI_NAME_IN_DF, np.nan)),
            "se_cfi": float(model.bse.get(CFI_NAME_IN_DF, np.nan)),
            "t_cfi": float(model.tvalues.get(CFI_NAME_IN_DF, np.nan)),
            "p_cfi": float(model.pvalues.get(CFI_NAME_IN_DF, np.nan)),
            "r2": float(model.rsquared),
            "hac_lags": hac_lags,
        })

    sum_df = pd.DataFrame(summary_rows).sort_values("horizon_days")
    out_csv = OUTPUT_DIR / "predictive_summary.csv"
    sum_df.to_csv(out_csv, index=False)

    sum_ldv_df = None
    if RUN_LDV:
        summary_rows_ldv: List[Dict] = []

        for h in HORIZONS:
            y_col = f"tvl_fwd_vol_{h}d"
            lag_col = f"{y_col}_lag1"

            panel[lag_col] = panel[y_col].shift(1)

            x_cols_ldv = [SRI_NAME_IN_DF, lag_col] + CONTROL_COLS
            needed = [y_col] + x_cols_ldv
            df_h = panel.dropna(subset=needed).copy()

            hac_lags = int(HAC_LAG_MULTIPLIER * h))

            model = run_ols_hac(df_h, y_col=y_col, x_cols=x_cols_ldv, hac_lags=hac_lags)

            out_txt = 
            with open(out_txt, "w") as f:
                f.write(model.summary().as_text())

            summary_rows_ldv.append({
                "horizon_days": h,
                "n_obs": int(model.nobs),
                "beta_cfi": float(model.params.get(CFI_NAME_IN_DF, np.nan)),
                "se_cfi": float(model.bse.get(CFI_NAME_IN_DF, np.nan)),
                "t_cfi": float(model.tvalues.get(CFI_NAME_IN_DF, np.nan)),
                "p_cfi": float(model.pvalues.get(CFI_NAME_IN_DF, np.nan)),
                "r2": float(model.rsquared),
                "hac_lags": hac_lags,
            })

        sum_ldv_df = pd.DataFrame(summary_rows_ldv).sort_values("horizon_days")
        out_csv_ldv =
        sum_ldv_df.to_csv(out_csv_ldv, index=False)

if __name__ == "__main__":
    main()
