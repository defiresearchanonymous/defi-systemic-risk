import sys
import os
from pathlib import Path
import pandas as pd
import statsmodels.api as sm
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH, DATA_PATH

BASE_DIR = 
SRI_PATH = 
METRICS_PATH = 
CONTROL_PATH = 

OUTPUT_DIR = 
OUTPUT_DIR.mkdir(exist_ok=True)

DATE_COL = "date"
SRI_COL = "CFI_PC1_z"

METRICS = [
    "avg_strength",
    "lambda_max_net",
    "strong_edge_density_0p3",
    "eig_entropy",
]

CONTROLS = [
    "dlog_BTC_Price",
    "ethereum_Price_Vol_30d_annualized",
    "avg_gas_fee_eth_Ethereum",
]

H = 4 

def run_ols(df, y, X):
    X_ = sm.add_constant(df[X])
    model = sm.OLS(df[y], X_).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": 5}
    )
    return model

def main():
    cfi = pd.read_csv(CFI_PATH, parse_dates=[DATE_COL]).set_index(DATE_COL)
    metrics = pd.read_csv(METRICS_PATH, parse_dates=[DATE_COL]).set_index(DATE_COL)
    controls = pd.read_excel(CONTROL_PATH, parse_dates=["day"]).set_index("day")

    df = metrics.join(cfi[[CFI_COL]], how="inner")
    df = df.join(controls[CONTROLS], how="left")

    results = []

    for m in METRICS:
        df_m = df[[m, CFI_COL] + CONTROLS].copy()
        df_m[f"{m}_lead"] = df_m[m].shift(-H)

        df_m = df_m.dropna()

        model_cfi = run_ols(
            df_m,
            y=f"{m}_lead",
            X=[CFI_COL] + CONTROLS
        )

        model_lag = run_ols(
            df_m,
            y=f"{m}_lead",
            X=[m] + CONTROLS
        )

        model_joint = run_ols(
            df_m,
            y=f"{m}_lead",
            X=[CFI_COL, m] + CONTROLS
        )

        results.append({
            "metric": m,
            "beta_CFI_only": model_cfi.params[CFI_COL],
            "p_CFI_only": model_cfi.pvalues[CFI_COL],
            "R2_CFI_only": model_cfi.rsquared,

            "beta_lag_only": model_lag.params[m],
            "p_lag_only": model_lag.pvalues[m],
            "R2_lag_only": model_lag.rsquared,

            "beta_CFI_joint": model_joint.params[CFI_COL],
            "p_CFI_joint": model_joint.pvalues[CFI_COL],
            "beta_lag_joint": model_joint.params[m],
            "p_lag_joint": model_joint.pvalues[m],
            "R2_joint": model_joint.rsquared,

            "N": int(model_joint.nobs)
        })

    out_df = pd.DataFrame(results)
    out_csv = 
    out_df.to_csv(out_csv, index=False)

if __name__ == "__main__":
    main()
