import sys
import os
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import jarque_bera, normaltest, skew, kurtosis
from statsmodels.tsa.stattools import adfuller, kpss
sys.path.append(str(Path(__file__).resolve().parents[1])) 
from constants import DATA_PATH,RESULTS_PATH
DEFAULT_INPUT = Path(DATA_PATH) / "category_returns_wide.csv"
OUT_DIR = Path(RESULTS_PATH) / "stats_checks"
ALPHA = 0.05   
MIN_LEN = 150  

def ensure_out_dir():
    os.makedirs(OUT_DIR, exist_ok=True)

def run_adf(x: np.ndarray):
    res = adfuller(x, autolag="AIC", regression="c")  
    stat, pval = float(res[0]), float(res[1])
    usedlag, nobs = int(res[2]), int(res[3])
    crit = {k: float(v) for k, v in res[4].items()}
    return dict(adf_stat=stat, adf_p=pval, adf_usedlag=usedlag, adf_nobs=nobs, adf_crit=crit)

def run_kpss_test(x: np.ndarray):
    try:
        stat, pval, lags, critical = kpss(x, regression="c", nlags="auto")
        return dict(kpss_stat=float(stat), kpss_p=float(pval), kpss_lags=int(lags),
                    kpss_crit={k: float(v) for k, v in critical.items()})
    except Exception as e:
        return dict(kpss_stat=np.nan, kpss_p=np.nan, kpss_lags=np.nan, kpss_crit={}, kpss_error=str(e))

def run_normality_tests(x: np.ndarray):
    jb_stat, jb_p = jarque_bera(x)
    k2_stat, k2_p = normaltest(x)  # D’Agostino
    return dict(jb_stat=float(jb_stat), jb_p=float(jb_p), k2_stat=float(k2_stat), k2_p=float(k2_p))

def main():
    parser = argparse.ArgumentParser(description="stationary & normality check")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--min-len", type=int, default=MIN_LEN)
    args = parser.parse_args()

    ensure_out_dir()

    df = pd.read_csv(args.input, index_col=0)
    try:
        df.index = pd.to_datetime(df.index, utc=True)
    except Exception:
        pass

    rows = []
    kept_cols = []
    dropped_cols = []
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < args.min_len or np.isclose(s.std(ddof=1), 0.0):
            dropped_cols.append(col)
            continue

        x = s.values.astype(float)

        adf_res = run_adf(x)
        adf_pass = (adf_res["adf_p"] < args.alpha)

        kpss_res = run_kpss_test(x)
        kpss_pass = (kpss_res.get("kpss_p", np.nan) >= args.alpha)

        norm_res = run_normality_tests(x)
        normality_pass = (norm_res["jb_p"] >= args.alpha) and (norm_res["k2_p"] >= args.alpha)

        mean_ = float(s.mean())
        std_  = float(s.std(ddof=1))
        skew_ = float(skew(x, bias=False, nan_policy="omit"))
        kurt_ = float(kurtosis(x, fisher=True, bias=False, nan_policy="omit"))  # Fisher: 正态=0

        kept_cols.append(col)
        rows.append({
            "category": col,
            "n_obs": int(len(s)),
            "mean": mean_,
            "std": std_,
            "skew": skew_,
            "kurtosis_fisher": kurt_,
            "adf_stat": adf_res["adf_stat"],
            "adf_p": adf_res["adf_p"],
            "adf_usedlag": adf_res["adf_usedlag"],
            "adf_nobs": adf_res["adf_nobs"],
            "adf_pass_stationary": bool(adf_pass),  
            "kpss_stat": kpss_res.get("kpss_stat", np.nan),
            "kpss_p": kpss_res.get("kpss_p", np.nan),
            "kpss_lags": kpss_res.get("kpss_lags", np.nan),
            "kpss_pass_stationary": bool(kpss_pass),  
            "kpss_error": kpss_res.get("kpss_error", ""),
            "jb_stat": norm_res["jb_stat"],
            "jb_p": norm_res["jb_p"],
            "k2_stat": norm_res["k2_stat"],
            "k2_p": norm_res["k2_p"],
            "normality_pass_both": bool(normality_pass)
        })

    per_cat = pd.DataFrame(rows).sort_values(["adf_pass_stationary", "kpss_pass_stationary", "normality_pass_both"],
                                             ascending=[False, False, False])
    per_cat.to_csv(os.path.join(OUT_DIR, "stats_checks_per_category.csv"), index=False)

    n_total = len(rows)
    n_adf_ok = int(per_cat["adf_pass_stationary"].sum())
    n_kpss_ok = int(per_cat["kpss_pass_stationary"].sum())
    n_norm_ok = int(per_cat["normality_pass_both"].sum())

    summary = {
        "alpha": args.alpha,
        "min_len": args.min_len,
        "n_categories_tested": n_total,
        "n_adf_stationary": n_adf_ok,
        "n_kpss_stationary": n_kpss_ok,
        "n_normality_pass_both": n_norm_ok,
        "dropped_columns_too_short_or_const": dropped_cols,
        "top_nonstationary_by_adf": per_cat.loc[~per_cat["adf_pass_stationary"], "category"].head(20).tolist(),
        "top_nonstationary_by_kpss": per_cat.loc[~per_cat["kpss_pass_stationary"], "category"].head(20).tolist(),
        "top_non_normal_by_both": per_cat.loc[~per_cat["normality_pass_both"], "category"].head(20).tolist()
    }

    with open(os.path.join(OUT_DIR, "stats_checks_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
