import os
import glob
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = 
CORR_DIR =
FILE_PATTERN =

PCA_DIR =
SCALER_PATH =
PCA_PATH    = 
META_PATH   =
SRI_TS_PATH = 

DELTA_SRI_PATH =

OUT_DIR =
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CURVES = 
OUT_SUMMARY =

FIG_CURVES =
FIG_HILO   = 
FIG_GAP    =

K_LIST = [1, 3, 5, 10]

N_RANDOM = 300

N_PERM = 2000

TAU_STRONG = 0.3

METRICS = 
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

def ensure_symmetric_corr(C: np.ndarray) -> np.ndarray:
    C_sym = 0.5 * (C + C.T)
    np.fill_diagonal(C_sym, 1.0)
    return C_sym

def corr_to_adj_abs(C: np.ndarray) -> np.ndarray:
    W = np.abs(C.copy())
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    return W

def strong_edge_density_corr(C: np.ndarray, tau: float = 0.3) -> float:
    n = C.shape[0]
    if n <= 1:
        return np.nan
    iu, ju = np.triu_indices(n, k=1)
    vals = C[iu, ju]
    strong = (np.abs(vals) > tau) 
    return float(strong.mean())

def avg_strength_from_W(W: np.ndarray) -> float:
    strengths = W.sum(axis=1)
    return float(strengths.mean()) if strengths.size > 0 else np.nan

def lambda_max_net_from_W(W: np.ndarray) -> float:
    eigvals = np.linalg.eigvalsh(W)
    return float(eigvals[-1])

def eig_entropy_from_W(W: np.ndarray) -> float:
    eigvals = np.linalg.eigvalsh(W)
    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    total = eigvals.sum()
    if total <= 0:
        return np.nan
    p = eigvals / total
    p = p[p > 0]
    H = -np.sum(p * np.log(p))
    N = len(eigvals)
    if N <= 1:
        return np.nan
    return float(H / np.log(N))  # normalized

def compute_four_metrics(corr_df: pd.DataFrame) -> pd.Series:
    C = corr_df.values.astype(float)
    C_sym = ensure_symmetric_corr(C)
    W = corr_to_adj_abs(C_sym)
    out = pd.Series({
        "avg_strength": avg_strength_from_W(W),
        "lambda_max_net": lambda_max_net_from_W(W),
        "strong_edge_density_0p3": strong_edge_density_corr(C_sym, tau=TAU_STRONG),
        "eig_entropy": eig_entropy_from_W(W),
    })
    return out.reindex(METRICS)

def node_strengths_from_corr_df(corr_df: pd.DataFrame) -> pd.Series:
    C = corr_df.values.astype(float)
    C_sym = ensure_symmetric_corr(C)
    W = corr_to_adj_abs(C_sym)
    strengths = W.sum(axis=1)
    return pd.Series(strengths, index=corr_df.index)

def cfi_from_metrics(metrics: pd.Series, scaler, pca, meta: dict) -> Tuple[float, float]:
    x = metrics.values.astype(float).reshape(1, -1)
    x_std = scaler.transform(x)
    pc1 = float(pca.transform(x_std)[0, 0])
    if meta.get("sign_flipped", False):
        pc1 = -pc1
    mean_ = float(meta.get("cfi_mean", 0.0))
    std_  = float(meta.get("cfi_std", 1.0))
    pc1_z = (pc1 - mean_) / std_ if std_ > 0 else 0.0
    return pc1, pc1_z

def parse_date_from_filename(path: Path) -> str:
    return path.stem.split("_")[-1]

def drop_nodes(corr_df: pd.DataFrame, nodes_to_drop: List[str]) -> pd.DataFrame:
    keep = [n for n in corr_df.index if n not in set(nodes_to_drop)]
    if len(keep) == 0:
        return corr_df.iloc[0:0, 0:0]
    return corr_df.loc[keep, keep]

def mean_ci(a: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float]:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.nan, np.nan, np.nan
    m = float(np.mean(a))
    lo = float(np.quantile(a, alpha/2))
    hi = float(np.quantile(a, 1-alpha/2))
    return m, lo, hi

def permutation_pvalue(target: float, samples: np.ndarray, n_perm: int = 2000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return np.nan
    perm_means = rng.choice(samples, size=(n_perm, samples.size), replace=True).mean(axis=1)
    return float(np.mean(perm_means >= target))

def main():
    scaler = joblib.load(SCALER_PATH)
    pca = joblib.load(PCA_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    df_delta = pd.read_csv()
    df_delta = df_delta.set_index(["date", "node"]).sort_index()

    cfi_ts = pd.read_csv().sort_values("date")
    cfi_ts = cfi_ts.set_index("date")
    cfi_z = cfi_ts["CFI_PC1_z"] if "CFI_PC1_z" in cfi_ts.columns else cfi_ts.iloc[:, 0]

    corr_files = sorted(glob.glob(str(CORR_DIR / FILE_PATTERN)))
    rng = np.random.default_rng(42)
    rows = []

    for f in corr_files:
        fpath = Path(f)
        date_str = parse_date_from_filename(fpath)
        date = pd.to_datetime(date_str)

        corr_full = pd.read_csv(fpath, index_col=0)

        if not corr_full.index.equals(corr_full.columns):
            if set(corr_full.index) != set(corr_full.columns):
                raise ValueError(f"Row/col label mismatch in {fpath.name}")
            corr_full = corr_full.loc[corr_full.index, corr_full.index]

        nodes = list(corr_full.index)
        n = len(nodes)
        if n <= 1:
            continue
        m_full = compute_four_metrics(corr_full)
        cfi_full, cfi_full_z = cfi_from_metrics(m_full, scaler, pca, meta)

        if (date, nodes[0]) not in df_delta.index:
            pass
        dsub = df_delta.loc[date] 
        dsub = dsub.reindex(nodes)
        dsub = dsub.dropna(subset=["delta_CFI_PC1"])
        targeted_rank = dsub["delta_CFI_PC1"].sort_values(ascending=False).index.tolist()

        strength_rank = node_strengths_from_corr_df(corr_full).sort_values(ascending=False).index.tolist()

        for k0 in K_LIST:
            k = min(k0, n-1)  
            if k <= 0:
                continue

            targ_nodes = targeted_rank[:k] if len(targeted_rank) >= k else nodes[:k]
            str_nodes  = strength_rank[:k]

            corr_t = drop_nodes(corr_full, targ_nodes)
            m_t = compute_four_metrics(corr_t) if corr_t.shape[0] > 0 else pd.Series([np.nan]*4, index=METRICS)
            cfi_t, cfi_t_z = cfi_from_metrics(m_t, scaler, pca, meta) if corr_t.shape[0] > 0 else (np.nan, np.nan)

            corr_s = drop_nodes(corr_full, str_nodes)
            m_s = compute_four_metrics(corr_s) if corr_s.shape[0] > 0 else pd.Series([np.nan]*4, index=METRICS)
            cfi_s, cfi_s_z = cfi_from_metrics(m_s, scaler, pca, meta) if corr_s.shape[0] > 0 else (np.nan, np.nan)

            rand_drops = []
            rand_metric_deltas = {m: [] for m in METRICS}
            for _ in range(N_RANDOM):
                rnodes = rng.choice(nodes, size=k, replace=False).tolist()
                corr_r = drop_nodes(corr_full, rnodes)
                if corr_r.shape[0] <= 0:
                    rand_drops.append(np.nan)
                    for m in METRICS:
                        rand_metric_deltas[m].append(np.nan)
                    continue
                m_r = compute_four_metrics(corr_r)
                cfi_r, _ = cfi_from_metrics(m_r, scaler, pca, meta)
                rand_drops.append(cfi_full - cfi_r)
                for m in METRICS:
                    rand_metric_deltas[m].append(float(m_full[m] - m_r[m]))

            rand_drops = np.array(rand_drops, dtype=float)
            rand_mean, rand_lo, rand_hi = mean_ci(rand_drops)

            rec = {
                "date": date,
                "n_nodes": n,
                "k": k,
                "CFI_full": sri_full,
                "CFI_full_z": sri_full_z,
                "CFI_drop_targeted": float(cfi_full - cfi_t),
                "CFI_drop_strength": float(cfi_full - cfi_s),
                "CFI_drop_random_mean": rand_mean,
                "CFI_drop_random_lo": rand_lo,
                "CFI_drop_random_hi": rand_hi,
            }

            for m in METRICS:
                rec[f"delta_{m}_targeted"] = float(m_full[m] - m_t[m]) if np.isfinite(m_t[m]) else np.nan
                rec[f"delta_{m}_strength"] = float(m_full[m] - m_s[m]) if np.isfinite(m_s[m]) else np.nan
                arr = np.array(rand_metric_deltas[m], dtype=float)
                rec[f"delta_{m}_random_mean"] = float(np.nanmean(arr)) if np.any(np.isfinite(arr)) else np.nan
            rows.append(rec)

        print(f"Processed {date_str} (N={n})")

    df = pd.DataFrame(rows).sort_values(["date", "k"]).reset_index(drop=True)
    df.to_csv(OUT_CURVES, index=False)

    summ_rows = []
    for k in sorted(df["k"].unique()):
        d = df[df["k"] == k].copy()

        targ_mean = float(d["CFI_drop_targeted"].mean())
        str_mean  = float(d["CFI_drop_strength"].mean())
        rand_mean = float(d["CFI_drop_random_mean"].mean())

        targ_ci = (float(d["CFI_drop_targeted"].quantile(0.025)), float(d["CFI_drop_targeted"].quantile(0.975)))
        str_ci  = (float(d["CFI_drop_strength"].quantile(0.025)), float(d["CFI_drop_strength"].quantile(0.975)))
        rand_ci = (float(d["CFI_drop_random_mean"].quantile(0.025)), float(d["CFI_drop_random_mean"].quantile(0.975)))
        pval = permutation_pvalue(targ_mean, d["CFI_drop_random_mean"].values, n_perm=N_PERM, seed=123 + int(k))

        summ_rows.append({
            "k": int(k),
            "targeted_mean": targ_mean,
            "targeted_ci_lo": targ_ci[0],
            "targeted_ci_hi": targ_ci[1],
            "strength_mean": str_mean,
            "strength_ci_lo": str_ci[0],
            "strength_ci_hi": str_ci[1],
            "random_mean": rand_mean,
            "random_ci_lo": rand_ci[0],
            "random_ci_hi": rand_ci[1],
            "targeted_minus_random": targ_mean - rand_mean,
            "targeted_minus_strength": targ_mean - str_mean,
            "pvalue_targeted_gt_random": pval,
        })

    df_sum = pd.DataFrame(summ_rows).sort_values("k")
    df_sum.to_csv(OUT_SUMMARY, index=False)

    plt.figure(figsize=(10, 6))
    x = df_sum["k"].values

    plt.plot(x, df_sum["targeted_mean"].values, marker="o", label="Targeted (RCS)")
    plt.plot(x, df_sum["strength_mean"].values, marker="o", label="Strength-based")
    plt.plot(x, df_sum["random_mean"].values, marker="o", label="Random (mean)")

    plt.fill_between(x, df_sum["random_ci_lo"].values, df_sum["random_ci_hi"].values, alpha=0.2, label="Random 95% CI (across dates)")

    plt.xlabel("k (removed nodes)")
    plt.ylabel("RCS drop = RCS_full - RCS_after_attack")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_CURVES, dpi=300)
    plt.close()
    plt.figure(figsize=(10, 6))
    plt.plot(x, df_sum["targeted_minus_random"].values, marker="o")
    plt.axhline(0, linewidth=1)
    plt.title("Targeted advantage over random: (targeted - random) CFI drop")
    plt.xlabel("k (removed nodes)")
    plt.ylabel("Δ(CFI drop)")
    plt.tight_layout()
    plt.savefig(FIG_GAP, dpi=200)
    plt.close()

    dz = sri_z.reindex(pd.to_datetime(df["date"].unique())).dropna()
    if dz.empty:
        print("No Data.")
        return

    q_hi = dz.quantile(0.8)
    q_lo = dz.quantile(0.2)

    high_dates = set(dz[dz >= q_hi].index)
    low_dates  = set(dz[dz <= q_lo].index)

    def summarize_subset(sub: pd.DataFrame) -> pd.DataFrame:
        out = []
        for k in sorted(sub["k"].unique()):
            d = sub[sub["k"] == k]
            out.append({
                "k": int(k),
                "targeted_mean": float(d["CFI_drop_targeted"].mean()),
                "strength_mean": float(d["CFI_drop_strength"].mean()),
                "random_mean": float(d["CFI_drop_random_mean"].mean()),
            })
        return pd.DataFrame(out).sort_values("k")

    df_high = df[df["date"].isin(high_dates)]
    df_low  = df[df["date"].isin(low_dates)]

    hi = summarize_subset(df_high) if not df_high.empty else None
    lo = summarize_subset(df_low)  if not df_low.empty else None

    plt.figure(figsize=(10, 6))
    if hi is not None and not hi.empty:
        plt.plot(hi["k"], hi["targeted_mean"], marker="o", label="High-risk: targeted")
        plt.plot(hi["k"], hi["random_mean"], marker="o", label="High-risk: random")
    if lo is not None and not lo.empty:
        plt.plot(lo["k"], lo["targeted_mean"], marker="o", label="Low-risk: targeted")
        plt.plot(lo["k"], lo["random_mean"], marker="o", label="Low-risk: random")

    plt.xlabel("k (removed nodes)")
    plt.ylabel("CFI drop")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_HILO, dpi=300)
    plt.close()

if __name__ == "__main__":
    main()
