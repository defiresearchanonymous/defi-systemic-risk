import sys
from pathlib import Path
import os
import glob
import json
import joblib
import numpy as np
import pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH
BASE_DIR = 

CORR_DIR = 
FILE_PATTERN = 
PCA_DIR =
SCALER_PATH = 
PCA_PATH    = 
META_PATH   =

OUT_CSV = 

METRICS = [
    "avg_strength",
    "lambda_max_net",
    "strong_edge_density_0p3",
    "eig_entropy",
]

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
    return float(H / np.log(N))   

def compute_four_metrics_from_corr_df(corr_df: pd.DataFrame) -> pd.Series:
    C = corr_df.values.astype(float)
    C_sym = ensure_symmetric_corr(C)
    W = corr_to_adj_abs(C_sym)
    out = pd.Series({
        "avg_strength": avg_strength_from_W(W),
        "lambda_max_net": lambda_max_net_from_W(W),
        "strong_edge_density_0p3": strong_edge_density_corr(C_sym, tau=0.3),
        "eig_entropy": eig_entropy_from_W(W),
    })

    return out.reindex(METRICS)

def cfi_from_metrics(metrics: pd.Series, scaler, pca, meta: dict):
    x = metrics.values.astype(float).reshape(1, -1)
    x_std = scaler.transform(x)
    pc1 = float(pca.transform(x_std)[0, 0])
    
    if meta.get("sign_flipped", False):
        pc1 = -pc1
        
    mean_ = meta.get("sri_mean", 0.0)
    std_ = meta.get("sri_std", 1.0)
    pc1_z = (pc1 - mean_) / std_ if std_ > 0 else 0.0
    return pc1, pc1_z

def main():
    scaler = joblib.load(SCALER_PATH)
    pca = joblib.load(PCA_PATH)
    with open(META_PATH, "r") as f:
        meta = json.load(f)

    corr_files = sorted(glob.glob(str(CORR_DIR / FILE_PATTERN)))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    for fpath in corr_files:
        date_str = Path(fpath).stem.split("_")[-1]
        date = pd.to_datetime(date_str)
        corr_full = pd.read_csv(fpath, index_col=0)

        if not corr_full.index.equals(corr_full.columns):
            corr_full = corr_full.loc[corr_full.index, corr_full.index]

        nodes = list(corr_full.index)
        m_full = compute_four_metrics_from_corr_df(corr_full)
        cfi_full, cfi_full_z = cfi_from_metrics(m_full, scaler, pca, meta)

        for node in nodes:
            corr_minus = corr_full.drop(index=node, columns=node)
            m_minus = compute_four_metrics_from_corr_df(corr_minus)
            cfi_minus, cfi_minus_z = cfi_from_metrics(m_minus, scaler, pca, meta)

    df = pd.DataFrame(records).set_index(["date", "node"]).sort_index()
    df.to_csv(OUT_CSV)

if __name__ == "__main__":
    main()
