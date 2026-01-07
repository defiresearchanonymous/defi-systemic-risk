import sys
import os
import glob
import os
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import networkx as nx
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH
BASE_DIR = 

def parse_date_from_filename(path: Path) -> str:
    stem = path.stem  
    parts = stem.split("_")
    date_str = parts[-1]
    return date_str

def ensure_symmetric_corr(C: np.ndarray) -> np.ndarray:
    C_sym = 0.5 * (C + C.T)
    np.fill_diagonal(C_sym, 1.0)
    return C_sym

def corr_to_adj_abs(C: np.ndarray) -> np.ndarray:
    W = np.abs(C.copy())
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    return W

def mean_corr_stats(C: np.ndarray) -> Dict[str, float]:
    n = C.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    vals = C[iu, ju]

    mean_corr = float(np.nanmean(vals))
    mean_abs_corr = float(np.nanmean(np.abs(vals)))

    pos = vals[vals > 0]
    neg = vals[vals < 0]

    mean_pos_corr = float(np.nanmean(pos)) if pos.size > 0 else np.nan
    mean_neg_corr = float(np.nanmean(neg)) if neg.size > 0 else np.nan

    return dict(
        mean_corr=mean_corr,
        mean_abs_corr=mean_abs_corr,
        mean_pos_corr=mean_pos_corr,
        mean_neg_corr=mean_neg_corr,
    )

def network_density_from_W(W: np.ndarray, tol: float = 1e-12) -> float:
    n = W.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    weights = W[iu, ju]
    edges = (weights > tol)
    if edges.size == 0:
        return np.nan
    density = 2.0 * edges.sum() / (n * (n - 1))
    return float(density)

def strong_edge_density_corr(C: np.ndarray, tau: float = 0.3) -> float:
    n = C.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    vals = C[iu, ju]
    if vals.size == 0:
        return np.nan
    strong = (np.abs(vals) > tau)
    return float(strong.mean())

def strength_stats(W: np.ndarray) -> Dict[str, float]:
    strengths = W.sum(axis=1)
    return dict(
        avg_strength=float(strengths.mean()),
        max_strength=float(strengths.max()) if strengths.size > 0 else np.nan,
    )

def lambda_max_net(W: np.ndarray) -> float:
    eigvals = np.linalg.eigvalsh(W)  
    return float(eigvals[-1])

def eig_entropy(W: np.ndarray) -> float:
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
    H_norm = H / np.log(N)
    return float(H_norm)

def clustering_coefficient(W: np.ndarray, nodes: List[str]) -> float:
    G = nx.Graph()
    G.add_nodes_from(nodes)
    n = W.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            w = W[i, j]
            if w > 0:
                G.add_edge(nodes[i], nodes[j], weight=float(w))
    if G.number_of_nodes() <= 1:
        return np.nan
    clust_dict = nx.clustering(G, weight="weight")
    return float(np.mean(list(clust_dict.values())))

def assortativity_coefficient(W: np.ndarray, nodes: List[str]) -> float:
    G = nx.Graph()
    G.add_nodes_from(nodes)
    n = W.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            w = W[i, j]
            if w > 0:
                G.add_edge(nodes[i], nodes[j], weight=float(w))

    if G.number_of_edges() == 0:
        return np.nan

    try:
        assort = nx.degree_pearson_correlation_coefficient(G, weight="weight")
    except Exception:
        assort = np.nan
    return float(assort)

def compute_all_metrics(C: np.ndarray, labels: List[str]) -> Dict[str, float]:
    C_sym = ensure_symmetric_corr(C)
    n = C_sym.shape[0]
    corr_stats = mean_corr_stats(C_sym)
    strong_density = strong_edge_density_corr(C_sym, tau=0.3)

    W = corr_to_adj_abs(C_sym)

    density = network_density_from_W(W)
    strength_stat = strength_stats(W)
    lam_max = lambda_max_net(W)
    entropy = eig_entropy(W)
    clust = clustering_coefficient(W, labels)
    assort = assortativity_coefficient(W, labels)

    metrics = {
        "n_nodes": int(n),
        "network_density": density,
        "strong_edge_density_0p3": strong_density,
        "lambda_max_net": lam_max,
        "eig_entropy": entropy,
        "clustering": clust,
        "assortativity": assort,
    }
    metrics.update(corr_stats)
    metrics.update(strength_stat)
    return metrics

def process_full70_corr_mats():
    corr_dir = BASE_DIR / "corr_mats"
    out_dir = BASE_DIR / "network_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    pattern = corr_dir / "shrinkage_full70_*.csv"
    files = sorted(glob.glob(str(pattern)))
    if not files:
        raise FileNotFoundError(f"No files found matching pattern {pattern}")

    rows: List[Dict[str, float]] = []

    for f in files:
        fpath = Path(f)
        date_str = parse_date_from_filename(fpath)
        print(f"Processing {fpath.name} (date={date_str})")

        corr_df = pd.read_csv(fpath, index_col=0)
        cols = corr_df.columns.tolist()
        C = corr_df.values.astype(float)

        metrics = compute_all_metrics(C, cols)
        metrics["date"] = pd.to_datetime(date_str)

        rows.append(metrics)

    df_metrics = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    out_csv = 
    df_metrics.to_csv(out_csv, index=False)
    return df_metrics


if __name__ == "__main__":
    _df = process_full70_corr_mats()
    print(_df.head())
