from __future__ import annotations
import sys
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
sys.path.append(str(Path(__file__).resolve().parents[1]))
from sklearn.covariance import LedoitWolf, graphical_lasso
from constants import DATA_PATH, RESULTS_PATH

CONFIG_7_1 = {
    "RETURNS_CSV": None,  
    "START_DATE": "2021-01-01",
    "END_DATE": "2025-10-31",

    "WINDOW_DAYS": 120,
    "STEP_DAYS": 7,
    "MIN_DAYS_EFFECTIVE": 60,
    "MIN_ASSETS": 5,

    "STRONG_CORR_THRESHOLD": 0.3,     
    "STRONG_PARTIAL_THRESHOLD": 0.1,  

    "GLASSO_ALPHA_GRID": [0.01, 0.02, 0.05, 0.1],
    "GLASSO_MAX_ITER": 200,
    "GLASSO_TOL": 1e-3,

    "OUT_ROOT": Path(RESULTS_PATH) / "robustness",   

    "MAKE_PLOTS": True,
    "REP_WINDOW_END": "2025-10-31",  
}

def set_paper_style_tcr():
    mpl.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 600,
        "savefig.dpi": 600,
        "figure.figsize": (3.5, 2.5),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 0.9,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.25,
    })
    sns.set_theme(style="whitegrid")

def load_returns(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
        df = df.set_index("date")
    else:
        df = pd.read_csv(csv_path, index_col=0)
        df.index = pd.to_datetime(df.index, errors="coerce", utc=True)

    df = df.loc[:, ~df.columns.str.lower().str.startswith("unnamed")]
    df.columns = [str(c) for c in df.columns]
    df = df.dropna(axis=1, how="all").sort_index()
    return df

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def ensure_method_dirs(base: Path) -> Dict[str, Path]:
    corr_dir = ensure_dir(base / "corr_mats")
    fig_dir = ensure_dir(base / "figs")
    return {"base": base, "corr": corr_dir, "figs": fig_dir}

def rolling_windows_by_index(dates: pd.DatetimeIndex, window: int, step: int) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    n = len(dates)
    out: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    if n < window:
        return out
    for end_idx in range(window - 1, n, step):
        start_idx = end_idx - window + 1
        out.append((dates[start_idx], dates[end_idx]))
    return out

def offdiag_values(A: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return A[mask]

def compute_corr_summary(corr_df: pd.DataFrame, strong_thr: float) -> Dict[str, float]:
    A = corr_df.values
    n = A.shape[0]
    if n <= 1:
        return dict(mean_corr=np.nan, mean_abs_corr=np.nan, strong_edge_density=np.nan)
    vals = offdiag_values(A)
    return dict(
        mean_corr=float(np.nanmean(vals)),
        mean_abs_corr=float(np.nanmean(np.abs(vals))),
        strong_edge_density=float(np.nanmean(np.abs(vals) > strong_thr)),
    )

def compute_partial_summary(partial_df: pd.DataFrame, strong_thr: float, eps: float = 1e-4) -> Dict[str, float]:
    A = partial_df.values
    n = A.shape[0]
    if n <= 1:
        return dict(mean_partial=np.nan, mean_abs_partial=np.nan, nonzero_edge_density=np.nan, strong_edge_density=np.nan)
    vals = offdiag_values(A)
    return dict(
        mean_partial=float(np.nanmean(vals)),
        mean_abs_partial=float(np.nanmean(np.abs(vals))),
        nonzero_edge_density=float(np.nanmean(np.abs(vals) > eps)),
        strong_edge_density=float(np.nanmean(np.abs(vals) > strong_thr)),
    )

def plot_rolling_lines(df: pd.DataFrame, x: str, y_cols: List[str], y2_cols: Optional[List[str]], out_png: Path,
                       y1_label: str, y2_label: Optional[str], title: str):
    set_paper_style_tcr()
    fig, ax1 = plt.subplots(figsize=(3.5, 2.5))
    for col in y_cols:
        ax1.plot(df[x], df[col], label=col)
    ax1.set_xlabel("Window end date")
    ax1.set_ylabel(y1_label)
    ax1.tick_params(axis="x", rotation=90)
    fig.subplots_adjust(bottom=0.25)

    lines = ax1.get_lines()
    labels = [l.get_label() for l in lines]

    if y2_cols:
        ax2 = ax1.twinx()
        for col in y2_cols:
            ax2.plot(df[x], df[col], label=col, linestyle="--")
        ax2.set_ylabel(y2_label if y2_label else "")
        lines2 = ax2.get_lines()
        labels2 = [l.get_label() for l in lines2]
        lines = lines + list(lines2)
        labels = labels + labels2

    ax1.legend(lines, labels, loc="upper left", frameon=True)
    ax1.set_title(title, pad=4)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

def plot_heatmap(matrix_csv: Path, out_png: Path, title: str):
    set_paper_style_tcr()
    df = pd.read_csv(matrix_csv, index_col=0)
    df = df.loc[df.index, df.index]
    n = df.shape[0]
    base = max(3.0, min(3.5 + n / 20.0, 6.0))
    fig, ax = plt.subplots(figsize=(base, base))

    labels = df.index.to_list()
    step = max(1, n // 20)
    show_labels = [lab if i % step == 0 else "" for i, lab in enumerate(labels)]

    sns.heatmap(
        df, vmin=-1, vmax=1, center=0, cmap="coolwarm", square=True,
        cbar_kws={"shrink": 0.7, "label": "Value"},
        xticklabels=show_labels, yticklabels=show_labels, ax=ax
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.set_title(title, pad=4)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

def plot_network_from_matrix(matrix_csv: Path, out_png: Path, threshold: float, title: str):
    set_paper_style_tcr()
    df = pd.read_csv(matrix_csv, index_col=0)
    df = df.loc[df.index, df.index]
    nodes = df.index.tolist()
    A = df.values
    n = len(nodes)

    G = nx.Graph()
    G.add_nodes_from(nodes)
    for i in range(n):
        for j in range(i + 1, n):
            w = A[i, j]
            if np.isnan(w):
                continue
            if abs(w) >= threshold:
                dist = 1.0 - abs(w)
                if dist <= 1e-6:
                    dist = 1e-6
                G.add_edge(nodes[i], nodes[j], weight=w, distance=dist)

    if G.number_of_edges() == 0:
        print(f"No edges for {matrix_csv.name} at threshold {threshold}, skip network plot.")
        return

    core_nodes = [u for u, d in G.degree() if d > 0]
    H = G.subgraph(core_nodes).copy()

    strength_mat = np.abs(A).copy()
    np.fill_diagonal(strength_mat, 0.0)
    strength = pd.Series(strength_mat.sum(axis=1), index=nodes)
  
    svals = strength.reindex(H.nodes()).values
    if np.nanmax(svals) > np.nanmin(svals):
        norm = (svals - np.nanmin(svals)) / (np.nanmax(svals) - np.nanmin(svals))
    else:
        norm = np.ones_like(svals)
    sizes = 30 + 220 * np.sqrt(norm)
    colors = norm
    if len(H.nodes()) <= 1:
        pos = {list(H.nodes())[0]: (0.0, 0.0)}
    else:
        pos = nx.kamada_kawai_layout(H, weight="distance")

    fig, ax = plt.subplots(figsize=(4.0, 3.5))
    edges = list(H.edges(data=True))
    weights = np.array([d["weight"] for _, _, d in edges])
    w_abs = np.abs(weights)
    if w_abs.max() > w_abs.min():
        w_norm = (w_abs - w_abs.min()) / (w_abs.max() - w_abs.min())
    else:
        w_norm = np.ones_like(w_abs)
    edge_widths = 0.3 + 1.2 * w_norm

    edges_coll = nx.draw_networkx_edges(
        H, pos,
        edgelist=[(u, v) for u, v, _ in edges],
        width=edge_widths,
        edge_color=weights,
        edge_cmap=plt.cm.coolwarm,
        edge_vmin=-1.0,
        edge_vmax=1.0,
        alpha=0.9,
        ax=ax,
    )
    nodes_coll = nx.draw_networkx_nodes(
        H, pos,
        node_size=sizes,
        node_color=colors,
        cmap="viridis",
        edgecolors="black",
        linewidths=0.3,
        ax=ax,
    )
    nx.draw_networkx_labels(H, pos, font_size=5, ax=ax, font_family="Times New Roman")

    cbar_nodes = fig.colorbar(nodes_coll, ax=ax, shrink=0.6, pad=0.01)
    cbar_nodes.set_label("Normalized strength", fontsize=6)
    cbar_edges = fig.colorbar(edges_coll, ax=ax, shrink=0.6, pad=0.06)
    cbar_edges.set_label("Edge weight", fontsize=6)

    ax.set_title(title, pad=4)
    ax.axis("off")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

def ledoit_wolf_corr(X: np.ndarray, cols: List[str]) -> pd.DataFrame:
    lw = LedoitWolf().fit(X)
    cov = lw.covariance_
    std = np.sqrt(np.diag(cov))
    std[std == 0] = np.nan
    corr = cov / np.outer(std, std)
    corr_df = pd.DataFrame(corr, index=cols, columns=cols)
    np.fill_diagonal(corr_df.values, 1.0)
    return corr_df

def run_shrinkage(df_returns: pd.DataFrame, out_base: Path, window: int, step: int,
                  min_days: int, min_assets: int, strong_thr: float,
                  rep_window_end: Optional[str] = None) -> Path:
    dirs = ensure_method_dirs(out_base)
    dates = df_returns.index
    wins = rolling_windows_by_index(dates, window=window, step=step)
    if not wins:
        raise RuntimeError("No rolling windows produced for shrinkage.")

    rows = []
    for start, end in wins:
        win_df = df_returns.loc[(df_returns.index >= start) & (df_returns.index <= end)]
        win_df = win_df.dropna(axis=1, how="all").dropna(axis=0, how="any")
        active_cols = win_df.columns[win_df.std() > 1e-10].tolist()
        win_df = win_df[active_cols]

        base = {
            "start_date": start.date(),
            "end_date": end.date(),
            "n_days_effective": int(win_df.shape[0]),
            "n_assets": int(win_df.shape[1]),
            "skipped": False,
        }

        if win_df.shape[0] < min_days or win_df.shape[1] < min_assets:
            rows.append({**base, "skipped": True, "mean_corr": np.nan, "mean_abs_corr": np.nan, "strong_edge_density": np.nan})
            continue

        corr_df = ledoit_wolf_corr(win_df.values.astype(float), win_df.columns.tolist())
        end_str = end.strftime("%Y-%m-%d")
        corr_csv = dirs["corr"] / f"corr_shrinkage_{end_str}.csv"
        corr_df.to_csv(corr_csv)

        m = compute_corr_summary(corr_df, strong_thr=strong_thr)
        rows.append({**base, **m})

    summary = pd.DataFrame(rows).sort_values("end_date")
    out_csv = dirs["base"] / "rolling_summary_shrinkage.csv"
    summary.to_csv(out_csv, index=False)

    used = summary[~summary["skipped"]].copy()
    if not used.empty:
        used["end_date"] = pd.to_datetime(used["end_date"])
        plot_rolling_lines(
            used, x="end_date",
            y_cols=["mean_corr", "mean_abs_corr"],
            y2_cols=["strong_edge_density"],
            out_png=dirs["figs"] / "fig_rolling_metrics_shrinkage.png",
            y1_label="Correlation", y2_label="Strong edge density",
            title="Shrinkage correlation rolling metrics"
        )

    if rep_window_end:
        rep_csv = dirs["corr"] / f"corr_shrinkage_{rep_window_end}.csv"
        if rep_csv.exists():
            plot_heatmap(rep_csv, dirs["figs"] / f"heatmap_shrinkage_{rep_window_end}.png",
                         title=f"Shrinkage corr heatmap ({rep_window_end})")
            plot_network_from_matrix(rep_csv, dirs["figs"] / f"network_shrinkage_{rep_window_end}.png",
                                     threshold=strong_thr, title=f"Shrinkage corr network |ρ|≥{strong_thr} ({rep_window_end})")
        else:
            print(f"Shrinkage rep window not found: {rep_csv}")

    return out_csv

def run_sample_corr(df_returns: pd.DataFrame, out_base: Path, window: int, step: int,
                    min_days: int, min_assets: int, strong_thr: float,
                    rep_window_end: Optional[str] = None) -> Path:
    dirs = ensure_method_dirs(out_base)
    dates = df_returns.index
    wins = rolling_windows_by_index(dates, window=window, step=step)
    if not wins:
        raise RuntimeError("No rolling windows produced for sample corr.")

    rows = []
    for start, end in wins:
        win_df = df_returns.loc[(df_returns.index >= start) & (df_returns.index <= end)]
        win_df = win_df.dropna(axis=1, how="all").dropna(axis=0, how="any")
        base = {
            "start_date": start.date(),
            "end_date": end.date(),
            "n_days_effective": int(win_df.shape[0]),
            "n_assets": int(win_df.shape[1]),
            "skipped": False,
        }
        if win_df.shape[0] < min_days or win_df.shape[1] < min_assets:
            rows.append({**base, "skipped": True, "mean_corr": np.nan, "mean_abs_corr": np.nan, "strong_edge_density": np.nan})
            continue

        corr_df = win_df.corr(method="pearson")
        np.fill_diagonal(corr_df.values, 1.0)

        end_str = end.strftime("%Y-%m-%d")
        corr_csv = dirs["corr"] / f"corr_sample_{end_str}.csv"
        corr_df.to_csv(corr_csv)

        m = compute_corr_summary(corr_df, strong_thr=strong_thr)
        rows.append({**base, **m})

    summary = pd.DataFrame(rows).sort_values("end_date")
    out_csv = dirs["base"] / "rolling_summary_sample_corr.csv"
    summary.to_csv(out_csv, index=False)

    used = summary[~summary["skipped"]].copy()
    if not used.empty:
        used["end_date"] = pd.to_datetime(used["end_date"])
        plot_rolling_lines(
            used, x="end_date",
            y_cols=["mean_corr", "mean_abs_corr"],
            y2_cols=["strong_edge_density"],
            out_png=dirs["figs"] / "fig_rolling_metrics_sample_corr.png",
            y1_label="Correlation", y2_label="Strong edge density",
            title="Sample Pearson correlation rolling metrics"
        )

    if rep_window_end:
        rep_csv = dirs["corr"] / f"corr_sample_{rep_window_end}.csv"
        if rep_csv.exists():
            plot_heatmap(rep_csv, dirs["figs"] / f"heatmap_sample_corr_{rep_window_end}.png",
                         title=f"Sample corr heatmap ({rep_window_end})")
            plot_network_from_matrix(rep_csv, dirs["figs"] / f"network_sample_corr_{rep_window_end}.png",
                                     threshold=strong_thr, title=f"Sample corr network |ρ|≥{strong_thr} ({rep_window_end})")
        else:
            print(f"Sample corr rep window not found: {rep_csv}")

    return out_csv

def precision_to_partial_corr(theta: np.ndarray, cols: List[str]) -> pd.DataFrame:
    theta = np.asarray(theta, dtype=float).copy()
    d = np.diag(theta).copy()
    d[d <= 0] = np.nan
    std = np.sqrt(d)
    denom = np.outer(std, std)
    with np.errstate(divide="ignore", invalid="ignore"):
        partial = -theta / denom
    np.fill_diagonal(partial, 1.0)
    return pd.DataFrame(partial, index=cols, columns=cols)

def standardize_window(X: np.ndarray) -> np.ndarray:
    X = X.astype(float)
    X = X - X.mean(axis=0, keepdims=True)
    s = X.std(axis=0, ddof=1)
    s[s == 0] = 1.0
    return X / s

def run_glasso(df_returns: pd.DataFrame, out_base: Path, window: int, step: int,
               min_days: int, min_assets: int, strong_partial_thr: float,
               alpha_grid: List[float], max_iter: int, tol: float,
               rep_window_end: Optional[str] = None) -> Path:
    dirs = ensure_method_dirs(out_base)
    dates = df_returns.index
    wins = rolling_windows_by_index(dates, window=window, step=step)
    if not wins:
        raise RuntimeError("No rolling windows produced for glasso.")

    rows = []
    for start, end in wins:
        win_df = df_returns.loc[(df_returns.index >= start) & (df_returns.index <= end)]
        win_df = win_df.dropna(axis=1, how="all").dropna(axis=0, how="any")

        base = {
            "start_date": start.date(),
            "end_date": end.date(),
            "n_days_effective": int(win_df.shape[0]),
            "n_assets": int(win_df.shape[1]),
            "skipped": False,
            "alpha": np.nan,
        }

        if win_df.shape[0] < min_days or win_df.shape[1] < min_assets:
            rows.append({**base, "skipped": True,
                         "mean_partial": np.nan, "mean_abs_partial": np.nan,
                         "nonzero_edge_density": np.nan, "strong_edge_density": np.nan})
            continue

        X = standardize_window(win_df.values)
        cols = win_df.columns.tolist()

        # Use LedoitWolf covariance then graphical_lasso on grid
        lw = LedoitWolf().fit(X)
        S = lw.covariance_

        theta = None
        alpha_used = None

        for alpha in alpha_grid:
            try:
                _, theta_try = graphical_lasso(emp_cov=S, alpha=float(alpha), max_iter=max_iter, tol=tol)
                theta = theta_try
                alpha_used = float(alpha)
                break
            except Exception:
                continue

        if theta is None or alpha_used is None:
            rows.append({**base, "skipped": True,
                         "mean_partial": np.nan, "mean_abs_partial": np.nan,
                         "nonzero_edge_density": np.nan, "strong_edge_density": np.nan})
            continue

        partial_df = precision_to_partial_corr(theta, cols)

        end_str = end.strftime("%Y-%m-%d")
        out_csv_mat = dirs["corr"] / f"partial_glasso_{end_str}.csv"
        partial_df.to_csv(out_csv_mat)

        m = compute_partial_summary(partial_df, strong_thr=strong_partial_thr, eps=1e-4)
        rows.append({**base, **m, "alpha": alpha_used})

    summary = pd.DataFrame(rows).sort_values("end_date")
    out_csv = dirs["base"] / "rolling_summary_glasso.csv"
    summary.to_csv(out_csv, index=False)

    used = summary[~summary["skipped"]].copy()
    if not used.empty:
        used["end_date"] = pd.to_datetime(used["end_date"])
        plot_rolling_lines(
            used, x="end_date",
            y_cols=["mean_partial", "mean_abs_partial"],
            y2_cols=["strong_edge_density"],
            out_png=dirs["figs"] / "fig_rolling_metrics_glasso.png",
            y1_label="Partial correlation", y2_label="Strong edge density",
            title="Graphical LASSO partial correlation rolling metrics"
        )

    if rep_window_end:
        rep_csv = dirs["corr"] / f"partial_glasso_{rep_window_end}.csv"
        if rep_csv.exists():
            plot_heatmap(rep_csv, dirs["figs"] / f"heatmap_glasso_{rep_window_end}.png",
                         title=f"Glasso partial corr heatmap ({rep_window_end})")
            plot_network_from_matrix(rep_csv, dirs["figs"] / f"network_glasso_{rep_window_end}.png",
                                     threshold=strong_partial_thr, title=f"Glasso partial network |ρ|≥{strong_partial_thr} ({rep_window_end})")
        else:
            print(f"Glasso rep window not found: {rep_csv}")
    return out_csv

def combine_summaries(shrink_csv: Path, sample_csv: Path, glasso_csv: Path, out_csv: Path) -> Path:
    a = pd.read_csv(shrink_csv)
    b = pd.read_csv(sample_csv)
    c = pd.read_csv(glasso_csv)

    for df in (a, b, c):
        df["end_date"] = pd.to_datetime(df["end_date"])

    a = a.rename(columns={
        "mean_corr": "mean_corr_shrink",
        "mean_abs_corr": "mean_abs_corr_shrink",
        "strong_edge_density": "strong_edge_density_shrink",
        "skipped": "skipped_shrink",
        "n_assets": "n_assets_shrink",
        "n_days_effective": "n_days_shrink",
    })

    b = b.rename(columns={
        "mean_corr": "mean_corr_sample",
        "mean_abs_corr": "mean_abs_corr_sample",
        "strong_edge_density": "strong_edge_density_sample",
        "skipped": "skipped_sample",
        "n_assets": "n_assets_sample",
        "n_days_effective": "n_days_sample",
    })

    c = c.rename(columns={
        "mean_partial": "mean_partial_glasso",
        "mean_abs_partial": "mean_abs_partial_glasso",
        "nonzero_edge_density": "nonzero_edge_density_glasso",
        "strong_edge_density": "strong_edge_density_glasso",
        "alpha": "alpha_glasso",
        "skipped": "skipped_glasso",
        "n_assets": "n_assets_glasso",
        "n_days_effective": "n_days_glasso",
    })

    keep_a = ["end_date", "mean_corr_shrink", "mean_abs_corr_shrink", "strong_edge_density_shrink",
              "n_assets_shrink", "n_days_shrink", "skipped_shrink"]
    keep_b = ["end_date", "mean_corr_sample", "mean_abs_corr_sample", "strong_edge_density_sample",
              "n_assets_sample", "n_days_sample", "skipped_sample"]
    keep_c = ["end_date", "mean_partial_glasso", "mean_abs_partial_glasso", "nonzero_edge_density_glasso",
              "strong_edge_density_glasso", "alpha_glasso", "n_assets_glasso", "n_days_glasso", "skipped_glasso"]

    m = a[keep_a].merge(b[keep_b], on="end_date", how="outer").merge(c[keep_c], on="end_date", how="outer")
    m = m.sort_values("end_date")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(out_csv, index=False)
    return out_csv

def main():
    cfg = CONFIG_7_1

    if cfg["OUT_ROOT"] is not None:
        results_root = Path(cfg["OUT_ROOT"])
    else:
        if RESULTS_PATH is None:
            raise RuntimeError("RESULTS_PATH not found.")
        results_root = Path(RESULTS_PATH)

    if cfg["RETURNS_CSV"] is not None:
        returns_csv = Path(cfg["RETURNS_CSV"])
    else:
        if DATA_PATH is None:
            raise RuntimeError("DATA_PATH not found.")
        returns_csv = Path(DATA_PATH) / "category_returns_wide.csv"

    if not returns_csv.exists():
        raise FileNotFoundError(f"Returns CSV not found: {returns_csv}")

    out_root = results_root / "robustness"
    shrink_dir = out_root / "shrinkage"
    sample_dir = out_root / "sample_corr"
    glasso_dir = out_root / "glasso"

    df = load_returns(returns_csv)

    start = pd.to_datetime(cfg["START_DATE"], utc=True)
    end = pd.to_datetime(cfg["END_DATE"], utc=True)
    df = df.loc[(df.index >= start) & (df.index <= end)].copy()

    if df.empty:
        raise RuntimeError("Empty returns panel after date slicing.")

    if df.shape[0] < cfg["WINDOW_DAYS"]:
        raise RuntimeError(
            f"Not enough days ({df.shape[0]}) for window={cfg['WINDOW_DAYS']}"
        )

    shrink_csv = run_shrinkage(
        df_returns=df,
        out_base=shrink_dir,
        window=cfg["WINDOW_DAYS"],
        step=cfg["STEP_DAYS"],
        min_days=cfg["MIN_DAYS_EFFECTIVE"],
        min_assets=cfg["MIN_ASSETS"],
        strong_thr=cfg["STRONG_CORR_THRESHOLD"],
        rep_window_end=cfg["REP_WINDOW_END"] if cfg["MAKE_PLOTS"] else None,
    )

    sample_csv = run_sample_corr(
        df_returns=df,
        out_base=sample_dir,
        window=cfg["WINDOW_DAYS"],
        step=cfg["STEP_DAYS"],
        min_days=cfg["MIN_DAYS_EFFECTIVE"],
        min_assets=cfg["MIN_ASSETS"],
        strong_thr=cfg["STRONG_CORR_THRESHOLD"],
        rep_window_end=cfg["REP_WINDOW_END"] if cfg["MAKE_PLOTS"] else None,
    )

    glasso_csv = run_glasso(
        df_returns=df,
        out_base=glasso_dir,
        window=cfg["WINDOW_DAYS"],
        step=cfg["STEP_DAYS"],
        min_days=cfg["MIN_DAYS_EFFECTIVE"],
        min_assets=cfg["MIN_ASSETS"],
        strong_partial_thr=cfg["STRONG_PARTIAL_THRESHOLD"],
        alpha_grid=cfg["GLASSO_ALPHA_GRID"],
        max_iter=cfg["GLASSO_MAX_ITER"],
        tol=cfg["GLASSO_TOL"],
        rep_window_end=cfg["REP_WINDOW_END"] if cfg["MAKE_PLOTS"] else None,
    )

    combined_csv = 
    combine_summaries(shrink_csv, sample_csv, glasso_csv, combined_csv)

if __name__ == "__main__":
    main()
