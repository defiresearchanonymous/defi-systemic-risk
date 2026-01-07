import sys
from pathlib import Path
from typing import List, Tuple, Union, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import networkx as nx
from sklearn.covariance import LedoitWolf

sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import DATA_PATH, RESULTS_PATH

DEFAULT_INPUT = Path(DATA_PATH) / "category_returns_wide.csv"

WINDOW_CONFIG = {
    "window_length": 90,   
    "step_size": 7,         
    "min_days_effective": 60,
    "min_assets": 5,
    "strong_corr_threshold": 0.3,
}

def set_paper_style_tcr():
    mpl.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 8,             
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 5.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "figure.figsize": (3.5, 2.5),  
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 0.8,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.3,
    })

def ensure_out_dir(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "corr_mats").mkdir(parents=True, exist_ok=True)
    return out_dir

def load_tvl_panel(tvl_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(tvl_csv)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df.set_index("date")
    df = df.loc[:, ~df.columns.str.lower().str.startswith("unnamed")]
    df.columns = [str(c) for c in df.columns]
    df = df.dropna(axis=1, how="all")
    df = df.sort_index()
    return df

def load_returns(input_path: Path) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
        df = df.set_index("date")
    else:
        df = pd.read_csv(input_path, index_col=0)
        try:
            df.index = pd.to_datetime(df.index, errors="coerce", utc=True)
        except Exception:
            pass

    df = df.loc[:, ~df.columns.str.lower().str.startswith("unnamed")]
    df.columns = [str(c) for c in df.columns]
    df = df.dropna(axis=1, how="all")
    df = df.sort_index()
    return df


def ledoit_wolf_corr(X: np.ndarray, cols: List[str]) -> pd.DataFrame:
    lw = LedoitWolf().fit(X)
    cov = lw.covariance_
    std = np.sqrt(np.diag(cov))
    std[std == 0] = np.nan
    corr = cov / np.outer(std, std)
    corr_df = pd.DataFrame(corr, index=cols, columns=cols)
    np.fill_diagonal(corr_df.values, 1.0)
    return corr_df


def rolling_windows_by_index(
    dates: pd.DatetimeIndex,
    window: int,
    step: int
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    n = len(dates)
    windows = []
    if n < window:
        return windows
    for end_idx in range(window - 1, n, step):
        start_idx = end_idx - window + 1
        start_date = dates[start_idx]
        end_date = dates[end_idx]
        windows.append((start_date, end_date))
    return windows


def compute_network_summary(
    corr_df: pd.DataFrame,
    strong_threshold: float
) -> dict:
    A = corr_df.values
    n = A.shape[0]
    if n <= 1:
        return dict(mean_corr=np.nan, mean_abs_corr=np.nan, strong_edge_density=np.nan)

    mask = ~np.eye(n, dtype=bool)
    vals = A[mask]
    mean_corr = float(np.nanmean(vals))
    mean_abs_corr = float(np.nanmean(np.abs(vals)))

    strong = np.abs(vals) > strong_threshold
    strong_edge_density = float(np.nanmean(strong))

    return dict(
        mean_corr=mean_corr,
        mean_abs_corr=mean_abs_corr,
        strong_edge_density=strong_edge_density
    )

def run_shrinkage_rolling(
    df_returns: pd.DataFrame,
    out_dir: Path,
    window_config: Dict,
    df_tvl: Optional[pd.DataFrame] = None,
    tvl_series: Optional[pd.Series] = None,
    variant_name: str = "default",
    do_plots: bool = False,
) -> pd.DataFrame:
  
    if df_tvl is not None:
        common_cols = df_returns.columns
        df_tvl = df_tvl[common_cols].copy()

    out_dir = ensure_out_dir(out_dir)
    corr_dir = out_dir / "corr_mats"
    corr_dir.mkdir(parents=True, exist_ok=True)

    window_days = window_config["window_length"]
    step_days = window_config["step_size"]
    min_days = window_config["min_days_effective"]
    min_assets = window_config["min_assets"]
    strong_thr = window_config["strong_corr_threshold"]

    dates = df_returns.index
    win_list = rolling_windows_by_index(dates, window=window_days, step=step_days)
  
    summary_rows = []

    for (start_date, end_date) in win_list:
        mask = (df_returns.index >= start_date) & (df_returns.index <= end_date)
        win_df = df_returns.loc[mask]

        win_df = win_df.dropna(axis=1, how="all")
        win_df = win_df.dropna(axis=0, how="any")

        active_cols = win_df.columns[win_df.std() > 1e-10].tolist() 
        win_df = win_df[active_cols]

        window_tvl_mean = None
        if df_tvl is not None:
            win_tvl = df_tvl.loc[win_df.index, win_df.columns].mean(axis=0)
            if not win_tvl.empty:
                window_tvl_mean = win_tvl

        if win_df.shape[0] < min_days or win_df.shape[1] < min_assets:
            summary_rows.append({
                "start_date": start_date.date(),
                "end_date": end_date.date(),
                "n_days_effective": int(win_df.shape[0]),
                "n_assets": int(win_df.shape[1]),
                "mean_corr": np.nan,
                "mean_abs_corr": np.nan,
                "strong_edge_density": np.nan,
                "skipped": True,
                "variant": variant_name,
            })
            continue

        X = win_df.values
        cols = win_df.columns.tolist()
        corr_df = ledoit_wolf_corr(X, cols)

        end_str = end_date.strftime("%Y-%m-%d")
        out_corr_path = corr_dir / f"shrinkage_{variant_name}_{end_str}.csv"
        corr_df.to_csv(out_corr_path)

        metrics = compute_network_summary(corr_df, strong_threshold=strong_thr)

        summary_rows.append({
            "start_date": start_date.date(),
            "end_date": end_date.date(),
            "n_days_effective": int(win_df.shape[0]),
            "n_assets": int(win_df.shape[1]),
            "mean_corr": metrics["mean_corr"],
            "mean_abs_corr": metrics["mean_abs_corr"],
            "strong_edge_density": metrics["strong_edge_density"],
            "skipped": False,
            "variant": variant_name,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("end_date")
    summary_path = out_dir / f"rolling_corr_summary_{variant_name}.csv"
    summary_df.to_csv(summary_path, index=False)

    n_used = (~summary_df["skipped"]).sum()

    if do_plots:
        summary_df_used = summary_df[~summary_df["skipped"]].sort_values("end_date")
        if not summary_df_used.empty:
            fig_metrics = out_dir / f"fig_rolling_metrics_{variant_name}.pdf"
            plot_rolling_metrics(summary_df_used, fig_metrics, strong_thr)

    return summary_df

def run_shrinkage_rolling_top_pct(
    df_returns: pd.DataFrame,
    df_tvl: pd.DataFrame,
    out_dir_base: Path, 
    window_config: Dict,
    top_pct: float,
    variant_name: str,
    do_plots: bool = False,
) -> pd.DataFrame:

    pct_int = int(top_pct * 100)
    out_dir = out_dir_base / f"shrinkage/90_top{pct_int}_threshold_0.3_tvl_size"
    out_dir = ensure_out_dir(out_dir)
    corr_dir = out_dir / "corr_mats"
    corr_dir.mkdir(parents=True, exist_ok=True)


    window_days = window_config["window_length"]
    step_days = window_config["step_size"]
    min_days = window_config["min_days_effective"]
    min_assets = window_config["min_assets"]
    strong_thr = window_config["strong_corr_threshold"]

    common_cols = sorted(set(df_returns.columns) & set(df_tvl.columns))

    df_ret = df_returns[common_cols].copy()
    df_tvl = df_tvl[common_cols].copy()
    dates = df_ret.index
    win_list = rolling_windows_by_index(dates, window=window_days, step=step_days)

    summary_rows = []

    n_assets_col = f"n_assets_top{pct_int}"
    coverage_col = f"top{pct_int}_coverage"

    for (start_date, end_date) in win_list:
        mask = (df_ret.index >= start_date) & (df_ret.index <= end_date)
        win_ret = df_ret.loc[mask]
        win_tvl = df_tvl.loc[mask]

        if win_ret.shape[0] < min_days:
            summary_rows.append({
                "start_date": start_date.date(),
                "end_date": end_date.date(),
                "n_days_effective": int(win_ret.shape[0]),
                "n_assets": 0,
                n_assets_col: 0,
                coverage_col: np.nan,
                "mean_corr": np.nan,
                "mean_abs_corr": np.nan,
                "strong_edge_density": np.nan,
                "skipped": True,
                "variant": variant_name,
            })
            continue

        win_tvl = win_tvl.dropna(axis=1, how="all")
        if win_tvl.empty:
            summary_rows.append({
                "start_date": start_date.date(),
                "end_date": end_date.date(),
                "n_days_effective": int(win_ret.shape[0]),
                "n_assets": 0,
                n_assets_col: 0,
                coverage_col: np.nan,
                "mean_corr": np.nan,
                "mean_abs_corr": np.nan,
                "strong_edge_density": np.nan,
                "skipped": True,
                "variant": variant_name,
            })
            continue

        tvl_mean = win_tvl.mean(axis=0)
        tvl_mean = tvl_mean[tvl_mean > 0]  
        if tvl_mean.empty:
            summary_rows.append({
                "start_date": start_date.date(),
                "end_date": end_date.date(),
                "n_days_effective": int(win_ret.shape[0]),
                "n_assets": 0,
                n_assets_col: 0,
                coverage_col: np.nan,
                "mean_corr": np.nan,
                "mean_abs_corr": np.nan,
                "strong_edge_density": np.nan,
                "skipped": True,
                "variant": variant_name,
            })
            continue

        total_tvl = tvl_mean.sum()
        top_cats = pick_top_tvl_categories(tvl_mean, top_pct=top_pct)
        if len(top_cats) < min_assets:
            coverage = float(tvl_mean[top_cats].sum() / total_tvl) if total_tvl > 0 else 0.0
            summary_rows.append({
                "start_date": start_date.date(),
                "end_date": end_date.date(),
                "n_days_effective": int(win_ret.shape[0]),
                "n_assets": int(len(tvl_mean)),
                n_assets_col: int(len(top_cats)),
                coverage_col: coverage,
                "mean_corr": np.nan,
                "mean_abs_corr": np.nan,
                "strong_edge_density": np.nan,
                "skipped": True,
                "variant": variant_name,
            })
            continue

        top_coverage = float(tvl_mean[top_cats].sum() / total_tvl)

        win_ret_top = win_ret[top_cats].copy()
        win_ret_top = win_ret_top.dropna(axis=1, how="all")
        win_ret_top = win_ret_top.dropna(axis=0, how="any")

        if win_ret_top.shape[0] < min_days or win_ret_top.shape[1] < min_assets:
            summary_rows.append({
                "start_date": start_date.date(),
                "end_date": end_date.date(),
                "n_days_effective": int(win_ret_top.shape[0]),
                "n_assets": int(len(tvl_mean)),
                n_assets_col: int(win_ret_top.shape[1]),
                coverage_col: top_coverage,
                "mean_corr": np.nan,
                "mean_abs_corr": np.nan,
                "strong_edge_density": np.nan,
                "skipped": True,
                "variant": variant_name,
            })
            continue

        X = win_ret_top.values
        cols = win_ret_top.columns.tolist()
        corr_df = ledoit_wolf_corr(X, cols)

        end_str = end_date.strftime("%Y-%m-%d")
        out_corr_path = corr_dir / f"shrinkage_{variant_name}_{end_str}.csv"
        corr_df.to_csv(out_corr_path)

        metrics = compute_network_summary(corr_df, strong_threshold=strong_thr)

        summary_rows.append({
            "start_date": start_date.date(),
            "end_date": end_date.date(),
            "n_days_effective": int(win_ret_top.shape[0]),
            "n_assets": int(len(tvl_mean)),       
            n_assets_col: int(len(cols)),        
            coverage_col: top_coverage,        
            "mean_corr": metrics["mean_corr"],
            "mean_abs_corr": metrics["mean_abs_corr"],
            "strong_edge_density": metrics["strong_edge_density"],
            "skipped": False,
            "variant": variant_name,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("end_date")
    summary_path = out_dir / f"rolling_corr_summary_{variant_name}.csv"
    summary_df.to_csv(summary_path, index=False)

    n_used = (~summary_df["skipped"]).sum()

    if do_plots:
        summary_df_used = summary_df[~summary_df["skipped"]].sort_values("end_date")
        if not summary_df_used.empty:
            fig_metrics = out_dir / f"fig_rolling_metrics_{variant_name}.pdf"
            plot_rolling_metrics(summary_df_used, fig_metrics, strong_thr)

    return summary_df

def plot_rolling_metrics(summary: pd.DataFrame, out_path: Path, strong_thr: float):
    df_plot = summary.copy()
    if not np.issubdtype(df_plot["end_date"].dtype, np.datetime64):
        df_plot["end_date"] = pd.to_datetime(df_plot["end_date"])

    EVENTS_POINT = {
        "Terra Collapse": "2022-05-10",
        "FTX Collapse": "2022-11-08",
        "Shanghai (LSD boom)": "2023-04-12",
    }

    EVENTS_SPAN = {
        "Restaking/LRT boom": ("2023-10-01", "2024-06-30"),
    }

    COLOR_MEAN_CORR = '#1f77b4'  
    COLOR_MEAN_ABS_CORR = '#ff7f0e' 
    COLOR_DENSITY = '#2ca02c'     

    set_paper_style_tcr()
    fig, ax1 = plt.subplots(figsize=(3.5, 2.5)) 

    line1, = ax1.plot(
        df_plot["end_date"], 
        df_plot["mean_corr"],
        label="Mean corr.", 
        color=COLOR_MEAN_CORR,
        linestyle='-', 
        linewidth=1.0,
        zorder=2
    )
    
    line2, = ax1.plot(
        df_plot["end_date"], 
        df_plot["mean_abs_corr"],
        label="Mean |corr.|", 
        color=COLOR_MEAN_ABS_CORR,
        linestyle='-', 
        linewidth=1.0,
        zorder=2
    )
    
    ax1.set_xlabel("Window end date")
    ax1.set_ylabel("Correlation")
    ax1.axhline(0, color="black", linewidth=0.6, linestyle="-", alpha=0.6, zorder=1)
    plt.xticks(rotation=90)
    fig.subplots_adjust(bottom=0.25)
    ax2 = ax1.twinx()

    line3, = ax2.plot(
        df_plot["end_date"],
        df_plot["strong_edge_density"],
        label=f"Strong edge dens. (|ρ|>{strong_thr})",
        color=COLOR_DENSITY,
        linestyle="-", 
        linewidth=1.0,
        zorder=2
    )
  
    ax2.set_ylabel("Strong edge density")
    y_min, y_max = ax1.get_ylim()
    y_range = y_max - y_min
    y_pos_initial = y_max - 0.05 * y_range
    V_OFFSET_FACTOR = 0.08 
    event_counter = 0

    for name, date_range in EVENTS_SPAN.items():
        try:
            start_date = pd.to_datetime(date_range[0])
            end_date = pd.to_datetime(date_range[1])
        except (ValueError, TypeError):
            continue

        ax1.axvspan(start_date, end_date, alpha=0.1, color='orange', zorder=1) 
        mid_date = start_date + (end_date - start_date) / 2
        y_pos_final = y_pos_initial - (event_counter * y_range * V_OFFSET_FACTOR)
        
        ax1.text(
            mid_date,
            y_pos_final,
            name,
            #rotation=90,
            va="top",
            ha="center", 
            fontsize=6,
            color='black',
            zorder=4
        )
        event_counter += 1
        
    for i, (name, date_str) in enumerate(EVENTS_POINT.items()):
        try:
            event_date = pd.to_datetime(date_str)
        except (ValueError, TypeError):
            continue

        ax1.axvline(event_date, linestyle=":", linewidth=0.7, color='orange', alpha=0.8, zorder=1)

        y_pos_final = y_pos_initial - (event_counter * y_range * V_OFFSET_FACTOR)
        
        ax1.text(
            event_date, 
            y_pos_final, 
            name,
            #rotation=90,
            va="top", 
            ha="center", 
            fontsize=6,
            color='black',
            zorder=4
        )
        event_counter += 1

    lines = [line1, line2, line3]
    labels = [line.get_label() for line in lines]

    ax1.legend(lines, labels, loc="lower right", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def plot_corr_heatmap(corr_csv: Path, out_path: Path, title_suffix: str = ""):
  
    corr_df = pd.read_csv(corr_csv, index_col=0)
    corr_df = corr_df.loc[corr_df.index, corr_df.index]
    n = corr_df.shape[0]
    set_paper_style_tcr()

    base_size = max(3.0, min(3.5 + n / 20.0, 6.0))
    fig, ax = plt.subplots(figsize=(base_size, base_size))

    labels = corr_df.index.to_list()
    step = max(1, n // 20)  
    show_labels = [lab if i % step == 0 else "" for i, lab in enumerate(labels)]

    sns.heatmap(
        corr_df,
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
        center=0,
        square=True,
        cbar_kws={"shrink": 0.6, "label": "Correlation"},
        xticklabels=show_labels,
        yticklabels=show_labels,
        ax=ax,
    )

    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    if title_suffix:
        ax.set_title(f"Correlation matrix {title_suffix}", pad=4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_corr_network(
    corr_csv: Path,
    out_path: Path,
    threshold: float = 0.3,
    title_suffix: str = "",
    tvl_mean_series: Optional[pd.Series] = None,
):

    corr_df = pd.read_csv(corr_csv, index_col=0)
    corr_df = corr_df.loc[corr_df.index, corr_df.index]

    nodes = corr_df.index.tolist()
    A = corr_df.values
    n = len(nodes)

    if threshold > 0.0:
        mask = np.abs(A) >= threshold
    else:
        mask = ~np.eye(n, dtype=bool) & ~np.isnan(A)
    
    np.fill_diagonal(mask, False)

    G = nx.Graph()
    G.add_nodes_from(nodes)
    edges_to_add = []

    for i in range(n):
        for j in range(i + 1, n):
            if mask[i, j]:
                rho = A[i, j]
                C=1000.0
                distance = C*(1.0 - abs(rho))
                if distance <= 1e-6:
                    distance = 1e-6  

                edges_to_add.append((
                    nodes[i],
                    nodes[j],
                    dict(
                        weight=rho,       
                        distance=distance  
                    )
                ))
    
    G.add_edges_from(edges_to_add)

    core_nodes = [n for n, d in G.degree() if d > 0]
    H = G.subgraph(core_nodes).copy()

    strength_mat = np.abs(A)
    np.fill_diagonal(strength_mat, 0.0)
    strength = strength_mat.sum(axis=1)
    strength_s = pd.Series(strength, index=nodes).reindex(H.nodes()).fillna(0) 

    node_size_base = strength_s 

    if tvl_mean_series is not None and not tvl_mean_series.empty:
        tvl_core = tvl_mean_series.reindex(H.nodes()).fillna(0)
        if tvl_core.sum() > 0:
            node_size_base = np.log1p(tvl_core)

    if node_size_base.max() > node_size_base.min():
        norm_size = (node_size_base - node_size_base.min()) / (node_size_base.max() - node_size_base.min())
    else:
        norm_size = pd.Series(1.0, index=node_size_base.index)

    node_sizes_mapped = 30 + 270 * np.sqrt(norm_size)  

    strength_range = strength_s.max() - strength_s.min()
    if strength_range > 1e-10: 
        norm_color = (strength_s - strength_s.min()) / strength_range
    else:
        norm_color = pd.Series(0.0, index=H.nodes())

    set_paper_style_tcr()
    fig, ax = plt.subplots(figsize=(4.0, 3.5))

    if len(H.nodes()) == 1:
        pos = {list(H.nodes())[0]: (0.0, 0.0)}
    else:
        pos = nx.kamada_kawai_layout(H, weight="distance") 

    edges = list(H.edges(data=True))
    weights = np.array([d["weight"] for (_, _, d) in edges])
    w_abs = np.abs(weights)

    w_abs_max = w_abs.max()
    w_abs_min = w_abs.min()
    w_abs_range = w_abs_max - w_abs_min
    
    if w_abs_range > 1e-10:
        w_norm = (w_abs - w_abs_min) / w_abs_range
    else:
        w_norm = np.ones_like(w_abs, dtype=float)
        
    edge_widths = 0.3 + 1.0 * w_norm

    edge_colors = weights

    edges_coll = nx.draw_networkx_edges(
        H, pos,
        edgelist=[(u, v) for (u, v, _) in edges],
        width=edge_widths,
        edge_color=edge_colors,
        edge_cmap=plt.cm.coolwarm,
        edge_vmin=-1.0,
        edge_vmax=1.0,
        alpha=0.9,
        ax=ax,
    )

    core_sizes = [node_sizes_mapped.get(n, 30) for n in H.nodes()]
    core_colors = [norm_color.get(n, 0.0) for n in H.nodes()]

    nodes_coll = nx.draw_networkx_nodes(
        H, pos,
        nodelist=list(H.nodes()),
        node_size=core_sizes,
        node_color=core_colors,
        cmap="viridis",
        edgecolors="black",
        linewidths=0.3,
        ax=ax,
    )

    nx.draw_networkx_labels(H, pos, font_size=5, ax=ax, font_family="Times New Roman")

    cbar_nodes = fig.colorbar(nodes_coll, ax=ax, shrink=0.5, pad=0.01)
    cbar_nodes.set_label("Node strength (∑|ρ|)", fontsize=6)

    cbar_edges = fig.colorbar(edges_coll, ax=ax, shrink=0.5, pad=0.06)
    cbar_edges.set_label("Correlation ρ", fontsize=6)

    if threshold > 0.0:
        net_desc = f"|ρ|≥{threshold}"
    else:
        net_desc = "All edges"
        
    #if title_suffix:
    #    ax.set_title(f"Shrinkage network ({net_desc}) {title_suffix}", pad=4)
    #else:
    #    ax.set_title(f"Shrinkage network ({net_desc})", pad=4)
        
    ax.axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def pick_top_tvl_categories(tvl_series: pd.Series, top_pct: float = 0.9) -> List[str]:

    s = tvl_series.sort_values(ascending=False)
    cum = s.cumsum() / s.sum()
    chosen = s[cum < top_pct] 

    if s.sum() > 0 and (chosen.empty or cum.loc[chosen.index[-1]] < top_pct):
        over_pct = cum[cum >= top_pct]
        if not over_pct.empty:
            next_idx = over_pct.index[0]
            chosen_all = s.iloc[:s.index.get_loc(next_idx) + 1]
            chosen = chosen_all
        
    return chosen.index.tolist()

def generate_window_figures(
    out_dir: Path,
    variant_name: str,
    network_thresholds: List[float], 
    df_tvl_panel: Optional[pd.DataFrame] = None,
):

    summary_path = out_dir / f"rolling_corr_summary_{variant_name}.csv"
    corr_dir = out_dir / "corr_mats"
    summary_df = pd.read_csv(summary_path)

    latest_tvl_snapshot = None
    if df_tvl_panel is not None and not df_tvl_panel.empty:
        latest_tvl_snapshot = df_tvl_panel.iloc[-1].dropna()
        latest_tvl_snapshot = latest_tvl_snapshot[latest_tvl_snapshot > 0]

    fig_heat_dir = out_dir / f"fig_heatmap_{variant_name}"
    fig_heat_dir.mkdir(parents=True, exist_ok=True)

    for thresh in network_thresholds:
        net_tag = f"network_{variant_name}_thr_{str(thresh).replace('.', 'p')}"
        fig_net_dir = out_dir / net_tag
        fig_net_dir.mkdir(parents=True, exist_ok=True)

        for _, row in summary_df.iterrows():
            if row.get("skipped", False):
                continue

            end_dt = pd.to_datetime(row["end_date"]).strftime("%Y-%m-%d")
            corr_csv = corr_dir / f"shrinkage_{variant_name}_{end_dt}.csv"

            fig_heat = fig_heat_dir / f"heatmap_{variant_name}_{end_dt}.pdf"
            if not fig_heat.exists():
                 plot_corr_heatmap(corr_csv, fig_heat, title_suffix=f"({end_dt})")

            # network
            fig_net = fig_net_dir / f"network_{variant_name}_thr_{str(thresh).replace('.', 'p')}_{end_dt}.pdf"
            plot_corr_network(
                corr_csv,
                fig_net,
                threshold=thresh,
                title_suffix=f"({end_dt})",
                tvl_mean_series=latest_tvl_snapshot
            )

def main():
    df_all = load_returns(DEFAULT_INPUT)

    start_date = "2021-01-01"
    end_date = "2025-10-31"

    df_tvl = load_tvl_panel(Path(DATA_PATH) / "category_tvl_interpolated_wide.csv")
    df_tvl_sub = df_tvl.loc[start_date:end_date].copy()
 
    full_mask = (df_all.index >= start_date) & (df_all.index <= end_date)
    df_full70 = df_all.loc[full_mask].copy()
    out_dir_base = Path(RESULTS_PATH)
    out_dir_full = out_dir_base / "shrinkage/90_full70_threshold_0.3_tvl_size"
    
    run_shrinkage_rolling(
        df_returns=df_full70,
        out_dir=out_dir_full,
        window_config=WINDOW_CONFIG,
        df_tvl=df_tvl, 
        variant_name="full70",
        do_plots=True,
    )

    # 4. early27
    EARLY_27_CATEGORIES = ["Algo-Stables","Bridge","Bug Bounty","CDP","CDP Manager","Canonical Bridge","Cross Chain Bridge","Derivatives","Dexs",
                           "Farm","Gaming","Indexes","Insurance","Lending","Leveraged Farming","Liquid Staking","Liquidations","Options","Payments",
                           "Prediction Market","Privacy","RWA Lending","Services","Synthetics","Uncollateralized Lending","Yield","Yield Aggregator"]
    if EARLY_27_CATEGORIES:
        cols_27 = [c for c in EARLY_27_CATEGORIES if c in df_all.columns]
        df_early27 = df_all.loc[full_mask, cols_27].copy()
        out_dir_early = out_dir_base / "shrinkage/90_early27_threshold_0.3_tvl_size"
        run_shrinkage_rolling(
            df_returns=df_early27,
            out_dir=out_dir_early,
            window_config=WINDOW_CONFIG,
            df_tvl=df_tvl, 
            variant_name="early27",
            do_plots=True,
        )
    else:
        print("Skip early27")

    # 5. topXX
    top_pct_experiments = [0.85, 0.90, 0.95, 0.99]
    top_variant_dirs = {}

    for pct in top_pct_experiments:
        pct_int = int(pct * 100)
        variant_name = f"top{pct_int}"

        summary_df = run_shrinkage_rolling_top_pct(
            df_returns=df_all.loc[start_date:end_date].copy(),
            df_tvl=df_tvl_sub,
            out_dir_base=out_dir_base,
            window_config=WINDOW_CONFIG,
            top_pct=pct,
            variant_name=variant_name,
            do_plots=True,
        )
        out_dir_top = out_dir_base / f"shrinkage/90_top{pct_int}_threshold_0.3_tvl_size"
        top_variant_dirs[variant_name] = out_dir_top

    NETWORK_THRESHOLDS = [WINDOW_CONFIG["strong_corr_threshold"], 0.0] 
    
    generate_window_figures(out_dir_full,  "full70",  network_thresholds=NETWORK_THRESHOLDS, df_tvl_panel=df_tvl)
    
    if EARLY_27_CATEGORIES:
        generate_window_figures(out_dir_early, "early27", network_thresholds=NETWORK_THRESHOLDS, df_tvl_panel=df_tvl)

    for variant_name, out_dir in top_variant_dirs.items():
        generate_window_figures(out_dir, variant_name, network_thresholds=NETWORK_THRESHOLDS, df_tvl_panel=df_tvl)


if __name__ == "__main__":
    main()
