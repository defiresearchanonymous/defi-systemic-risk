"""
Rolling Sample Correlation Network (with plotting)
"""

from pathlib import Path
from typing import List, Tuple, Optional, Dict
import numpy as np
import pandas as pd
from constants import DATA_PATH, RESULTS_PATH
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

DEFAULT_INPUT = Path(DATA_PATH) / "category_returns_wide.csv"
OUT_DIR = Path(RESULTS_PATH) / "rolling_sample_corr"

CONFIG = {
    "INPUT_PATH": str(DEFAULT_INPUT),

    "WINDOW_DAYS": 90,         
    "STEP_DAYS": 7,             
    "MIN_DAYS_EFFECTIVE": 60,   
    "MIN_ASSETS": 5,            

    "STRONG_CORR_THRESHOLD": 0.3,

    "TVL_CSV": None, 

    "PLOT_SUMMARY": True,                
    "PLOT_WINDOW_END": "2025-10-31",     
    "PLOT_ALL_WINDOWS": True,            
}


def ensure_out_dir():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "corr_mats").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "figs").mkdir(parents=True, exist_ok=True)


def load_returns(input_path: Path) -> pd.DataFrame:

    df = pd.read_csv(input_path, index_col=0)
    try:
        df.index = pd.to_datetime(df.index, utc=True)
    except Exception:
        pass
    df.columns = [str(c) for c in df.columns]

    df = df.dropna(axis=1, how="all")
    return df.sort_index()


def rolling_windows_by_index(
    dates: pd.DatetimeIndex,
    window: int,
    step: int
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:

    n = len(dates)
    windows: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    if n < window:
        return windows
    for end_idx in range(window - 1, n, step):
        start_idx = end_idx - window + 1
        windows.append((dates[start_idx], dates[end_idx]))
    return windows

def compute_network_summary(
    corr_df: pd.DataFrame,
    strong_threshold: float
) -> Dict[str, float]:

    A = corr_df.values
    n = A.shape[0]
    if n <= 1:
        return dict(
            mean_corr=np.nan,
            mean_abs_corr=np.nan,
            strong_edge_density=np.nan
        )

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


def set_paper_style():
    mpl.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.5,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
    })
    sns.set_theme(style="whitegrid")


def load_tvl_series(tvl_csv: Path) -> pd.Series:
    tvl_df = pd.read_csv(tvl_csv)
    cols_lower = [c.lower() for c in tvl_df.columns]
    tvl_df.columns = cols_lower

    if "category" in cols_lower:
        key_col = "category"
    elif "protocol_type" in cols_lower:
        key_col = "protocol_type"
    else:
        key_col = tvl_df.columns[0]

    if "tvl" not in cols_lower:
        raise ValueError("TVL CSV WRONG")

    tvl_series = tvl_df.set_index(key_col)["tvl"].astype(float)
    return tvl_series


def plot_rolling_corr_metrics(summary_csv: Path, out_path: Path,
                              strong_threshold: float):
    df = pd.read_csv(summary_csv, parse_dates=["end_date"])
    if "skipped" in df.columns:
        df = df[~df["skipped"]].copy()
    df = df.sort_values("end_date")

    if df.empty:
        print("No Effective Window")
        return

    set_paper_style()
    fig, ax1 = plt.subplots(figsize=(8, 4))

    ax1.plot(df["end_date"], df["mean_corr"],
             label="Mean correlation", marker="o", markersize=2)
    ax1.plot(df["end_date"], df["mean_abs_corr"],
             label="Mean |correlation|", marker="s", markersize=2)

    ax1.set_xlabel("Window end date")
    ax1.set_ylabel("Correlation")
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="-", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.plot(df["end_date"], df["strong_edge_density"],
             label=f"Strong edge density (|ρ| > {strong_threshold})",
             linestyle="--", marker="^", markersize=2)
    ax2.set_ylabel("Strong edge density")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def plot_corr_heatmap(corr_csv: Path, out_path: Path, title_suffix: str = ""):
    corr_df = pd.read_csv(corr_csv, index_col=0)
    corr_df = corr_df.loc[corr_df.index, corr_df.index]

    n = corr_df.shape[0]
    base = max(0.3 * n, 6)
    size = min(base, 18)

    set_paper_style()
    fig, ax = plt.subplots(figsize=(size, size))

    labels = corr_df.index.to_list()
    step = max(1, n // 30)
    show_labels = [lab if i % step == 0 else "" for i, lab in enumerate(labels)]
    tick_font = max(5, 12 - n // 10)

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
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=tick_font)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=tick_font)
    ax.set_title(f"Correlation matrix {title_suffix}")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def plot_corr_network(
    corr_csv: Path,
    out_path: Path,
    threshold: float,
    title_suffix: str = "",
    tvl_series: Optional[pd.Series] = None,
    hide_isolates: bool = True,
):

    corr_df = pd.read_csv(corr_csv, index_col=0)
    corr_df = corr_df.loc[corr_df.index, corr_df.index]

    nodes_all = corr_df.index.tolist()
    A = corr_df.values
    n = len(nodes_all)

    G = nx.Graph()
    G.add_nodes_from(nodes_all)

    for i in range(n):
        for j in range(i + 1, n):
            rho = A[i, j]
            if np.isnan(rho):
                continue
            if abs(rho) >= threshold:
                distance = 1.0 - abs(rho)
                if distance <= 1e-6:
                    distance = 1e-6
                G.add_edge(nodes_all[i], nodes_all[j], weight=rho, distance=distance) # 新增 distance 属性

    num_edges = G.number_of_edges()
    print(f"Edges with |corr| >= {threshold}: {num_edges}")
    if num_edges == 0:
        print("Threshold Wrong")
        return

    core_nodes = [n for n, d in G.degree() if d > 0]
    iso_nodes = [n for n in G.nodes() if G.degree(n) == 0]
    H = G.subgraph(core_nodes).copy()
    print(f"Core nodes: {len(core_nodes)}, isolates: {len(iso_nodes)}")

    set_paper_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    strength = np.abs(A)
    np.fill_diagonal(strength, 0.0)
    strength_s = pd.Series(strength.sum(axis=1), index=nodes_all)

    if tvl_series is not None:
        tvl_aligned = tvl_series.reindex(nodes_all).fillna(0.0).values
        vals = np.log1p(tvl_aligned)
    else:
        vals = strength_s.values

    if vals.max() > 0:
        norm = (vals - vals.min()) / (vals.max() - vals.min())
    else:
        norm = np.ones_like(vals)
    norm = np.sqrt(norm)

    min_size, max_size = 30, 200 
    node_sizes_all = min_size + (max_size - min_size) * norm

    # node color = strength
    s_vals = strength_s.values
    if s_vals.max() > 0:
        s_norm = (s_vals - s_vals.min()) / (s_vals.max() - s_vals.min())
    else:
        s_norm = np.zeros_like(s_vals)
    node_colors_all = s_norm

    if len(H.nodes()) <= 1:
        pos_core = {n: (0.0, 0.0) for n in H.nodes()}
    else:
        pos_core = nx.kamada_kawai_layout(H, weight="distance")


    core_list = list(H.nodes())
    core_sizes = [node_sizes_all[nodes_all.index(v)] for v in core_list]
    core_colors = [node_colors_all[nodes_all.index(v)] for v in core_list]

    edges = list(H.edges(data=True))
    weights = np.array([d["weight"] for (_, _, d) in edges])
    w_abs = np.abs(weights)
    if w_abs.max() > 0:
        w_norm = (w_abs - w_abs.min()) / (w_abs.max() - w_abs.min())
    else:
        w_norm = np.ones_like(w_abs)

    min_w, max_w = 0.3, 2.2
    edge_widths = min_w + (max_w - min_w) * w_norm
    edge_colors = weights

    edges_coll = nx.draw_networkx_edges(
        H, pos_core,
        edgelist=[(u, v) for (u, v, _) in edges],
        width=edge_widths,
        edge_color=edge_colors,
        edge_cmap=plt.cm.coolwarm,
        edge_vmin=-1.0,
        edge_vmax=1.0,
        alpha=0.9,
        ax=ax,
    )

    nodes_coll = nx.draw_networkx_nodes(
        H, pos_core,
        nodelist=core_list,
        node_size=core_sizes,
        node_color=core_colors,
        cmap="viridis",
        edgecolors="black",
        linewidths=0.6,
        ax=ax,
    )

    nx.draw_networkx_labels(H, pos_core, font_size=4, ax=ax)

    if not hide_isolates and len(iso_nodes) > 0:
        x0 = 1.4
        ys = np.linspace(-1, 1, len(iso_nodes))
        pos_iso = {n: (x0, y) for n, y in zip(iso_nodes, ys)}
        iso_sizes = [node_sizes_all[nodes_all.index(v)] for v in iso_nodes]
        iso_colors = [node_colors_all[nodes_all.index(v)] for v in iso_nodes]

        nx.draw_networkx_nodes(
            G, pos_iso,
            nodelist=iso_nodes,
            node_size=iso_sizes,
            node_color=iso_colors,
            cmap="viridis",
            edgecolors="black",
            linewidths=0.5,
            alpha=0.7,
            ax=ax,
        )
        nx.draw_networkx_labels(
            G, pos_iso,
            labels={n: n for n in iso_nodes},
            font_size=4,
            ax=ax,
        )

    nodes_coll.set_clim(0, 1)
    cbar_nodes = fig.colorbar(nodes_coll, ax=ax, shrink=0.55, pad=0.01) # shrink 0.7 -> 0.55
    cbar_nodes.set_label("Node strength (∑|ρ|)", fontsize=8) 

    cbar_edges = fig.colorbar(edges_coll, ax=ax, shrink=0.55, pad=0.06) # shrink 0.7 -> 0.55
    cbar_edges.set_label("Correlation ρ", fontsize=8) 

    ax.set_title(f"Correlation network (|ρ| ≥ {threshold}) {title_suffix}")
    ax.axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ sample corr network 图已保存：{out_path}")

def main():
    ensure_out_dir()

    input_path = Path(CONFIG["INPUT_PATH"])
    window = CONFIG["WINDOW_DAYS"]
    step = CONFIG["STEP_DAYS"]
    min_days = CONFIG["MIN_DAYS_EFFECTIVE"]
    min_assets = CONFIG["MIN_ASSETS"]
    strong_threshold = CONFIG["STRONG_CORR_THRESHOLD"]

    df = load_returns(input_path)

    dates = df.index
    win_list = rolling_windows_by_index(dates, window=window, step=step)
    summary_rows = []

    corr_dir = OUT_DIR / "corr_mats_01"

    for (start_date, end_date) in win_list:
        mask = (df.index >= start_date) & (df.index <= end_date)
        win_df = df.loc[mask]
        win_df = win_df.dropna(axis=1, how="all")
        win_df = win_df.dropna(axis=0, how="any")

        base_row = {
            "start_date": start_date.date(),
            "end_date": end_date.date(),
            "n_days_effective": int(win_df.shape[0]),
            "n_assets": int(win_df.shape[1]),
        }

        if win_df.shape[0] < min_days or win_df.shape[1] < min_assets:
            summary_rows.append({
                **base_row,
                "mean_corr": np.nan,
                "mean_abs_corr": np.nan,
                "strong_edge_density": np.nan,
                "skipped": True,
            })
            continue

        corr_df = win_df.corr(method="pearson")
        np.fill_diagonal(corr_df.values, 1.0)

        end_str = end_date.strftime("%Y-%m-%d")
        out_corr_path = corr_dir / f"corr_sample_{end_str}_thre_01.csv"
        corr_df.to_csv(out_corr_path)

        metrics = compute_network_summary(corr_df, strong_threshold)

        summary_rows.append({
            **base_row,
            **metrics,
            "skipped": False,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("end_date")
    summary_path = OUT_DIR / "rolling_sample_corr_summary_thre_01.csv"
    summary_df.to_csv(summary_path, index=False)

    n_used = (~summary_df["skipped"]).sum()


    if CONFIG["PLOT_SUMMARY"]:
        fig_metrics = OUT_DIR / "figs" / "fig_sample_corr_rolling_metrics_thre_01.png"
        plot_rolling_corr_metrics(summary_path, fig_metrics, strong_threshold)

    tvl_series = None
    if CONFIG["TVL_CSV"] is not None:
        tvl_series = load_tvl_series(Path(CONFIG["TVL_CSV"]))

    if CONFIG["PLOT_WINDOW_END"] is not None:
        end_str = CONFIG["PLOT_WINDOW_END"]
        corr_csv = corr_dir / f"corr_sample_{end_str}_thre_01.csv"
        if not corr_csv.exists():
            print(f"No file：{corr_csv}")
        else:
            fig_hm = OUT_DIR / "figs" / f"fig_sample_corr_heatmap_{end_str}_thre_01.png"
            plot_corr_heatmap(corr_csv, fig_hm, title_suffix=f"({end_str})")

            fig_net = OUT_DIR / "figs" / f"fig_sample_corr_network_{end_str}_thre_01.png"
            plot_corr_network(
                corr_csv,
                fig_net,
                threshold=strong_threshold,
                title_suffix=f"({end_str})",
                tvl_series=tvl_series,
                hide_isolates=True,
            )

    if CONFIG["PLOT_ALL_WINDOWS"]:
        for row in summary_df[~summary_df["skipped"]].itertuples():
            end_str = str(row.end_date)
            corr_csv = corr_dir / f"corr_sample_{end_str}_thre_01.csv"
            if not corr_csv.exists():
                continue
            fig_hm = OUT_DIR / "figs_thre_01" / f"fig_sample_corr_heatmap_{end_str}_thre_01.png"
            fig_net = OUT_DIR / "figs_thre_01" / f"fig_sample_corr_network_{end_str}_thre_01.png"
            plot_corr_heatmap(corr_csv, fig_hm, title_suffix=f"({end_str})")
            plot_corr_network(
                corr_csv,
                fig_net,
                threshold=strong_threshold,
                title_suffix=f"({end_str})",
                tvl_series=tvl_series,
                hide_isolates=True,
            )


if __name__ == "__main__":
    main()

