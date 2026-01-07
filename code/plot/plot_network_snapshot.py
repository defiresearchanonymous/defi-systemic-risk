import os
import sys
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
from adjustText import adjust_text
from sklearn.manifold import MDS
from matplotlib.gridspec import GridSpec

sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


MATRIX_PATH = 
TVL_WIDE_PATH = 

OUT_DIR = Path(RESULTS_PATH) / "fig_network_snapshot"
DATE_LABEL = "2022-05-11"
THRESH = 0.3

TOPK_LABEL_FULL = 46
TOPK_LABEL_THR = 24

EDGE_ALPHA_FULL = 1
EDGE_ALPHA_THR = 1

MIN_EDGE_WIDTH = 0.2
MAX_EDGE_WIDTH = 3.0

NODE_SIZE_MIN = 250
NODE_SIZE_MAX = 1700

TVL_LOG1P = True
TVL_CLIP_Q = (0.02, 0.98)
REPEL_MIN_DIST = 0.09
FIG_W, FIG_H = 16, 7
WSPACE = 0.06              
CBAR_PAD = 0.06            
CBAR_GAP = 0.035  
CBAR_W = 0.022            
CBAR_LABEL_FONTSIZE = 10  
CBAR_TICK_FONTSIZE = 9    
NODE_LABEL_FONTSIZE = 9   
REPEL_K = 0.00225         
REPEL_ITERS = 450     

MAKE_VERSION_WITH_ISOLATES = True
MAKE_VERSION_NO_ISOLATES = True

def read_corr_matrix(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df = df.loc[df.index, df.index]
    return df

def matrix_to_graph(C: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    nodes = list(C.index)
    G.add_nodes_from(nodes)
    for i, u in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            v = nodes[j]
            corr = float(C.loc[u, v])
            G.add_edge(u, v, corr=corr, weight=abs(corr))
    return G

def compute_node_strength(G: nx.Graph) -> dict:
    strength = {n: 0.0 for n in G.nodes()}
    for u, v, d in G.edges(data=True):
        w = float(d.get("weight", 0.0))
        strength[u] += w
        strength[v] += w
    return strength

def drop_isolates(G: nx.Graph) -> nx.Graph:
    isolates = [n for n, d in G.degree() if d == 0]
    H = G.copy()
    H.remove_nodes_from(isolates)
    return H

def filter_pos_and_sizes(pos, node_sizes, nodes_order, keep_nodes):
    keep_nodes = list(keep_nodes)
    pos2 = {n: pos[n] for n in keep_nodes}
    idx = {n: i for i, n in enumerate(nodes_order)}
    sizes2 = np.array([node_sizes[idx[n]] for n in keep_nodes], dtype=float)
    return pos2, sizes2

def pick_label_nodes_for_graph(G: nx.Graph, node_strength: dict, topk: int):
    nodes = list(G.nodes())
    ranked = sorted(nodes, key=lambda n: node_strength.get(n, 0.0), reverse=True)
    return set(ranked[:topk])

def repel_close_nodes(pos, node_sizes_scaled, iters=350, seed=7, k=0.0018):
    rng = np.random.default_rng(seed)
    nodes = list(pos.keys())
    X = np.array([pos[n] for n in nodes], dtype=float)
    sizes = np.array([node_sizes_scaled[i] for i in range(len(nodes))], dtype=float)
    R = np.sqrt(sizes) * k

    for _ in range(iters):
        moved = False
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                dx = X[i] - X[j]
                dist = float(np.linalg.norm(dx))

                # tiny jitter if identical position
                if dist < 1e-12:
                    X[i] += rng.normal(scale=1e-3, size=2)
                    dx = X[i] - X[j]
                    dist = float(np.linalg.norm(dx))
                    
                min_dist = R[i] + R[j]
                if dist < min_dist:
                    moved = True
                    direction = dx / dist
                    push = (min_dist - dist) * 0.5
                    X[i] += direction * push
                    X[j] -= direction * push
        if not moved:
            break
    return {nodes[i]: (X[i, 0], X[i, 1]) for i in range(len(nodes))}


def _normalize_date_str(s: str) -> str:
    s = str(s).strip()
    s = s.split(" ")[0].replace("/", "-")
    return s

def load_category_tvl_from_wide(path: str, categories: list, date_label: str) -> np.ndarray:
    tvl = pd.read_csv(path)
    cand = [c for c in tvl.columns if c.lower() in {"date", "datetime", "time", "timestamp"}]
    date_col = cand[0] if cand else tvl.columns[0]
    tvl[date_col] = tvl[date_col].apply(_normalize_date_str)
    target = _normalize_date_str(date_label)

    row = tvl.loc[tvl[date_col] == target]
    if row.empty:
        sample_dates = tvl[date_col].dropna().unique()[:8]
        raise ValueError(
            f"Date '{date_label}' not found in TVL file (parsed as '{target}'). "
            f"Example dates in file: {sample_dates}"
        )
    row = row.iloc[0]

    values = np.array([row.get(cat, np.nan) for cat in categories], dtype=float)
    med = np.nanmedian(values) if np.isfinite(values).any() else 0.0
    values = np.where(np.isfinite(values), values, med)
    return values

def transform_tvl_to_node_size(values: np.ndarray) -> np.ndarray:
    v = values.astype(float).copy()
    lo_q, hi_q = TVL_CLIP_Q
    lo = np.quantile(v, lo_q)
    hi = np.quantile(v, hi_q)
    v = np.clip(v, lo, hi)
    if TVL_LOG1P:
        v = np.log1p(np.maximum(v, 0.0))
    return v

def rescale(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo, hi = float(np.min(values)), float(np.max(values))
    if np.isclose(hi, lo):
        return np.full_like(values, (vmin + vmax) / 2.0)
    return vmin + (values - lo) * (vmax - vmin) / (hi - lo)

def mds_layout_from_abs_corr(C: pd.DataFrame, seed: int = 7) -> dict:
    absC = C.abs().to_numpy(copy=True)
    np.fill_diagonal(absC, 1.0)
    D = 1.0 - absC
    mds = MDS(
        n_components=2,
        dissimilarity="precomputed",
        random_state=seed,
        n_init=4,
        max_iter=800,
    )
    XY = mds.fit_transform(D)
    return {node: (XY[i, 0], XY[i, 1]) for i, node in enumerate(C.index)}

def _shrink_cax_height(cax, frac=0.82):
    bb = cax.get_position()
    new_h = bb.height * frac
    y0 = bb.y0 + (bb.height - new_h) / 2.0
    cax.set_position([bb.x0, y0, bb.width, new_h])

def draw_network(ax, G, pos, node_strength, node_sizes_scaled,
                 edge_alpha: float, label_nodes: set[str]):
    nodes = list(G.nodes())
    edges = list(G.edges())
    strength_vals = np.array([node_strength[n] for n in nodes], dtype=float)
    smin, smax = float(strength_vals.min()), float(strength_vals.max())
    node_norm = mpl.colors.Normalize(vmin=smin, vmax=smax)
    node_cmap = plt.cm.viridis
    node_rgba = node_cmap(node_norm(strength_vals))  # <-- map to RGBA manually

    if edges:
        corr_vals = np.array([G[u][v]["corr"] for u, v in edges], dtype=float)
        abs_vals = np.abs(corr_vals)
        widths = rescale(abs_vals, MIN_EDGE_WIDTH, MAX_EDGE_WIDTH)

        nx.draw_networkx_edges(
            G, pos, ax=ax, edgelist=edges,
            width=widths,
            # alpha=edge_alpha,
            alpha = np.clip(abs_vals / abs_vals.max(), 0.15, 1.0) * EDGE_ALPHA_FULL,
            edge_color=corr_vals,
            edge_cmap=plt.cm.coolwarm,
            edge_vmin=-1.0, edge_vmax=1.0
        )

    sc = nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_size=node_sizes_scaled,
        node_color=node_rgba,    
        linewidths=0.35,
        edgecolors="white",
        alpha=0.99
    )

    texts = []
    for n in nodes:
        if n in label_nodes:
            x, y = pos[n]
            texts.append(ax.text(
                x, y, n, fontsize=NODE_LABEL_FONTSIZE,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.50)
            ))

    if texts:
        adjust_text(
            texts, ax=ax,
            expand_text=(1.15, 1.20),
            expand_points=(1.10, 1.15),
            force_text=(0.3, 0.5),
            force_points=(0.2, 0.4),
            arrowprops=dict(arrowstyle="-", lw=0.3, color="gray", alpha=0.6)
        )

    #ax.set_title(title, fontsize=10)
    ax.set_axis_off()

    return sc, (smin, smax)

def plot_two_panel(pos, G_full, G_thr, strength, node_sizes_all, nodes_order, tvl_raw, tag: str):
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    gs = GridSpec(
        nrows=1, ncols=5, figure=fig,
        width_ratios=[1.18, 1.18, CBAR_W, CBAR_GAP, CBAR_W],
        wspace=WSPACE
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax_node = fig.add_subplot(gs[0, 2])
    gap_ax = fig.add_subplot(gs[0, 3])   # empty gap axis
    cax_edge = fig.add_subplot(gs[0, 4])
    gap_ax.axis("off")
    pos1, sizes1 = filter_pos_and_sizes(pos, node_sizes_all, nodes_order, G_full.nodes())
    pos2, sizes2 = filter_pos_and_sizes(pos, node_sizes_all, nodes_order, G_thr.nodes())
    label_full = pick_label_nodes_for_graph(G_full, strength, TOPK_LABEL_FULL)
    label_thr  = pick_label_nodes_for_graph(G_thr,  strength, TOPK_LABEL_THR)

    (sc_full, (smin1, smax1)) = draw_network(
        ax1, G_full, pos1, strength, sizes1,
        edge_alpha=EDGE_ALPHA_FULL,
        label_nodes=label_full
    )

    (sc_thr,  (smin2, smax2)) = draw_network(
        ax2, G_thr, pos2, strength, sizes2,
        edge_alpha=EDGE_ALPHA_THR,
        label_nodes=label_thr
    )

    ax1.margins(0.06)
    ax2.margins(0.06)
    smin = min(smin1, smin2)
    smax = max(smax1, smax2)
    node_sm = mpl.cm.ScalarMappable(
        norm=mpl.colors.Normalize(vmin=smin, vmax=smax),
        cmap=plt.cm.viridis
    )
    node_sm.set_array([])
    cbar1 = fig.colorbar(node_sm, cax=cax_node)
    cbar1.set_label("Node strength (sum of absolute correlations)", fontsize=CBAR_LABEL_FONTSIZE)
    cbar1.ax.tick_params(labelsize=CBAR_TICK_FONTSIZE)
    edge_sm = mpl.cm.ScalarMappable(
        norm=mpl.colors.Normalize(vmin=-1.0, vmax=1.0),
        cmap=plt.cm.coolwarm
    )
    edge_sm.set_array([])

    cbar2 = fig.colorbar(edge_sm, cax=cax_edge)
    cbar2.set_label("Correlation (signed)", fontsize=CBAR_LABEL_FONTSIZE)
    cbar2.ax.tick_params(labelsize=CBAR_TICK_FONTSIZE)

    cbar1.locator = mpl.ticker.MaxNLocator(nbins=5)
    cbar1.update_ticks()

    cbar2.set_ticks([-1.0, 0.0, 1.0])
    cbar2.set_ticklabels(["-1", "0", "1"])

    fig.subplots_adjust(left=0.02, right=0.95, top=0.98, bottom=0.02)
    _shrink_cax_height(cax_node, frac=0.60)
    _shrink_cax_height(cax_edge, frac=0.60)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / f"defi_network_snapshot_{DATE_LABEL}_{tag}.pdf"
    out_png = OUT_DIR / f"defi_network_snapshot_{DATE_LABEL}_{tag}.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    C = read_corr_matrix(MATRIX_PATH)
    nodes_order = list(C.index)
    G_full = matrix_to_graph(C)
    strength = compute_node_strength(G_full)
    tvl_raw = load_category_tvl_from_wide(TVL_WIDE_PATH, nodes_order, DATE_LABEL)
    tvl_t = transform_tvl_to_node_size(tvl_raw)
    node_sizes_all = rescale(tvl_t, NODE_SIZE_MIN, NODE_SIZE_MAX)

    G_thr = nx.Graph()
    G_thr.add_nodes_from(G_full.nodes())
    for u, v, d in G_full.edges(data=True):
        if abs(d["corr"]) > THRESH:
            G_thr.add_edge(u, v, **d)

    pos = mds_layout_from_abs_corr(C, seed=7)
    pos = repel_close_nodes(pos, node_sizes_all, iters=REPEL_ITERS, seed=7, k=REPEL_K)

    if MAKE_VERSION_WITH_ISOLATES:
        plot_two_panel(
            pos, G_full, G_thr, strength,
            node_sizes_all, nodes_order, tvl_raw,
            tag="with_isolates"
        )

    if MAKE_VERSION_NO_ISOLATES:
        G_full_noiso = drop_isolates(G_full)
        G_thr_noiso = drop_isolates(G_thr)

        plot_two_panel(
            pos, G_full_noiso, G_thr_noiso, strength,
            node_sizes_all, nodes_order, tvl_raw,
            tag="no_isolates"
        )

if __name__ == "__main__":
    main()
