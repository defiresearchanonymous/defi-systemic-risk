from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH

CFG = {
    "INPUT_CSV": 
    "OUT_DIR": 
    "DROP_IF_ANY_SKIPPED": True,
    "PRIMARY_SERIES": {
        "Shrinkage": "mean_abs_corr_shrink",
        "SampleCorr": "mean_abs_corr_sample",
        "Glasso": "mean_abs_partial_glasso",
    },

    "DENSITY_SERIES": {
        "Shrinkage": "strong_edge_density_shrink",
        "SampleCorr": "strong_edge_density_sample",
        "Glasso": "strong_edge_density_glasso",
    },

    "MAKE_PLOTS": True,
    "PLOT_DATES_ROTATE": 90,
    "FIG_DPI": 300,
    "FIGSIZE": (3.6, 2.6),  
}

def set_paper_style():
    mpl.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": CFG["FIG_DPI"],
        "savefig.dpi": CFG["FIG_DPI"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.25,
        "lines.linewidth": 0.9,
    })

def zscore(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    mu = s.mean()
    sd = s.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return s * 0.0
    return (s - mu) / sd

def corr_and_rank(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    pearson = df.corr(method="pearson")
    spearman = df.corr(method="spearman")
    return {"pearson": pearson, "spearman": spearman}

def pairwise_corr_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(df.columns)
    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            sub = df[[a, b]].dropna()
            n = len(sub)
            if n < 3:
                r_p, r_s = np.nan, np.nan
            else:
                r_p = sub[a].corr(sub[b], method="pearson")
                r_s = sub[a].corr(sub[b], method="spearman")
            rows.append({
                "pair": f"{a} vs {b}",
                "N_windows": n,
                "pearson_r": r_p,
                "spearman_r": r_s,
            })
    out = pd.DataFrame(rows).sort_values("pair")
    return out

def plot_zseries(df_z: pd.DataFrame, out_png: Path, title: str):
    set_paper_style()
    fig, ax = plt.subplots(figsize=CFG["FIGSIZE"])
    for col in df_z.columns:
        ax.plot(df_z.index, df_z[col], label=col)
    ax.set_title(title, pad=4)
    ax.set_xlabel("Window end date")
    ax.set_ylabel("Z-score")
    ax.tick_params(axis="x", rotation=CFG["PLOT_DATES_ROTATE"])
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

def plot_scatter(df: pd.DataFrame, x: str, y: str, out_png: Path, title: str):
    set_paper_style()
    fig, ax = plt.subplots(figsize=CFG["FIGSIZE"])
    sub = df[[x, y]].dropna()
    ax.scatter(sub[x], sub[y], s=10)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title, pad=4)
    # add Pearson/Spearman in title footer
    if len(sub) >= 3:
        rp = sub[x].corr(sub[y], method="pearson")
        rs = sub[x].corr(sub[y], method="spearman")
        ax.text(0.02, 0.02, f"Pearson r={rp:.3f}\nSpearman ρ={rs:.3f}\nN={len(sub)}",
                transform=ax.transAxes, fontsize=6, va="bottom")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

def main():
    in_csv = 
    out_dir = 
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_csv, parse_dates=["end_date"])
    df = df.sort_values("end_date").set_index("end_date")

    if CFG["DROP_IF_ANY_SKIPPED"]:
        skip_cols = [c for c in df.columns if c.startswith("skipped_")]
        if skip_cols:
            mask_ok = np.ones(len(df), dtype=bool)
            for c in skip_cols:
                v = df[c]
                if v.dtype == object:
                    v = v.astype(str).str.lower().map({"true": True, "false": False})
                mask_ok &= (v == False)
            df = df.loc[mask_ok].copy()

    primary_map = CFG["PRIMARY_SERIES"]
    primary_df = pd.DataFrame({k: df[v] for k, v in primary_map.items()})
    primary_df = primary_df.dropna(how="any")

    dens_map = CFG["DENSITY_SERIES"]
    dens_df = pd.DataFrame({k: df[v] for k, v in dens_map.items()})
    dens_df = dens_df.dropna(how="any")

    primary_corr = corr_and_rank(primary_df)
    dens_corr = corr_and_rank(dens_df)

    primary_corr["pearson"].to_csv(out_dir / "corr_primary_pearson.csv")
    primary_corr["spearman"].to_csv(out_dir / "corr_primary_spearman.csv")
    dens_corr["pearson"].to_csv(out_dir / "corr_density_pearson.csv")
    dens_corr["spearman"].to_csv(out_dir / "corr_density_spearman.csv")

    pair_primary = pairwise_corr_table(primary_df)
    pair_density = pairwise_corr_table(dens_df)
    pair_primary.to_csv(out_dir / "pairwise_primary_corrs.csv", index=False)
    pair_density.to_csv(out_dir / "pairwise_density_corrs.csv", index=False)

    if CFG["MAKE_PLOTS"]:
        primary_z = primary_df.apply(zscore)
        dens_z = dens_df.apply(zscore)

        plot_zseries(primary_z, out_dir / "fig_primary_zseries.pdf",
                     title="Alternative specifications: co-movement (z-scored)")
        plot_zseries(dens_z, out_dir / "fig_density_zseries.pdf",
                     title="Alternative specifications: strong-edge density (z-scored)")
        plot_scatter(primary_z, "Shrinkage", "Glasso",
                     out_dir / "fig_scatter_primary_shrink_vs_glasso.pdf",
                     title="Primary proxy: Shrinkage vs Glasso (z-scored)")

    paper_table = pd.DataFrame({
        "Pearson (primary)": [
            primary_corr["pearson"].loc["Shrinkage", "SampleCorr"],
            primary_corr["pearson"].loc["Shrinkage", "Glasso"],
            primary_corr["pearson"].loc["SampleCorr", "Glasso"],
        ],
        "Spearman (primary)": [
            primary_corr["spearman"].loc["Shrinkage", "SampleCorr"],
            primary_corr["spearman"].loc["Shrinkage", "Glasso"],
            primary_corr["spearman"].loc["SampleCorr", "Glasso"],
        ],
        "Pearson (density)": [
            dens_corr["pearson"].loc["Shrinkage", "SampleCorr"],
            dens_corr["pearson"].loc["Shrinkage", "Glasso"],
            dens_corr["pearson"].loc["SampleCorr", "Glasso"],
        ],
        "Spearman (density)": [
            dens_corr["spearman"].loc["Shrinkage", "SampleCorr"],
            dens_corr["spearman"].loc["Shrinkage", "Glasso"],
            dens_corr["spearman"].loc["SampleCorr", "Glasso"],
        ],
    }, index=[
        "Shrinkage vs SampleCorr",
        "Shrinkage vs Glasso",
        "SampleCorr vs Glasso",
    ]).round(3)

    paper_table.to_csv()

if __name__ == "__main__":
    main()
