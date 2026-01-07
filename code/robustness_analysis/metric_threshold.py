import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH

CFG = {
    "BASE_CORR_DIR": ,
    "OUT_DIR": ,
    "THRESHOLDS": [0.25, 0.30, 0.35],
    "FIGSIZE": (3.6, 2.6),
    "DPI": 300,
}

def set_style():
    mpl.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": CFG["DPI"],
        "savefig.dpi": CFG["DPI"],
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

def zscore(s):
    return (s - s.mean()) / s.std(ddof=1)

def compute_metrics_from_corr(corr: pd.DataFrame, thresholds):
    A = corr.values
    n = A.shape[0]
    mask = ~np.eye(n, dtype=bool)
    vals = A[mask]
    out = {
        "mean_corr": np.nanmean(vals),
        "mean_abs_corr": np.nanmean(np.abs(vals)),
    }
    for thr in thresholds:
        out[f"density_{thr:.2f}"] = np.mean(np.abs(vals) > thr)
    return out

def main():
    out_dir = CFG["OUT_DIR"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    files = sorted(CFG["BASE_CORR_DIR"].glob("*.csv"))
    if not files:
        raise RuntimeError("No correlation matrices found.")

    for f in files:
        end_date = f.stem.split("_")[-1]
        corr = pd.read_csv(f, index_col=0)

        metrics = compute_metrics_from_corr(corr, CFG["THRESHOLDS"])
        metrics["end_date"] = pd.to_datetime(end_date)
        rows.append(metrics)

    df = pd.DataFrame(rows).sort_values("end_date").set_index("end_date")
    df.to_csv(out_dir / "rolling_metrics_all.csv")

    metric_cols = ["mean_abs_corr", "mean_corr"]
    density_cols = [f"density_{t:.2f}" for t in CFG["THRESHOLDS"]]

    corr_primary_pearson = df[metric_cols].corr(method="pearson")
    corr_primary_spearman = df[metric_cols].corr(method="spearman")

    corr_density_pearson = df[density_cols].corr(method="pearson")
    corr_density_spearman = df[density_cols].corr(method="spearman")

    corr_primary_pearson.to_csv(out_dir / "corr_primary_pearson.csv")
    corr_primary_spearman.to_csv(out_dir / "corr_primary_spearman.csv")
    corr_density_pearson.to_csv(out_dir / "corr_density_pearson.csv")
    corr_density_spearman.to_csv(out_dir / "corr_density_spearman.csv")
  
    set_style()
    fig, ax = plt.subplots(figsize=CFG["FIGSIZE"])
    for c in metric_cols:
        ax.plot(df.index, zscore(df[c]), label=c)
    ax.set_title("Metric substitution: co-movement proxy (z-scored)")
    ax.set_xlabel("Window end date")
    ax.set_ylabel("Z-score")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_metric_substitution.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=CFG["FIGSIZE"])
    for c in density_cols:
        ax.plot(df.index, zscore(df[c]), label=c.replace("density_", "|ρ|>"))
    ax.set_title("Threshold sensitivity: strong-edge density (z-scored)")
    ax.set_xlabel("Window end date")
    ax.set_ylabel("Z-score")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_threshold_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    main()
