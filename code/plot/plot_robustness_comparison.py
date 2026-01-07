import sys
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH 
COMBINED_CSV = 
THRESHOLD_DIR = 
METRICS_CSV = 

OUT_DIR = 
OUT_PDF = 

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.3,
})

def zscore(s):
    return (s - s.mean()) / s.std()

def main():

    df = pd.read_csv(COMBINED_CSV, parse_dates=["end_date"])
    df = df.sort_values("end_date")

    target_cols = {
        "mean_abs_corr_shrink": "Shrinkage Correlation",
        "mean_abs_corr_sample": "Sample Pearson Correlation",
        "mean_abs_partial_glasso": "GLASSO Partial Correlation"
    }

    df = df.dropna(subset=list(target_cols.keys()))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    colors = {
        "mean_abs_corr_shrink": "#4C72B0",    
        "mean_abs_corr_sample": "#55A868",    
        "mean_abs_partial_glasso": "#C44E52" 
    }

    for col, label in target_cols.items():
        ax.plot(
            df["end_date"], 
            zscore(df[col]), 
            label=label, 
            color=colors[col], 
            linewidth=1.2, 
            linestyle="-"  
        )

    ax.set_ylabel("Standardized Index (Z-score)")
    ax.set_xlabel("Window End Date")

    ax.legend(loc="best", frameon=True, edgecolor="none", facecolor="white", framealpha=0.8)
    plt.xticks(rotation=45)
    plt.tight_layout()

    out_pdf = 
    fig.savefig(out_pdf, format='pdf', bbox_inches='tight')

def zscore(s):
    return (s - s.mean()) / s.std(ddof=1)

def plot_threshold_sensitivity():

    df = pd.read_csv(METRICS_CSV, parse_dates=["end_date"]).set_index("end_date")
    
    density_cols = [c for c in df.columns if c.startswith("density_")]
    density_cols.sort()

    fig, ax = plt.subplots(figsize=(5, 3.2))

    colors = ["#4C72B0", "#55A868", "#C44E52"] 
    ALPHA = 1.0 
    LINEWIDTH = 1.2

    for i, col in enumerate(density_cols):
        thr_label = col.replace("density_", "|ρ| > ")
        ax.plot(
            df.index, 
            zscore(df[col]), 
            label=thr_label, 
            color=colors[i % len(colors)],
            alpha=ALPHA,
            linewidth=LINEWIDTH,
            linestyle="-"
        )

    ax.set_ylabel("Standardized Density (Z-score)")
    ax.set_xlabel("Window End Date")

    leg = ax.legend(loc="upper left", frameon=True, edgecolor="none", facecolor="white", framealpha=0.8)
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)

    plt.xticks(rotation=45)
    plt.tight_layout()

    out_pdf =
    fig.savefig(out_pdf, format='pdf', bbox_inches='tight')

if __name__ == "__main__":
    plot_threshold_sensitivity()
