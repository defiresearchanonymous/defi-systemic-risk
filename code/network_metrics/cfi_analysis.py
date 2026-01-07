import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH
BASE_DIR = 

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

metrics_path = 
cfi_path = 
out_dir = 
out_dir.mkdir(parents=True, exist_ok=True)

df_met = pd.read_csv(metrics_path, parse_dates=["date"])
df_sri = pd.read_csv(sri_path, parse_dates=["date"])

df = df_met.merge(df_sri, on="date", how="inner")
df = df.sort_values("date").reset_index(drop=True)

metrics = [
    "avg_strength",
    "lambda_max_net",
    "strong_edge_density_0p3",
    "eig_entropy"
]

df_z = df.copy()
for m in metrics:
    df_z[m + "_z"] = (df[m] - df[m].mean()) / df[m].std()

if "CFI_PC1_z" not in df_z.columns:
    df_z["CFI_PC1_z"] = (df_z["CFI_PC1"] - df_z["CFI_PC1"].mean()) / df_z["CFI_PC1"].std()

fig, ax = plt.subplots(figsize=(6.0, 2.0))
ax.plot(df["date"], df_z["CFI_PC1_z"], lw=0.8, label="CFI (PC1, z-score)")
ax.set_xlabel("Date")
ax.set_ylabel("CFI (z-score)")
#ax.set_title("Systemic Risk Indicator (CFI) – full70")
ax.legend(loc="upper left", frameon=False)

fig.tight_layout()
out_fig = 
fig.savefig(out_fig)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.0, 3.0))

ax.plot(df["date"], df_z["CFI_PC1_z"], lw=1.0, label="CFI (PC1, z-score)")

for m in metrics:
    ax.plot(df["date"], df_z[m + "_z"], lw=0.7, linestyle="-", label=m + " (z)")

ax.set_xlabel("Date")
ax.set_ylabel("z-score")
ax.set_title("CFI and underlying network metrics (z-scores)")
ax.legend(loc="upper left", frameon=False, ncol=2)

fig.tight_layout()
out_fig = out_dir / "fig_cfi_vs_metrics_zscore_panel_full70.pdf"
fig.savefig(out_fig)
plt.close(fig)

corr_cols = metrics + ["CFI_PC1_z"]
corr_mat = df_z[corr_cols].corr()

fig, ax = plt.subplots(figsize=(4.0, 3.5))
sns.heatmap(
    corr_mat,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    cbar_kws={"shrink": 0.7},
    ax=ax
)
ax.set_title("Correlation: CFI and network metrics")

fig.tight_layout()
out_fig = out_dir / "fig_cfi_corr_heatmap_full70.pdf"
fig.savefig(out_fig)
plt.close(fig)

cfi_stats = df_z["CFI_PC1_z"].describe()
cfi_stats_df = cfi_stats.to_frame(name="CFI_PC1_z")
out_stats = out_dir / "cfi_descriptive_stats_full70.csv"
cfi_stats_df.to_csv(out_stats)
