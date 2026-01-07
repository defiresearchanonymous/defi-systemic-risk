import sys
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH
BASE_DIR = 
METRIC_FILE = 
OUT_PCA_INFO_CSV = 
OUT_PCA_LOADINGS_CSV = 
OUT_PCA_BAR_FIG = 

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

df = pd.read_csv(METRIC_FILE)

if "end_date" in df.columns:
    df["end_date"] = pd.to_datetime(df["end_date"])

if "skipped" in df.columns:
    df = df[df["skipped"] == False].copy()

metrics = [
    "mean_corr",
    "mean_abs_corr",
    "mean_pos_corr",
    "mean_neg_corr",
    "net_density",
    "strong_edge_density_0p3",
    "avg_strength",
    "max_strength",
    "lambda_max_net",
    "eig_entropy",
    "mst_length",
    "ncv",
]
metrics = [m for m in metrics if m in df.columns]
df_metrics = df[metrics].dropna()

scaler = StandardScaler()
X = scaler.fit_transform(df_metrics.values)

pca = PCA()
pca.fit(X)

expl_var   = pca.explained_variance_ratio_
expl_var_cum = np.cumsum(expl_var)
n_comp = len(expl_var)

pca_info = pd.DataFrame({
    "PC": [f"PC{i+1}" for i in range(n_comp)],
    "Explained_Var": expl_var,
    "Cumulative_Explained_Var": expl_var_cum,
})

OUT_PCA_INFO_CSV.parent.mkdir(parents=True, exist_ok=True)
pca_info.to_csv(OUT_PCA_INFO_CSV, index=False)

loadings = pca.components_.T * np.sqrt(pca.explained_variance_)

loadings_df = pd.DataFrame(
    loadings,
    index=metrics,
    columns=[f"PC{i+1}" for i in range(n_comp)]
)

loadings_df.to_csv(OUT_PCA_LOADINGS_CSV)

plt.figure(figsize=(8, 4))
idx = np.arange(len(metrics))
width = 0.35

plt.bar(idx - width/2, loadings_df["PC1"], width, label="PC1")
plt.bar(idx + width/2, loadings_df["PC2"], width, label="PC2")

plt.xticks(idx, metrics, rotation=45, ha="right")
plt.ylabel("Loadings")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_PCA_BAR_FIG, dpi=300, bbox_inches="tight")
plt.close()
