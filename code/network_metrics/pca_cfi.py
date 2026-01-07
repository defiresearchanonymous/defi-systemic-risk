import sys
from pathlib import Path
import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH
BASE_DIR = 
INPUT = 
OUT_DIR = 
OUT_DIR.mkdir(exist_ok=True, parents=True)

df = pd.read_csv(INPUT, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

metrics = [
    "avg_strength",
    "lambda_max_net",
    "strong_edge_density_0p3",
    "eig_entropy"
]

X = df[metrics].values.copy()

scaler = StandardScaler()
X_std = scaler.fit_transform(X)

pca = PCA(n_components=4)
PCs = pca.fit_transform(X_std)

explained = pca.explained_variance_ratio_
loadings = pca.components_   

pd.DataFrame({
    "PC": [f"PC{i+1}" for i in range(4)],
    "explained_variance_ratio": explained
}).to_csv(OUT_DIR / "pca_explained_variance.csv", index=False)

load_df = pd.DataFrame(
    loadings,
    index=[f"PC{i+1}" for i in range(4)],
    columns=metrics
)
load_df.to_csv(OUT_DIR / "pca_loadings.csv")

cfi = PCs[:, 0]  

if np.corrcoef(cfi, df["lambda_max_net"].values)[0,1] < 0:
    cfi = -cfi
    PCs[:,0] = -PCs[:,0]
    loadings[0,:] = -loadings[0,:]

cfi_z = (cfi - np.mean(cfi)) / np.std(cfi)

df_cfi = pd.DataFrame({
    "date": df["date"],
    "CFI_PC1": cfi,
    "CFI_PC1_z": cfi_z
})

df_sri.to_csv(OUT_DIR / "cfi_timeseries.csv", index=False)
