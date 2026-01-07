import os
import sys
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH 

CFI_PATH = 

OUT_DIR = Path(RESULTS_PATH) / "cfi_timeseries"
OUT_PDF = OUT_DIR / "fig_cfi_timeseries_full70.pdf"
OUT_PNG = OUT_DIR / "fig_cfi_timeseries_full70.png"

LINEWIDTH = 1.0

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,  
})

def zscore(s: pd.Series) -> pd.Series:
    mu = s.mean()
    sd = s.std(ddof=0)  
    if sd == 0 or pd.isna(sd):
        return s * 0.0
    return (s - mu) / sd

def main():
    df = pd.read_csv(SRI_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

    if "CFI_PC1_z" in df.columns:
        df["CFI_z"] = df["CFI_PC1_z"]
    elif "CFI_PC1" in df.columns:
        df["CFI_z"] = zscore(df["CFI_PC1"])
    else:
        raise ValueError("Expected column not found in sri_timeseries.csv")

    fig, ax = plt.subplots(figsize=(6.0, 2.3))

    ax.plot(df["date"], df["CFI_z"], lw=LINEWIDTH, label="CFI (PC1, standardized)")
    ax.set_xlabel("Date")
    ax.set_ylabel("CFI (standard deviations)")
    ax.legend(loc="upper left", frameon=False, handlelength=2.0)
    fig.tight_layout(pad=0.2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    main()
