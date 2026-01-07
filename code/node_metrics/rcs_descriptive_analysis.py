import sys
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import skew, kurtosis

BASE_DIR = 
SIS_PATH = 
OUTPUT_DIR = 
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIS_COL = 
DATE_COL = 
NODE_COL = 

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def main():
    global RCS_COL

    try:
        df_rcs = pd.read_csv(RCS_PATH, parse_dates=[DATE_COL])
        df_rcs = df_rcs.set_index([DATE_COL, NODE_COL])
    except Exception as e:
        print(f"Error")
        sys.exit(1)
        
    if RCS_COL not in df_rcs.columns:
        if "delta_CFI_PC1" in df_rcs.columns:
            RCS_COL = "delta_CFI_PC1"
        else:
            sys.exit(1)
            
    rcs_series = df_sis[RCS_COL].copy()
    global_stats = pd.Series({
        'Count': rcs_series.count(),
        'Mean': rcs_series.mean(),
        'Std. Dev.': rcs_series.std(),
        'Min': rcs_series.min(),
        'Max': rcs_series.max(),
        'Median': rcs_series.median(),
        'Skewness': skew(rcs_series.dropna()),
        'Kurtosis': kurtosis(rcs_series.dropna())
    })

    stats_path = 
    with open(stats_path, 'w') as f:
        f.write(global_stats.to_string())
    
    df_node_stats = sis_series.groupby(NODE_COL).agg(
        RCS_Mean='mean', 
        RCS_Std='std', 
        RCS_Min='min',
        RCS_Max='max',
        RCS_Skew='skew'
    ).rename(columns={
    })

    df_node_stats.columns =
    df_node_stats.sort_values(by='RCS_Mean', ascending=False, inplace=True)
    
    node_stats_path =
    df_node_stats.to_csv(node_stats_path)
    
    plt.figure(figsize=(6, 4))
    rcs_series.dropna().hist(bins=50, density=True, alpha=0.6, label='RCS (Normalized)')

    rcs_series.dropna().plot(kind='kde', color='red', linewidth=1.5, label='KDE')

    plt.axvline(global_stats['Mean'], color='blue', linestyle='--', linewidth=1, label=f'Mean ({global_stats["Mean"]:.3f})')
    plt.axvline(global_stats['Median'], color='green', linestyle=':', linewidth=1, label=f'Median ({global_stats["Median"]:.3f})')
    
    plt.title(f"Global Distribution of RCS")
    plt.xlabel(f"RCS ($\Delta$SRI, {RCS_COL})") 
    plt.ylabel("Density")
    plt.legend(frameon=False)
    plt.tight_layout()
    
    dist_fig_path = 
    plt.savefig(dist_fig_path)
    plt.close()

if __name__ == "__main__":
    main()
