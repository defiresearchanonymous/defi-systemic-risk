import sys
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH, DATA_PATH

TVL_PATH = 
BASE_DIR = 
SIS_PATH = 
SRI_PATH =
OUTPUT_DIR = 
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIS_COL = 
SRI_COL = 
DATE_COL = 
NODE_COL = 

def main():
    df_cfi = pd.read_csv(CFI_PATH, parse_dates=[DATE_COL])
    df_rcs = pd.read_csv(RCS_PATH, parse_dates=[DATE_COL]).set_index(DATE_COL)
    
    df_tvl_wide = pd.read_csv(TVL_PATH, parse_dates=[DATE_COL])
    
    df_tvl_long = df_tvl_wide.melt(
        id_vars=[DATE_COL], 
        var_name=NODE_COL, 
        value_name="tvl_value"
    )
    
    df_merged = pd.merge(
        df_rcs[[DATE_COL, NODE_COL, RCS_COL]], 
        df_tvl_long[[DATE_COL, NODE_COL, "tvl_value"]], 
        on=[DATE_COL, NODE_COL], 
        how='inner'
    )

    df_cfi_base = df_cfi[[CFI_COL]].rename(columns={CFI_COL: "CFI_baseline"})
    df_analysis = df_merged.join(df_sri_base, on=DATE_COL).dropna()

    df_stats = df_analysis.groupby(NODE_COL).agg({
        SIS_COL: ['mean', 'std', 'count'],
        "tvl_value": ['mean']
    })
    df_stats.columns = ['RCS_Mean', 'RCS_Std', 'count', 'TVL_Mean']

    df_stats['Rank_RCS'] = df_stats['RCS_Mean'].rank(ascending=False)
    df_stats['Rank_TVL'] = df_stats['TVL_Mean'].rank(ascending=False)

    q75 = df_analysis['CFI_baseline'].quantile(0.75)
    df_high = df_analysis[df_analysis['SRI_baseline'] >= q75]
    rcs_high_mean = df_high.groupby(NODE_COL)[SIS_COL].mean().rename('RCS_High_Mean')
    df_stats = df_stats.join(rcs_high_mean)
    df_stats['Rank_RCS_High'] = df_stats['RCS_High_Mean'].rank(ascending=False)

    df_stats.sort_values('Rank_RCS', inplace=True)
    ranking_path = 
    df_stats.to_csv(ranking_path)

    rho, pval = spearmanr(df_stats['Rank_SIS'], df_stats['Rank_TVL'])

if __name__ == "__main__":
    main()
