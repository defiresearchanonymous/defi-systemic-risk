import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[1]))
from constants import RESULTS_PATH 

OUT_DIR = 
OUT_DIR.mkdir(parents=True, exist_ok=True)

PANEL_PATH = 
SUMMARY_PATH = 
DATE_COL = 
NODE_COL = 
SCORE_COL_PANEL = 
MEAN_COL = 
TOPK = 10

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "figure.dpi": 300,
    "pdf.fonttype": 42  
})

def read_data():
    df_panel = pd.read_csv(PANEL_PATH)
    df_panel.columns = df_panel.columns.str.strip()
    df_panel[DATE_COL] = pd.to_datetime(df_panel[DATE_COL])

    df_summary = pd.read_csv(SUMMARY_PATH)
    df_summary.columns = df_summary.columns.str.strip()
    df_summary[MEAN_COL] = pd.to_numeric(df_summary[MEAN_COL], errors="coerce")
    df_summary = df_summary.sort_values(MEAN_COL, ascending=False).dropna(subset=[MEAN_COL])
    
    return df_panel, df_summary

def compute_freq(df_panel):
    top_daily = df_panel.sort_values([DATE_COL, SCORE_COL_PANEL], ascending=[True, False]).groupby(DATE_COL).head(TOPK)
    freq = top_daily.groupby(NODE_COL).size().reset_index(name="count")
    freq = freq.sort_values("count", ascending=False)
    return freq

def draw_single_plot(labels, values, xlabel, title=None, is_int=False, show_title=True):
    fig, ax = plt.subplots(figsize=(5, 4))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color="#4C72B0", edgecolor="white", height=0.7)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    
    if show_title and title:
        ax.set_title(title, fontweight='bold', pad=12)
    
    ax.set_xlabel(xlabel)

    for bar in bars:
        width = bar.get_width()
        txt = f"{int(width)}" if is_int else f"{width:.3f}"
        ax.text(width + (max(values)*0.01), bar.get_y() + bar.get_height()/2, 
                txt, va='center', fontsize=8)
    
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.grid(axis='x', linestyle='--', alpha=0.3)
    plt.tight_layout()
    return fig

def main():
    df_p, df_s = read_data()
    df_f = compute_freq(df_p)
    
    f_top = df_f.head(TOPK)
    m_top = df_s.head(TOPK)
    
    fig_f = draw_single_plot(f_top[NODE_COL].values, f_top["count"].values, 
                             "Occurrence Count", is_int=True, show_title=False)
    fig_f.savefig(OUT_DIR / "fig_freq_top10.pdf", format='pdf', bbox_inches='tight')
    
    fig_m = draw_single_plot(m_top[NODE_COL].values, m_top[MEAN_COL].values, 
                             "Average RCS Score", is_int=False, show_title=False)
    fig_m.savefig(OUT_DIR / "fig_mean_rcs_top10.pdf", format='pdf', bbox_inches='tight')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    for ax, data, col, lab, title, is_i in zip([ax1, ax2], 
                                              [f_top, m_top], 
                                              ["count", MEAN_COL],
                                              ["Count", "Score"],
                                              ["Frequency Rank", "Mean SIS Rank"],
                                              [True, False]):
        y = np.arange(len(data))
        ax.barh(y, data[col], color="#4C72B0")
        ax.set_yticks(y)
        ax.set_yticklabels(data[NODE_COL])
        ax.invert_yaxis()
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel(lab)
        ax.grid(axis='x', alpha=0.2)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_combined_preview.png", dpi=300)
  
if __name__ == "__main__":
    main()
