import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = 
ATTACK = 
df = pd.read_csv(ATTACK, parse_dates=["date"])

# define regimes by SRI_full_z quantiles
q_hi = df["SRI_full_z"].quantile(0.8)
q_lo = df["SRI_full_z"].quantile(0.2)

df_hi = df[df["SRI_full_z"] >= q_hi].copy()
df_lo = df[df["SRI_full_z"] <= q_lo].copy()

def summarize(sub):
    out = (sub.groupby("k")[["SRI_drop_targeted","SRI_drop_random_mean","SRI_drop_strength"]]
              .mean()
              .rename(columns={
                  "SRI_drop_targeted":"targeted_mean",
                  "SRI_drop_random_mean":"random_mean",
                  "SRI_drop_strength":"strength_mean"
              }))
    out["gap_targeted_minus_random"] = out["targeted_mean"] - out["random_mean"]
    out["gap_targeted_minus_strength"] = out["targeted_mean"] - out["strength_mean"]
    return out.reset_index()

hi = summarize(df_hi).add_suffix("_high")
lo = summarize(df_lo).add_suffix("_low")

hi = hi.rename(columns={"k_high":"k"})
lo = lo.rename(columns={"k_low":"k"})

tbl = hi.merge(lo, on="k", how="inner").sort_values("k")
print(tbl.to_string(index=False))

OUT = 
tbl.to_csv(OUT, index=False)

