import sys
import os
import json
import glob
import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Set
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1])) 
from constants import DATA_PATH
import pandas as pd
import numpy as np

MAPPING_CSV = Path(DATA_PATH) / "protocol_category_mapping.csv"  
TVL_DIR     = Path(DATA_PATH) / "tvl_csv"                 
OUT_DIR     = Path(DATA_PATH)                 

EXCLUDE_CATEGORIES = {"CEX", "Chain"}        

ABS_JUMP_USD  = 5_000_000.0
REL_JUMP_PCT  = 2.0
MAD_K         = 12.0
FILL_MISSING_WITH_FFILL = True
FFILL_LIMIT_DAYS        = None

RETURN_TYPE   = "log"     
LOG_EPS       = 1e-11     
WINSOR_Q      = 0.005     
START_DATE = "2020-12-31"
END_DATE   = "2025-10-31"
YEARS_BACK    = 3          
MIN_DAYS_KEEP = 250       

OUT_RET_WIDE  = os.path.join(OUT_DIR, "category_returns_wide.csv")
OUT_RET_LONG  = os.path.join(OUT_DIR, "category_returns_long.csv")
OUT_META      = os.path.join(OUT_DIR, "returns_dataset_report.json")

def ensure_out_dir():
    os.makedirs(OUT_DIR, exist_ok=True)

def load_mapping(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={c: c.lower() for c in df.columns})
    for col in ("protocol", "slug", "category"):
        assert col in df.columns, f"mapping wrong：{col}"
    df["protocol"] = df["protocol"].astype(str).str.strip()
    df["slug"] = df["slug"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    return df[["protocol", "slug", "category"]]

def list_tvl_csvs(tvl_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(tvl_dir, "*.csv")))

def read_protocol_tvl(fp: str) -> pd.DataFrame:
    df = pd.read_csv(fp)
    df = df.rename(columns={c: c.lower() for c in df.columns})
    for col in ("date", "tvl_usd", "slug"):
        assert col in df.columns, f"{os.path.basename(fp)} wrong：{col}"
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.normalize()
    df["tvl_usd"] = pd.to_numeric(df["tvl_usd"], errors="coerce")
    df["slug"] = df["slug"].astype(str).str.strip()
    return df[["date", "tvl_usd", "slug"]].sort_values("date")

def build_calendar(dfs: List[pd.DataFrame]) -> pd.DatetimeIndex:
    start = min(df["date"].min() for df in dfs if len(df))
    end   = max(df["date"].max() for df in dfs if len(df))
    return pd.date_range(start, end, freq="D", tz="UTC")

def mad(x: pd.Series) -> float:
    med = x.median()
    return max((x - med).abs().median(), 1e-9)

def flag_anomalies(level: pd.Series) -> pd.DataFrame:
    delta = level.diff()

    with np.errstate(divide="ignore", invalid="ignore"):
        pct = (level / level.shift(1)) - 1.0

    cond_abs = delta.abs() >= ABS_JUMP_USD
    cond_rel = pct.abs() >= REL_JUMP_PCT

    m = mad(delta.dropna())
    z = (delta - delta.median(skipna=True)).abs() / m
    cond_mad = z >= MAD_K

    jump_flag = (cond_abs | cond_rel | cond_mad).fillna(False)

    prev = level.shift(1)
    next_ = level.shift(-1)
    recovered = ((next_ > 0.7 * prev) & (next_ < 1.3 * prev))

    econ_anomaly = (jump_flag & ~recovered).fillna(False)

    tech_anomaly = (jump_flag & recovered).fillna(False)

    if len(level) > 0:
        tech_anomaly.iloc[0] = False
        econ_anomaly.iloc[0] = False

    return pd.DataFrame({
        "tech_anomaly": tech_anomaly,
        "econ_anomaly": econ_anomaly
    })

def repair(level: pd.Series, flags: pd.DataFrame) -> pd.Series:
    s = level.copy()

    tech = flags["tech_anomaly"]
    econ = flags["econ_anomaly"]
    s[tech] = np.nan
    if FILL_MISSING_WITH_FFILL:
        s = s.ffill(limit=FFILL_LIMIT_DAYS)
    s = s.bfill().fillna(0.0)
    s = s.mask(s < 0, 0.0)

    return s


def winsorize(s: pd.Series, q: float) -> pd.Series:
    if s.notna().sum() == 0:
        return s
    low, high = s.quantile(q), s.quantile(1 - q)
    return s.clip(lower=low, upper=high)

def main():
    ensure_out_dir()

    map_df = load_mapping(MAPPING_CSV)
    map_df = map_df[~map_df["category"].isin(EXCLUDE_CATEGORIES)].copy()
    slug_to_cat = dict(zip(map_df["slug"], map_df["category"]))
    valid_slugs = set(slug_to_cat.keys())

    files = list_tvl_csvs(TVL_DIR)
    proto_dfs = []
    for fp in files:
        df = read_protocol_tvl(fp)
        if df.empty:
            continue
        slug = df["slug"].iloc[0]
        if slug not in valid_slugs:
            continue
        df["category"] = slug_to_cat[slug]
        proto_dfs.append(df)

    cal = build_calendar(proto_dfs)
    cleaned = []
    for df in proto_dfs:
        df['date'] = pd.to_datetime(df['date'])
        df = df.drop_duplicates(subset=['date'], keep='last')      
        # s = df.set_index("date")["tvl_usd"].reindex(cal)
        s = df.set_index("date")["tvl_usd"].reindex(cal)

        s = s.mask(s < 0)  
        flags = flag_anomalies(s)
        s_clean = repair(s, flags)

        out = pd.DataFrame({
            "date": cal,
            "tvl_usd": s_clean.values,
            "tech_anomaly": flags["tech_anomaly"].values,
            "econ_anomaly": flags["econ_anomaly"].values,
            "slug": df["slug"].iloc[0],
            "category": df["category"].iloc[0],
        })

        cleaned.append(out)

    all_clean = pd.concat(cleaned, ignore_index=True)

    cat_level = (
        all_clean.groupby(["date", "category"], as_index=False)["tvl_usd"]
        .sum(min_count=1)
        .sort_values(["date", "category"])
    )

    lvl_wide = cat_level.pivot(index="date", columns="category", values="tvl_usd").sort_index()

    if START_DATE is not None or END_DATE is not None:
        start = pd.Timestamp(START_DATE, tz="UTC") if START_DATE else lvl_wide.index.min()
        end   = pd.Timestamp(END_DATE,   tz="UTC") if END_DATE   else lvl_wide.index.max()
        lvl_wide = lvl_wide.loc[(lvl_wide.index >= start) & (lvl_wide.index <= end)]
    elif YEARS_BACK is not None:
        end = lvl_wide.index.max()
        start = end - pd.Timedelta(days=int(365.25 * YEARS_BACK))
        lvl_wide = lvl_wide.loc[lvl_wide.index >= start]

    if RETURN_TYPE == "log":
        ret = np.log(lvl_wide.add(LOG_EPS)).diff()
    else:
        ret = lvl_wide.pct_change()

    ret = ret.iloc[1:].copy()
    ret = ret.fillna(method="ffill").fillna(method="bfill")
    ret = ret.apply(lambda s: winsorize(s, WINSOR_Q), axis=0)
    stds = ret.std(axis=0, ddof=1)
    keep_cols = stds[stds > 0].index.tolist()
    ret = ret[keep_cols]

    ret.to_csv(OUT_RET_WIDE, index=True)  # index 为 date
    ret_long = ret.reset_index().melt(id_vars="date", var_name="category", value_name="ret")
    ret_long.to_csv(OUT_RET_LONG, index=False)

    meta = {
        "n_days": int(ret.shape[0]),
        "n_categories": int(ret.shape[1]),
        "date_start": ret.index.min().strftime("%Y-%m-%d"),
        "date_end": ret.index.max().strftime("%Y-%m-%d"),
        "return_type": RETURN_TYPE,
        "winsor_quantile": WINSOR_Q,
        "years_back": YEARS_BACK,
        "dropped_zero_var_categories": sorted(set(stds.index) - set(keep_cols)),
    }
    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    ANOMALY_CSV = os.path.join(OUT_DIR, "anomaly_flags.csv")
    pd.concat(cleaned, ignore_index=True)[
        ["date", "slug", "category", "tech_anomaly", "econ_anomaly"]
    ].to_csv(ANOMALY_CSV, index=False)

if __name__ == "__main__":
    main()
