import pandas as pd
import numpy as np
import os
from pathlib import Path
import glob
from typing import Dict, Any, List, Optional, Union
import sys
sys.path.append(str(Path(__file__).resolve().parents[1])) 
from constants import DATA_PATH 

DATA_ROOT = Path(DATA_PATH)
TVL_DIR = Path(DATA_ROOT) / "tvl"
MAPPING_CSV = Path(DATA_ROOT) / "protocol_category_mapping.csv"

CATEGORY_TVL_WIDE_OUTPUT = Path(DATA_ROOT) / "category_tvl_interpolated_wide.csv"
TOTAL_TVL_OUTPUT = Path(DATA_ROOT) / "total_tvl_time_series.csv"
COMPARISON_CSV_OUTPUT = Path(DATA_ROOT) / "tvl_comparison_summary_post_clean.csv" 

DATE_COL_NAME = "date"
TVL_COL_NAME = "tvl_usd"
MAPPING_PROTOCOL_COL = "slug"
MAPPING_CATEGORY_COL = "category"

EXCLUDE_CATEGORIES = {"CEX", "Chain"} 
ALL_TVL_CSV_PATH = DATA_ROOT / "All.csv" 
DUPLICATE_TVL_RECORDS = []

def interpolate_protocol_tvl(df: pd.DataFrame, protocol_slug: str) -> pd.DataFrame:
    if df.empty:
        return df

    date_counts = df[DATE_COL_NAME].value_counts()
    duplicate_dates = date_counts[date_counts > 1].index
    
    if not duplicate_dates.empty:
        df_duplicates = df[df[DATE_COL_NAME].isin(duplicate_dates)].sort_values(DATE_COL_NAME)

        df_aggregated = df_duplicates.groupby(DATE_COL_NAME, as_index=False)[TVL_COL_NAME].max()

        for dup_date in duplicate_dates:
            original_tvls = df_duplicates[df_duplicates[DATE_COL_NAME] == dup_date][TVL_COL_NAME].tolist()
            aggregated_tvl = df_aggregated[df_aggregated[DATE_COL_NAME] == dup_date][TVL_COL_NAME].iloc[0]

            max_tvl = max(original_tvls)
            
            DUPLICATE_TVL_RECORDS.append({
                "protocol_slug": protocol_slug,
                "date": dup_date.strftime('%Y-%m-%d'),
                "original_tvl_records_count": len(original_tvls),
                "original_tvl_values": str(original_tvls), 
                "processed_value": aggregated_tvl, 
                "processing_method": "Max",
            })

        df = df.groupby(DATE_COL_NAME, as_index=False)[TVL_COL_NAME].max()
    else:
        df = df.copy() 

    df = df.set_index(DATE_COL_NAME).sort_index()

    idx = pd.date_range(df.index.min(), df.index.max(), freq='D')
    df_interp = df.reindex(idx)

    df_interp[TVL_COL_NAME] = df_interp[TVL_COL_NAME].interpolate(method='linear')

    df_interp = df_interp.fillna(0.0)

    return df_interp.reset_index().rename(columns={'index': DATE_COL_NAME})

def load_and_map_protocols(mapping_path: Path) -> Dict[str, str]:
    m = pd.read_csv(mapping_path)      
    m['category_lower'] = m[MAPPING_CATEGORY_COL].str.lower()

    excluded_set = {cat.lower() for cat in EXCLUDE_CATEGORIES}
    m_filtered = m[~m['category_lower'].isin(excluded_set)].copy()
    
    return dict(zip(m_filtered[MAPPING_PROTOCOL_COL].astype(str), m_filtered[MAPPING_CATEGORY_COL].astype(str)))

def compare_total_tvl(internal_tvl_path: Path, external_tvl_path: Path, output_path: Path):

    try:
        df_internal = pd.read_csv(internal_tvl_path)
        df_internal['date'] = pd.to_datetime(df_internal['date'])
        df_internal.rename(columns={'Total_TVL': 'Computed_TVL'}, inplace=True)
    except Exception as e:
        print(f"ERROR：loading total TVL failed: {e}")
        return

    try:
        df_external = pd.read_csv(external_tvl_path)
        df_external.rename(columns={'Date': 'date', 'TVL': 'DeFiLlama_TVL'}, inplace=True)
        df_external['date'] = pd.to_datetime(df_external['date'])
        df_external = df_external[['Timestamp', 'date', 'DeFiLlama_TVL']]
    except Exception as e:
        print(f"ERROR：loading All.csv failed: {e}")
        return

    df_merged = pd.merge(df_external, df_internal, on='date', how='inner')
    df_merged['Difference'] = df_merged['DeFiLlama_TVL'] - df_merged['Computed_TVL']

    output_cols = ['Timestamp', 'date', 'DeFiLlama_TVL', 'Computed_TVL', 'Difference']
    df_final = df_merged[output_cols].sort_values('date').rename(columns={'date': 'Date'})
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(output_path, index=False)

def aggregate_and_save(tvl_dir: Path, mapping_dict: Dict[str, str], wide_output: Path, total_output: Path):
    
    files = list(tvl_dir.glob("*.csv"))
    all_interpolated_data = []

    for path in files:
        slug = path.stem 
        if slug not in mapping_dict:
            continue

        category = mapping_dict[slug]
        
        try:
            df_protocol = pd.read_csv(path)

            if TVL_COL_NAME not in df_protocol.columns:
                 df_protocol.columns = ['timestamp', 'date', 'tvl_usd'] + list(df_protocol.columns[3:])
            
            df_protocol[DATE_COL_NAME] = pd.to_datetime(df_protocol[DATE_COL_NAME])
            df_protocol = df_protocol[[DATE_COL_NAME, TVL_COL_NAME]]

            df_interp = interpolate_protocol_tvl(df_protocol, protocol_slug=slug)
 
            df_interp['category'] = category
            all_interpolated_data.append(df_interp)
            
        except Exception as e:
            print(f"  ERROR: protocol {slug} processing failed: {e}")
            continue

    merged_df = pd.concat(all_interpolated_data, ignore_index=True)

    category_grouped = (
        merged_df
        .groupby([DATE_COL_NAME, 'category'])[TVL_COL_NAME]
        .sum()
    )

    cat_wide = category_grouped.unstack(fill_value=0.0) 
    cat_wide.index.name = DATE_COL_NAME
    cat_wide.columns.name = 'category'
    cat_wide.to_csv(wide_output)

    total_tvl_series = cat_wide.sum(axis=1).to_frame(name='Total_TVL')
    total_tvl_series.index.name = DATE_COL_NAME
    total_tvl_series.to_csv(total_output)

    if DUPLICATE_TVL_RECORDS:
        df_duplicates_log = pd.DataFrame(DUPLICATE_TVL_RECORDS)
        DUPLICATE_LOG_OUTPUT = Path(DATA_ROOT) / "tvl_duplicate_aggregation_log.csv"
        df_duplicates_log.to_csv(DUPLICATE_LOG_OUTPUT, index=False)
        print(f"\n Find {len(df_duplicates_log)} duplicated data，saved to: {DUPLICATE_LOG_OUTPUT}")
    else:
        print("\n Do not find any duplicated data.")

def main():
    TVL_DIR.mkdir(parents=True, exist_ok=True)
    
    try:
        mapping_dict = load_and_map_protocols(MAPPING_CSV)

        aggregate_and_save(TVL_DIR, mapping_dict, CATEGORY_TVL_WIDE_OUTPUT, TOTAL_TVL_OUTPUT)

        compare_total_tvl(TOTAL_TVL_OUTPUT, ALL_TVL_CSV_PATH, COMPARISON_CSV_OUTPUT)
        
    except FileNotFoundError as e:
        print(f"Do not find any files: {e}")
    except ValueError as e:
        print(f"Data error: {e}")
    except Exception as e:
        print(f"Undefined error: {e}")

if __name__ == "__main__":
    main()
