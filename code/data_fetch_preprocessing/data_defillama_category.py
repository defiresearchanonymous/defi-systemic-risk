"""
DeFiLlama protocols -> Category
"""
import argparse
import csv
import json
import sys
import time
from typing import Any, Dict, List, Tuple
import requests
from pathlib import Path
from datetime import datetime
sys.path.append(str(Path(__file__).resolve().parents[1])) 
from constants import DATA_PATH

OPEN_API_PROTOCOLS_URL = "https://api.llama.fi/protocols"  
PRO_API_BASE = "https://pro-api.llama.fi"

CSV_OUT = Path(DATA_PATH) / "protocol_category_mapping.csv"
JSON_OUT = Path(DATA_PATH) / "categories_unique.json"

def fetch_protocols(pro_key: str = None, max_retries: int = 3, timeout: int = 30) -> List[Dict[str, Any]]:
    if pro_key:
        url = f"{PRO_API_BASE}/{pro_key}/api/protocols"
        headers = {}
    else:
        url = OPEN_API_PROTOCOLS_URL
        headers = {}

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list):
                    return data
                else:
                    raise ValueError("Unexpected JSON shape (expected list).")
            else:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(1.5 * attempt)
            else:
                raise e
    raise last_err or RuntimeError("Unknown error fetching protocols")

def is_active_protocol(p: Dict[str, Any]) -> bool:
    cat = p.get("category")
    tvl = p.get("tvl", 0)
    if not cat or (not isinstance(cat, str)) or not cat.strip():
        return False

    try:
        tvl_val = float(tvl)
    except Exception:
        tvl_val = 0.0

    if tvl_val <= 0:
        return False

    if bool(p.get("dead")) is True:
        return False
    if bool(p.get("rugged")) is True:
        return False

    return True

def build_mapping(protocols: List[Dict[str, Any]]) -> Tuple[List[Tuple[str, str, str]], Dict[str, int]]:
    rows: List[Tuple[str, str, str]] = []
    counts: Dict[str, int] = {}

    for p in protocols:
        name = str(p.get("name", "")).strip()
        slug = str(p.get("slug", "") or p.get("slugify", "") or p.get("id", "")).strip()
        category = str(p.get("category", "")).strip()

        if not (name and category):
            continue

        rows.append((name, slug, category))
        counts[category] = counts.get(category, 0) + 1

    return rows, counts

def write_csv(rows: List[Tuple[str, str, str]], out_path: str = CSV_OUT) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "slug", "category"])
        for r in rows:
            w.writerow(r)

def write_categories_json(counts: Dict[str, int], out_path: str = JSON_OUT) -> None:
    payload = {
        "total_unique_categories": len(counts),
        "categories": [
            {"category": k, "protocol_count": v}
            for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
        ],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

def main():
    parser = argparse.ArgumentParser(description="Fetch DeFiLlama Protocol → Category mapping")
    parser.add_argument("--pro-key", type=str, default=None, help="DeFiLlama Pro API Key")
    parser.add_argument("--no-filter", action="store_true")
    args = parser.parse_args()

    try:
        data = fetch_protocols(pro_key=args.pro_key)
    except Exception as e:
        print(f"[ERROR] Fetch protocol list failed: {e}", file=sys.stderr)
        sys.exit(1)

    if args.no_filter:
        filtered = [p for p in data if p.get("category")]
    else:
        filtered = [p for p in data if is_active_protocol(p)]

    rows, counts = build_mapping(filtered)
    if not rows:
        print("[WARN] Do not have any protocol mappings", file=sys.stderr)

    write_csv(rows, CSV_OUT)
    write_categories_json(counts, JSON_OUT)

    top_preview = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))[:15]
    for cat, c in top_preview:
        print(f"  - {cat}: {c}")

if __name__ == "__main__":
    main()
