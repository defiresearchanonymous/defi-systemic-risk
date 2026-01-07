import argparse
import asyncio
import csv
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple, Set, Union
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1])) 
from constants import DATA_PATH 
import aiohttp
from aiohttp import ClientResponseError

OPEN_PROTOCOLS_URL   = "https://api.llama.fi/protocols"     
OPEN_PROTOCOL_INFO   = "https://api.llama.fi/protocol/{slug}"  

PRO_BASE             = "https://pro-api.llama.fi"
PRO_PROTOCOLS_PATH  = "/api/protocols"
PRO_PROTOCOL_PATH   = "/api/protocol/{slug}"

OUT_DIR              = DATA_PATH
TVL_DIR              = os.path.join(OUT_DIR, "tvl")
FAILED_JSON          = os.path.join(OUT_DIR, "summary_failed.json")
MERGED_CSV           = os.path.join(OUT_DIR, "tvl_merged.csv")
CHECKPOINT_FILE      = os.path.join(OUT_DIR, "checkpoint_done_slugs.txt")

CONFIG = {
    "PRO_KEY": None,               
    "PROTOCOL_CSV": None,          
    "FILTER_CATEGORIES": None,     
    "NO_ACTIVE_FILTER": True,      
    "CONCURRENCY": 6,               
    "RPS": 2.0,                   
    "MERGE_OUTPUT": False,         
}

def ensure_dirs():
    os.makedirs(TVL_DIR, exist_ok=True)

def unix_to_datestr(ts: Union[int, float]) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")

def is_active_protocol(p: Dict[str, Any]) -> bool:
    cat = (p.get("category") or "").strip()
    if not cat:
        return False
    tvl = p.get("tvl", 0)
    try:
        tvl = float(tvl)
    except Exception:
        tvl = 0.0
    if tvl <= 0:
        return False
    if bool(p.get("dead")) is True:
        return False
    if bool(p.get("rugged")) is True:
        return False
    return True

def read_core_protocols_from_csv(csv_path: str, categories_filter: Optional[Set[str]] = None) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            name = (r.get("protocol") or r.get("name") or "").strip()
            slug = (r.get("slug") or r.get("id") or "").strip()
            category = (r.get("category") or "").strip()
            if not (name and slug):
                continue
            if categories_filter and category not in categories_filter:
                continue
            rows.append((name, slug))
    return rows

async def fetch_json(session: aiohttp.ClientSession, url: str, *, rps: float, semaphore: asyncio.Semaphore, max_retries: int = 4) -> Any:
    delay = max(0.0, 1.0 / max(rps, 0.001))
    backoff = 1.5
    for attempt in range(1, max_retries + 1):
        async with semaphore:
            await asyncio.sleep(delay)  
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                    resp.raise_for_status()
                    return await resp.json()
            except (aiohttp.ClientConnectionError, aiohttp.ServerTimeoutError, ClientResponseError) as e:
                if attempt < max_retries:
                    await asyncio.sleep((backoff ** attempt))
                else:
                    raise e

def aggregate_from_chain_tvls(chain_tvls: Dict[str, Any]) -> List[Dict[str, Any]]:
    buckets: Dict[int, float] = {}
    if not isinstance(chain_tvls, dict):
        return []
    for _, chain_obj in chain_tvls.items():
        series = chain_obj.get("tvl") if isinstance(chain_obj, dict) else None
        if not isinstance(series, list):
            continue
        for point in series:
            try:
                d = int(point.get("date"))
                v = float(point.get("totalLiquidityUSD", 0))
            except Exception:
                continue
            buckets[d] = buckets.get(d, 0.0) + v
    out = [{"date": d, "totalLiquidityUSD": v} for d, v in sorted(buckets.items())]
    return out

def tvl_rows_from_payload(payload: Dict[str, Any], protocol_name: str, slug: str) -> List[Tuple[int, str, float, str, str]]:
    rows: List[Tuple[int, str, float, str, str]] = []
    series = payload.get("tvl")
    if not isinstance(series, list) or len(series) == 0:
        series = aggregate_from_chain_tvls(payload.get("chainTvls", {}))
    if not series:
        return rows
    for p in series:
        try:
            ts = int(p["date"]) 
            d = unix_to_datestr(ts)
            v = float(p.get("totalLiquidityUSD", p.get("tvl", 0.0)))
        except Exception:
            continue
        rows.append((ts, d, v, protocol_name, slug))
    
    rows = sorted({(ts, d, v, protocol_name, slug) for (ts, d, v, protocol_name, slug) in rows}, key=lambda x: x[0])
    return rows

def write_protocol_csv(slug: str, rows: List[Tuple[int, str, float, str, str]]) -> None:
    out_path = os.path.join(TVL_DIR, f"{slug}.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "date", "tvl_usd", "protocol", "slug"])
        w.writerows(rows)

def append_checkpoint(slug: str):
    with open(CHECKPOINT_FILE, "a", encoding="utf-8") as f:
        f.write(slug + "\n")

def load_done_slugs() -> Set[str]:
    if not os.path.exists(CHECKPOINT_FILE):
        return set()
    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}

async def fetch_all_tvl(
    pro_key: Optional[str],
    rps: float,
    concurrency: int,
    from_csv: Optional[str],
    categories: Optional[List[str]],
    no_active_filter: bool,
    merge_output: bool,
) -> None:

    ensure_dirs()
    failed: Dict[str, str] = {}
    done_slugs: Set[str] = load_done_slugs()

    if from_csv:
        cat_set = set(categories) if categories else None
        proto_list = read_core_protocols_from_csv(from_csv, cat_set)
    else:
        if pro_key:
            base = f"{PRO_BASE}/{pro_key}"
            url = f"{base}{PRO_PROTOCOLS_PATH}"
        else:
            url = OPEN_PROTOCOLS_URL

        async with aiohttp.ClientSession() as session:
            raw = await fetch_json(session, url, rps=rps, semaphore=asyncio.Semaphore(max(1, concurrency)))
        proto_list = []
        for p in raw:
            if not no_active_filter and not is_active_protocol(p):
                continue
            name = (p.get("name") or "").strip()
            slug = (p.get("slug") or p.get("slugify") or p.get("id") or "").strip()
            if name and slug:
                if categories and p.get("category") not in set(categories):
                    continue
                proto_list.append((name, slug))

    if not proto_list:
        print("[ERROR] protocol list is empty）")
        return

    semaphore = asyncio.Semaphore(concurrency)

    async def worker(session: aiohttp.ClientSession, name: str, slug: str):
        if slug in done_slugs:
            return 
        if pro_key:
            base = f"{PRO_BASE}/{pro_key}"
            url = f"{base}{PRO_PROTOCOL_PATH.format(slug=slug)}"
        else:
            url = OPEN_PROTOCOL_INFO.format(slug=slug)

        try:
            payload = await fetch_json(session, url, rps=rps, semaphore=semaphore)
            rows = tvl_rows_from_payload(payload, name, slug)
            if not rows:
                failed[slug] = "Empty TVL series"
                return
            write_protocol_csv(slug, rows)
            append_checkpoint(slug)
        except Exception as e:
            failed[slug] = str(e)[:300]

    async with aiohttp.ClientSession() as session:
        tasks = [asyncio.create_task(worker(session, n, s)) for (n, s) in proto_list]
        for i, t in enumerate(asyncio.as_completed(tasks), 1):
            try:
                await t
            except Exception:
                pass
            if i % 50 == 0:
                print(f"processing：{i}/{len(tasks)}")

    if failed:
        with open(FAILED_JSON, "w", encoding="utf-8") as f:
            json.dump(failed, f, ensure_ascii=False, indent=2)
        print(f"[WARN] we have {len(failed)} protocols failed，details in：{FAILED_JSON}")

    if merge_output:
        import glob
        files = glob.glob(os.path.join(TVL_DIR, "*.csv"))
        with open(MERGED_CSV, "w", newline="", encoding="utf-8") as out:
            w = csv.writer(out)
            w.writerow(["timestamp", "date", "tvl_usd", "protocol", "slug"])
            for fp in files:
                with open(fp, "r", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    header = next(reader, None)
                    for row in reader:
                        w.writerow(row)

def main():
    cfg = CONFIG
    categories_list = cfg["FILTER_CATEGORIES"] if isinstance(cfg["FILTER_CATEGORIES"], list) else None
    
    try:
        asyncio.run(fetch_all_tvl(
            pro_key=cfg["PRO_KEY"],
            rps=cfg["RPS"],
            concurrency=cfg["CONCURRENCY"],
            from_csv=cfg["PROTOCOL_CSV"],
            categories=categories_list,
            no_active_filter=cfg["NO_ACTIVE_FILTER"],
            merge_output=cfg["MERGE_OUTPUT"],
        ))
    except KeyboardInterrupt:
        print("User Interruption")
    except Exception as e:
        print(f"[FATAL] {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
