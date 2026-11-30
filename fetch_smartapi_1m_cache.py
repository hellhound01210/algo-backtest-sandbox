#!/usr/bin/env python3
"""
Chunked, Resumable Angel One SmartAPI 1-Minute & Daily Parquet Fetcher (v1.2.3-fixed).

Environment variables (checked in order):
  API Key     : ANGEL_HIST_API_KEY | ANGEL_API_KEY
  Client Code : ANGEL_CLIENT_CODE  | ANGEL_CLIENT_ID
  PIN / Pass  : ANGEL_MPIN         | ANGEL_PASSWORD | ANGEL_PIN
  TOTP Secret : ANGEL_TOTP_SECRET  | ANGEL_TOTP_KEY
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import pyotp
import requests
from SmartApi import SmartConnect

IST = timezone(timedelta(hours=5, minutes=30))
BUCKET_EPOCH = date(2020, 1, 1)  # Fixed anchor so historical chunk keys never shift across days

SCRIP_MASTER_URLS = [
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
]

NIFTY_50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDUSINDBK", "INFY",
    "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "NESTLEIND", "NTPC", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN",
    "SUNPHARMA", "TATACONSUM", "TATASTEEL", "TCS", "TECHM",
    "TITAN", "TRENT", "ULTRACEMCO", "WIPRO", "MAXHEALTH",
]

NIFTY_NEXT_50 = [
    "ABB", "ADANIENSOL", "ADANIGREEN", "ADANIPOWER", "AMBUJACEM",
    "BAJAJHLDNG", "BANKBARODA", "BOSCHLTD", "BPCL", "BRITANNIA",
    "CANBK", "CGPOWER", "CHOLAFIN", "DABUR", "DIVISLAB",
    "DLF", "DMART", "GAIL", "GODREJCP", "HAL",
    "HAVELLS", "HINDZINC", "HYUNDAI", "ICICIGI", "ICICIPRULI",
    "INDHOTEL", "INDIGO", "IOC", "IRFC", "JINDALSTEL",
    "JSWENERGY", "LICI", "LODHA", "LTIM", "MAZDOCK",
    "MOTHERSON", "NAUKRI", "PFC", "PIDILITIND", "PNB",
    "RECLTD", "SHREECEM", "SIEMENS", "SOLARINDS", "TATAPOWER",
    "TORNTPHARM", "TVSMOTOR", "UNITDSPR", "VBL", "VEDL",
]


class SmartAPIRateLimiter:
    """Enforces <= 35 req/min, >= 1.65s spacing, and a hard per-run hourly budget."""

    def __init__(self, min_interval_sec: float = 1.65, max_per_min: int = 35, max_calls: int = 1400):
        self.min_interval = min_interval_sec
        self.max_per_min = max_per_min
        self.max_calls = max_calls
        self.calls_made = 0
        self._window: deque = deque()
        self._last_ts = 0.0

    def acquire(self) -> bool:
        if self.calls_made >= self.max_calls:
            return False
        now = time.monotonic()

        wait_sec = self.min_interval - (now - self._last_ts)
        if wait_sec > 0:
            time.sleep(wait_sec)
            now = time.monotonic()

        while self._window and (now - self._window[0]) >= 60.5:
            self._window.popleft()
        if len(self._window) >= self.max_per_min:
            sleep_for = 60.5 - (now - self._window[0])
            if sleep_for > 0:
                time.sleep(sleep_for)
            now = time.monotonic()
            while self._window and (now - self._window[0]) >= 60.5:
                self._window.popleft()

        self._last_ts = now
        self._window.append(now)
        self.calls_made += 1
        return True


def _get_env_any(*names: str) -> str:
    for n in names:
        val = os.getenv(n, "").strip()
        if val:
            return val
    raise RuntimeError(f"Missing required environment variable. Set one of: {', '.join(names)}")


def login_smartapi() -> Tuple[SmartConnect, str]:
    api_key = _get_env_any("ANGEL_HIST_API_KEY", "ANGEL_API_KEY")
    client_code = _get_env_any("ANGEL_CLIENT_CODE", "ANGEL_CLIENT_ID")
    mpin = _get_env_any("ANGEL_MPIN", "ANGEL_PASSWORD", "ANGEL_PIN")
    totp_secret = _get_env_any("ANGEL_TOTP_SECRET", "ANGEL_TOTP_KEY")

    smart_api = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret).now()
    resp = smart_api.generateSession(client_code, mpin, totp)
    if not isinstance(resp, dict) or not resp.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {resp}")
    print(f"[AUTH] Logged in as {client_code}")
    return smart_api, client_code


def load_nse_eq_tokens(cache_file: Path) -> Dict[str, str]:
    use_cached = cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < 86_400
    data = None

    if use_cached:
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            data = None

    if data is None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        last_err = None
        for url in SCRIP_MASTER_URLS:
            for attempt in range(1, 4):
                try:
                    print(f"[MASTER] Downloading Scrip Master from {url} (attempt {attempt})...")
                    r = requests.get(url, timeout=90, stream=True)
                    r.raise_for_status()
                    raw_bytes = b"".join(chunk for chunk in r.iter_content(chunk_size=1024 * 512) if chunk)
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                    if isinstance(parsed, list) and len(parsed) > 10_000:
                        tmp = cache_file.with_suffix(".tmp")
                        tmp.write_bytes(raw_bytes)
                        tmp.replace(cache_file)
                        data = parsed
                        break
                except Exception as exc:
                    last_err = exc
                    time.sleep(3 * attempt)
            if data is not None:
                break
        if data is None:
            raise RuntimeError(f"Failed to download OpenAPIScripMaster.json: {last_err}")

    token_map: Dict[str, str] = {}
    for item in data:
        if item.get("exch_seg") == "NSE":
            tsym = str(item.get("symbol", "")).upper()
            if tsym.endswith("-EQ"):
                token_map[tsym[:-3]] = str(item.get("token"))
    print(f"[MASTER] Mapped {len(token_map)} NSE -EQ tokens")
    return token_map


def fetch_candle_chunk(
    smart_api: SmartConnect,
    limiter: SmartAPIRateLimiter,
    token: str,
    interval: str,
    start_dt: datetime,
    end_dt: datetime,
) -> Tuple[Optional[pd.DataFrame], str]:
    """
    Returns (df_or_None, status) where status is strictly one of:
      - "ok"     : API returned status=True (df may be empty if no trades in window)
      - "budget" : Per-run call limit reached before completing call
      - "error"  : All retry attempts failed (do NOT mark chunk done or exhausted)
    """
    payload = {
        "exchange": "NSE",
        "symboltoken": token,
        "interval": interval,
        "fromdate": start_dt.strftime("%Y-%m-%d %H:%M"),
        "todate": end_dt.strftime("%Y-%m-%d %H:%M"),
    }

    for attempt in range(1, 5):
        if not limiter.acquire():
            return None, "budget"
        try:
            resp = smart_api.getCandleData(payload)
            if isinstance(resp, dict) and resp.get("status"):
                rows = resp.get("data") or []
                if not rows:
                    return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"]), "ok"
                df = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
                df["datetime"] = pd.to_datetime(df["datetime"])
                return df, "ok"

            err_code = str(resp.get("errorcode", "")) if isinstance(resp, dict) else ""
            msg = str(resp.get("message", resp)) if isinstance(resp, dict) else str(resp)
            print(f"  [WARN] getCandleData attempt {attempt} failed ({err_code}): {msg}")
            if "access rate" in msg.lower() or "403" in msg or err_code in ("AB1004", "AG8001"):
                time.sleep(15 * attempt)
            else:
                time.sleep(4 * attempt)
        except Exception as exc:
            msg = str(exc)
            print(f"  [WARN] Exception on attempt {attempt}: {msg}")
            if "403" in msg or "rate" in msg.lower():
                time.sleep(20 * attempt)
            else:
                time.sleep(5 * attempt)

    return None, "error"


def merge_and_save_parquet(path: Path, frames: List[pd.DataFrame]) -> int:
    existing = pd.read_parquet(path) if path.exists() else None
    all_parts = [f for f in ([existing] + frames) if f is not None and not f.empty]
    if not all_parts:
        return 0
    merged = pd.concat(all_parts, ignore_index=True)
    merged["datetime"] = pd.to_datetime(merged["datetime"])
    merged = merged.sort_values("datetime").drop_duplicates(subset=["datetime"], keep="last").reset_index(drop=True)
    tmp = path.with_suffix(".tmp.parquet")
    merged.to_parquet(tmp, index=False)
    tmp.replace(path)
    return len(merged)


def build_fixed_1m_buckets(
    start_date: date,
    now_ist: datetime,
    bucket_days: int = 25,
) -> List[Tuple[str, datetime, datetime, bool]]:
    """
    Generates invariant, epoch-aligned 25-day buckets (newest -> oldest).
    Returns list of (chunk_key, start_dt, end_dt, is_closed_bucket).
    Closed buckets strictly end before today's IST date and keep permanent keys across days.
    """
    end_date = now_ist.date()
    first_b = max(0, (start_date - BUCKET_EPOCH).days // bucket_days)
    last_b = max(first_b, (end_date - BUCKET_EPOCH).days // bucket_days)

    buckets: List[Tuple[str, datetime, datetime, bool]] = []
    for b in range(last_b, first_b - 1, -1):
        b_start_d = BUCKET_EPOCH + timedelta(days=b * bucket_days)
        b_end_d = b_start_d + timedelta(days=bucket_days - 1)
        is_closed = b_end_d < end_date

        req_start_dt = datetime(b_start_d.year, b_start_d.month, b_start_d.day, 9, 15)
        if is_closed:
            req_end_dt = datetime(b_end_d.year, b_end_d.month, b_end_d.day, 15, 30)
        else:
            req_end_dt = min(now_ist, datetime(b_end_d.year, b_end_d.month, b_end_d.day, 15, 30))

        if req_end_dt <= req_start_dt:
            continue

        chunk_key = f"B{bucket_days}_{b_start_d.strftime('%Y%m%d')}_{b_end_d.strftime('%Y%m%d')}"
        buckets.append((chunk_key, req_start_dt, req_end_dt, is_closed))
    return buckets


def resolve_symbols(args: argparse.Namespace) -> List[str]:
    if args.symbols_file:
        lines = Path(args.symbols_file).read_text(encoding="utf-8").splitlines()
        return [s.strip().upper().replace("-EQ", "") for s in lines if s.strip() and not s.strip().startswith("#")]
    if args.universe == "nifty50":
        return list(NIFTY_50)
    return list(dict.fromkeys(NIFTY_50 + NIFTY_NEXT_50))


def main() -> None:
    p = argparse.ArgumentParser(description="Chunked Angel One SmartAPI 1m + Daily Parquet Fetcher")
    p.add_argument("--data-dir", required=True, help="Output directory for 1m parquet files")
    p.add_argument("--daily-dir", required=True, help="Output directory for 1d warm-up parquet files")
    p.add_argument("--universe", choices=["nifty50", "nifty100"], default="nifty50")
    p.add_argument("--symbols-file", default=None, help="Optional newline-separated symbol list file")
    p.add_argument("--lookback-days", type=int, default=730, help="Calendar days of 1m history (e.g., 730 or 1095)")
    p.add_argument("--max-calls", type=int, default=1400, help="Max API calls per run (stay < 2,000/hr)")
    p.add_argument("--bucket-days", type=int, default=25, help="Fixed bucket size in days (<= 29)")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    daily_dir = Path(args.daily_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    daily_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = data_dir / "fetch_manifest.json"
    manifest: Dict[str, dict] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    now_ist = datetime.now(IST).replace(tzinfo=None) - timedelta(minutes=5)
    target_start_d = (now_ist - timedelta(days=args.lookback_days)).date()
    daily_start_dt = datetime.combine(target_start_d - timedelta(days=90), datetime.min.time()).replace(hour=9, minute=15)
    today_tag = now_ist.strftime("%Y-%m-%d")

    symbols = resolve_symbols(args)
    token_map = load_nse_eq_tokens(data_dir.parent / "scrip_master.json")
    smart_api, client_code = login_smartapi()
    limiter = SmartAPIRateLimiter(min_interval_sec=1.65, max_per_min=35, max_calls=args.max_calls)

    completed_symbols = 0
    error_symbols: List[str] = []
    missing_tokens: List[str] = []
    budget_exhausted = False
    buckets = build_fixed_1m_buckets(target_start_d, now_ist, bucket_days=min(args.bucket_days, 28))

    try:
        for sym in symbols:
            token = token_map.get(sym)
            if not token:
                print(f"[SKIP] {sym}-EQ not found in Scrip Master")
                missing_tokens.append(sym)
                continue

            sym_state = manifest.setdefault(sym, {"done_chunks": [], "daily_until": "", "history_exhausted_before": ""})
            done_set = set(sym_state.get("done_chunks", []))
            sym_had_error = False

            # 1. Fetch ONE_DAY warm-up file
            daily_file = daily_dir / f"{sym}.parquet"
            if not daily_file.exists() or sym_state.get("daily_until") != today_tag:
                d_df, st = fetch_candle_chunk(smart_api, limiter, token, "ONE_DAY", daily_start_dt, now_ist)
                if st == "budget":
                    budget_exhausted = True
                    break
                if st == "error":
                    sym_had_error = True
                else:
                    if d_df is not None and not d_df.empty:
                        merge_and_save_parquet(daily_file, [d_df])
                    sym_state["daily_until"] = today_tag

            # 2. Fetch missing epoch-aligned ONE_MINUTE buckets (newest -> oldest)
            new_frames: List[pd.DataFrame] = []
            consec_empty = 0
            exhausted_before = sym_state.get("history_exhausted_before", "")

            for chunk_key, w_start, w_end, is_closed in buckets:
                if is_closed and chunk_key in done_set:
                    continue
                if exhausted_before and w_end.strftime("%Y-%m-%d") <= exhausted_before:
                    continue

                df_chunk, st = fetch_candle_chunk(smart_api, limiter, token, "ONE_MINUTE", w_start, w_end)
                if st == "budget":
                    budget_exhausted = True
                    break
                if st == "error":
                    sym_had_error = True
                    consec_empty = 0
                    continue

                if df_chunk is not None and not df_chunk.empty:
                    new_frames.append(df_chunk)
                    consec_empty = 0
                    if is_closed:
                        done_set.add(chunk_key)
                else:
                    consec_empty += 1
                    if is_closed:
                        done_set.add(chunk_key)
                    if consec_empty >= 2:
                        sym_state["history_exhausted_before"] = w_end.strftime("%Y-%m-%d")
                        break

            if new_frames:
                total_rows = merge_and_save_parquet(data_dir / f"{sym}.parquet", new_frames)
                print(f"[CACHE] {sym}: saved {total_rows:,} total 1m bars (calls used: {limiter.calls_made}/{args.max_calls})")
            else:
                print(f"[CACHE] {sym}: up-to-date (calls used: {limiter.calls_made}/{args.max_calls})")

            sym_state["done_chunks"] = sorted(done_set)
            manifest_path.write_text(json.dumps(manifest, indent=2))

            if budget_exhausted:
                break
            if sym_had_error:
                error_symbols.append(sym)
                continue
            completed_symbols += 1

    finally:
        try:
            smart_api.terminateSession(client_code)
        except Exception:
            pass

    total_expected = len(symbols) - len(missing_tokens)
    remaining = max(0, total_expected - completed_symbols)
    status = {
        "completed_symbols": completed_symbols,
        "remaining_symbols": remaining,
        "error_symbols": error_symbols,
        "missing_tokens": missing_tokens,
        "calls_used": limiter.calls_made,
        "budget_exhausted": budget_exhausted,
        "cache_complete": (remaining == 0 and not budget_exhausted and len(error_symbols) == 0),
    }
    (data_dir / "cache_status.json").write_text(json.dumps(status, indent=2))
    print(f"\n[SUMMARY] {json.dumps(status)}")
    if not status["cache_complete"]:
        print("[INFO] Cache incomplete (budget reached or transient chunk errors). Re-dispatch to resume cleanly.")


if __name__ == "__main__":
    main()
