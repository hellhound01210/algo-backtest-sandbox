#!/usr/bin/env python3
"""
fetch_angelone_1m.py — Resumable 5-Year 1-Minute NSE Candle Fetcher (Angel One SmartAPI)
========================================================================================
Downloads 5 years of 1-minute NSE cash equity OHLCV candles from Angel One SmartAPI
into `data/nse_1m/<SYMBOL>.csv`, formatted directly for `sanket_ra_backtester.py`.

Built for 2026 SmartAPI limits:
- Chunks ONE_MINUTE requests into 28-day windows (under the 30-day API cap)
- Paces requests at ~0.65s (~92 req/min, under the 120 req/min & 3 req/sec limits)
- Exponential backoff on "exceeding access rate" / transient network errors
- Resumable: skips already-downloaded ranges and only appends new candles
- Local caching of OpenAPIScripMaster.json with retry/fallback domains

Environment Variables (or GitHub Actions Secrets):
  ANGEL_API_KEY       SmartAPI Historical/Market Data API Key
  ANGEL_CLIENT_CODE   Angel One Client ID
  ANGEL_PIN           4-digit MPIN / trading password
  ANGEL_TOTP_SECRET   Base32 TOTP secret (from smartapi.angelone.in/enable-totp)

Usage:
  python3 fetch_angelone_1m.py --years 5 --out-dir data/nse_1m
  python3 fetch_angelone_1m.py --years 5 --symbols RELIANCE,HDFCBANK,ICICIBANK
  python3 fetch_angelone_1m.py --self-test
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fetch_angelone_1m")

SCRIP_MASTER_URLS = [
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
]

# Default 20 high-liquidity NSE F&O / NIFTY 50 equities (~1,220 API calls for 5y cold start, ~13 mins)
DEFAULT_SYMBOLS = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS",
    "SBIN", "BHARTIARTL", "LT", "AXISBANK", "KOTAKBANK",
    "BAJFINANCE", "ITC", "M&M", "SUNPHARMA", "TATAMOTORS",
    "TATASTEEL", "MARUTI", "HCLTECH", "NTPC", "INDUSINDBK",
]

REQUIRED_COLS = ["timestamp", "open", "high", "low", "close", "volume"]


def normalize_symbol(sym: str) -> str:
    s = str(sym).strip().upper()
    return s[:-3] if s.endswith("-EQ") else s


def load_scrip_master(cache_path: Path, max_age_hours: int = 24) -> Dict[str, str]:
    """Download/cache OpenAPIScripMaster.json and map NSE -EQ symbols to SmartAPI tokens."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    raw_data = None

    if cache_path.exists():
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
        if age_hours < max_age_hours:
            try:
                raw_data = json.loads(cache_path.read_text(encoding="utf-8"))
                logger.info("Loaded cached scrip master (%d entries).", len(raw_data))
            except Exception:
                raw_data = None

    if raw_data is None:
        last_err = None
        for url in SCRIP_MASTER_URLS:
            for attempt in range(1, 4):
                try:
                    logger.info("Downloading scrip master from %s (attempt %d)...", url, attempt)
                    resp = requests.get(url, timeout=90, stream=True)
                    resp.raise_for_status()
                    chunks = [c for c in resp.iter_content(chunk_size=1024 * 256) if c]
                    payload = b"".join(chunks).decode("utf-8")
                    raw_data = json.loads(payload)
                    cache_path.write_text(payload, encoding="utf-8")
                    logger.info("Saved scrip master (%d entries).", len(raw_data))
                    break
                except Exception as exc:
                    last_err = exc
                    logger.warning("Scrip master download failed: %s", exc)
                    time.sleep(2 * attempt)
            if raw_data is not None:
                break

        if raw_data is None:
            raise RuntimeError(f"Failed to download OpenAPIScripMaster.json: {last_err}")

    token_map: Dict[str, str] = {}
    for row in raw_data:
        if row.get("exch_seg") == "NSE" and str(row.get("symbol", "")).endswith("-EQ"):
            base = normalize_symbol(row["symbol"])
            token_map[base] = str(row["token"])
    return token_map


def build_date_chunks(
    start_dt: datetime,
    end_dt: datetime,
    chunk_days: int = 28,
) -> List[Tuple[datetime, datetime]]:
    """Split [start_dt, end_dt] into non-overlapping <=28-day windows for ONE_MINUTE API."""
    if start_dt >= end_dt:
        return []
    chunks: List[Tuple[datetime, datetime]] = []
    cur = start_dt
    while cur < end_dt:
        nxt = min(cur + timedelta(days=chunk_days), end_dt)
        chunks.append((cur, nxt))
        cur = nxt + timedelta(minutes=1)
    return chunks


def candles_to_df(rows: Sequence[Sequence[object]]) -> pd.DataFrame:
    """Convert SmartAPI getCandleData rows into clean IST-naive 1-minute DataFrame."""
    if not rows:
        return pd.DataFrame(columns=REQUIRED_COLS)
    df = pd.DataFrame(rows, columns=REQUIRED_COLS)
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df["timestamp"] = ts
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED_COLS)
    t = df["timestamp"].dt.time
    df = df[(t >= datetime.strptime("09:15", "%H:%M").time()) & (t <= datetime.strptime("15:29", "%H:%M").time())]
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    return df


def merge_and_save_csv(csv_path: Path, new_frames: List[pd.DataFrame]) -> pd.DataFrame:
    """Merge existing CSV (if any) with new frames, deduplicate, and write atomically."""
    frames: List[pd.DataFrame] = []
    if csv_path.exists() and csv_path.stat().st_size > 0:
        existing = pd.read_csv(csv_path)
        existing["timestamp"] = pd.to_datetime(existing["timestamp"], errors="coerce")
        frames.append(existing[REQUIRED_COLS])
    frames.extend(f for f in new_frames if not f.empty)

    if not frames:
        return pd.DataFrame(columns=REQUIRED_COLS)

    combined = pd.concat(frames, ignore_index=True)
    combined = (
        combined.dropna(subset=REQUIRED_COLS)
        .sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    combined.to_csv(tmp_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    tmp_path.replace(csv_path)
    return combined


def smartapi_login():
    """Authenticate with Angel One SmartAPI using TOTP."""
    from SmartApi import SmartConnect
    import pyotp

    api_key = os.environ.get("ANGEL_API_KEY", "").strip()
    client_code = os.environ.get("ANGEL_CLIENT_CODE", "").strip()
    pin = os.environ.get("ANGEL_PIN", "").strip()
    totp_secret = os.environ.get("ANGEL_TOTP_SECRET", "").strip()

    missing = [k for k, v in [
        ("ANGEL_API_KEY", api_key),
        ("ANGEL_CLIENT_CODE", client_code),
        ("ANGEL_PIN", pin),
        ("ANGEL_TOTP_SECRET", totp_secret),
    ] if not v]
    if missing:
        raise EnvironmentError(f"Missing required environment variables: {', '.join(missing)}")

    obj = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret).now()
    session = obj.generateSession(client_code, pin, totp)
    if not session or not session.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {session}")
    logger.info("Authenticated with Angel One SmartAPI as %s.", client_code)
    return obj


def fetch_chunk_with_backoff(
    smart_api,
    token: str,
    from_dt: datetime,
    to_dt: datetime,
    min_delay_sec: float = 0.65,
    max_retries: int = 5,
) -> pd.DataFrame:
    """Fetch a single <=28-day ONE_MINUTE chunk with rate-limit pacing and exponential backoff."""
    params = {
        "exchange": "NSE",
        "symboltoken": token,
        "interval": "ONE_MINUTE",
        "fromdate": from_dt.strftime("%Y-%m-%d %H:%M"),
        "todate": to_dt.strftime("%Y-%m-%d %H:%M"),
    }
    for attempt in range(1, max_retries + 1):
        time.sleep(min_delay_sec)
        try:
            resp = smart_api.getCandleData(params)
            if isinstance(resp, dict) and resp.get("status"):
                return candles_to_df(resp.get("data") or [])
            msg = str(resp)
            if "exceeding access rate" in msg.lower() or "AB1004" in msg or "429" in msg or "403" in msg:
                wait = min(60.0, 2.0 ** attempt)
                logger.warning("Rate-limited on token %s (%s..%s); sleeping %.1fs...", token, from_dt.date(), to_dt.date(), wait)
                time.sleep(wait)
                continue
            if isinstance(resp, dict) and resp.get("data") in (None, []):
                return pd.DataFrame(columns=REQUIRED_COLS)
            logger.warning("Unexpected response on attempt %d: %s", attempt, msg[:180])
        except Exception as exc:
            wait = min(60.0, 2.0 ** attempt)
            logger.warning("Request error (%s) on attempt %d; sleeping %.1fs...", exc, attempt, wait)
            time.sleep(wait)
    logger.error("Exhausted retries for token %s (%s..%s).", token, from_dt.date(), to_dt.date())
    return pd.DataFrame(columns=REQUIRED_COLS)


def compute_missing_windows(
    csv_path: Path,
    target_start: datetime,
    target_end: datetime,
    chunk_days: int = 28,
) -> List[Tuple[datetime, datetime]]:
    """Determine which date chunks are missing relative to an existing local CSV."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return build_date_chunks(target_start, target_end, chunk_days)

    existing = pd.read_csv(csv_path, usecols=["timestamp"])
    ts = pd.to_datetime(existing["timestamp"], errors="coerce").dropna()
    if ts.empty:
        return build_date_chunks(target_start, target_end, chunk_days)

    min_ts = ts.min().to_pydatetime()
    max_ts = ts.max().to_pydatetime()
    windows: List[Tuple[datetime, datetime]] = []

    if target_start < (min_ts - timedelta(days=5)):
        windows.extend(build_date_chunks(target_start, min_ts - timedelta(minutes=1), chunk_days))

    if target_end > (max_ts + timedelta(hours=12)):
        windows.extend(build_date_chunks(max_ts + timedelta(minutes=1), target_end, chunk_days))

    return windows


def run_self_test() -> None:
    """Offline verification of chunking, IST conversion, and incremental CSV merge."""
    import tempfile

    chunks = build_date_chunks(datetime(2021, 12, 21, 9, 15), datetime(2026, 12, 21, 15, 30), chunk_days=28)
    assert len(chunks) >= 65, f"Expected >=65 chunks for 5 years, got {len(chunks)}"
    for a, b in chunks:
        assert (b - a).days <= 28

    sample_rows = [
        ["2026-04-02T09:15:00+05:30", 100.0, 101.5, 99.8, 101.0, 50000],
        ["2026-04-02T09:16:00+05:30", 101.0, 102.0, 100.5, 101.8, 42000],
        ["2026-04-02T15:30:00+05:30", 102.0, 102.0, 102.0, 102.0, 1000],
    ]
    df = candles_to_df(sample_rows)
    assert len(df) == 2 and df["timestamp"].dt.tz is None

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "RELIANCE.csv"
        merged = merge_and_save_csv(p, [df])
        assert len(merged) == 2
        win_none = compute_missing_windows(p, datetime(2026, 4, 2, 9, 15), datetime(2026, 4, 2, 15, 30))
        assert len(win_none) == 0
        win_fwd = compute_missing_windows(p, datetime(2026, 4, 2, 9, 15), datetime(2026, 4, 12, 15, 30))
        assert len(win_fwd) == 1

    print("SELF-TEST PASSED: 5-year chunking, IST normalization, and incremental CSV merge verified.")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fetch 5 years of 1-minute NSE CSVs via Angel One SmartAPI")
    ap.add_argument("--years", type=int, default=5, help="Years of 1-minute history to fetch (default: 5)")
    ap.add_argument("--out-dir", type=Path, default=Path("data/nse_1m"), help="Output folder for <SYMBOL>.csv files")
    ap.add_argument("--symbols", type=str, default="", help="Comma-separated NSE symbols (default: 20 liquid NIFTY 50 stocks)")
    ap.add_argument("--symbols-file", type=Path, default=None, help="Optional text file with one NSE symbol per line")
    ap.add_argument("--delay", type=float, default=0.65, help="Seconds between getCandleData requests (default: 0.65)")
    ap.add_argument("--cache-dir", type=Path, default=Path("data/.cache"), help="Cache folder for scrip master")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit self-test and exit")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    if args.symbols_file and args.symbols_file.exists():
        symbols = [normalize_symbol(line) for line in args.symbols_file.read_text().splitlines() if line.strip() and not line.strip().startswith("#")]
    elif args.symbols.strip():
        symbols = [normalize_symbol(s) for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = list(DEFAULT_SYMBOLS)

    token_map = load_scrip_master(args.cache_dir / "OpenAPIScripMaster.json")
    smart_api = smartapi_login()

    target_end = datetime.now().replace(hour=15, minute=30, second=0, microsecond=0)
    target_start = (target_end - timedelta(days=365 * args.years + 2)).replace(hour=9, minute=15)

    logger.info("Fetching %d years (%s -> %s) for %d symbols into %s", args.years, target_start.date(), target_end.date(), len(symbols), args.out_dir)

    for idx, sym in enumerate(symbols, 1):
        token = token_map.get(sym)
        if not token:
            logger.warning("[%d/%d] %s not found in NSE -EQ scrip master; skipping.", idx, len(symbols), sym)
            continue

        csv_path = args.out_dir / f"{sym}.csv"
        windows = compute_missing_windows(csv_path, target_start, target_end, chunk_days=28)
        if not windows:
            logger.info("[%d/%d] %s already up to date (%s).", idx, len(symbols), sym, csv_path.name)
            continue

        logger.info("[%d/%d] %s (token %s): fetching %d chunks...", idx, len(symbols), sym, token, len(windows))
        new_frames: List[pd.DataFrame] = []
        for w_idx, (w_start, w_end) in enumerate(windows, 1):
            df_chunk = fetch_chunk_with_backoff(smart_api, token, w_start, w_end, min_delay_sec=args.delay)
            if not df_chunk.empty:
                new_frames.append(df_chunk)
            if w_idx % 10 == 0 or w_idx == len(windows):
                logger.info("  %s progress: %d/%d chunks", sym, w_idx, len(windows))

        merged = merge_and_save_csv(csv_path, new_frames)
        if not merged.empty:
            logger.info("  Saved %s: %d rows (%s -> %s)", csv_path.name, len(merged), merged["timestamp"].iloc[0], merged["timestamp"].iloc[-1])
        else:
            logger.warning("  No candles returned for %s.", sym)

    logger.info("Done fetching %d symbols.", len(symbols))


if __name__ == "__main__":
    main()
