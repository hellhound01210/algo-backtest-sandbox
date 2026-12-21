#!/usr/bin/env python3
"""
build_1m_cache.py — Resumable 5-Year 1-Minute NSE Parquet Release Cache Builder
===============================================================================
Fetches 5 years of 1-minute NSE cash equity OHLCV candles from Angel One SmartAPI,
stores each symbol as Parquet, runs a corporate-action & data-hygiene audit, and
packages the result into:
  - nifty_1m_bundle.tar.gz
  - manifest.csv
  - audit_summary.txt

Designed to run in resumable batches inside GitHub Actions (staying safely under
Angel One's 120 req/min, 3 req/sec, and 5,000 req/hr limits) and publish to a
persistent GitHub Release tag (e.g. `nifty-1m-cache`).

Usage:
  python3 build_1m_cache.py --years 5 --batch-size 26 --data-dir data/nse_1m_parquet
  python3 build_1m_cache.py --self-test
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tarfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("build_1m_cache")

SCRIP_MASTER_URLS = [
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
]

# Default NIFTY 50 + NIFTYBEES benchmark (51 symbols; 2 runs at batch-size=26 completes 5y)
DEFAULT_NIFTY50 = [
    "NIFTYBEES",
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDUSINDBK", "INFY",
    "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "NESTLEIND", "NTPC", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN",
    "SUNPHARMA", "TATACONSUM", "TATAMOTORS", "TATASTEEL", "TCS",
    "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO",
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
                    payload = b"".join(c for c in resp.iter_content(chunk_size=1024 * 256) if c).decode("utf-8")
                    raw_data = json.loads(payload)
                    cache_path.write_text(payload, encoding="utf-8")
                    break
                except Exception as exc:
                    last_err = exc
                    logger.warning("Scrip master attempt failed: %s", exc)
                    time.sleep(2 * attempt)
            if raw_data is not None:
                break
        if raw_data is None:
            raise RuntimeError(f"Failed to download OpenAPIScripMaster.json: {last_err}")

    token_map: Dict[str, str] = {}
    for row in raw_data:
        if row.get("exch_seg") == "NSE" and str(row.get("symbol", "")).endswith("-EQ"):
            token_map[normalize_symbol(row["symbol"])] = str(row["token"])
    return token_map


def build_date_chunks(start_dt: datetime, end_dt: datetime, chunk_days: int = 28) -> List[Tuple[datetime, datetime]]:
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
    if not rows:
        return pd.DataFrame(columns=REQUIRED_COLS)
    df = pd.DataFrame(rows, columns=REQUIRED_COLS)
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df["timestamp"] = ts
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df = df.dropna(subset=REQUIRED_COLS)
    df["volume"] = df["volume"].astype("int64")
    t = df["timestamp"].dt.time
    t_open = datetime.strptime("09:15", "%H:%M").time()
    t_close = datetime.strptime("15:29", "%H:%M").time()
    df = df[(t >= t_open) & (t <= t_close)]
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    return df


def compute_missing_windows(
    pq_path: Path,
    target_start: datetime,
    target_end: datetime,
    chunk_days: int = 28,
) -> List[Tuple[datetime, datetime]]:
    if not pq_path.exists() or pq_path.stat().st_size == 0:
        return build_date_chunks(target_start, target_end, chunk_days)

    existing = pd.read_parquet(pq_path, columns=["timestamp"])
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


def merge_and_save_parquet(pq_path: Path, new_frames: List[pd.DataFrame]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    if pq_path.exists() and pq_path.stat().st_size > 0:
        existing = pd.read_parquet(pq_path)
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
    pq_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = pq_path.with_suffix(".parquet.tmp")
    combined.to_parquet(tmp_path, index=False, compression="snappy")
    tmp_path.replace(pq_path)
    return combined


def audit_symbol_df(symbol: str, df: pd.DataFrame) -> Tuple[Dict[str, object], List[str]]:
    """Audit a symbol's 1m DataFrame for corporate-action jumps and OHLC hygiene."""
    notes: List[str] = []
    if df.empty:
        return {
            "symbol": symbol,
            "rows": 0,
            "trading_days": 0,
            "start_date": "",
            "end_date": "",
            "max_overnight_jump_pct": 0.0,
            "flagged_jumps": 0,
            "bad_ohlc_bars": 0,
            "status": "EMPTY",
        }, [f"{symbol}: EMPTY"]

    d = df.copy()
    d["date"] = d["timestamp"].dt.date
    daily = d.groupby("date").agg(day_open=("open", "first"), day_close=("close", "last")).reset_index()
    daily["prev_close"] = daily["day_close"].shift(1)
    daily["jump_pct"] = ((daily["day_open"] - daily["prev_close"]) / daily["prev_close"]) * 100.0

    flagged = daily[(daily["jump_pct"] > 45.0) | (daily["jump_pct"] < -35.0)]
    for _, row in flagged.iterrows():
        notes.append(f"{symbol} {row['date']}: overnight jump {row['jump_pct']:+.1f}% (possible split/bonus glitch)")

    bad_ohlc = int(((d["high"] < d["low"]) | (d["close"] <= 0) | (d["open"] <= 0)).sum())
    max_jump = float(daily["jump_pct"].abs().max()) if daily["jump_pct"].notna().any() else 0.0

    status = "REVIEW" if (len(flagged) > 0 or bad_ohlc > 0) else "OK"

    manifest_row = {
        "symbol": symbol,
        "rows": int(len(d)),
        "trading_days": int(len(daily)),
        "start_date": str(daily["date"].iloc[0]),
        "end_date": str(daily["date"].iloc[-1]),
        "max_overnight_jump_pct": round(max_jump, 2),
        "flagged_jumps": int(len(flagged)),
        "bad_ohlc_bars": bad_ohlc,
        "status": status,
    }
    return manifest_row, notes


def smartapi_login():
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
                logger.warning("Rate-limited (%s %s..%s); sleeping %.1fs...", token, from_dt.date(), to_dt.date(), wait)
                time.sleep(wait)
                continue
            if isinstance(resp, dict) and resp.get("data") in (None, []):
                return pd.DataFrame(columns=REQUIRED_COLS)
            logger.warning("Unexpected response on attempt %d: %s", attempt, msg[:160])
        except Exception as exc:
            wait = min(60.0, 2.0 ** attempt)
            logger.warning("Request error (%s) on attempt %d; sleeping %.1fs...", exc, attempt, wait)
            time.sleep(wait)
    logger.error("Exhausted retries for token %s (%s..%s).", token, from_dt.date(), to_dt.date())
    return pd.DataFrame(columns=REQUIRED_COLS)


def build_bundle_and_audit(data_dir: Path, bundle_path: Path, manifest_path: Path, audit_path: Path) -> None:
    """Audit all Parquet files in data_dir and package them into tar.gz + manifest + summary."""
    pq_files = sorted(data_dir.glob("*.parquet"))
    manifest_rows: List[Dict[str, object]] = []
    all_notes: List[str] = []

    for pq in pq_files:
        sym = normalize_symbol(pq.stem)
        df = pd.read_parquet(pq)
        row, notes = audit_symbol_df(sym, df)
        manifest_rows.append(row)
        all_notes.extend(notes)

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(manifest_path, index=False)

    with tarfile.open(bundle_path, "w:gz") as tar:
        for pq in pq_files:
            tar.add(pq, arcname=pq.name)

    size_mb = bundle_path.stat().st_size / (1024 * 1024) if bundle_path.exists() else 0.0
    total_rows = int(manifest_df["rows"].sum()) if not manifest_df.empty else 0
    flagged_syms = int((manifest_df["status"] == "REVIEW").sum()) if not manifest_df.empty else 0

    summary_lines = [
        "Sanket-RA 1-Minute NSE Parquet Cache Audit",
        f"Generated UTC  : {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Symbols Cached : {len(pq_files)}",
        f"Total 1m Bars  : {total_rows:,}",
        f"Bundle Size    : {size_mb:.1f} MB ({bundle_path.name})",
        f"Review Flags   : {flagged_syms} symbols",
    ]
    if all_notes:
        summary_lines.append("")
        summary_lines.append("Corporate-Action / Hygiene Alerts:")
        summary_lines.extend(f"- {n}" for n in all_notes[:50])
    audit_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    logger.info("Packaged %s (%.1f MB, %d symbols).", bundle_path.name, size_mb, len(pq_files))


def run_self_test() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_dir = root / "pq"
        sample = candles_to_df([
            ["2026-04-02T09:15:00+05:30", 100.0, 101.0, 99.5, 100.5, 50000],
            ["2026-04-02T09:16:00+05:30", 100.5, 101.2, 100.0, 101.0, 41000],
            ["2026-04-03T09:15:00+05:30", 200.0, 202.0, 199.0, 201.0, 60000],
        ])
        pq_path = data_dir / "RELIANCE.parquet"
        merge_and_save_parquet(pq_path, [sample])

        bundle = root / "nifty_1m_bundle.tar.gz"
        manifest = root / "manifest.csv"
        audit = root / "audit_summary.txt"
        build_bundle_and_audit(data_dir, bundle, manifest, audit)

        m = pd.read_csv(manifest)
        assert len(m) == 1 and m.loc[0, "flagged_jumps"] == 1 and m.loc[0, "status"] == "REVIEW"
        assert bundle.exists() and audit.exists()
    print("SELF-TEST PASSED: Parquet merge, corporate-action jump audit, and tar.gz bundle verified.")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build resumable 5-year 1-minute NSE Parquet Release bundle")
    ap.add_argument("--years", type=int, default=5, help="Years of 1m history (default: 5)")
    ap.add_argument("--batch-size", type=int, default=26, help="Max symbols to fetch per run (default: 26)")
    ap.add_argument("--data-dir", type=Path, default=Path("data/nse_1m_parquet"), help="Working folder for Parquet files")
    ap.add_argument("--bundle-out", type=Path, default=Path("nifty_1m_bundle.tar.gz"), help="Output tar.gz bundle path")
    ap.add_argument("--manifest-out", type=Path, default=Path("manifest.csv"), help="Output manifest CSV path")
    ap.add_argument("--audit-out", type=Path, default=Path("audit_summary.txt"), help="Output audit summary path")
    ap.add_argument("--symbols", type=str, default="", help="Optional comma-separated NSE symbols (default: NIFTY 50 + NIFTYBEES)")
    ap.add_argument("--delay", type=float, default=0.65, help="Seconds between API calls (default: 0.65)")
    ap.add_argument("--cache-dir", type=Path, default=Path("data/.cache"), help="Cache folder for scrip master")
    ap.add_argument("--self-test", action="store_true", help="Run offline self-test and exit")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    symbols = (
        [normalize_symbol(s) for s in args.symbols.split(",") if s.strip()]
        if args.symbols.strip()
        else list(DEFAULT_NIFTY50)
    )

    token_map = load_scrip_master(args.cache_dir / "OpenAPIScripMaster.json")
    smart_api = smartapi_login()

    target_end = datetime.now().replace(hour=15, minute=30, second=0, microsecond=0)
    target_start = (target_end - timedelta(days=365 * args.years + 2)).replace(hour=9, minute=15)

    fetched_in_batch = 0
    remaining = 0

    for idx, sym in enumerate(symbols, 1):
        token = token_map.get(sym)
        if not token:
            logger.warning("[%d/%d] %s not found in NSE -EQ scrip master; skipping.", idx, len(symbols), sym)
            continue

        pq_path = args.data_dir / f"{sym}.parquet"
        windows = compute_missing_windows(pq_path, target_start, target_end, chunk_days=28)
        if not windows:
            logger.info("[%d/%d] %s already up to date.", idx, len(symbols), sym)
            continue

        if fetched_in_batch >= args.batch_size:
            remaining += 1
            continue

        logger.info("[%d/%d] Fetching %s (%d chunks)...", idx, len(symbols), sym, len(windows))
        new_frames: List[pd.DataFrame] = []
        for w_idx, (w_start, w_end) in enumerate(windows, 1):
            df_chunk = fetch_chunk_with_backoff(smart_api, token, w_start, w_end, min_delay_sec=args.delay)
            if not df_chunk.empty:
                new_frames.append(df_chunk)
            if w_idx % 15 == 0 or w_idx == len(windows):
                logger.info("  %s: %d/%d chunks", sym, w_idx, len(windows))

        merge_and_save_parquet(pq_path, new_frames)
        fetched_in_batch += 1

    build_bundle_and_audit(args.data_dir, args.bundle_out, args.manifest_out, args.audit_out)
    logger.info("Batch complete: updated %d symbols, %d symbols remaining for next run.", fetched_in_batch, remaining)


if __name__ == "__main__":
    main()
