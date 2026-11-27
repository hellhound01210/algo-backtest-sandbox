"""
Chunked SmartAPI 15-Minute OHLCV Cache Builder for Nifty 50 Constituents
Saves one Parquet file per symbol in --cache-dir (skips already-cached files unless --refresh).
"""

import argparse
import os
import time
from datetime import datetime, timedelta
from typing import Dict, List

import pandas as pd
import pyotp
import requests

try:
    from SmartApi import SmartConnect
except ImportError:
    from smartapi import SmartConnect

NIFTY50_SYMBOLS: List[str] = [
    "HDFCBANK", "ICICIBANK", "RELIANCE", "BHARTIARTL", "LT",
    "SBIN", "INFY", "AXISBANK", "KOTAKBANK", "BAJFINANCE",
    "M&M", "ITC", "ETERNAL", "TCS", "SUNPHARMA",
    "TITAN", "HINDUNILVR", "MARUTI", "BSE", "NTPC",
    "ADANIPORTS", "TATASTEEL", "ULTRACEMCO", "BEL", "HCLTECH",
    "SHRIRAMFIN", "HINDALCO", "JSWSTEEL", "INDIGO", "POWERGRID",
    "ASIANPAINT", "GRASIM", "BAJAJ-AUTO", "TECHM", "BAJAJFINSV",
    "EICHERMOT", "TRENT", "COALINDIA", "NESTLEIND", "ADANIENT",
    "APOLLOHOSP", "ONGC", "DRREDDY", "SBILIFE", "CIPLA",
    "JIOFIN", "MAXHEALTH", "TATACONSUM", "HDFCLIFE", "TMPV",
]

SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)


def load_nse_eq_tokens(symbols: List[str]) -> Dict[str, str]:
    print("[SCRIP] Downloading Angel One OpenAPIScripMaster.json...")
    resp = requests.get(SCRIP_MASTER_URL, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    wanted = {f"{s}-EQ": s for s in symbols}
    tokens: Dict[str, str] = {}
    for row in data:
        if row.get("exch_seg") == "NSE":
            tsym = row.get("symbol", "")
            if tsym in wanted:
                tokens[wanted[tsym]] = str(row["token"])

    missing = [s for s in symbols if s not in tokens]
    if missing:
        print(f"[WARN] Missing from Scrip Master (skipped): {missing}")
    print(f"[SCRIP] Resolved {len(tokens)}/{len(symbols)} NSE-EQ tokens.")
    return tokens


def login_smartapi() -> SmartConnect:
    api_key = os.getenv("ANGEL_HIST_API_KEY") or os.getenv("ANGEL_API_KEY")
    client_id = os.getenv("ANGEL_CLIENT_ID")
    pin = os.getenv("ANGEL_PIN") or os.getenv("ANGEL_MPIN")
    totp_secret = os.getenv("ANGEL_TOTP_SECRET")

    if not all([api_key, client_id, pin, totp_secret]):
        raise RuntimeError(
            "Missing SmartAPI credentials. Set ANGEL_HIST_API_KEY (or ANGEL_API_KEY), "
            "ANGEL_CLIENT_ID, ANGEL_PIN (or ANGEL_MPIN), and ANGEL_TOTP_SECRET."
        )

    smart = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret.strip()).now()
    session = smart.generateSession(client_id.strip(), pin.strip(), totp)
    if not session or not session.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {session}")
    print("[AUTH] SmartAPI session authenticated.")
    return smart


def fetch_symbol_15m(
    smart: SmartConnect,
    symbol: str,
    token: str,
    start_dt: datetime,
    end_dt: datetime,
    chunk_days: int = 150,
) -> pd.DataFrame:
    frames = []
    cur = start_dt

    while cur < end_dt:
        nxt = min(cur + timedelta(days=chunk_days), end_dt)
        params = {
            "exchange": "NSE",
            "symboltoken": token,
            "interval": "FIFTEEN_MINUTE",
            "fromdate": cur.strftime("%Y-%m-%d 09:15"),
            "todate": nxt.strftime("%Y-%m-%d 15:30"),
        }

        candles = None
        for attempt in range(4):
            try:
                res = smart.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    candles = res["data"]
                    break
                msg = str(res.get("message", "")) if isinstance(res, dict) else ""
                if "Access denied" in msg or "exceeding" in msg.lower() or "AB1004" in str(res):
                    time.sleep(1.5 * (attempt + 1))
                else:
                    break
            except Exception:
                time.sleep(1.5 * (attempt + 1))

        if candles:
            df_chunk = pd.DataFrame(
                candles, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"]
            )
            frames.append(df_chunk)

        cur = nxt + timedelta(days=1)
        time.sleep(0.42)  # Stay safely under Angel One 3 req/sec historical rate limit

    if not frames:
        return pd.DataFrame(columns=["timestamp", "Open", "High", "Low", "Close", "Volume"])

    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = (
        df.dropna(subset=["timestamp", "Open", "High", "Low", "Close"])
        .drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return df


def main():
    parser = argparse.ArgumentParser(description="Fetch Nifty 50 15m OHLCV cache via SmartAPI")
    parser.add_argument("--start-date", type=str, default="2022-09-01")
    parser.add_argument("--end-date", type=str, default="")
    parser.add_argument("--cache-dir", type=str, default="data_cache/nifty50_15m")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    start_dt = datetime.strptime(args.start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(args.end_date, "%Y-%m-%d") if args.end_date else datetime.now()

    pending = [
        s for s in NIFTY50_SYMBOLS
        if args.refresh or not os.path.exists(os.path.join(args.cache_dir, f"{s}.parquet"))
    ]
    if not pending:
        print(f"[CACHE] All {len(NIFTY50_SYMBOLS)} Nifty 50 parquet files already exist in {args.cache_dir}.")
        return

    print(f"[CACHE] Need to fetch {len(pending)}/{len(NIFTY50_SYMBOLS)} symbols into {args.cache_dir}...")
    tokens = load_nse_eq_tokens(pending)
    smart = login_smartapi()

    fetched = 0
    for idx, sym in enumerate(pending, 1):
        tok = tokens.get(sym)
        if not tok:
            continue
        df = fetch_symbol_15m(smart, sym, tok, start_dt, end_dt)
        if len(df) >= 200:
            out_path = os.path.join(args.cache_dir, f"{sym}.parquet")
            df.to_parquet(out_path, index=False)
            fetched += 1
            print(f"  [{idx:02d}/{len(pending):02d}] {sym:12s} -> {len(df):6d} bars saved")
        else:
            print(f"  [{idx:02d}/{len(pending):02d}] {sym:12s} -> skipped ({len(df)} bars)")

    print(f"[DONE] Cached {fetched} new symbols in {args.cache_dir}.")


if __name__ == "__main__":
    main()
