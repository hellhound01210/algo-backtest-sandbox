import os
import time
import json
from pathlib import Path
from datetime import datetime, timedelta

import pyotp
import requests
import pandas as pd
from SmartApi import SmartConnect

# --- Configuration ---
CACHE_DIR = Path("data_cache")
SCRIP_MASTER_CACHE = CACHE_DIR / "OpenAPIScripMaster.json"
SCRIP_MASTER_URL = (
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"
)

INTERVAL = "FIFTEEN_MINUTE"   # Options: FIVE_MINUTE (chunk<=90d), FIFTEEN_MINUTE (chunk<=180d)
CHUNK_DAYS = 120              # Safe margin under SmartAPI 200-day limit for 15m bars
YEARS_BACK = 3
BASE_SLEEP_SEC = 0.8          # Stays safely below 3 req/s & 120 req/min
MAX_RETRIES = 5

# 15 liquid, sector-diverse NSE F&O cash equities
UNIVERSE = [
    "RELIANCE-EQ", "HDFCBANK-EQ", "ICICIBANK-EQ", "SBIN-EQ", "AXISBANK-EQ",
    "INFY-EQ", "TCS-EQ", "LT-EQ", "BAJFINANCE-EQ", "BHARTIARTL-EQ",
    "TATAMOTORS-EQ", "TATASTEEL-EQ", "SUNPHARMA-EQ", "M&M-EQ", "ADANIENT-EQ",
]


def get_env_first(*keys: str) -> str:
    for k in keys:
        val = os.getenv(k)
        if val:
            return val.strip()
    raise EnvironmentError(f"Missing required environment variable. Checked: {keys}")


def login_smartapi() -> SmartConnect:
    api_key = get_env_first("ANGEL_HIST_API_KEY", "ANGEL_API_KEY")
    client_id = get_env_first("ANGEL_CLIENT_ID", "ANGEL_CLIENT_CODE")
    pin = get_env_first("ANGEL_PIN", "ANGEL_PASSWORD")
    totp_secret = get_env_first("ANGEL_TOTP_SECRET", "ANGEL_TOTP_KEY")

    smart = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret).now()
    session = smart.generateSession(client_id, pin, totp)
    if not session or not session.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {session}")
    print(f"[AUTH] Logged in cleanly as {client_id}")
    return smart


def load_token_map(symbols: list[str]) -> dict[str, str]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    refresh = True
    if SCRIP_MASTER_CACHE.exists():
        age_hours = (time.time() - SCRIP_MASTER_CACHE.stat().st_mtime) / 3600
        refresh = age_hours > 24

    if refresh:
        print("[SCRIP] Downloading OpenAPIScripMaster.json...")
        resp = requests.get(SCRIP_MASTER_URL, timeout=60)
        resp.raise_for_status()
        SCRIP_MASTER_CACHE.write_bytes(resp.content)

    with open(SCRIP_MASTER_CACHE, "r", encoding="utf-8") as f:
        raw = json.load(f)

    df = pd.DataFrame(raw)
    nse_eq = df[(df["exch_seg"] == "NSE") & (df["symbol"].isin(symbols))]
    token_map = dict(zip(nse_eq["symbol"], nse_eq["token"]))

    missing = [s for s in symbols if s not in token_map]
    if missing:
        print(f"[WARN] Symbols not found in scrip master: {missing}")
    return token_map


def fetch_chunk_with_backoff(
    smart: SmartConnect,
    symbol: str,
    token: str,
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    params = {
        "exchange": "NSE",
        "symboltoken": str(token),
        "interval": INTERVAL,
        "fromdate": start_dt.strftime("%Y-%m-%d 09:15"),
        "todate": end_dt.strftime("%Y-%m-%d 15:30"),
    }

    for attempt in range(1, MAX_RETRIES + 1):
        time.sleep(BASE_SLEEP_SEC)
        try:
            resp = smart.getCandleData(params)
            if isinstance(resp, dict) and resp.get("status"):
                rows = resp.get("data") or []
                if not rows:
                    return pd.DataFrame()
                df = pd.DataFrame(
                    rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
                )
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                return df

            msg = str(resp)
            if "exceeding access rate" in msg.lower() or "AB1004" in msg:
                wait = (2 ** attempt) * 5
                print(f"  [RATE LIMIT] {symbol} {start_dt.date()} -> sleeping {wait}s")
                time.sleep(wait)
                continue

            print(f"  [API WARN] {symbol} {start_dt.date()} -> {msg}")
            time.sleep(attempt * 3)

        except Exception as exc:
            wait = (2 ** attempt) * 4
            print(f"  [ERR] {symbol} attempt {attempt}/{MAX_RETRIES}: {exc} (wait {wait}s)")
            time.sleep(wait)

    print(f"  [SKIP] Failed chunk {symbol} {start_dt.date()}..{end_dt.date()}")
    return pd.DataFrame()


def fetch_symbol_history(smart: SmartConnect, symbol: str, token: str) -> None:
    out_path = CACHE_DIR / f"{symbol.replace('-EQ', '')}_{INTERVAL}.parquet"
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=365 * YEARS_BACK)

    existing = pd.DataFrame()
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        if not existing.empty:
            last_ts = pd.to_datetime(existing["timestamp"]).max()
            # Resume forward from last cached day
            resume_dt = last_ts.tz_localize(None) - timedelta(days=1)
            if resume_dt >= end_dt - timedelta(days=1):
                print(f"[CACHED] {symbol} already up to date ({len(existing)} rows)")
                return
            start_dt = max(start_dt, resume_dt)
            print(f"[RESUME] {symbol} from {start_dt.date()}")

    frames = [existing] if not existing.empty else []
    cursor = start_dt
    while cursor < end_dt:
        chunk_end = min(cursor + timedelta(days=CHUNK_DAYS), end_dt)
        chunk_df = fetch_chunk_with_backoff(smart, symbol, token, cursor, chunk_end)
        if not chunk_df.empty:
            frames.append(chunk_df)
        cursor = chunk_end + timedelta(days=1)

    if not frames:
        print(f"[EMPTY] No data fetched for {symbol}")
        return

    full = pd.concat(frames, ignore_index=True)
    full["timestamp"] = pd.to_datetime(full["timestamp"])
    full = full.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    full.to_parquet(out_path, index=False)
    print(f"[SAVED] {symbol}: {len(full)} bars -> {out_path}")


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    token_map = load_token_map(UNIVERSE)
    smart = login_smartapi()

    for sym, tok in token_map.items():
        fetch_symbol_history(smart, sym, tok)


if __name__ == "__main__":
    main()
