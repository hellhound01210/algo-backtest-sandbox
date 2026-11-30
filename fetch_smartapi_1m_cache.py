#!/usr/bin/env python3
"""
Chunked, Resumable Angel One SmartAPI 1-Minute & Daily Parquet Fetcher (v1.2.6).
Includes adaptive AB1021/403 pacing, 1095d default lookback, 1800d ONE_DAY warm-up,
EOD session_tag deduplication, atomic JSON writes, interruptible sleeps, and closed-bucket
pre-IPO cutoff protection.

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
import random
import signal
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
BUCKET_EPOCH = date(2020, 1, 1)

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

STOP_REQUESTED = False


def _handle_stop_signal(signum, frame) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"\n[SIGNAL] Received signal {signum}; flushing progress and exiting cleanly...")


def atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def compute_session_tag(now_ist: datetime) -> Tuple[str, bool]:
    """
    Returns (session_tag, is_eod_finalized).
    After 15:35 IST on weekdays, before 09:15 IST on weekdays, and on weekends,
    tags map to the latest completed weekday EOD so same-evening/weekend resumes
    do not redundantly re-fetch ONE_DAY or the open ONE_MINUTE bucket.
    """
    d = now_ist.date()
    wd = d.weekday()
    if wd == 5:  # Saturday -> Friday EOD
        return f"{(d - timedelta(days=1)).isoformat()}_eod", True
    if wd == 6:  # Sunday -> Friday EOD
        return f"{(d - timedelta(days=2)).isoformat()}_eod", True

    hm = (now_ist.hour, now_ist.minute)
    if hm >= (15, 35):
        return f"{d.isoformat()}_eod", True
    if hm < (9, 15):
        prev_d = d - timedelta(days=3 if wd == 0 else 1)
        return f"{prev_d.isoformat()}_eod", True
    return f"{d.isoformat()}_live", False


class AdaptiveRateLimiter:
    """Adaptive AIMD pacing + per-minute cap + call budget + wall-clock runtime cap."""

    def __init__(
        self,
        base_interval_sec: float = 2.5,
        max_interval_sec: float = 6.0,
        max_per_min: int = 20,
        max_calls: int = 800,
        max_runtime_minutes: float = 45.0,
    ):
        self.base_interval = base_interval_sec
        self.min_interval = base_interval_sec
        self.max_interval = max_interval_sec
        self.max_per_min = max_per_min
        self.max_calls = max_calls
        self.max_runtime_sec = max_runtime_minutes * 60.0
        self.start_ts = time.monotonic()
        self.calls_made = 0
        self._window: deque = deque()
        self._last_ts = 0.0
        self._clean_streak = 0

    def time_exceeded(self) -> bool:
        return (time.monotonic() - self.start_ts) >= self.max_runtime_sec

    def sleep_interruptible(self, seconds: float) -> str:
        """Sleeps in <=0.5s slices, returning 'ok', 'signal', or 'timeout'."""
        end_ts = time.monotonic() + max(0.0, seconds)
        while True:
            if STOP_REQUESTED:
                return "signal"
            if self.time_exceeded():
                return "timeout"
            rem = end_ts - time.monotonic()
            if rem <= 0.0:
                return "ok"
            time.sleep(min(0.5, rem))

    def on_rate_limit(self) -> None:
        self._clean_streak = 0
        self.min_interval = min(self.max_interval, self.min_interval + 0.5)

    def on_success(self) -> None:
        self._clean_streak += 1
        if self._clean_streak >= 15 and self.min_interval > self.base_interval:
            self.min_interval = max(self.base_interval, self.min_interval - 0.25)
            self._clean_streak = 0

    def acquire(self) -> str:
        """Returns 'ok', 'budget', 'timeout', or 'signal'."""
        if STOP_REQUESTED:
            return "signal"
        if self.calls_made >= self.max_calls:
            return "budget"
        if self.time_exceeded():
            return "timeout"

        now = time.monotonic()
        wait_sec = self.min_interval - (now - self._last_ts)
        if wait_sec > 0:
            st = self.sleep_interruptible(wait_sec)
            if st != "ok":
                return st
            now = time.monotonic()

        while self._window and (now - self._window[0]) >= 60.5:
            self._window.popleft()
        if len(self._window) >= self.max_per_min:
            sleep_for = 60.5 - (now - self._window[0])
            if sleep_for > 0:
                st = self.sleep_interruptible(sleep_for)
                if st != "ok":
                    return st
            now = time.monotonic()
            while self._window and (now - self._window[0]) >= 60.5:
                self._window.popleft()

        if STOP_REQUESTED:
            return "signal"
        if self.time_exceeded():
            return "timeout"

        self._last_ts = now
        self._window.append(now)
        self.calls_made += 1
        return "ok"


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


def _is_rate_limit(err_code: str, msg: str) -> bool:
    code_u = err_code.upper()
    msg_l = msg.lower()
    return (
        code_u in ("AB1021", "AB1004", "AG8001")
        or "too many requests" in msg_l
        or "access rate" in msg_l
        or "rate limit" in msg_l
        or "403" in msg_l
    )


def fetch_candle_chunk(
    smart_api: SmartConnect,
    limiter: AdaptiveRateLimiter,
    token: str,
    interval: str,
    start_dt: datetime,
    end_dt: datetime,
) -> Tuple[Optional[pd.DataFrame], str]:
    """
    Returns (df_or_None, status) where status is one of:
      'ok' | 'budget' | 'timeout' | 'signal' | 'rate_limit' | 'error'
    """
    payload = {
        "exchange": "NSE",
        "symboltoken": token,
        "interval": interval,
        "fromdate": start_dt.strftime("%Y-%m-%d %H:%M"),
        "todate": end_dt.strftime("%Y-%m-%d %H:%M"),
    }

    saw_rate_limit = False
    for attempt in range(1, 5):
        gate = limiter.acquire()
        if gate != "ok":
            return None, gate

        try:
            resp = smart_api.getCandleData(payload)
            if isinstance(resp, dict) and resp.get("status"):
                limiter.on_success()
                rows = resp.get("data") or []
                if not rows:
                    return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"]), "ok"
                df = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
                df["datetime"] = pd.to_datetime(df["datetime"])
                return df, "ok"

            err_code = str(resp.get("errorcode", "")) if isinstance(resp, dict) else ""
            msg = str(resp.get("message", resp)) if isinstance(resp, dict) else str(resp)
            if _is_rate_limit(err_code, msg):
                saw_rate_limit = True
                limiter.on_rate_limit()
                wait_s = min(90.0, 20.0 * attempt + random.uniform(2.0, 6.0))
                print(f"  [THROTTLE] attempt {attempt} ({err_code or 'RL'}): {msg} | pace->{limiter.min_interval:.2f}s, sleep {wait_s:.0f}s")
            else:
                wait_s = 5.0 * attempt
                print(f"  [WARN] attempt {attempt} ({err_code}): {msg} | sleep {wait_s:.0f}s")
        except Exception as exc:
            msg = str(exc)
            if _is_rate_limit("", msg):
                saw_rate_limit = True
                limiter.on_rate_limit()
                wait_s = min(90.0, 25.0 * attempt + random.uniform(2.0, 6.0))
                print(f"  [THROTTLE] attempt {attempt}: {msg} | pace->{limiter.min_interval:.2f}s, sleep {wait_s:.0f}s")
            else:
                wait_s = 6.0 * attempt
                print(f"  [WARN] Exception attempt {attempt}: {msg} | sleep {wait_s:.0f}s")

        if attempt < 4:
            sleep_st = limiter.sleep_interruptible(wait_s)
            if sleep_st != "ok":
                return None, sleep_st

    return None, ("rate_limit" if saw_rate_limit else "error")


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
    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)

    p = argparse.ArgumentParser(description="Chunked Angel One SmartAPI 1m + Daily Parquet Fetcher v1.2.6")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--daily-dir", required=True)
    p.add_argument("--universe", choices=["nifty50", "nifty100"], default="nifty50")
    p.add_argument("--symbols-file", default=None)
    p.add_argument("--lookback-days", type=int, default=1095, help="Calendar days (1095 = 3yr for 150+ OOS active days)")
    p.add_argument("--max-calls", type=int, default=800)
    p.add_argument("--max-runtime-minutes", type=float, default=45.0)
    p.add_argument("--base-interval", type=float, default=2.5)
    p.add_argument("--bucket-days", type=int, default=25)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    daily_dir = Path(args.daily_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    daily_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = data_dir / "fetch_manifest.json"
    manifest: Dict[str, dict] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Corrupt manifest ignored ({exc}); rebuilding manifest state.")

    now_ist = datetime.now(IST).replace(tzinfo=None) - timedelta(minutes=5)
    session_tag, is_eod_finalized = compute_session_tag(now_ist)
    target_start_d = (now_ist - timedelta(days=args.lookback_days)).date()

    # Pull up to 1,800 calendar days (~5yr) in 1 ONE_DAY call so 730->1095 upgrades never starve ATR/ADV20
    daily_lookback = min(1950, max(args.lookback_days + 90, 1800))
    daily_start_d = (now_ist - timedelta(days=daily_lookback)).date()
    daily_start_dt = datetime.combine(daily_start_d, datetime.min.time()).replace(hour=9, minute=15)
    daily_from_tag = daily_start_d.isoformat()

    symbols = resolve_symbols(args)
    token_map = load_nse_eq_tokens(data_dir.parent / "scrip_master.json")
    smart_api, client_code = login_smartapi()
    limiter = AdaptiveRateLimiter(
        base_interval_sec=args.base_interval,
        max_interval_sec=6.0,
        max_per_min=20,
        max_calls=args.max_calls,
        max_runtime_minutes=args.max_runtime_minutes,
    )

    completed_symbols = 0
    error_symbols: List[str] = []
    missing_tokens: List[str] = []
    stop_reason = "completed"
    consec_rl_failures = 0
    buckets = build_fixed_1m_buckets(target_start_d, now_ist, bucket_days=min(args.bucket_days, 28))
    print(f"[CONFIG] universe={args.universe} ({len(symbols)} syms), lookback={args.lookback_days}d, "
          f"buckets={len(buckets)}, session={session_tag}, daily_from={daily_from_tag}")

    def write_status() -> dict:
        total_expected = len(symbols) - len(missing_tokens)
        remaining = max(0, total_expected - completed_symbols)
        st = {
            "session_tag": session_tag,
            "lookback_days": args.lookback_days,
            "completed_symbols": completed_symbols,
            "remaining_symbols": remaining,
            "error_symbols": error_symbols,
            "missing_tokens": missing_tokens,
            "calls_used": limiter.calls_made,
            "final_pace_sec": round(limiter.min_interval, 2),
            "stop_reason": stop_reason,
            "cache_complete": (remaining == 0 and stop_reason == "completed" and len(error_symbols) == 0),
        }
        atomic_write_json(manifest_path, manifest)
        atomic_write_json(data_dir / "cache_status.json", st)
        return st

    try:
        for sym in symbols:
            token = token_map.get(sym)
            if not token:
                print(f"[SKIP] {sym}-EQ not found in Scrip Master")
                missing_tokens.append(sym)
                continue

            sym_state = manifest.setdefault(
                sym,
                {
                    "done_chunks": [],
                    "daily_session": "",
                    "daily_from": "",
                    "open_bucket_session": "",
                    "open_bucket_key": "",
                    "history_exhausted_before": "",
                },
            )
            done_set = set(sym_state.get("done_chunks", []))
            sym_had_error = False

            # 1. ONE_DAY warm-up (skip only if saved for this EOD session AND covers daily_from_tag)
            daily_file = daily_dir / f"{sym}.parquet"
            saved_daily_from = sym_state.get("daily_from", "")
            daily_done = (
                daily_file.exists()
                and is_eod_finalized
                and sym_state.get("daily_session") == session_tag
                and bool(saved_daily_from)
                and saved_daily_from <= daily_from_tag
            )
            if not daily_done:
                d_df, st = fetch_candle_chunk(smart_api, limiter, token, "ONE_DAY", daily_start_dt, now_ist)
                if st in ("budget", "timeout", "signal"):
                    stop_reason = st
                    break
                if st == "rate_limit":
                    consec_rl_failures += 1
                    error_symbols.append(sym)
                    write_status()
                    if consec_rl_failures >= 4:
                        stop_reason = "rate_limited"
                        break
                    continue
                if st == "error":
                    error_symbols.append(sym)
                    write_status()
                    continue

                consec_rl_failures = 0
                if d_df is not None and not d_df.empty:
                    merge_and_save_parquet(daily_file, [d_df])
                    if is_eod_finalized:
                        sym_state["daily_session"] = session_tag
                        sym_state["daily_from"] = daily_from_tag

            # 2. ONE_MINUTE epoch-aligned buckets (newest -> oldest)
            new_frames: List[pd.DataFrame] = []
            consec_empty = 0
            exhausted_before = sym_state.get("history_exhausted_before", "")
            parquet_1m = data_dir / f"{sym}.parquet"

            for chunk_key, w_start, w_end, is_closed in buckets:
                if is_closed and chunk_key in done_set:
                    continue
                if (
                    not is_closed
                    and parquet_1m.exists()
                    and is_eod_finalized
                    and sym_state.get("open_bucket_session") == session_tag
                    and sym_state.get("open_bucket_key") == chunk_key
                ):
                    continue
                if exhausted_before and w_end.strftime("%Y-%m-%d") <= exhausted_before:
                    continue

                df_chunk, st = fetch_candle_chunk(smart_api, limiter, token, "ONE_MINUTE", w_start, w_end)
                if st in ("budget", "timeout", "signal"):
                    stop_reason = st
                    break
                if st == "rate_limit":
                    consec_rl_failures += 1
                    sym_had_error = True
                    consec_empty = 0
                    if consec_rl_failures >= 4:
                        stop_reason = "rate_limited"
                        break
                    continue
                if st == "error":
                    sym_had_error = True
                    consec_empty = 0
                    continue

                consec_rl_failures = 0
                if df_chunk is not None and not df_chunk.empty:
                    new_frames.append(df_chunk)
                    consec_empty = 0
                    if is_closed:
                        done_set.add(chunk_key)
                    elif is_eod_finalized:
                        sym_state["open_bucket_session"] = session_tag
                        sym_state["open_bucket_key"] = chunk_key
                else:
                    if is_closed:
                        consec_empty += 1
                        done_set.add(chunk_key)
                        if consec_empty >= 2:
                            sym_state["history_exhausted_before"] = w_end.strftime("%Y-%m-%d")
                            break
                    elif is_eod_finalized:
                        sym_state["open_bucket_session"] = session_tag
                        sym_state["open_bucket_key"] = chunk_key

            if new_frames:
                total_rows = merge_and_save_parquet(parquet_1m, new_frames)
                print(f"[CACHE] {sym}: saved {total_rows:,} total 1m bars (calls: {limiter.calls_made}/{args.max_calls}, pace: {limiter.min_interval:.2f}s)")
            else:
                print(f"[CACHE] {sym}: up-to-date (calls: {limiter.calls_made}/{args.max_calls})")

            sym_state["done_chunks"] = sorted(done_set)
            write_status()

            if stop_reason != "completed":
                break
            if sym_had_error:
                error_symbols.append(sym)
                write_status()
                continue
            completed_symbols += 1

    finally:
        final_status = write_status()
        try:
            smart_api.terminateSession(client_code)
        except Exception:
            pass
        print(f"\n[SUMMARY] {json.dumps(final_status)}")
        if not final_status["cache_complete"]:
            print(f"[INFO] Stopped cleanly ({stop_reason}). Progress persisted—re-dispatch to resume.")


if __name__ == "__main__":
    main()
