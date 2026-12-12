#!/usr/bin/env python3
"""
Daily OHLC Fetcher for Tactical ETF Rotation v2.1.2
===================================================
Supports:
  --source yfinance : Yahoo Finance NSE adjusted OHLC (<TICKER>.NS) with retry backoff
  --source smartapi : Angel One SmartAPI (dynamic ScripMaster token lookup)

Fix #2 & #7:
  - Pass 1 detects 1-day rebound glitches (downward >40% or upward >80% that immediately
    revert on the next bar) and drops ONLY that single bad bar—preserving full history.
  - Pass 2 detects persistent unadjusted corporate splits (>40% drop that stays down)
    and trims pre-split bars if --trim-pre-split is enabled.
  - Writes <out-dir>/fetch_summary.md for direct publishing into GITHUB_STEP_SUMMARY.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests

IST = timezone(timedelta(hours=5, minutes=30))
ETFS = ["NIFTYBEES", "JUNIORBEES", "MID150BEES", "MOM30IETF", "GOLDBEES", "LIQUIDCASE"]
SCRIP_MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"

LISTING_DATES: Dict[str, date] = {
    "NIFTYBEES": date(2002, 1, 8),
    "JUNIORBEES": date(2003, 2, 21),
    "GOLDBEES": date(2007, 3, 19),
    "MID150BEES": date(2019, 2, 21),
    "MOM30IETF": date(2022, 8, 16),
    "LIQUIDCASE": date(2024, 1, 24),
}


def sanitize_and_check_splits(
    ticker: str,
    df: pd.DataFrame,
    strict_splits: bool,
    trim_pre_split: bool,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Drop non-positive prices, isolate 1-day rebound glitches, and detect/handle
    persistent unadjusted corporate splits. Returns (clean_df, audit_notes).
    """
    notes: List[str] = []
    if df.empty:
        return df, ["Empty feed"]

    df = df[(df["Open"] > 0.0) & (df["Close"] > 0.0)].dropna(subset=["Open", "Close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if len(df) < 3:
        return df, notes

    # Pass 1: Detect and drop isolated 1-day corrupted price prints (downward or upward spikes)
    closes = df["Close"].to_numpy(dtype=float)
    glitch_positions: List[int] = []
    for i in range(1, len(closes) - 1):
        prev_c, cur_c, next_c = closes[i - 1], closes[i], closes[i + 1]
        r_in = (cur_c / prev_c) - 1.0
        r_out = (next_c / cur_c) - 1.0
        r_span = abs((next_c / prev_c) - 1.0)
        is_down_glitch = (r_in < -0.40) and (r_out > 0.40) and (r_span < 0.25)
        is_up_glitch = (r_in > 0.80) and (r_out < -0.40) and (r_span < 0.25)
        if is_down_glitch or is_up_glitch:
            glitch_positions.append(i)

    if glitch_positions:
        bad_dates = df.index[glitch_positions]
        dates_str = ", ".join(d.date().isoformat() for d in bad_dates)
        msg = f"[GLITCH DROP] {ticker}: dropped {len(bad_dates)} 1-day spike bar(s) [{dates_str}]"
        print(f"  {msg}")
        notes.append(f"Dropped {len(bad_dates)} glitch bar(s): {dates_str}")
        df = df.drop(index=bad_dates)

    if len(df) < 2:
        return df, notes

    # Pass 2: Persistent unadjusted split detection (>40% drop that does NOT rebound next bar)
    pct_drops = df["Close"].pct_change()
    shocks = pct_drops[pct_drops < -0.40]
    if not shocks.empty:
        dates_str = ", ".join(f"{idx.date()} ({val*100:.1f}%)" for idx, val in shocks.items())
        if trim_pre_split:
            cutoff = shocks.index[-1]
            print(
                f"  [SPLIT TRIM] {ticker} persistent unadjusted drop(s) [{dates_str}]. "
                f"Trimming to clean post-split bars after {cutoff.date()}."
            )
            notes.append(f"Split-trimmed <= {cutoff.date()} ({dates_str})")
            df = df.loc[df.index > cutoff]
        else:
            print(
                f"[SPLIT ALERT] {ticker} has persistent >40% close drops: {dates_str}. "
                "Pass --trim-pre-split or use split-adjusted data.",
                file=sys.stderr,
            )
            notes.append(f"SPLIT ALERT: {dates_str}")
            if strict_splits:
                sys.exit(2)

    return df, notes


def write_fetch_summary(out_dir: Path, source: str, rows: List[Tuple[str, str, str, int, str]]) -> None:
    lines = [
        f"### Step 2 — Data Fetch & Glitch/Split Audit (`{source}`)",
        "",
        "| Ticker | Saved First | Saved Last | Bars | Glitch / Split Actions |",
        "| :--- | :---: | :---: | ---: | :--- |",
    ]
    for t, first_s, last_s, n_bars, note_s in rows:
        lines.append(f"| `{t}` | `{first_s}` | `{last_s}` | {n_bars} | {note_s} |")
    lines.append("")
    (out_dir / "fetch_summary.md").write_text("\n".join(lines), encoding="utf-8")


def fetch_via_yfinance(
    out_dir: Path,
    start: str,
    end: str,
    strict_splits: bool,
    trim_pre_split: bool,
) -> None:
    import yfinance as yf

    out_dir.mkdir(parents=True, exist_ok=True)
    end_excl = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
    summary_rows: List[Tuple[str, str, str, int, str]] = []

    for t in ETFS:
        print(f"Downloading {t}.NS via yfinance ({start} -> {end})...")
        df = pd.DataFrame()
        for attempt in range(3):
            try:
                df = yf.download(f"{t}.NS", start=start, end=end_excl, auto_adjust=True, progress=False)
                if not df.empty:
                    break
            except Exception as exc:
                print(f"  Retry {attempt+1} for {t}.NS: {exc}")
            time.sleep(2.0 * (attempt + 1))

        if df.empty:
            print(f"  WARN: No data returned for {t}.NS after 3 attempts")
            summary_rows.append((t, "NONE", "NONE", 0, "Download failed / empty"))
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df, notes = sanitize_and_check_splits(t, df, strict_splits=strict_splits, trim_pre_split=trim_pre_split)
        if df.empty:
            print(f"  WARN: No valid bars left for {t} after sanitization")
            summary_rows.append((t, "NONE", "NONE", 0, "; ".join(notes) or "Empty after sanitize"))
            continue

        out_path = out_dir / f"{t}.csv"
        df.to_csv(out_path, index_label="Date")
        first_s, last_s = df.index[0].date().isoformat(), df.index[-1].date().isoformat()
        print(f"  Saved {len(df)} bars ({first_s} -> {last_s}) to {out_path}")
        summary_rows.append((t, first_s, last_s, len(df), "; ".join(notes) if notes else "Clean"))

    write_fetch_summary(out_dir, "yfinance", summary_rows)


def _env_first(*keys: str) -> str:
    for k in keys:
        val = os.getenv(k, "").strip()
        if val:
            return val
    raise EnvironmentError(f"Missing required environment variable (tried: {', '.join(keys)})")


def resolve_smartapi_tokens() -> Dict[str, str]:
    print("Downloading Angel One OpenAPIScripMaster.json...")
    resp = requests.get(SCRIP_MASTER_URL, timeout=60)
    resp.raise_for_status()
    master = resp.json()

    eq_targets = {f"{t}-EQ": t for t in ETFS}
    bare_targets = {t: t for t in ETFS}
    tokens: Dict[str, str] = {}

    for row in master:
        if row.get("exch_seg") != "NSE":
            continue
        sym = row.get("symbol", "")
        if sym in eq_targets:
            tokens[eq_targets[sym]] = str(row["token"])
        elif sym in bare_targets and bare_targets[sym] not in tokens:
            tokens[bare_targets[sym]] = str(row["token"])

    missing = [t for t in ETFS if t not in tokens]
    if missing:
        raise RuntimeError(f"Could not resolve NSE tokens for: {missing}")
    return tokens


def fetch_via_smartapi(
    out_dir: Path,
    start: str,
    end: str,
    strict_splits: bool,
    trim_pre_split: bool,
) -> None:
    import pyotp
    from SmartApi import SmartConnect

    api_key = _env_first("ANGEL_API_KEY", "SMARTAPI_API_KEY", "SMARTAPI_KEY")
    client_code = _env_first("ANGEL_CLIENT_CODE", "ANGEL_CLIENT_ID", "SMARTAPI_CLIENT_ID")
    pin = _env_first("ANGEL_PIN", "ANGEL_MPIN", "ANGEL_PASSWORD", "SMARTAPI_PASSWORD")
    totp_secret = _env_first("ANGEL_TOTP_SECRET", "SMARTAPI_TOTP_SECRET", "TOTP_SECRET")

    tokens = resolve_smartapi_tokens()
    smart = SmartConnect(api_key=api_key)
    session = smart.generateSession(client_code, pin, pyotp.TOTP(totp_secret).now())
    if not session or not session.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {session}")
    print("SmartAPI login successful.")

    out_dir.mkdir(parents=True, exist_ok=True)
    req_start_dt = date.fromisoformat(start)
    end_dt = date.fromisoformat(end)
    summary_rows: List[Tuple[str, str, str, int, str]] = []

    for t in ETFS:
        tok = tokens[t]
        eff_start = max(req_start_dt, LISTING_DATES[t] - timedelta(days=5))
        print(f"Fetching {t} (token={tok}) from SmartAPI ({eff_start} -> {end_dt})...")
        rows: List[list] = []
        chunk_start = eff_start

        while chunk_start <= end_dt:
            chunk_end = min(end_dt, chunk_start + timedelta(days=1450))
            params = {
                "exchange": "NSE",
                "symboltoken": tok,
                "interval": "ONE_DAY",
                "fromdate": f"{chunk_start.isoformat()} 09:15",
                "todate": f"{chunk_end.isoformat()} 15:30",
            }
            data = None
            for attempt in range(4):
                try:
                    resp = smart.getCandleData(params)
                    if resp and resp.get("status") and resp.get("data"):
                        data = resp["data"]
                        break
                    if resp and resp.get("message") == "SUCCESS" and not resp.get("data"):
                        data = []
                        break
                except Exception as exc:
                    print(f"  Retry {attempt+1} for {t} ({chunk_start}): {exc}")
                time.sleep(1.0 * (2 ** attempt))

            if data:
                rows.extend(data)
            chunk_start = chunk_end + timedelta(days=1)
            time.sleep(0.45)

        if not rows:
            print(f"  WARN: No SmartAPI candles returned for {t}")
            summary_rows.append((t, "NONE", "NONE", 0, "No SmartAPI candles returned"))
            continue

        df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
        for col in ("Open", "High", "Low", "Close", "Volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.set_index("Date")
        df, notes = sanitize_and_check_splits(t, df, strict_splits=strict_splits, trim_pre_split=trim_pre_split)
        if df.empty:
            print(f"  WARN: No valid bars left for {t} after sanitization")
            summary_rows.append((t, "NONE", "NONE", 0, "; ".join(notes) or "Empty after sanitize"))
            continue

        out_path = out_dir / f"{t}.csv"
        df.to_csv(out_path, index_label="Date")
        first_s, last_s = df.index[0].date().isoformat(), df.index[-1].date().isoformat()
        print(f"  Saved {len(df)} bars ({first_s} -> {last_s}) to {out_path}")
        summary_rows.append((t, first_s, last_s, len(df), "; ".join(notes) if notes else "Clean"))

    write_fetch_summary(out_dir, "smartapi", summary_rows)


def main() -> None:
    ist_today = datetime.now(IST).date().isoformat()
    parser = argparse.ArgumentParser(description="Fetch clean daily NSE ETF CSVs")
    parser.add_argument("--source", choices=["yfinance", "smartapi"], required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("./etf_data"))
    parser.add_argument("--start", default="2014-01-01")
    parser.add_argument("--end", default=ist_today)
    parser.add_argument("--strict-splits", action="store_true", help="Exit non-zero if unadjusted split detected")
    parser.add_argument("--trim-pre-split", action="store_true", help="Trim pre-split bars if unadjusted split detected")
    args = parser.parse_args()

    if args.source == "yfinance":
        fetch_via_yfinance(args.out_dir, args.start, args.end, args.strict_splits, args.trim_pre_split)
    else:
        fetch_via_smartapi(args.out_dir, args.start, args.end, args.strict_splits, args.trim_pre_split)


if __name__ == "__main__":
    main()
