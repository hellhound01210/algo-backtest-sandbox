"""
validate_swing_nifty200.py
Causal 3-Year Long-Only CNC Swing Validator for the Nifty 200 Universe (Angel One SmartAPI).

Guarantees:
  1. Reuses data/nifty200_baseline.csv (stocks + NIFTYBEES benchmark) with zero lookahead.
  2. IST-anchored daily cache (`data_cache/nifty200_1d`) paced at 1.60s/call (<40 req/min limit)
     in single <=1800-day SmartAPI ONE_DAY requests (within 2000-day cap).
  3. Exact 2026 Angel One NSE Equity CNC & same-day intraday charges (with automatic intraday
     buy-leg STT/stamp adjustment on same-day stop-outs) plus 0.10% slippage per side.
  4. Real cash + SEBI 80/20 T+1 CNC settlement accounting, upside chase + downside structural
     open guards, gap-down SL fills, exact END_OF_TEST equity reconciliation, >30% unadjusted
     split masking with 200-day cooldown.
  5. Diagnostic audit: winning vs losing trail splits, closed-only vs EOT PnL, MFE giveback,
     capital exposure %, effective risk %, and causal annually-rebalanced EW benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

try:
    import pyotp
    from SmartApi.smartConnect import SmartConnect
except ImportError:
    pyotp = None
    SmartConnect = None


IST = ZoneInfo("Asia/Kolkata")
BENCHMARK_SYMBOL = "NIFTYBEES"


# =============================================================================
# 1. CONFIGURATION & DATA STRUCTURES
# =============================================================================

@dataclass(frozen=True)
class SwingConfig:
    name: str = "01_DONCHIAN_20"
    strategy: str = "DONCHIAN_20"        # "DONCHIAN_20", "EMA20_PULLBACK", "VCP_TIGHT_BO"
    exit_mode: str = "CHANDELIER"        # "CHANDELIER", "EMA20_CLOSE"

    # Market regime & liquidity filters
    use_regime_filter: bool = True       # Require benchmark close > 200-DMA
    min_breadth_50dma: float = 0.0       # Optional % of Nifty 200 > 50-DMA (0.0 = off)
    min_price: float = 100.0
    min_avg_turnover_inr: float = 100_000_000.0  # Rs 10 Cr 20-day avg daily turnover
    max_split_gap_pct: float = 0.30      # Mask >30% overnight gaps (catches 1:2 bonus & splits)

    # Entry / Stop / Exit parameters
    donchian_len: int = 20
    breakout_vol_mult: float = 1.20
    vcp_vol_mult: float = 1.50
    vcp_atr_ratio_max: float = 0.85      # ATR10 / ATR50 contraction
    vcp_base_range_max: float = 0.12     # 10-day high-low range <= 12%
    pullback_rs_pctile: float = 0.60     # Top 40% 63-day RS for pullback entries
    max_dist_from_52w_high: float = 0.15 # Within 15% of 52-week high
    max_open_chase_pct: float = 0.030    # Skip if Day T+1 opens >3.0% above signal close
    max_open_gap_down_pct: float = 0.025 # Skip if Day T+1 opens >2.5% below signal close

    min_sl_pct: float = 0.040            # 4.0% minimum initial stop
    max_sl_pct: float = 0.100            # 10.0% max initial stop (skip if wider)
    init_atr_mult: float = 2.0
    chandelier_atr_mult: float = 2.5

    # Portfolio & Friction (Long-only 1x Cash CNC with SEBI 80/20 T+1 settlement)
    starting_capital: float = 100_000.0
    max_positions: int = 5
    max_per_industry: int = 2
    risk_per_trade_pct: float = 0.015    # 1.5% equity risked per trade
    max_slot_weight_pct: float = 0.20    # Max 20% of equity per position (no leverage)
    slippage_pct_per_side: float = 0.0010  # 0.10% per side (next-day Open fill realism)


@dataclass
class EntryCandidate:
    symbol: str
    industry: str
    signal_date: str
    signal_close: float
    trigger_level: float
    atr14: float
    swing_low: float
    rs63: float


@dataclass
class OpenSwingPos:
    symbol: str
    industry: str
    entry_date: str
    entry_price: float
    entry_equity: float
    qty: int
    buy_charges: float
    init_sl_price: float
    sl_price: float
    one_r_price: float
    highest_close: float
    highest_high: float
    lowest_low: float
    last_close: float
    rs63_at_entry: float
    pending_exit_reason: Optional[str] = None


@dataclass
class SwingTrade:
    strategy: str
    symbol: str
    industry: str
    entry_date: str
    exit_date: str
    hold_days: int
    entry_price: float
    init_sl_price: float
    exit_price: float
    qty: int
    sl_width_pct: float
    eff_risk_pct: float
    exit_reason: str
    gross_pnl: float
    charges_inr: float
    net_pnl: float
    net_r: float
    mfe_r: float
    mae_r: float
    rs63_at_entry: float


@dataclass
class PrecomputedSwingData:
    frames: Dict[str, pd.DataFrame]
    by_date: Dict[str, Dict[str, dict]]
    bench_series: pd.DataFrame
    breadth_50dma: Dict[str, float]
    adj_price_panel: pd.DataFrame
    sorted_dates: List[str]
    split_anomalies: List[Tuple[str, str, float]]


# =============================================================================
# 2. ANGEL ONE 2026 NSE EQUITY DELIVERY (CNC) & INTRADAY CHARGE CALCULATORS
# =============================================================================

def calc_delivery_buy_charges(buy_val: float) -> float:
    """2026 Angel One NSE Equity Delivery buy-side charges."""
    if buy_val <= 0:
        return 0.0
    brokerage = max(5.0, min(20.0, 0.001 * buy_val))
    stt = 0.001 * buy_val                  # 0.1% delivery buy STT
    exch_txn = 0.0000307 * buy_val         # NSE 0.0030699% + IPFT 0.0000001%
    sebi = (10.0 / 1e7) * buy_val          # Rs 10 / crore
    stamp = 0.00015 * buy_val              # 0.015% delivery buy stamp duty
    gst = 0.18 * (brokerage + exch_txn + sebi)
    return round(brokerage + stt + exch_txn + sebi + stamp + gst, 2)


def calc_intraday_buy_charges(buy_val: float) -> float:
    """2026 Angel One NSE Equity Intraday buy-side charges (used if stopped out same day)."""
    if buy_val <= 0:
        return 0.0
    brokerage = max(5.0, min(20.0, 0.001 * buy_val))
    exch_txn = 0.0000307 * buy_val
    sebi = (10.0 / 1e7) * buy_val
    stamp = 0.00003 * buy_val              # 0.003% intraday buy stamp duty (0% buy STT)
    gst = 0.18 * (brokerage + exch_txn + sebi)
    return round(brokerage + exch_txn + sebi + stamp + gst, 2)


def calc_delivery_sell_charges(sell_val: float, is_overnight_delivery: bool = True) -> float:
    """2026 Angel One NSE Equity sell-side charges (delivery incl. Rs 20 + GST DP, or intraday)."""
    if sell_val <= 0:
        return 0.0
    brokerage = max(5.0, min(20.0, 0.001 * sell_val))
    stt = (0.001 if is_overnight_delivery else 0.00025) * sell_val
    exch_txn = 0.0000307 * sell_val
    sebi = (10.0 / 1e7) * sell_val
    dp = 20.0 if is_overnight_delivery else 0.0
    gst = 0.18 * (brokerage + exch_txn + sebi + dp)
    return round(brokerage + stt + exch_txn + sebi + dp + gst, 2)


# =============================================================================
# 3. UNIVERSE LOADER & IST-ANCHORED DAILY SMARTAPI CACHE
# =============================================================================

def last_closed_session_date_ist(now_ist: Optional[datetime] = None) -> date:
    now = now_ist or datetime.now(IST)
    target = now.date()
    if target.weekday() < 5 and (now.hour, now.minute) < (15, 45):
        target -= timedelta(days=1)
    while target.weekday() >= 5:
        target -= timedelta(days=1)
    return target


def load_universe_from_baseline(baseline_csv: Path) -> Tuple[List[Dict[str, str]], Optional[Dict[str, str]]]:
    if not baseline_csv.exists():
        raise FileNotFoundError(f"{baseline_csv} not found. Commit data/nifty200_baseline.csv first.")
    df = pd.read_csv(baseline_csv, dtype={"token": str})
    if df.empty:
        raise RuntimeError(f"{baseline_csv} is empty.")

    if "industry" not in df.columns:
        df["industry"] = "Unknown"
    else:
        df["industry"] = df["industry"].fillna("Unknown").astype(str).str.strip()

    if "is_benchmark" in df.columns:
        is_bench = df["is_benchmark"].fillna(False).astype(str).str.lower() == "true"
    else:
        is_bench = df["symbol"].astype(str).str.strip().str.upper() == BENCHMARK_SYMBOL

    bench_rec: Optional[Dict[str, str]] = None
    bench_rows = df[is_bench]
    if not bench_rows.empty:
        r = bench_rows.iloc[0]
        bench_rec = {
            "symbol": str(r["symbol"]).strip(),
            "token": str(r["token"]).strip(),
            "industry": "BENCHMARK",
        }

    records: List[Dict[str, str]] = []
    seen_tokens = set()
    for row in df[~is_bench].to_dict("records"):
        tok = str(row["token"]).strip()
        sym = str(row["symbol"]).strip()
        if not tok or not sym or tok in seen_tokens:
            continue
        seen_tokens.add(tok)
        records.append({
            "symbol": sym,
            "token": tok,
            "industry": str(row.get("industry") or "Unknown").strip() or "Unknown",
        })
    return records, bench_rec


def response_ok(resp: dict | None) -> bool:
    return bool(resp and (resp.get("status") or resp.get("success")))


def login_smartapi() -> SmartConnect:
    if SmartConnect is None or pyotp is None:
        raise RuntimeError("Install smartapi-python, pyotp, logzero, websocket-client or use --offline-cache.")

    api_key = os.environ["ANGEL_API_KEY"].strip()
    client_id = (os.environ.get("ANGEL_CLIENT_ID") or os.environ.get("ANGEL_CLIENT_CODE") or "").strip()
    mpin = (os.environ.get("ANGEL_MPIN") or os.environ.get("ANGEL_PIN") or "").strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].replace(" ", "").strip()
    if not client_id or not mpin:
        raise RuntimeError("Missing ANGEL_CLIENT_ID / ANGEL_MPIN environment variables.")

    obj = SmartConnect(api_key=api_key)
    last_err = None
    for attempt in range(1, 4):
        try:
            totp = pyotp.TOTP(totp_secret).now()
            res = obj.generateSession(client_id, mpin, totp)
            if response_ok(res):
                return obj
            last_err = res
        except Exception as exc:
            last_err = exc
        time.sleep(2 * attempt)
    raise RuntimeError(f"SmartAPI login failed: {last_err}")


def fetch_daily_range_smartapi(
    smart: SmartConnect,
    symbol: str,
    token: str,
    start_d: date,
    end_d: date,
    chunk_days: int = 1800,
    min_delay_sec: float = 1.60,
) -> Tuple[pd.DataFrame, SmartConnect, bool]:
    """
    Fetches ONE_DAY candles (SmartAPI allows up to 2000 days/request).
    1.60s pacing keeps call rate at ~37.5/min, strictly below the 40/min limit.
    """
    all_rows: List[list] = []
    cursor = start_d
    all_chunks_ok = True

    while cursor <= end_d:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_d)
        params = {
            "exchange": "NSE",
            "symboltoken": token,
            "interval": "ONE_DAY",
            "fromdate": f"{cursor.strftime('%Y-%m-%d')} 09:15",
            "todate": f"{chunk_end.strftime('%Y-%m-%d')} 15:30",
        }

        chunk_ok = False
        backoff = 5.0
        for attempt in range(1, 6):
            time.sleep(min_delay_sec)
            try:
                res = smart.getCandleData(params)
                if response_ok(res):
                    if res.get("data"):
                        all_rows.extend(res["data"])
                    chunk_ok = True
                    break
                msg = str(res)
                if "AB1021" in msg or "access rate" in msg.lower() or "403" in msg:
                    print(f"  [RateLimit] {symbol} {cursor}..{chunk_end} attempt {attempt}: sleep {backoff:.0f}s")
                    time.sleep(backoff)
                    backoff = min(backoff * 2.0, 30.0)
                    continue
                if "AG8001" in msg or "AG8002" in msg or "AB1010" in msg or "invalid token" in msg.lower():
                    print(f"  [Re-login] {symbol} session expired; re-authenticating...")
                    smart = login_smartapi()
                    continue
                print(f"  [API-Err] {symbol} {cursor}..{chunk_end} attempt {attempt}: {msg[:140]}")
                time.sleep(backoff)
                backoff = min(backoff * 1.5, 20.0)
            except Exception as exc:
                err_str = str(exc)
                if "AB1021" in err_str or "access rate" in err_str.lower() or "403" in err_str:
                    print(f"  [RateLimit] {symbol} {cursor}..{chunk_end} attempt {attempt}: sleep {backoff:.0f}s")
                    time.sleep(backoff)
                    backoff = min(backoff * 2.0, 30.0)
                else:
                    print(f"  [Warn] {symbol} {cursor}..{chunk_end} attempt {attempt}: {exc}")
                    time.sleep(3.0)
                    if attempt >= 3:
                        try:
                            smart = login_smartapi()
                        except Exception:
                            pass

        if not chunk_ok:
            all_chunks_ok = False
            print(f"  [Incomplete] {symbol} failed chunk {cursor}..{chunk_end}; metadata will NOT advance.")

        cursor = chunk_end + timedelta(days=1)

    if not all_rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"]), smart, all_chunks_ok

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    ts = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    df["date"] = ts.dt.strftime("%Y-%m-%d")
    df = df[["date", "open", "high", "low", "close", "volume"]]
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= end_d.strftime("%Y-%m-%d")].reset_index(drop=True)
    return df, smart, all_chunks_ok


def load_or_fetch_daily_universe(
    items: List[Dict[str, str]],
    cache_dir: Path,
    eval_years: int,
    offline_cache: bool = False,
) -> Dict[str, pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "cache_meta_1d.json"
    meta: Dict[str, Dict[str, str]] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    end_d = last_closed_session_date_ist()
    start_d = end_d - timedelta(days=eval_years * 365 + 400)
    req_from_str = start_d.strftime("%Y-%m-%d")
    req_to_str = end_d.strftime("%Y-%m-%d")
    print(f"IST daily closed-session window: {req_from_str} -> {req_to_str} (offline_cache={offline_cache})")

    smart: Optional[SmartConnect] = None
    data_map: Dict[str, pd.DataFrame] = {}
    updated_meta_count = 0
    failed_symbols: List[str] = []

    try:
        for idx, item in enumerate(items, start=1):
            sym, tok = item["symbol"], item["token"]
            safe_sym = sym.replace("/", "_").replace("&", "_")
            csv_path = cache_dir / f"{safe_sym}_{tok}_1d.csv"

            existing_df = pd.read_csv(csv_path, dtype={"date": str}) if csv_path.exists() else pd.DataFrame()
            if not existing_df.empty:
                existing_df = existing_df[existing_df["date"] <= req_to_str].reset_index(drop=True)

            sym_meta = meta.get(tok, {})
            cached_from = sym_meta.get("fetched_from")
            cached_to = sym_meta.get("fetched_to")

            if offline_cache:
                if not existing_df.empty:
                    data_map[sym] = existing_df
                continue

            ranges_to_fetch: List[Tuple[date, date]] = []
            if existing_df.empty or not cached_from or not cached_to:
                ranges_to_fetch.append((start_d, end_d))
            else:
                c_from_d = datetime.strptime(cached_from, "%Y-%m-%d").date()
                c_to_d = datetime.strptime(cached_to, "%Y-%m-%d").date()
                if start_d < c_from_d:
                    ranges_to_fetch.append((start_d, c_from_d - timedelta(days=1)))
                if end_d > c_to_d:
                    ranges_to_fetch.append((c_to_d + timedelta(days=1), end_d))

            if ranges_to_fetch:
                if smart is None:
                    smart = login_smartapi()
                    print(f"SmartAPI authenticated. Syncing missing daily history for {len(items)} symbols...")

                pieces = [existing_df] if not existing_df.empty else []
                symbol_all_ok = True

                for r_start, r_end in ranges_to_fetch:
                    if r_start > r_end:
                        continue
                    new_df, smart, ok = fetch_daily_range_smartapi(smart, sym, tok, r_start, r_end)
                    if not new_df.empty:
                        pieces.append(new_df)
                    if not ok:
                        symbol_all_ok = False

                if pieces:
                    merged = (
                        pd.concat(pieces, ignore_index=True)
                        .drop_duplicates(subset=["date"])
                        .sort_values("date")
                        .reset_index(drop=True)
                    )
                    merged = merged[merged["date"] <= req_to_str].reset_index(drop=True)
                    merged.to_csv(csv_path, index=False)
                    existing_df = merged

                if symbol_all_ok:
                    new_from = min(req_from_str, cached_from) if cached_from else req_from_str
                    new_to = max(req_to_str, cached_to) if cached_to else req_to_str
                    meta[tok] = {"symbol": sym, "fetched_from": new_from, "fetched_to": new_to}
                    updated_meta_count += 1
                    if updated_meta_count % 25 == 0:
                        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
                        print(f"  Synced {idx}/{len(items)} symbols ({updated_meta_count} verified updates)...")
                else:
                    failed_symbols.append(sym)

            if not existing_df.empty:
                data_map[sym] = existing_df
    finally:
        if updated_meta_count > 0:
            meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
            print(f"Daily cache metadata saved ({updated_meta_count} symbols verified up to {req_to_str}).")
        if failed_symbols:
            print(
                f"WARNING: {len(failed_symbols)} symbols had incomplete daily chunks "
                f"(will retry on next run): {', '.join(failed_symbols[:10])}"
            )

    return data_map


# =============================================================================
# 4. DAILY INDICATOR ENGINE & CORPORATE-ACTION HYGIENE
# =============================================================================

def wilder_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
    anomaly_mask: Optional[pd.Series] = None,
) -> pd.Series:
    """Wilder RMA ATR with exact same-day TR masking on unadjusted split/bonus jumps."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    if anomaly_mask is not None:
        tr = tr.mask(anomaly_mask.astype(bool), np.nan)

    tr_vals = tr.to_numpy(dtype=float)
    atr_vals = np.full(len(tr_vals), np.nan, dtype=float)
    valid_mask = ~np.isnan(tr_vals)
    if int(valid_mask.sum()) < period:
        return pd.Series(atr_vals, index=tr.index, dtype=float)

    first_valid = int(np.argmax(valid_mask))
    if first_valid + period > len(tr_vals):
        return pd.Series(atr_vals, index=tr.index, dtype=float)

    atr_vals[first_valid + period - 1] = float(np.nanmean(tr_vals[first_valid : first_valid + period]))
    alpha = 1.0 / period
    for i in range(first_valid + period, len(tr_vals)):
        v = tr_vals[i]
        atr_vals[i] = alpha * v + (1.0 - alpha) * atr_vals[i - 1] if not np.isnan(v) else atr_vals[i - 1]
    return pd.Series(atr_vals, index=tr.index, dtype=float)


def prepare_daily_frame(
    df: pd.DataFrame,
    symbol: str,
    max_split_gap_pct: float = 0.30,
) -> Tuple[pd.DataFrame, List[Tuple[str, str, float]]]:
    f = df.copy().sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        f[col] = pd.to_numeric(f[col], errors="coerce")
    f = f.dropna().reset_index(drop=True)
    if f.empty:
        return f, []

    prev_close = f["close"].shift(1)
    f["prev_close"] = prev_close
    f["open_gap_signed_pct"] = (f["open"] - prev_close) / prev_close
    f["open_gap_pct"] = f["open_gap_signed_pct"].abs()
    f["is_split_anomaly"] = f["open_gap_pct"] > max_split_gap_pct

    # Block new entries for 200 sessions after an unadjusted split/bonus so MAs & 52W levels stay clean
    f["split_cooldown_200d"] = f["is_split_anomaly"].astype(int).rolling(200, min_periods=1).max() > 0

    anomalies: List[Tuple[str, str, float]] = []
    if f["is_split_anomaly"].any():
        for _, r in f[f["is_split_anomaly"]].iterrows():
            anomalies.append((symbol, str(r["date"]), round(float(r["open_gap_signed_pct"]) * 100.0, 1)))

    # Indicators (strictly causal on Day T close)
    f["ema20"] = f["close"].ewm(span=20, adjust=False).mean()
    f["sma20"] = f["close"].rolling(20, min_periods=20).mean()
    f["sma50"] = f["close"].rolling(50, min_periods=50).mean()
    f["sma200"] = f["close"].rolling(200, min_periods=200).mean()
    f["sma200_prev20"] = f["sma200"].shift(20)

    f["atr10"] = wilder_atr(f["high"], f["low"], f["close"], 10, anomaly_mask=f["is_split_anomaly"])
    f["atr14"] = wilder_atr(f["high"], f["low"], f["close"], 14, anomaly_mask=f["is_split_anomaly"])
    f["atr50"] = wilder_atr(f["high"], f["low"], f["close"], 50, anomaly_mask=f["is_split_anomaly"])

    f["prior_high_20"] = f["high"].shift(1).rolling(20, min_periods=20).max()
    f["prior_high_10"] = f["high"].shift(1).rolling(10, min_periods=10).max()
    f["prior_low_10"] = f["low"].shift(1).rolling(10, min_periods=10).min()
    f["prior_low_5"] = f["low"].rolling(5, min_periods=5).min()
    f["high_252"] = f["high"].rolling(252, min_periods=180).max()

    f["vol_sma20"] = f["volume"].shift(1).rolling(20, min_periods=20).mean()
    f["turnover"] = f["close"] * f["volume"]
    f["turnover_sma20"] = f["turnover"].shift(1).rolling(20, min_periods=20).mean()

    touch_ema = (f["low"] <= f["ema20"] * 1.015).astype(int)
    f["touched_ema20_5d"] = touch_ema.rolling(5, min_periods=1).max() > 0

    split_in_63 = f["is_split_anomaly"].astype(int).rolling(63, min_periods=1).max() > 0
    raw_rs63 = f["close"] / f["close"].shift(63) - 1.0
    f["rs63"] = np.where(split_in_63, np.nan, raw_rs63)

    # Split-masked daily return and synthetic split-adjusted price series (for realistic benchmarks)
    raw_ret1 = f["close"] / prev_close - 1.0
    f["ret1"] = np.where(f["is_split_anomaly"] | (raw_ret1.abs() > max_split_gap_pct), np.nan, raw_ret1)
    f["adj_idx"] = (1.0 + pd.Series(f["ret1"], index=f.index).fillna(0.0)).cumprod()

    return f, anomalies


def precompute_swing_dataset(
    raw_data: Dict[str, pd.DataFrame],
    bench_symbol: Optional[str],
    max_split_gap_pct: float = 0.30,
) -> PrecomputedSwingData:
    frames: Dict[str, pd.DataFrame] = {}
    by_date: Dict[str, Dict[str, dict]] = {}
    all_anomalies: List[Tuple[str, str, float]] = []
    all_dates = set()
    adj_cols: Dict[str, pd.Series] = {}

    bench_df = pd.DataFrame()
    for sym, df in raw_data.items():
        prep, anom = prepare_daily_frame(df, sym, max_split_gap_pct=max_split_gap_pct)
        all_anomalies.extend(anom)
        if prep.empty:
            continue
        if bench_symbol and sym == bench_symbol:
            bench_df = prep.set_index("date")[["open", "high", "low", "close", "sma50", "sma200"]]
            continue
        frames[sym] = prep
        adj_cols[sym] = prep.set_index("date")["adj_idx"]
        for rec in prep.to_dict("records"):
            dt = rec["date"]
            all_dates.add(dt)
            by_date.setdefault(dt, {})[sym] = rec

    sorted_dates = sorted(all_dates)

    # Split-adjusted price panel: NaN before a stock's listing date, ffilled after (strictly causal)
    adj_panel = pd.DataFrame(adj_cols).reindex(sorted_dates).ffill()

    breadth_50dma: Dict[str, float] = {}
    for dt in sorted_dates:
        day_map = by_date.get(dt, {})
        valid_50, above_50 = 0, 0
        for rec in day_map.values():
            c, s50 = rec.get("close"), rec.get("sma50")
            if pd.notna(c) and pd.notna(s50) and not rec.get("split_cooldown_200d"):
                valid_50 += 1
                if c > s50:
                    above_50 += 1
        breadth_50dma[dt] = (above_50 / valid_50) if valid_50 > 0 else 0.50

    if bench_df.empty:
        fallback_eq = build_annual_rebal_ew_benchmark(adj_panel, sorted_dates, 100.0)
        bench_df = pd.DataFrame({"close": fallback_eq})
        bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
        bench_df["sma200"] = bench_df["close"].rolling(200, min_periods=200).mean()

    return PrecomputedSwingData(
        frames=frames,
        by_date=by_date,
        bench_series=bench_df,
        breadth_50dma=breadth_50dma,
        adj_price_panel=adj_panel,
        sorted_dates=sorted_dates,
        split_anomalies=sorted(all_anomalies, key=lambda x: (x[1], x[0])),
    )


def build_annual_rebal_ew_benchmark(
    adj_panel: pd.DataFrame,
    eval_dates: List[str],
    starting_capital: float,
    rebal_every_days: int = 252,
) -> pd.Series:
    """
    Causal annually-rebalanced Equal-Weight Nifty 200 buy-and-hold benchmark.
    Eliminates synthetic daily mean-reversion alpha from daily-rebalanced EW indices.
    """
    if adj_panel.empty or not eval_dates:
        return pd.Series(dtype=float)

    sub = adj_panel.reindex(eval_dates)
    port_val = float(starting_capital)
    units: Dict[str, float] = {}
    values: List[float] = []

    for i, dt in enumerate(eval_dates):
        row = sub.loc[dt]
        if units:
            port_val = sum(u * float(row[s]) for s, u in units.items() if pd.notna(row[s]))

        if i == 0 or (i % rebal_every_days == 0):
            valid = row.dropna()
            if not valid.empty:
                slot = port_val / len(valid)
                units = {str(s): slot / float(px) for s, px in valid.items() if float(px) > 0}
                port_val = sum(u * float(row[s]) for s, u in units.items())

        values.append(port_val)

    return pd.Series(values, index=eval_dates, dtype=float)


# =============================================================================
# 5. STRATEGY SIGNAL SCANNER (EOD DAY T -> EXECUTE DAY T+1 OPEN)
# =============================================================================

def scan_eod_candidates(
    day_map: Dict[str, dict],
    industry_map: Dict[str, str],
    trade_date: str,
    cfg: SwingConfig,
) -> List[EntryCandidate]:
    rs_vals = [
        float(r["rs63"])
        for r in day_map.values()
        if pd.notna(r.get("rs63")) and not r.get("split_cooldown_200d")
    ]
    rs_thresh = float(np.quantile(rs_vals, cfg.pullback_rs_pctile)) if rs_vals else 0.0

    candidates: List[EntryCandidate] = []
    for sym, r in day_map.items():
        if r.get("is_split_anomaly") or r.get("split_cooldown_200d"):
            continue

        req = (
            "open", "high", "low", "close", "volume",
            "ema20", "sma50", "sma200", "atr10", "atr14", "atr50",
            "vol_sma20", "turnover_sma20", "prior_high_20", "prior_high_10",
            "prior_low_10", "prior_low_5", "high_252", "rs63",
        )
        if any(pd.isna(r.get(k)) for k in req):
            continue

        o, h, l, c = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
        vol, vol_sma20 = float(r["volume"]), float(r["vol_sma20"])
        turn_sma20 = float(r["turnover_sma20"])
        ema20, sma50, sma200 = float(r["ema20"]), float(r["sma50"]), float(r["sma200"])
        atr10, atr14, atr50 = float(r["atr10"]), float(r["atr14"]), float(r["atr50"])
        high_252 = float(r["high_252"])
        rs63 = float(r["rs63"])

        if c < cfg.min_price or turn_sma20 < cfg.min_avg_turnover_inr or vol_sma20 <= 0 or atr14 <= 0:
            continue

        # Universal Stage-2 trend alignment: Close > 50-DMA > 200-DMA
        if not (c > sma50 and sma50 > sma200):
            continue

        bar_range = h - l
        close_pos = ((c - l) / bar_range) if bar_range > 0 else 0.5
        dist_52w = (high_252 - c) / high_252 if high_252 > 0 else 1.0

        passed = False
        swing_low = float(r["prior_low_5"])
        trigger_level = ema20

        if cfg.strategy == "DONCHIAN_20":
            ph20 = float(r["prior_high_20"])
            if c > ph20 and vol >= cfg.breakout_vol_mult * vol_sma20 and close_pos >= 0.50:
                passed = True
                swing_low = float(r["prior_low_10"])
                trigger_level = ph20

        elif cfg.strategy == "EMA20_PULLBACK":
            sma200_prev = r.get("sma200_prev20")
            rising_200 = pd.notna(sma200_prev) and sma200 > float(sma200_prev)
            if (
                rising_200
                and rs63 >= rs_thresh
                and dist_52w <= cfg.max_dist_from_52w_high
                and bool(r.get("touched_ema20_5d"))
                and c > o
                and c > ema20
                and close_pos >= 0.60
            ):
                passed = True
                swing_low = float(r["prior_low_5"])
                trigger_level = ema20

        elif cfg.strategy == "VCP_TIGHT_BO":
            ph10 = float(r["prior_high_10"])
            pl10 = float(r["prior_low_10"])
            base_range_pct = (ph10 - pl10) / ph10 if ph10 > 0 else 1.0
            atr_ratio = (atr10 / atr50) if atr50 > 0 else 1.0
            if (
                dist_52w <= cfg.max_dist_from_52w_high
                and atr_ratio <= cfg.vcp_atr_ratio_max
                and base_range_pct <= cfg.vcp_base_range_max
                and c > ph10
                and vol >= cfg.vcp_vol_mult * vol_sma20
                and close_pos >= 0.55
            ):
                passed = True
                swing_low = pl10
                trigger_level = ph10

        if passed:
            candidates.append(
                EntryCandidate(
                    symbol=sym,
                    industry=industry_map.get(sym, "Unknown"),
                    signal_date=trade_date,
                    signal_close=c,
                    trigger_level=trigger_level,
                    atr14=atr14,
                    swing_low=swing_low,
                    rs63=rs63,
                )
            )

    candidates.sort(key=lambda x: x.rs63, reverse=True)
    return candidates


# =============================================================================
# 6. CAUSAL PORTFOLIO SIMULATOR (SEBI 80/20 T+1 CASH + DAILY MARK-TO-MARKET)
# =============================================================================

def get_eval_dates(dataset: PrecomputedSwingData, eval_years: int) -> List[str]:
    if not dataset.sorted_dates:
        raise RuntimeError("No trading dates available in daily cache.")
    end_d = datetime.strptime(dataset.sorted_dates[-1], "%Y-%m-%d").date()
    start_cutoff = (end_d - timedelta(days=eval_years * 365)).strftime("%Y-%m-%d")
    eval_dates = [d for d in dataset.sorted_dates if d >= start_cutoff]
    min_warm_idx = min(200, max(0, len(dataset.sorted_dates) - 60))
    warm_floor = dataset.sorted_dates[min_warm_idx]
    eval_dates = [d for d in eval_dates if d >= warm_floor]
    if len(eval_dates) < 30:
        raise RuntimeError(f"Only {len(eval_dates)} warmed evaluation days available.")
    return eval_dates


def compute_initial_stop(entry_px: float, cand: EntryCandidate, cfg: SwingConfig) -> Optional[float]:
    if cfg.strategy == "DONCHIAN_20":
        raw_dist = max(entry_px * cfg.min_sl_pct, cand.atr14 * cfg.init_atr_mult)
    elif cfg.strategy == "VCP_TIGHT_BO":
        base_dist = max(0.0, entry_px - cand.swing_low * 0.995)
        atr_cap = cand.atr14 * 2.2
        chosen = min(base_dist, atr_cap) if base_dist > 0 else cand.atr14 * 2.0
        raw_dist = max(entry_px * cfg.min_sl_pct, chosen)
    else:  # EMA20_PULLBACK
        struct_dist = max(0.0, entry_px - cand.swing_low * 0.995)
        atr_cap = cand.atr14 * 2.2
        chosen = min(struct_dist, atr_cap) if struct_dist > 0 else cand.atr14 * 1.8
        raw_dist = max(entry_px * cfg.min_sl_pct, chosen)

    sl_pct = raw_dist / entry_px
    if sl_pct > cfg.max_sl_pct:
        return None
    return raw_dist


def simulate_swing_portfolio(
    dataset: PrecomputedSwingData,
    industry_map: Dict[str, str],
    cfg: SwingConfig,
    eval_years: int,
) -> Tuple[List[SwingTrade], pd.Series, Dict[str, object]]:
    eval_dates = get_eval_dates(dataset, eval_years)
    cash = float(cfg.starting_capital)
    unsettled_cash = 0.0  # SEBI 20% T+1 CNC sell proceeds hold
    open_positions: Dict[str, OpenSwingPos] = {}
    pending_entries: List[EntryCandidate] = []
    trades: List[SwingTrade] = []
    equity_points: List[Tuple[str, float]] = []
    daily_exposures: List[float] = []
    daily_open_counts: List[int] = []

    skipped_chase = 0
    skipped_gap_down = 0
    skipped_sl_wide = 0
    skipped_cash = 0
    split_guard_exits: List[Tuple[str, str, float]] = []

    def close_pos(pos: OpenSwingPos, exit_date: str, raw_exit: float, reason: str) -> None:
        nonlocal cash, unsettled_cash
        fill_exit = raw_exit * (1.0 - cfg.slippage_pct_per_side)
        is_delivery = exit_date > pos.entry_date
        sell_val = fill_exit * pos.qty
        sell_chg = calc_delivery_sell_charges(sell_val, is_overnight_delivery=is_delivery)

        if is_delivery:
            effective_buy_chg = pos.buy_charges
            hold_20 = round(0.20 * sell_val, 2)
            cash += (sell_val - sell_chg - hold_20)
            unsettled_cash += hold_20
        else:
            effective_buy_chg = calc_intraday_buy_charges(pos.entry_price * pos.qty)
            buy_refund = round(pos.buy_charges - effective_buy_chg, 2)
            cash += (sell_val - sell_chg + buy_refund)

        total_chg = round(effective_buy_chg + sell_chg, 2)
        gross_pnl = (fill_exit - pos.entry_price) * pos.qty
        net_pnl = gross_pnl - total_chg
        denom_r = pos.one_r_price * pos.qty

        # Separate winning vs losing trailing exits for unbiased diagnosis
        final_reason = reason
        if reason == "TRAIL_STOP":
            final_reason = "TRAIL_STOP_WIN" if net_pnl > 0 else "TRAIL_STOP_LOSS"
        elif reason == "TRAIL_STOP_GAP":
            final_reason = "TRAIL_GAP_WIN" if net_pnl > 0 else "TRAIL_GAP_LOSS"
        elif reason == "TRAIL_EMA20":
            final_reason = "TRAIL_EMA20_WIN" if net_pnl > 0 else "TRAIL_EMA20_LOSS"

        hold_days = (
            datetime.strptime(exit_date, "%Y-%m-%d").date()
            - datetime.strptime(pos.entry_date, "%Y-%m-%d").date()
        ).days

        mfe_r = max(0.0, (max(pos.highest_high, raw_exit) - pos.entry_price) / pos.one_r_price)
        mae_r = min(0.0, (min(pos.lowest_low, raw_exit) - pos.entry_price) / pos.one_r_price)
        eff_risk_pct = (denom_r / pos.entry_equity * 100.0) if pos.entry_equity > 0 else 0.0

        trades.append(
            SwingTrade(
                strategy=cfg.name,
                symbol=pos.symbol,
                industry=pos.industry,
                entry_date=pos.entry_date,
                exit_date=exit_date,
                hold_days=hold_days,
                entry_price=round(pos.entry_price, 2),
                init_sl_price=round(pos.init_sl_price, 2),
                exit_price=round(fill_exit, 2),
                qty=pos.qty,
                sl_width_pct=round((pos.one_r_price / pos.entry_price) * 100.0, 2),
                eff_risk_pct=round(eff_risk_pct, 2),
                exit_reason=final_reason,
                gross_pnl=round(gross_pnl, 2),
                charges_inr=total_chg,
                net_pnl=round(net_pnl, 2),
                net_r=round(net_pnl / denom_r, 3) if denom_r > 0 else 0.0,
                mfe_r=round(mfe_r, 2),
                mae_r=round(mae_r, 2),
                rs63_at_entry=round(pos.rs63_at_entry * 100.0, 1),
            )
        )

    prev_eod_equity = float(cfg.starting_capital)

    for dt in eval_dates:
        day_map = dataset.by_date.get(dt, {})

        if unsettled_cash > 0.0:
            cash += unsettled_cash
            unsettled_cash = 0.0

        # STEP A: OPEN OF DAY T — Trailing exits, gap-down SLs, new entries
        for sym in list(open_positions.keys()):
            pos = open_positions[sym]
            bar = day_map.get(sym)
            if bar is None:
                continue
            if bar.get("is_split_anomaly"):
                gap_signed = round(float(bar.get("open_gap_signed_pct", 0.0)) * 100.0, 1)
                split_guard_exits.append((sym, dt, gap_signed))
                close_pos(pos, dt, pos.last_close, "SPLIT_GUARD")
                del open_positions[sym]
                continue

            bar_open = float(bar["open"])
            if pos.pending_exit_reason is not None:
                close_pos(pos, dt, bar_open, pos.pending_exit_reason)
                del open_positions[sym]
                continue

            if bar_open <= pos.sl_price:
                reason = "TRAIL_STOP_GAP" if pos.sl_price > pos.init_sl_price else "STOP_LOSS_GAP"
                close_pos(pos, dt, bar_open, reason)
                del open_positions[sym]

        if pending_entries:
            ind_counts: Dict[str, int] = {}
            for p in open_positions.values():
                if p.industry != "Unknown":
                    ind_counts[p.industry] = ind_counts.get(p.industry, 0) + 1

            for cand in pending_entries:
                if len(open_positions) >= cfg.max_positions:
                    break
                if cand.symbol in open_positions:
                    continue
                if cand.industry != "Unknown" and ind_counts.get(cand.industry, 0) >= cfg.max_per_industry:
                    continue

                bar = day_map.get(cand.symbol)
                if bar is None or bar.get("is_split_anomaly"):
                    continue

                raw_open = float(bar["open"])
                if raw_open > cand.signal_close * (1.0 + cfg.max_open_chase_pct):
                    skipped_chase += 1
                    continue
                if (
                    raw_open < cand.trigger_level
                    or raw_open < cand.signal_close * (1.0 - cfg.max_open_gap_down_pct)
                ):
                    skipped_gap_down += 1
                    continue

                entry_px = raw_open * (1.0 + cfg.slippage_pct_per_side)
                one_r = compute_initial_stop(entry_px, cand, cfg)
                if one_r is None or one_r <= 0:
                    skipped_sl_wide += 1
                    continue

                sl_px = entry_px - one_r
                if raw_open <= sl_px:
                    skipped_sl_wide += 1
                    continue

                risk_budget = prev_eod_equity * cfg.risk_per_trade_pct
                max_notional = prev_eod_equity * cfg.max_slot_weight_pct
                cash_usable = max(0.0, cash * 0.992)
                qty = int(min(risk_budget / one_r, max_notional / entry_px, cash_usable / entry_px))
                while qty > 0 and (entry_px * qty + calc_delivery_buy_charges(entry_px * qty)) > cash:
                    qty -= 1
                if qty <= 0:
                    skipped_cash += 1
                    continue

                buy_val = entry_px * qty
                buy_chg = calc_delivery_buy_charges(buy_val)
                cash -= (buy_val + buy_chg)

                open_positions[cand.symbol] = OpenSwingPos(
                    symbol=cand.symbol,
                    industry=cand.industry,
                    entry_date=dt,
                    entry_price=entry_px,
                    entry_equity=prev_eod_equity,
                    qty=qty,
                    buy_charges=buy_chg,
                    init_sl_price=sl_px,
                    sl_price=sl_px,
                    one_r_price=one_r,
                    highest_close=entry_px,
                    highest_high=entry_px,
                    lowest_low=entry_px,
                    last_close=entry_px,
                    rs63_at_entry=cand.rs63,
                )
                if cand.industry != "Unknown":
                    ind_counts[cand.industry] = ind_counts.get(cand.industry, 0) + 1
            pending_entries = []

        # STEP B: INTRABAR SL & EOD TRAIL UPDATE ON DAY T
        for sym in list(open_positions.keys()):
            pos = open_positions[sym]
            bar = day_map.get(sym)
            if bar is None:
                continue

            hi, lo, cl = float(bar["high"]), float(bar["low"]), float(bar["close"])
            if lo <= pos.sl_price:
                reason = "TRAIL_STOP" if pos.sl_price > pos.init_sl_price else "STOP_LOSS"
                close_pos(pos, dt, pos.sl_price, reason)
                del open_positions[sym]
                continue

            pos.highest_close = max(pos.highest_close, cl)
            pos.highest_high = max(pos.highest_high, hi)
            pos.lowest_low = min(pos.lowest_low, lo)
            pos.last_close = cl

            if cfg.exit_mode == "CHANDELIER" and pd.notna(bar.get("atr14")):
                new_trail = pos.highest_close - cfg.chandelier_atr_mult * float(bar["atr14"])
                if new_trail > pos.sl_price:
                    pos.sl_price = new_trail
            elif cfg.exit_mode == "EMA20_CLOSE" and pd.notna(bar.get("ema20")):
                if cl < float(bar["ema20"]):
                    pos.pending_exit_reason = "TRAIL_EMA20"

        # Mark-to-market daily equity & invested exposure tracking
        mtm_val = sum(pos.qty * pos.last_close for pos in open_positions.values())
        prev_eod_equity = cash + unsettled_cash + mtm_val
        equity_points.append((dt, prev_eod_equity))
        daily_exposures.append((mtm_val / prev_eod_equity * 100.0) if prev_eod_equity > 0 else 0.0)
        daily_open_counts.append(len(open_positions))

        # STEP C: EOD SIGNAL SCAN ON DAY T CLOSE FOR DAY T+1 OPEN
        regime_ok = True
        if cfg.use_regime_filter and dt in dataset.bench_series.index:
            brow = dataset.bench_series.loc[dt]
            if pd.notna(brow["close"]) and pd.notna(brow["sma200"]):
                regime_ok = float(brow["close"]) > float(brow["sma200"])
        if regime_ok and cfg.min_breadth_50dma > 0:
            regime_ok = dataset.breadth_50dma.get(dt, 0.50) >= cfg.min_breadth_50dma

        if regime_ok:
            pending_entries = scan_eod_candidates(day_map, industry_map, dt, cfg)

    # Close remaining open positions at final session close and reconcile final equity point
    final_dt = eval_dates[-1]
    if open_positions:
        for sym in list(open_positions.keys()):
            pos = open_positions[sym]
            close_pos(pos, final_dt, pos.last_close, "END_OF_TEST")
            del open_positions[sym]
        equity_points[-1] = (final_dt, cash + unsettled_cash)

    eq_series = pd.Series([v for _, v in equity_points], index=[d for d, _ in equity_points], dtype=float)
    guards: Dict[str, object] = {
        "chase": skipped_chase,
        "gap_down": skipped_gap_down,
        "sl_wide": skipped_sl_wide,
        "cash": skipped_cash,
        "split_exits": split_guard_exits,
        "avg_exposure_pct": round(float(np.mean(daily_exposures)) if daily_exposures else 0.0, 1),
        "avg_open_slots": round(float(np.mean(daily_open_counts)) if daily_open_counts else 0.0, 2),
    }
    return trades, eq_series, guards


# =============================================================================
# 7. METRICS, BENCHMARKS & MULTI-YEAR DIAGNOSTIC AUDIT REPORT
# =============================================================================

def equity_stats(eq: pd.Series) -> Dict[str, float]:
    if eq.empty or len(eq) < 2:
        return {"tot_pct": 0.0, "cagr_pct": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0}

    start_val, end_val = float(eq.iloc[0]), float(eq.iloc[-1])
    tot_ret = (end_val / start_val) - 1.0 if start_val > 0 else 0.0
    d0 = datetime.strptime(str(eq.index[0]), "%Y-%m-%d").date()
    d1 = datetime.strptime(str(eq.index[-1]), "%Y-%m-%d").date()
    years = max((d1 - d0).days / 365.25, 0.1)
    cagr = ((end_val / start_val) ** (1.0 / years) - 1.0) if (start_val > 0 and end_val > 0) else -1.0

    dd = (eq / eq.cummax() - 1.0).min()
    daily_ret = eq.pct_change().dropna()
    sharpe = (
        (daily_ret.mean() / daily_ret.std()) * math.sqrt(252.0)
        if len(daily_ret) > 10 and daily_ret.std() > 0
        else 0.0
    )
    calmar = (cagr / abs(dd)) if dd < 0 else 0.0
    return {
        "tot_pct": round(tot_ret * 100.0, 1),
        "cagr_pct": round(cagr * 100.0, 1),
        "max_dd_pct": round(float(dd) * 100.0, 1),
        "sharpe": round(float(sharpe), 2),
        "calmar": round(float(calmar), 2),
    }


def split_three_periods_return(eq: pd.Series) -> Tuple[float, float, float]:
    n = len(eq)
    if n < 6:
        return 0.0, 0.0, 0.0
    t1, t2 = n // 3, (2 * n) // 3
    p1 = (float(eq.iloc[t1 - 1]) / float(eq.iloc[0]) - 1.0) * 100.0
    p2 = (float(eq.iloc[t2 - 1]) / float(eq.iloc[t1 - 1]) - 1.0) * 100.0
    p3 = (float(eq.iloc[-1]) / float(eq.iloc[t2 - 1]) - 1.0) * 100.0
    return round(p1, 1), round(p2, 1), round(p3, 1)


def _calc_pf(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    wins = df.loc[df["net_pnl"] > 0, "net_pnl"].sum()
    losses = abs(df.loc[df["net_pnl"] <= 0, "net_pnl"].sum())
    if losses == 0:
        return 99.9 if wins > 0 else 0.0
    return round(float(wins / losses), 2)


def summarize_swing_run(
    name: str,
    trades: List[SwingTrade],
    eq: pd.Series,
    avg_exposure_pct: float = 100.0,
) -> dict:
    es = equity_stats(eq)
    y1, y2, y3 = split_three_periods_return(eq)

    if not trades:
        return {
            "Strategy": name, "N": 0, "WR%": 0.0, "NetPF": 0.0, "RealPF": 0.0,
            "ExpR": 0.0, "Exp%": avg_exposure_pct, "HoldD": 0.0,
            "CAGR%": es["cagr_pct"], "MaxDD%": es["max_dd_pct"],
            "Sharpe": es["sharpe"], "Y1%": y1, "Y2%": y2, "Y3%": y3,
        }

    df = pd.DataFrame([asdict(t) for t in trades])
    closed = df[df["exit_reason"] != "END_OF_TEST"]
    return {
        "Strategy": name,
        "N": len(df),
        "WR%": round(float((df["net_pnl"] > 0).mean() * 100.0), 1),
        "NetPF": _calc_pf(df),
        "RealPF": _calc_pf(closed),
        "ExpR": round(float(df["net_r"].mean()), 3),
        "Exp%": avg_exposure_pct,
        "HoldD": round(float(df["hold_days"].mean()), 1),
        "CAGR%": es["cagr_pct"],
        "MaxDD%": es["max_dd_pct"],
        "Sharpe": es["sharpe"],
        "Y1%": y1,
        "Y2%": y2,
        "Y3%": y3,
    }


def print_detailed_report(
    cfg: SwingConfig,
    trades: List[SwingTrade],
    eq: pd.Series,
    guards: Dict[str, object],
    out_dir: Path,
) -> None:
    if not trades:
        print(f"\n[{cfg.name}] 0 trades generated.")
        return

    df = pd.DataFrame([asdict(t) for t in trades])
    csv_path = out_dir / f"swing_trades_{cfg.name.lower()}.csv"
    df.to_csv(csv_path, index=False)

    es = equity_stats(eq)
    ledger_pnl = float(df["net_pnl"].sum())
    eq_pnl = float(eq.iloc[-1] - cfg.starting_capital)
    reconcile_diff = abs(eq_pnl - ledger_pnl)

    closed = df[df["exit_reason"] != "END_OF_TEST"]
    eot = df[df["exit_reason"] == "END_OF_TEST"]
    closed_pnl = float(closed["net_pnl"].sum())
    eot_pnl = float(eot["net_pnl"].sum())
    closed_pf = _calc_pf(closed)
    closed_exp_r = float(closed["net_r"].mean()) if not closed.empty else 0.0

    wins = df[df["net_pnl"] > 0]
    losses = df[df["net_pnl"] <= 0]

    print(f"\n--- Detailed Audit: {cfg.name} ({eq.index[0]} -> {eq.index[-1]}) ---")
    print(
        f"Capital Rs {cfg.starting_capital:,.0f} -> Rs {eq.iloc[-1]:,.0f} "
        f"(Tot {es['tot_pct']:+.1f}% | CAGR {es['cagr_pct']:+.1f}% | MaxDD {es['max_dd_pct']:.1f}% | "
        f"Sharpe {es['sharpe']:.2f} | Calmar {es['calmar']:.2f} | ReconDiff Rs {reconcile_diff:.2f})"
    )
    print(
        f"Trades: {len(df)} | WR: {(df['net_pnl']>0).mean()*100:.1f}% | "
        f"Avg SL: {df['sl_width_pct'].mean():.2f}% | EffRisk: {df['eff_risk_pct'].mean():.2f}%eq | "
        f"Exposure: {guards['avg_exposure_pct']:.1f}% ({guards['avg_open_slots']:.2f}/{cfg.max_positions} slots) | "
        f"Charges: Rs {df['charges_inr'].sum():,.0f} (Rs {df['charges_inr'].mean():.1f}/tr)"
    )
    print(
        f"Realized vs EOT -> Closed ({len(closed)}): Rs {closed_pnl:+,.0f} "
        f"(PF {closed_pf:.2f}, Exp {closed_exp_r:+.3f}R) | Open EOT ({len(eot)}): Rs {eot_pnl:+,.0f}"
    )

    if not wins.empty and not losses.empty:
        win_mfe = float(wins["mfe_r"].median())
        win_net = float(wins["net_r"].median())
        win_giveback = float((wins["mfe_r"] - wins["net_r"]).median())
        loss_hit_1r = float((losses["mfe_r"] >= 1.0).mean() * 100.0)
        loss_hit_15r = float((losses["mfe_r"] >= 1.5).mean() * 100.0)
        print(
            f"MFE Giveback    -> Winners ({len(wins)}): Med MFE {win_mfe:.2f}R -> Net {win_net:.2f}R "
            f"(Giveback {win_giveback:.2f}R) | Losers ({len(losses)}): {loss_hit_1r:.0f}% hit >=1R, "
            f"{loss_hit_15r:.0f}% hit >=1.5R"
        )

    print(
        f"Guards Skipped  -> Chase: {guards['chase']} | GapDown/Broken: {guards['gap_down']} | "
        f"Wide-SL: {guards['sl_wide']} | Cash/T+1: {guards['cash']}"
    )
    split_exits = guards.get("split_exits") or []
    if split_exits:
        formatted = ", ".join(f"{s}@{d}({g:+.1f}%)" for s, d, g in split_exits)
        print(f"SPLIT_GUARD Exits ({len(split_exits)}): {formatted}")
    print(df.groupby("exit_reason")[["net_pnl", "net_r", "hold_days"]].agg(["count", "sum", "mean"]).to_string())


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Causal 3-Year Nifty 200 Daily Swing Validator")
    parser.add_argument("--baseline-csv", type=str, default="data/nifty200_baseline.csv")
    parser.add_argument("--eval-years", type=int, default=3, help="Evaluation horizon in years")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Starting CNC capital in INR")
    parser.add_argument("--max-positions", type=int, default=5, help="Max concurrent open CNC positions")
    parser.add_argument("--cache-dir", type=str, default="data_cache/nifty200_1d")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--offline-cache", action="store_true", help="Skip SmartAPI calls and use cached CSVs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stocks, bench_rec = load_universe_from_baseline(Path(args.baseline_csv))
    industry_map = {u["symbol"]: u["industry"] for u in stocks}
    fetch_items = list(stocks) + ([bench_rec] if bench_rec else [])
    bench_sym = bench_rec["symbol"] if bench_rec else None

    print(
        f"Loaded {len(stocks)} Nifty 200 equities"
        f"{' + ' + bench_sym + ' benchmark' if bench_sym else ''} from {args.baseline_csv}."
    )
    raw_data = load_or_fetch_daily_universe(
        items=fetch_items,
        cache_dir=Path(args.cache_dir),
        eval_years=args.eval_years,
        offline_cache=args.offline_cache,
    )

    print(f"Precomputing daily indicators across {len(raw_data)} symbols...")
    dataset = precompute_swing_dataset(raw_data, bench_symbol=bench_sym)
    eval_dates = get_eval_dates(dataset, eval_years=args.eval_years)
    print(f"Evaluation window: {eval_dates[0]} -> {eval_dates[-1]} ({len(eval_dates)} trading days)")

    base = SwingConfig(
        starting_capital=args.capital,
        max_positions=args.max_positions,
        max_slot_weight_pct=round(1.0 / max(args.max_positions, 1), 4),
    )

    configs: List[SwingConfig] = [
        replace(base, name="01_DONCHIAN_20", strategy="DONCHIAN_20", exit_mode="CHANDELIER"),
        replace(base, name="02_EMA20_PULLBACK", strategy="EMA20_PULLBACK", exit_mode="EMA20_CLOSE"),
        replace(base, name="03_VCP_TIGHT_BO", strategy="VCP_TIGHT_BO", exit_mode="CHANDELIER"),
        replace(base, name="04_DONCHIAN_NO_REGIME", strategy="DONCHIAN_20", exit_mode="CHANDELIER", use_regime_filter=False),
        replace(base, name="05_PULLBACK_CHANDEL", strategy="EMA20_PULLBACK", exit_mode="CHANDELIER"),
    ]

    summary_rows: List[dict] = []
    total_split_guard_exits = 0
    for cfg in configs:
        trades, eq, guards = simulate_swing_portfolio(dataset, industry_map, cfg, eval_years=args.eval_years)
        total_split_guard_exits += len(guards.get("split_exits") or [])
        summary_rows.append(
            summarize_swing_run(cfg.name, trades, eq, avg_exposure_pct=float(guards["avg_exposure_pct"]))
        )
        print_detailed_report(cfg, trades, eq, guards, out_dir)

    if bench_sym and not dataset.bench_series.empty:
        b_eq = dataset.bench_series["close"].reindex(eval_dates).ffill().dropna()
        if len(b_eq) >= 2:
            b_eq = b_eq / float(b_eq.iloc[0]) * args.capital
            summary_rows.append(summarize_swing_run(f"BENCH_{bench_sym}", [], b_eq, avg_exposure_pct=100.0))

    ew_ann_eq = build_annual_rebal_ew_benchmark(
        dataset.adj_price_panel, eval_dates, starting_capital=args.capital, rebal_every_days=252
    )
    if len(ew_ann_eq) >= 2:
        summary_rows.append(summarize_swing_run("BENCH_EW_ANNUAL", [], ew_ann_eq, avg_exposure_pct=100.0))

    sum_df = pd.DataFrame(summary_rows)
    sum_csv = out_dir / "swing_summary_3y.csv"
    sum_df.to_csv(sum_csv, index=False)

    print("\n================ 3-YEAR NIFTY 200 SWING VALIDATOR SUMMARY ================")
    if dataset.split_anomalies:
        preview = ", ".join(f"{s}@{d}({g:+.1f}%)" for s, d, g in dataset.split_anomalies[:10])
        more = f" (+{len(dataset.split_anomalies) - 10} more)" if len(dataset.split_anomalies) > 10 else ""
        print(f"Data Hygiene : {len(dataset.split_anomalies)} >30% gap(s) masked ({preview}{more}) | SPLIT_GUARD exits: {total_split_guard_exits}")
    else:
        print(f"Data Hygiene : 0 >30% overnight gaps detected across {len(raw_data)} symbols | SPLIT_GUARD exits: 0")
    print("NOTE: Compare against BENCH_EW_ANNUAL (causal annual rebalance) to control for survivorship.")
    print(sum_df.to_string(index=False))
    print(f"\nSaved summary: {sum_csv}")
    print("==========================================================================\n")


if __name__ == "__main__":
    main()
