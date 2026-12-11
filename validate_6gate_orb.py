"""
validate_6gate_orb.py
Causal Nifty 200 Backtester wired 1:1 to Scan_nifty200_morning.py + the 6-Gate 5m ORB Engine.

Guarantees:
  1. Full Nifty 200 universe (symbol, token, industry) read from data/nifty200_baseline.csv.
  2. IST-anchored incremental SmartAPI cache: excludes unfinished sessions (<15:45 IST)
     and only advances cache_meta.json when every chunk succeeds cleanly.
  3. Chart parity: continuous Wilder ATR 14, EMA 20, and Volume SMA 20; daily-resetting HLC3 VWAP;
     14-day trailing MEDIAN 15m volume for TOD-RVOL; corporate-action ADR masking.
  4. Execution realism: next-bar Open + 0.05% slippage, 0.30% chase & PDH/PDL open guards,
     60% close-strength wick filter, gap-through SL fills, next-bar Open trailing exits,
     conservative SL-first tie-breaking, hard 15:10 IST exit, 2026 Angel One charges.
  5. Diagnostic mode (`--diagnose`): baseline trade slicing (time/rank/ADR/RVOL/MFE-MAE)
     plus a controlled single-variable ablation matrix with First-Half / Second-Half OOS split.
"""

from __future__ import annotations

import argparse
import json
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
# 1. LOCKED CONFIGURATION (1:1 PARITY WITH Scan_nifty200_morning.py)
# =============================================================================

@dataclass(frozen=True)
class StrategyConfig:
    # Session timing (Angel One 5m timestamps mark bar START in IST)
    orb_bars: Tuple[str, ...] = ("09:15", "09:20", "09:25")
    first_signal_bar: str = "09:30"   # closes 09:35 -> enters on 09:35 Open
    last_signal_bar: str = "11:25"    # closes 11:30 -> enters on 11:30 Open
    hard_exit_time: str = "15:10"

    # Exact Scan_nifty200_morning.py 09:30 Screener Thresholds
    min_price: float = 150.0
    min_adr_pct: float = 2.5          # percentage points (2.5 == 2.5%)
    min_tod_rvol: float = 1.5         # vs trailing 14-day median 15m volume
    min_abs_chg_pct: float = 1.0
    max_abs_chg_pct: float = 4.0
    min_turnover_inr: float = 50_000_000.0  # Rs 5 Cr
    require_atp_alignment: bool = True
    max_move_adr_ratio: float = 1.00
    max_orb_adr_ratio: float = 0.85
    confluence_pct: float = 0.40
    min_level_room_pct: float = 1.70
    max_per_industry: int = 1
    top_n_watchlist: int = 5
    adr_lookback_days: int = 14
    max_corp_action_gap_pct: float = 20.0  # mask & skip unadjusted split/bonus jumps

    # 6-Gate Signal & Risk Rules
    max_trades_per_day: int = 2
    max_adr_consumed: float = 1.00
    min_close_strength: float = 0.60   # close in top 40% (long) / bottom 40% (short) of bar
    max_open_chase_pct: float = 0.0030 # skip if next bar opens >0.30% past signal close
    min_sl_floor_pct: float = 0.0082   # 0.82% minimum SL floor
    atr_period: int = 14
    vol_sma_period: int = 20
    target_r_multiple: float = 2.0

    # Structural levers for controlled `--diagnose` ablations (defaults = exact baseline)
    direction_filter: str = "BOTH"          # "BOTH", "LONG_ONLY", "SHORT_ONLY"
    require_prior_session_extreme: bool = True
    use_breadth_filter: bool = False        # causal 09:30 Nifty 200 breadth alignment
    breadth_long_min: float = 0.55
    breadth_short_max: float = 0.45
    sl_mode: str = "FLOOR_ATR"              # "FLOOR_ATR", "ADR_MULT", "ORB_OPP"
    sl_adr_mult: float = 0.35               # used only when sl_mode == "ADR_MULT"
    exit_mode: str = "FIXED_R"              # "FIXED_R", "TRAIL_VWAP", "TRAIL_EMA20"

    # Capital, Sizing & Friction
    starting_capital: float = 100_000.0
    risk_per_trade_inr: float = 1_000.0
    intraday_leverage: float = 5.0
    slippage_pct_per_side: float = 0.0005  # 0.05% per leg


# =============================================================================
# 2. DATA STRUCTURES
# =============================================================================

@dataclass
class GateSignal:
    symbol: str
    industry: str
    direction: str          # "LONG" or "SHORT"
    signal_bar_time: pd.Timestamp
    signal_close: float
    atr14: float
    ema20: float
    vol_ratio: float
    adr_consumed: float
    scanner_rank: int
    vwap: float
    pdh: float
    pdl: float
    orh: float
    orl: float
    prev_close: float
    adr_pct: float
    session_high_at_signal: float
    session_low_at_signal: float
    eff_room_pct: float


@dataclass
class TradeRecord:
    date: str
    symbol: str
    industry: str
    direction: str
    scanner_rank: int
    signal_bar: str
    entry_bar: str
    exit_bar: str
    entry_price: float
    sl_price: float
    target_price: float
    exit_price: float
    qty: int
    one_r_price: float
    sl_width_pct: float
    sl_binding_rule: str
    exit_reason: str
    gross_pnl: float
    charges_inr: float
    net_pnl: float
    gross_r: float
    net_r: float
    mfe_r: float
    mae_r: float
    adr_consumed_at_signal: float
    vol_ratio_at_signal: float


@dataclass
class OpenPosition:
    signal: GateSignal
    entry_bar: str
    entry_price: float
    sl_price: float
    target_price: float
    qty: int
    one_r_price: float
    sl_width_pct: float
    sl_binding_rule: str
    max_fav_price: float
    max_adv_price: float
    pending_trail_exit: Optional[str] = None


@dataclass
class PrecomputedDataset:
    prepared: Dict[str, pd.DataFrame]
    daily_snapshots: Dict[str, Dict[str, dict]]
    breadth_0930: Dict[str, float]
    sorted_dates: List[str]


# =============================================================================
# 3. ANGEL ONE 2026 NSE EQUITY INTRADAY CHARGE CALCULATOR
# =============================================================================

def calculate_angel_one_intraday_charges(
    entry_price: float,
    exit_price: float,
    qty: int,
    direction: str,
) -> float:
    """
    2026 Angel One NSE Equity Intraday fee schedule:
      - Brokerage: max(Rs 5, min(Rs 20, 0.1%)) per executed leg
      - STT: 0.025% on sell turnover only
      - NSE Txn: 0.0030699% | IPFT: 0.0000001% | SEBI: Rs 10/cr (total turnover)
      - Stamp Duty: 0.003% on buy turnover only
      - GST: 18% on (Brokerage + NSE Txn + IPFT + SEBI)
    """
    if direction == "LONG":
        buy_val = entry_price * qty
        sell_val = exit_price * qty
    else:
        sell_val = entry_price * qty
        buy_val = exit_price * qty

    turnover = buy_val + sell_val
    brokerage = max(5.0, min(20.0, 0.001 * buy_val)) + max(5.0, min(20.0, 0.001 * sell_val))
    stt = 0.00025 * sell_val
    exchange_txn = 0.000030699 * turnover
    ipft = 0.000000001 * turnover
    sebi_fee = (10.0 / 1e7) * turnover
    stamp_duty = 0.00003 * buy_val
    gst = 0.18 * (brokerage + exchange_txn + ipft + sebi_fee)
    return round(brokerage + stt + exchange_txn + ipft + sebi_fee + stamp_duty + gst, 2)


# =============================================================================
# 4. UNIVERSE LOADER & IST-ANCHORED SAFE SMARTAPI CACHE
# =============================================================================

def last_closed_session_date_ist(now_ist: Optional[datetime] = None) -> date:
    """
    Returns the most recent fully closed weekday in IST (after 15:45 IST buffer).
    Prevents partial-day candle caching on UTC runners or mid-session runs.
    """
    now = now_ist or datetime.now(IST)
    target = now.date()
    if target.weekday() < 5 and (now.hour, now.minute) < (15, 45):
        target -= timedelta(days=1)
    while target.weekday() >= 5:
        target -= timedelta(days=1)
    return target


def load_universe_from_baseline(baseline_csv: Path) -> List[Dict[str, str]]:
    if not baseline_csv.exists():
        raise FileNotFoundError(
            f"{baseline_csv} not found. Run your Build Baseline workflow first or pass --baseline-csv."
        )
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

    stock_df = df[~is_bench].copy()
    records: List[Dict[str, str]] = []
    seen_tokens = set()
    for row in stock_df.to_dict("records"):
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
    return records


def response_ok(resp: dict | None) -> bool:
    return bool(resp and (resp.get("status") or resp.get("success")))


def login_smartapi() -> SmartConnect:
    if SmartConnect is None or pyotp is None:
        raise RuntimeError(
            "Install smartapi-python, pyotp, logzero, and websocket-client, or run with --offline-cache."
        )

    api_key = os.environ["ANGEL_API_KEY"].strip()
    client_id = os.environ["ANGEL_CLIENT_ID"].strip()
    mpin = (os.environ.get("ANGEL_MPIN") or os.environ.get("ANGEL_PIN") or "").strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].replace(" ", "").strip()
    if not mpin:
        raise RuntimeError("Missing ANGEL_MPIN environment variable.")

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


def fetch_5m_range_smartapi(
    smart: SmartConnect,
    symbol: str,
    token: str,
    start_d: date,
    end_d: date,
    chunk_days: int = 90,
    min_delay_sec: float = 1.25,
) -> Tuple[pd.DataFrame, SmartConnect, bool]:
    """
    Fetches FIVE_MINUTE candles in <=90-day chunks (SmartAPI cap is 100 days/call).
    Returns (df, smart_client, all_chunks_ok).
    """
    all_rows: List[list] = []
    cursor = start_d
    all_chunks_ok = True

    while cursor <= end_d:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_d)
        params = {
            "exchange": "NSE",
            "symboltoken": token,
            "interval": "FIVE_MINUTE",
            "fromdate": f"{cursor.strftime('%Y-%m-%d')} 09:15",
            "todate": f"{chunk_end.strftime('%Y-%m-%d')} 15:30",
        }

        chunk_ok = False
        backoff = 4.0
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
                if "AB1021" in msg or "access rate" in msg.lower():
                    print(f"  [RateLimit] {symbol} {cursor}..{chunk_end} attempt {attempt}: sleep {backoff:.0f}s")
                    time.sleep(backoff)
                    backoff *= 2.0
                    continue
                if "AG8001" in msg or "AB1010" in msg or "invalid token" in msg.lower():
                    print(f"  [Re-login] {symbol} session expired; re-authenticating...")
                    smart = login_smartapi()
                    continue
                print(f"  [API-Err] {symbol} {cursor}..{chunk_end} attempt {attempt}: {msg[:140]}")
                time.sleep(backoff)
                backoff = min(backoff * 1.5, 20.0)
            except Exception as exc:
                err_str = str(exc)
                if "AB1021" in err_str or "access rate" in err_str.lower():
                    print(f"  [RateLimit] {symbol} {cursor}..{chunk_end} attempt {attempt}: sleep {backoff:.0f}s")
                    time.sleep(backoff)
                    backoff *= 2.0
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
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"]), smart, all_chunks_ok

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df = df[df["timestamp"].dt.date <= end_d].reset_index(drop=True)
    return df, smart, all_chunks_ok


def load_or_fetch_universe_data(
    universe: List[Dict[str, str]],
    cache_dir: Path,
    lookback_calendar_days: int,
    offline_cache: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    IST-anchored incremental CSV cache:
      - Anchors end_date to last fully closed IST trading session (never caches live partial day).
      - Only updates cache_meta.json when all chunks for a symbol succeed cleanly.
      - Flushes metadata periodically and inside `finally` so partial runs resume seamlessly.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "cache_meta.json"
    meta: Dict[str, Dict[str, str]] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    end_d = last_closed_session_date_ist()
    start_d = end_d - timedelta(days=lookback_calendar_days + 40)
    req_from_str = start_d.strftime("%Y-%m-%d")
    req_to_str = end_d.strftime("%Y-%m-%d")
    print(f"IST closed-session window: {req_from_str} -> {req_to_str} (offline_cache={offline_cache})")

    smart: Optional[SmartConnect] = None
    data_map: Dict[str, pd.DataFrame] = {}
    updated_meta_count = 0
    failed_symbols: List[str] = []

    try:
        for idx, item in enumerate(universe, start=1):
            sym, tok = item["symbol"], item["token"]
            safe_sym = sym.replace("/", "_").replace("&", "_")
            csv_path = cache_dir / f"{safe_sym}_{tok}_5m.csv"

            existing_df = (
                pd.read_csv(csv_path, parse_dates=["timestamp"]) if csv_path.exists() else pd.DataFrame()
            )
            if not existing_df.empty:
                existing_df = existing_df[existing_df["timestamp"].dt.date <= end_d].reset_index(drop=True)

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
                    print(f"SmartAPI authenticated. Syncing missing 5m history for {len(universe)} symbols...")

                pieces = [existing_df] if not existing_df.empty else []
                symbol_all_ok = True

                for r_start, r_end in ranges_to_fetch:
                    if r_start > r_end:
                        continue
                    new_df, smart, ok = fetch_5m_range_smartapi(smart, sym, tok, r_start, r_end)
                    if not new_df.empty:
                        pieces.append(new_df)
                    if not ok:
                        symbol_all_ok = False

                if pieces:
                    merged = (
                        pd.concat(pieces, ignore_index=True)
                        .drop_duplicates(subset=["timestamp"])
                        .sort_values("timestamp")
                        .reset_index(drop=True)
                    )
                    merged = merged[merged["timestamp"].dt.date <= end_d].reset_index(drop=True)
                    merged.to_csv(csv_path, index=False)
                    existing_df = merged

                if symbol_all_ok:
                    new_from = min(req_from_str, cached_from) if cached_from else req_from_str
                    new_to = max(req_to_str, cached_to) if cached_to else req_to_str
                    meta[tok] = {"symbol": sym, "fetched_from": new_from, "fetched_to": new_to}
                    updated_meta_count += 1
                    if updated_meta_count % 25 == 0:
                        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
                        print(f"  Synced {idx}/{len(universe)} symbols ({updated_meta_count} verified updates)...")
                else:
                    failed_symbols.append(sym)

            if not existing_df.empty:
                data_map[sym] = existing_df
    finally:
        if updated_meta_count > 0:
            meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
            print(f"Cache metadata saved ({updated_meta_count} symbols verified up to {req_to_str}).")
        if failed_symbols:
            print(
                f"WARNING: {len(failed_symbols)} symbols had incomplete SmartAPI chunks "
                f"(will retry on next run): {', '.join(failed_symbols[:10])}"
            )

    return data_map


# =============================================================================
# 5. TRADINGVIEW / ANGEL ONE PARITY INDICATOR ENGINE
# =============================================================================

def wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Exact Wilder RMA ATR matching TradingView `ta.atr(14)`."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    atr = pd.Series(np.nan, index=tr.index, dtype=float)
    if len(tr) < period:
        return atr

    tr_vals = tr.to_numpy(dtype=float)
    atr_vals = np.full(len(tr_vals), np.nan, dtype=float)
    atr_vals[period - 1] = float(np.mean(tr_vals[:period]))
    alpha = 1.0 / period
    for i in range(period, len(tr_vals)):
        atr_vals[i] = alpha * tr_vals[i] + (1.0 - alpha) * atr_vals[i - 1]
    return pd.Series(atr_vals, index=tr.index, dtype=float)


def prepare_symbol_frame(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """Computes chart-parity indicators & strictly causal daily reference levels."""
    frame = df.copy().sort_values("timestamp").reset_index(drop=True)
    hhmm = frame["timestamp"].dt.strftime("%H:%M")
    frame = frame[(hhmm >= "09:15") & (hhmm <= "15:25")].reset_index(drop=True)
    if frame.empty:
        return frame

    frame["date"] = frame["timestamp"].dt.strftime("%Y-%m-%d")
    frame["hhmm"] = frame["timestamp"].dt.strftime("%H:%M")

    # Continuous cross-session indicators (matches Angel One / TradingView)
    frame["atr14"] = wilder_atr(frame["high"], frame["low"], frame["close"], cfg.atr_period)
    frame["vol_sma20"] = frame["volume"].rolling(cfg.vol_sma_period, min_periods=cfg.vol_sma_period).mean()
    frame["ema20"] = frame["close"].ewm(span=20, adjust=False).mean()

    # Daily-resetting intraday VWAP (HLC3)
    tp = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    tpv = tp * frame["volume"]
    cum_vol = frame.groupby("date")["volume"].cumsum()
    cum_tpv = tpv.groupby(frame["date"]).cumsum()
    frame["vwap"] = np.where(cum_vol > 0, cum_tpv / cum_vol, np.nan)

    # Causal running session extremes + prior bar close (for fresh-cross ORB checks)
    frame["session_high"] = frame.groupby("date")["high"].cummax()
    frame["session_low"] = frame.groupby("date")["low"].cummin()
    frame["prior_session_high"] = frame.groupby("date")["session_high"].shift(1)
    frame["prior_session_low"] = frame.groupby("date")["session_low"].shift(1)
    frame["prev_bar_close"] = frame.groupby("date")["close"].shift(1)

    # Daily OHLC from 5m bars (safe across both 15:15 and 15:30 CAS regimes)
    daily = frame.groupby("date").agg(
        day_open=("open", "first"),
        day_high=("high", "max"),
        day_low=("low", "min"),
        day_close=("close", "last"),
    )
    daily["prev_close"] = daily["day_close"].shift(1)
    daily["pdh"] = daily["day_high"].shift(1)
    daily["pdl"] = daily["day_low"].shift(1)
    daily["open_gap_abs_pct"] = (
        (daily["day_open"] - daily["prev_close"]).abs() / daily["prev_close"] * 100.0
    )

    # Mask corporate-action / split jump days before rolling ADR 14
    raw_day_range_pct = (daily["day_high"] - daily["day_low"]) / daily["prev_close"] * 100.0
    daily["day_range_pct"] = np.where(
        daily["open_gap_abs_pct"] > cfg.max_corp_action_gap_pct,
        np.nan,
        raw_day_range_pct,
    )
    min_adr_obs = max(10, cfg.adr_lookback_days - 2)
    daily["adr_pct"] = (
        daily["day_range_pct"]
        .rolling(cfg.adr_lookback_days, min_periods=min_adr_obs)
        .mean()
        .shift(1)
    )

    # Causal 15-minute ORB summary locked at 09:30:00 IST (09:15, 09:20, 09:25 bars)
    orb_slice = frame[frame["hhmm"].isin(cfg.orb_bars)]
    orb_daily = orb_slice.groupby("date").agg(
        orh=("high", "max"),
        orl=("low", "min"),
        orb_vol=("volume", "sum"),
        orb_close=("close", "last"),
        orb_vwap=("vwap", "last"),
        orb_bar_count=("close", "count"),
    )
    orb_daily["med_15m_vol"] = (
        orb_daily["orb_vol"]
        .rolling(cfg.adr_lookback_days, min_periods=min_adr_obs)
        .median()
        .shift(1)
    )
    orb_daily["tod_rvol_0930"] = np.where(
        orb_daily["med_15m_vol"] > 0, orb_daily["orb_vol"] / orb_daily["med_15m_vol"], np.nan
    )

    daily_ref = daily[["prev_close", "pdh", "pdl", "adr_pct", "open_gap_abs_pct"]].join(
        orb_daily[["orh", "orl", "orb_vol", "orb_close", "orb_vwap", "tod_rvol_0930", "orb_bar_count"]],
        how="left",
    )

    return frame.merge(daily_ref, left_on="date", right_index=True, how="left")


def precompute_dataset(
    raw_data: Dict[str, pd.DataFrame],
    cfg: StrategyConfig,
) -> PrecomputedDataset:
    """Prepares all symbols once so `--diagnose` can test 15+ variants in seconds."""
    prepared: Dict[str, pd.DataFrame] = {}
    daily_snapshots: Dict[str, Dict[str, dict]] = {}
    all_dates = set()

    snapshot_cols = [
        "orb_close", "orb_vwap", "prev_close", "adr_pct", "tod_rvol_0930",
        "orb_vol", "orh", "orl", "pdh", "pdl", "orb_bar_count", "open_gap_abs_pct",
    ]

    for sym, df in raw_data.items():
        p = prepare_symbol_frame(df, cfg)
        if p.empty:
            continue
        prepared[sym] = p
        first_rows = p.groupby("date", sort=False)[snapshot_cols].first()
        for dt_str, row in first_rows.iterrows():
            all_dates.add(dt_str)
            daily_snapshots.setdefault(dt_str, {})[sym] = row.to_dict()

    # Causal 09:30 IST Nifty 200 breadth (% of valid stocks trading above PrevClose at 09:30)
    breadth_0930: Dict[str, float] = {}
    for dt_str, day_map in daily_snapshots.items():
        valid = 0
        green = 0
        for row in day_map.values():
            oc, pc = row.get("orb_close"), row.get("prev_close")
            if pd.notna(oc) and pd.notna(pc) and pc > 0:
                valid += 1
                if oc > pc:
                    green += 1
        breadth_0930[dt_str] = (green / valid) if valid > 0 else 0.50

    return PrecomputedDataset(
        prepared=prepared,
        daily_snapshots=daily_snapshots,
        breadth_0930=breadth_0930,
        sorted_dates=sorted(all_dates),
    )


# =============================================================================
# 6. EXACT Scan_nifty200_morning.py SCREENER + PURE 6-GATE EVALUATOR
# =============================================================================

def effective_level_room_pct(cfg: StrategyConfig, adr_pct: float, orb_range_pct: float) -> float:
    """
    Scales required PDH/PDL runway with stop width * target R so wider-stop
    or higher-R ablations aren't unfairly trapped under nearby walls.
    Matches exact 1.70% on baseline (0.82% * 2.0 + 0.06% = 1.70%).
    """
    if cfg.exit_mode != "FIXED_R":
        return cfg.min_level_room_pct
    est_sl_pct = cfg.min_sl_floor_pct * 100.0
    if cfg.sl_mode == "ADR_MULT":
        est_sl_pct = max(est_sl_pct, adr_pct * cfg.sl_adr_mult)
    elif cfg.sl_mode == "ORB_OPP":
        est_sl_pct = max(est_sl_pct, orb_range_pct)
    return max(cfg.min_level_room_pct, round(est_sl_pct * cfg.target_r_multiple + 0.06, 2))


def check_level_runway(
    is_long: bool,
    high: float,
    low: float,
    pdh: float,
    pdl: float,
    cfg: StrategyConfig,
    min_room_pct: float,
) -> bool:
    """Exact copy of Scan_nifty200_morning.py PDH/PDL runway check."""
    if is_long:
        if pdh > high > 0:
            room_pct = (pdh - high) / high * 100.0
            return (room_pct <= cfg.confluence_pct) or (room_pct >= min_room_pct)
        return True

    if 0 < pdl < low:
        room_pct = (low - pdl) / low * 100.0
        return (room_pct <= cfg.confluence_pct) or (room_pct >= min_room_pct)
    return True


def build_causal_daily_watchlist(
    daily_snapshots: Dict[str, Dict[str, dict]],
    industry_map: Dict[str, str],
    trade_date: str,
    cfg: StrategyConfig,
    day_breadth: float = 0.50,
) -> Tuple[List[Tuple[str, str, str, int, float]], int]:
    """
    Runs Scan_nifty200_morning.py causally at 09:30 IST for `trade_date`.
    Returns (selected_top_n, total_clean_passed).
    """
    day_items = daily_snapshots.get(trade_date)
    if not day_items:
        return [], 0

    passed: List[dict] = []
    for sym, row in day_items.items():
        if row["orb_bar_count"] != len(cfg.orb_bars):
            continue
        if any(
            pd.isna(row[k])
            for k in (
                "orb_close", "orb_vwap", "prev_close", "adr_pct", "tod_rvol_0930",
                "orb_vol", "orh", "orl", "pdh", "pdl", "open_gap_abs_pct",
            )
        ):
            continue

        if row["open_gap_abs_pct"] > cfg.max_corp_action_gap_pct:
            continue

        ltp = float(row["orb_close"])
        atp = float(row["orb_vwap"])
        prev_close = float(row["prev_close"])
        adr_pct = float(row["adr_pct"])
        tod_rvol = float(row["tod_rvol_0930"])
        vol = float(row["orb_vol"])
        high = float(row["orh"])
        low = float(row["orl"])
        pdh = float(row["pdh"])
        pdl = float(row["pdl"])

        if ltp < cfg.min_price or prev_close <= 0 or adr_pct <= 0 or vol <= 0 or atp <= 0:
            continue

        chg_pct = (ltp - prev_close) / prev_close * 100.0
        turnover = atp * vol
        if not (
            turnover >= cfg.min_turnover_inr
            and adr_pct >= cfg.min_adr_pct
            and tod_rvol >= cfg.min_tod_rvol
            and cfg.min_abs_chg_pct <= abs(chg_pct) <= cfg.max_abs_chg_pct
        ):
            continue

        is_long = chg_pct > 0
        if cfg.direction_filter == "LONG_ONLY" and not is_long:
            continue
        if cfg.direction_filter == "SHORT_ONLY" and is_long:
            continue
        if cfg.use_breadth_filter:
            if is_long and day_breadth < cfg.breadth_long_min:
                continue
            if (not is_long) and day_breadth > cfg.breadth_short_max:
                continue

        if cfg.require_atp_alignment:
            atp_ok = (ltp >= atp) if is_long else (ltp <= atp)
            if not atp_ok:
                continue

        orb_range_pct = (high - low) / prev_close * 100.0 if high >= low else 0.0
        eff_room = effective_level_room_pct(cfg, adr_pct, orb_range_pct)
        if not check_level_runway(is_long, high, low, pdh, pdl, cfg, eff_room):
            continue

        move_adr = abs(chg_pct) / adr_pct
        range_adr = orb_range_pct / adr_pct
        if move_adr > cfg.max_move_adr_ratio or range_adr > cfg.max_orb_adr_ratio:
            continue

        passed.append({
            "symbol": sym,
            "industry": industry_map.get(sym, "Unknown"),
            "bias": "LONG" if is_long else "SHORT",
            "tod_rvol": tod_rvol,
        })

    passed.sort(key=lambda x: x["tod_rvol"], reverse=True)

    selected: List[Tuple[str, str, str, int, float]] = []
    ind_counts: Dict[str, int] = {}
    for cand in passed:
        ind = cand["industry"]
        if ind != "Unknown" and ind_counts.get(ind, 0) >= cfg.max_per_industry:
            continue
        selected.append((cand["symbol"], cand["industry"], cand["bias"], len(selected) + 1, cand["tod_rvol"]))
        if ind != "Unknown":
            ind_counts[ind] = ind_counts.get(ind, 0) + 1
        if len(selected) >= cfg.top_n_watchlist:
            break

    return selected, len(passed)


def evaluate_6_gates(
    bar: pd.Series,
    symbol: str,
    industry: str,
    bias: str,
    scanner_rank: int,
    cfg: StrategyConfig,
) -> Optional[GateSignal]:
    """
    Evaluates a single CLOSED 5m bar against all 6 locked gates.
    Pure function designed for 1:1 reuse in Step 2 (live Telegram alerts).
    """
    hhmm = bar["hhmm"]
    if not (cfg.first_signal_bar <= hhmm <= cfg.last_signal_bar):
        return None

    required = (
        bar["vwap"], bar["pdh"], bar["pdl"], bar["orh"], bar["orl"],
        bar["prev_close"], bar["adr_pct"], bar["atr14"], bar["ema20"], bar["vol_sma20"],
        bar["prior_session_high"], bar["prior_session_low"], bar["prev_bar_close"],
    )
    if any(pd.isna(v) for v in required) or bar["adr_pct"] <= 0 or bar["vol_sma20"] <= 0:
        return None

    # Gate 2: Session range <= 1.0x ADR
    prev_close = float(bar["prev_close"])
    adr_pct = float(bar["adr_pct"])
    sh = float(bar["session_high"])
    sl = float(bar["session_low"])
    adr_consumed = ((sh - sl) / prev_close * 100.0) / adr_pct
    if adr_consumed > cfg.max_adr_consumed:
        return None

    # Gate 5: Completed bar Volume > Volume 20
    vol_ratio = float(bar["volume"]) / float(bar["vol_sma20"])
    if vol_ratio <= 1.0:
        return None

    # Gates 3 & 4: Structure, confirmed breakout close, and wick rejection filter
    o, h, l, c = float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])
    bar_range = h - l
    if bar_range <= 0:
        return None

    vwap, pdh, pdl = float(bar["vwap"]), float(bar["pdh"]), float(bar["pdl"])
    orh, orl = float(bar["orh"]), float(bar["orl"])
    ema20 = float(bar["ema20"])
    prev_sh, prev_sl = float(bar["prior_session_high"]), float(bar["prior_session_low"])
    prev_bar_c = float(bar["prev_bar_close"])

    orb_range_pct = (orh - orl) / prev_close * 100.0 if orh >= orl else 0.0
    eff_room = effective_level_room_pct(cfg, adr_pct, orb_range_pct)

    if bias == "LONG":
        close_strength = (c - l) / bar_range
        pdh_ok = (c > pdh) or ((pdh - c) / c * 100.0 >= eff_room)
        # Either break prior session high OR (in 18_NO_PRIOR_SH) execute a fresh ORH cross
        breakout_ok = (c > prev_sh) if cfg.require_prior_session_extreme else (prev_bar_c <= orh)
        ema_ok = (c > ema20) if cfg.exit_mode == "TRAIL_EMA20" else True
        if not (c > o and close_strength >= cfg.min_close_strength and c > vwap and c > orh and breakout_ok and pdh_ok and ema_ok):
            return None
    elif bias == "SHORT":
        close_strength = (h - c) / bar_range
        pdl_ok = (c < pdl) or (pdl <= 0) or ((c - pdl) / c * 100.0 >= eff_room)
        breakout_ok = (c < prev_sl) if cfg.require_prior_session_extreme else (prev_bar_c >= orl)
        ema_ok = (c < ema20) if cfg.exit_mode == "TRAIL_EMA20" else True
        if not (c < o and close_strength >= cfg.min_close_strength and c < vwap and c < orl and breakout_ok and pdl_ok and ema_ok):
            return None
    else:
        return None

    return GateSignal(
        symbol=symbol,
        industry=industry,
        direction=bias,
        signal_bar_time=bar["timestamp"],
        signal_close=c,
        atr14=float(bar["atr14"]),
        ema20=ema20,
        vol_ratio=vol_ratio,
        adr_consumed=adr_consumed,
        scanner_rank=scanner_rank,
        vwap=vwap,
        pdh=pdh,
        pdl=pdl,
        orh=orh,
        orl=orl,
        prev_close=prev_close,
        adr_pct=adr_pct,
        session_high_at_signal=sh,
        session_low_at_signal=sl,
        eff_room_pct=eff_room,
    )


# =============================================================================
# 7. CAUSAL PORTFOLIO BACKTEST ENGINE
# =============================================================================

def compute_stop_distance(entry_px: float, sig: GateSignal, cfg: StrategyConfig) -> Tuple[float, str]:
    floor_dist = entry_px * cfg.min_sl_floor_pct
    atr_dist = sig.atr14

    if cfg.sl_mode == "ADR_MULT":
        adr_dist = entry_px * (sig.adr_pct / 100.0) * cfg.sl_adr_mult
        candidates = [
            (floor_dist, f"FLOOR_{cfg.min_sl_floor_pct * 100:.2f}%"),
            (atr_dist, "ATR_14"),
            (adr_dist, f"ADR_{cfg.sl_adr_mult:.2f}x"),
        ]
        return max(candidates, key=lambda x: x[0])

    if cfg.sl_mode == "ORB_OPP":
        orb_dist = (entry_px - sig.orl) if sig.direction == "LONG" else (sig.orh - entry_px)
        candidates = [
            (floor_dist, f"FLOOR_{cfg.min_sl_floor_pct * 100:.2f}%"),
            (atr_dist, "ATR_14"),
            (max(0.0, orb_dist), "ORB_OPP"),
        ]
        return max(candidates, key=lambda x: x[0])

    if floor_dist >= atr_dist:
        return floor_dist, f"FLOOR_{cfg.min_sl_floor_pct * 100:.2f}%"
    return atr_dist, "ATR_14"


def get_eval_dates(dataset: PrecomputedDataset, cfg: StrategyConfig, test_days: int) -> List[str]:
    warmup_cutoff = cfg.adr_lookback_days + 1
    if len(dataset.sorted_dates) <= warmup_cutoff:
        raise RuntimeError(
            f"Only {len(dataset.sorted_dates)} trading days loaded; need > {warmup_cutoff} for 14-day warmup."
        )
    warmed_dates = dataset.sorted_dates[warmup_cutoff:]
    if test_days <= 0 or len(warmed_dates) <= test_days:
        return warmed_dates
    return warmed_dates[-test_days:]


def simulate_portfolio(
    dataset: PrecomputedDataset,
    industry_map: Dict[str, str],
    cfg: StrategyConfig,
    test_days: int,
) -> Tuple[List[TradeRecord], Dict[str, float]]:
    eval_dates = get_eval_dates(dataset, cfg, test_days)
    target_label = f"TARGET_{cfg.target_r_multiple:g}R"

    trades: List[TradeRecord] = []
    days_with_candidates = 0
    total_selected_slots = 0
    total_clean_qualified = 0
    skipped_chase_count = 0
    skipped_sizing_count = 0

    for trade_date in eval_dates:
        day_breadth = dataset.breadth_0930.get(trade_date, 0.50)
        watchlist, clean_passed = build_causal_daily_watchlist(
            dataset.daily_snapshots, industry_map, trade_date, cfg, day_breadth=day_breadth
        )
        total_clean_qualified += clean_passed
        if not watchlist:
            continue

        days_with_candidates += 1
        total_selected_slots += len(watchlist)

        day_bars: Dict[str, Dict[str, pd.Series]] = {}
        day_times = set()
        watch_meta: Dict[str, Tuple[str, str, int]] = {}

        for sym, ind, bias, rank, _ in watchlist:
            sub = dataset.prepared[sym][dataset.prepared[sym]["date"] == trade_date]
            bar_dict = {row["hhmm"]: row for _, row in sub.iterrows()}
            day_bars[sym] = bar_dict
            day_times.update(bar_dict.keys())
            watch_meta[sym] = (ind, bias, rank)

        ordered_times = sorted(t for t in day_times if t >= cfg.first_signal_bar)
        open_positions: Dict[str, OpenPosition] = {}
        pending_signals: List[GateSignal] = []
        traded_symbols_today = set()
        daily_trades_count = 0

        def close_position(pos: OpenPosition, exit_bar: str, raw_exit: float, reason: str) -> None:
            if pos.signal.direction == "LONG":
                fill_exit = raw_exit * (1.0 - cfg.slippage_pct_per_side)
                gross_pnl = (fill_exit - pos.entry_price) * pos.qty
                fav_px = max(pos.max_fav_price, raw_exit)
                adv_px = min(pos.max_adv_price, raw_exit)
                mfe_r = (fav_px - pos.entry_price) / pos.one_r_price if pos.one_r_price > 0 else 0.0
                mae_r = (adv_px - pos.entry_price) / pos.one_r_price if pos.one_r_price > 0 else 0.0
            else:
                fill_exit = raw_exit * (1.0 + cfg.slippage_pct_per_side)
                gross_pnl = (pos.entry_price - fill_exit) * pos.qty
                fav_px = min(pos.max_fav_price, raw_exit)
                adv_px = max(pos.max_adv_price, raw_exit)
                mfe_r = (pos.entry_price - fav_px) / pos.one_r_price if pos.one_r_price > 0 else 0.0
                mae_r = (pos.entry_price - adv_px) / pos.one_r_price if pos.one_r_price > 0 else 0.0

            charges = calculate_angel_one_intraday_charges(
                pos.entry_price, fill_exit, pos.qty, pos.signal.direction
            )
            net_pnl = gross_pnl - charges
            denom_r = pos.one_r_price * pos.qty
            trades.append(
                TradeRecord(
                    date=trade_date,
                    symbol=pos.signal.symbol,
                    industry=pos.signal.industry,
                    direction=pos.signal.direction,
                    scanner_rank=pos.signal.scanner_rank,
                    signal_bar=pos.signal.signal_bar_time.strftime("%H:%M"),
                    entry_bar=pos.entry_bar,
                    exit_bar=exit_bar,
                    entry_price=round(pos.entry_price, 2),
                    sl_price=round(pos.sl_price, 2),
                    target_price=round(pos.target_price, 2),
                    exit_price=round(fill_exit, 2),
                    qty=pos.qty,
                    one_r_price=round(pos.one_r_price, 2),
                    sl_width_pct=round(pos.sl_width_pct * 100.0, 3),
                    sl_binding_rule=pos.sl_binding_rule,
                    exit_reason=reason,
                    gross_pnl=round(gross_pnl, 2),
                    charges_inr=charges,
                    net_pnl=round(net_pnl, 2),
                    gross_r=round(gross_pnl / denom_r, 3) if denom_r > 0 else 0.0,
                    net_r=round(net_pnl / denom_r, 3) if denom_r > 0 else 0.0,
                    mfe_r=round(max(0.0, mfe_r), 3),
                    mae_r=round(min(0.0, mae_r), 3),
                    adr_consumed_at_signal=round(pos.signal.adr_consumed, 3),
                    vol_ratio_at_signal=round(pos.signal.vol_ratio, 2),
                )
            )

        for hhmm in ordered_times:
            # Step A: Execute pending signals on THIS bar's Open (chase + PDH/PDL + ADR guards)
            if pending_signals:
                for sig in pending_signals:
                    if daily_trades_count >= cfg.max_trades_per_day:
                        break
                    if sig.symbol in traded_symbols_today or sig.symbol in open_positions:
                        continue
                    bar = day_bars[sig.symbol].get(hhmm)
                    if bar is None:
                        continue

                    raw_open = float(bar["open"])
                    open_sh = max(sig.session_high_at_signal, raw_open)
                    open_sl = min(sig.session_low_at_signal, raw_open)
                    adr_at_open = ((open_sh - open_sl) / sig.prev_close * 100.0) / sig.adr_pct
                    if adr_at_open > cfg.max_adr_consumed:
                        skipped_chase_count += 1
                        continue

                    if sig.direction == "LONG":
                        if raw_open > sig.signal_close * (1.0 + cfg.max_open_chase_pct):
                            skipped_chase_count += 1
                            continue
                        if raw_open <= sig.vwap or raw_open <= sig.orh:
                            skipped_chase_count += 1
                            continue
                        if cfg.exit_mode == "TRAIL_EMA20" and raw_open <= sig.ema20:
                            skipped_chase_count += 1
                            continue
                        if sig.signal_close > sig.pdh:
                            pdh_open_ok = raw_open > sig.pdh
                        else:
                            pdh_open_ok = (raw_open > sig.pdh) or (
                                (sig.pdh - raw_open) / raw_open * 100.0 >= sig.eff_room_pct
                            )
                        if not pdh_open_ok:
                            skipped_chase_count += 1
                            continue
                        entry_px = raw_open * (1.0 + cfg.slippage_pct_per_side)
                    else:
                        if raw_open < sig.signal_close * (1.0 - cfg.max_open_chase_pct):
                            skipped_chase_count += 1
                            continue
                        if raw_open >= sig.vwap or raw_open >= sig.orl:
                            skipped_chase_count += 1
                            continue
                        if cfg.exit_mode == "TRAIL_EMA20" and raw_open >= sig.ema20:
                            skipped_chase_count += 1
                            continue
                        if sig.pdl > 0:
                            if sig.signal_close < sig.pdl:
                                pdl_open_ok = raw_open < sig.pdl
                            else:
                                pdl_open_ok = (raw_open < sig.pdl) or (
                                    (raw_open - sig.pdl) / raw_open * 100.0 >= sig.eff_room_pct
                                )
                            if not pdl_open_ok:
                                skipped_chase_count += 1
                                continue
                        entry_px = raw_open * (1.0 - cfg.slippage_pct_per_side)

                    one_r, binding = compute_stop_distance(entry_px, sig, cfg)
                    if one_r <= 0:
                        continue

                    if sig.direction == "LONG":
                        sl_px = entry_px - one_r
                        tgt_px = entry_px + cfg.target_r_multiple * one_r
                    else:
                        sl_px = entry_px + one_r
                        tgt_px = entry_px - cfg.target_r_multiple * one_r

                    max_slot_notional = (cfg.starting_capital * cfg.intraday_leverage) / cfg.max_trades_per_day
                    qty = min(int(cfg.risk_per_trade_inr // one_r), int(max_slot_notional // entry_px))
                    if qty <= 0:
                        skipped_sizing_count += 1
                        continue

                    open_positions[sig.symbol] = OpenPosition(
                        signal=sig,
                        entry_bar=hhmm,
                        entry_price=entry_px,
                        sl_price=sl_px,
                        target_price=tgt_px,
                        qty=qty,
                        one_r_price=one_r,
                        sl_width_pct=one_r / entry_px,
                        sl_binding_rule=binding,
                        max_fav_price=entry_px,
                        max_adv_price=entry_px,
                    )
                    traded_symbols_today.add(sig.symbol)
                    daily_trades_count += 1
                pending_signals = []

            # Step B: Manage open positions (SL-first; next-bar Open fills for trailing exits)
            for sym in list(open_positions.keys()):
                pos = open_positions[sym]
                bar = day_bars[sym].get(hhmm)
                if bar is None:
                    continue

                bar_open = float(bar["open"])
                if hhmm >= cfg.hard_exit_time:
                    close_position(pos, hhmm, bar_open, "TIME_1510")
                    del open_positions[sym]
                    continue

                if pos.pending_trail_exit is not None:
                    close_position(pos, hhmm, bar_open, pos.pending_trail_exit)
                    del open_positions[sym]
                    continue

                hi, lo, cl = float(bar["high"]), float(bar["low"]), float(bar["close"])
                exited = False

                if pos.signal.direction == "LONG":
                    if hhmm != pos.entry_bar and bar_open <= pos.sl_price:
                        close_position(pos, hhmm, bar_open, "STOP_LOSS_GAP")
                        exited = True
                    elif cfg.exit_mode == "FIXED_R" and hhmm != pos.entry_bar and bar_open >= pos.target_price:
                        close_position(pos, hhmm, pos.target_price, target_label)
                        exited = True
                    elif lo <= pos.sl_price:
                        close_position(pos, hhmm, pos.sl_price, "STOP_LOSS")
                        exited = True
                    elif cfg.exit_mode == "FIXED_R" and hi >= pos.target_price:
                        close_position(pos, hhmm, pos.target_price, target_label)
                        exited = True

                    if exited:
                        del open_positions[sym]
                    else:
                        pos.max_fav_price = max(pos.max_fav_price, hi)
                        pos.max_adv_price = min(pos.max_adv_price, lo)
                        if cfg.exit_mode == "TRAIL_VWAP" and pd.notna(bar["vwap"]) and cl < float(bar["vwap"]):
                            pos.pending_trail_exit = "TRAIL_VWAP"
                        elif cfg.exit_mode == "TRAIL_EMA20" and pd.notna(bar["ema20"]) and cl < float(bar["ema20"]):
                            pos.pending_trail_exit = "TRAIL_EMA20"
                else:
                    if hhmm != pos.entry_bar and bar_open >= pos.sl_price:
                        close_position(pos, hhmm, bar_open, "STOP_LOSS_GAP")
                        exited = True
                    elif cfg.exit_mode == "FIXED_R" and hhmm != pos.entry_bar and bar_open <= pos.target_price:
                        close_position(pos, hhmm, pos.target_price, target_label)
                        exited = True
                    elif hi >= pos.sl_price:
                        close_position(pos, hhmm, pos.sl_price, "STOP_LOSS")
                        exited = True
                    elif cfg.exit_mode == "FIXED_R" and lo <= pos.target_price:
                        close_position(pos, hhmm, pos.target_price, target_label)
                        exited = True

                    if exited:
                        del open_positions[sym]
                    else:
                        pos.max_fav_price = min(pos.max_fav_price, lo)
                        pos.max_adv_price = max(pos.max_adv_price, hi)
                        if cfg.exit_mode == "TRAIL_VWAP" and pd.notna(bar["vwap"]) and cl > float(bar["vwap"]):
                            pos.pending_trail_exit = "TRAIL_VWAP"
                        elif cfg.exit_mode == "TRAIL_EMA20" and pd.notna(bar["ema20"]) and cl > float(bar["ema20"]):
                            pos.pending_trail_exit = "TRAIL_EMA20"

            # Step C: Queue ALL valid signals sorted by scanner_rank (slot cap enforced in Step A)
            if daily_trades_count < cfg.max_trades_per_day and cfg.first_signal_bar <= hhmm <= cfg.last_signal_bar:
                bar_signals: List[GateSignal] = []
                for sym, (ind, bias, rank) in watch_meta.items():
                    if sym in traded_symbols_today or sym in open_positions:
                        continue
                    bar = day_bars[sym].get(hhmm)
                    if bar is None:
                        continue
                    sig = evaluate_6_gates(bar, sym, ind, bias, rank, cfg)
                    if sig is not None:
                        bar_signals.append(sig)
                if bar_signals:
                    bar_signals.sort(key=lambda s: s.scanner_rank)
                    pending_signals = bar_signals

        for sym, pos in list(open_positions.items()):
            last_hhmm = max(day_bars[sym].keys())
            close_position(pos, last_hhmm, float(day_bars[sym][last_hhmm]["close"]), "TIME_EOD")

    diagnostics = {
        "eval_days": float(len(eval_dates)),
        "days_with_candidates": float(days_with_candidates),
        "avg_clean_per_day": total_clean_qualified / max(len(eval_dates), 1),
        "avg_selected_per_day": total_selected_slots / max(len(eval_dates), 1),
        "skipped_chase": float(skipped_chase_count),
        "skipped_sizing": float(skipped_sizing_count),
    }
    return trades, diagnostics


# =============================================================================
# 8. AUDIT REPORT, METRICS & `--diagnose` ENGINE (WITH H1/H2 OOS SPLIT)
# =============================================================================

def summarize_trades(trades: List[TradeRecord]) -> Dict[str, float]:
    if not trades:
        return {
            "n": 0, "long_n": 0, "short_n": 0, "wr_pct": 0.0,
            "gross_pf": 0.0, "net_pf": 0.0, "gross_r": 0.0, "net_r": 0.0,
            "exp_r": 0.0, "net_pnl": 0.0, "dd_r": 0.0, "max_streak": 0,
            "avg_sl_pct": 0.0, "avg_chg_inr": 0.0,
        }

    df = pd.DataFrame([asdict(t) for t in trades])
    n = len(df)
    wins = df[df["net_pnl"] > 0]
    losses = df[df["net_pnl"] <= 0]

    g_prof = df.loc[df["gross_pnl"] > 0, "gross_pnl"].sum()
    g_loss = abs(df.loc[df["gross_pnl"] <= 0, "gross_pnl"].sum())
    n_prof = wins["net_pnl"].sum()
    n_loss = abs(losses["net_pnl"].sum())

    cum_r = df["net_r"].cumsum()
    dd_r = float((cum_r - cum_r.cummax()).min())

    streak, max_streak = 0, 0
    for pnl in df["net_pnl"]:
        if pnl <= 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0

    return {
        "n": int(n),
        "long_n": int((df["direction"] == "LONG").sum()),
        "short_n": int((df["direction"] == "SHORT").sum()),
        "wr_pct": round((len(wins) / n) * 100.0, 1),
        "gross_pf": round(g_prof / g_loss, 2) if g_loss > 0 else 99.9,
        "net_pf": round(n_prof / n_loss, 2) if n_loss > 0 else 99.9,
        "gross_r": round(float(df["gross_r"].sum()), 2),
        "net_r": round(float(df["net_r"].sum()), 2),
        "exp_r": round(float(df["net_r"].mean()), 3),
        "net_pnl": round(float(df["net_pnl"].sum()), 2),
        "dd_r": round(dd_r, 2),
        "max_streak": int(max_streak),
        "avg_sl_pct": round(float(df["sl_width_pct"].mean()), 2),
        "avg_chg_inr": round(float(df["charges_inr"].mean()), 2),
    }


def print_audit_report(trades: List[TradeRecord], diag: Dict[str, float], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n================ 6-GATE NIFTY 200 BACKTEST AUDIT ================")
    print(
        f"Screener Days   : {int(diag['days_with_candidates'])}/{int(diag['eval_days'])} days had candidates "
        f"(Avg {diag['avg_clean_per_day']:.2f} qualified / {diag['avg_selected_per_day']:.2f} selected)"
    )
    print(
        f"Entry Guards    : Skipped {int(diag['skipped_chase'])} on open-chase/PDH/ADR | "
        f"{int(diag['skipped_sizing'])} on 0-qty sizing"
    )

    if not trades:
        print("Total Trades    : 0 (No trades triggered under strict 6-gate rules).")
        print("=================================================================\n")
        return

    df = pd.DataFrame([asdict(t) for t in trades])
    csv_path = out_dir / "trades_6gate_orb.csv"
    df.to_csv(csv_path, index=False)

    s = summarize_trades(trades)
    cum_inr = df["net_pnl"].cumsum()
    dd_inr = float((cum_inr - cum_inr.cummax()).min())
    wins = int((df["net_pnl"] > 0).sum())
    losses = len(df) - wins

    print(f"Period          : {df['date'].min()} -> {df['date'].max()} ({df['date'].nunique()} traded days)")
    print(f"Total Trades    : {s['n']}  (Long: {s['long_n']} | Short: {s['short_n']})")
    print(f"Win Rate (Net)  : {s['wr_pct']:.1f}%  ({wins}W / {losses}L)")
    print(f"Gross PnL / R   : Rs {df['gross_pnl'].sum():,.2f}  ({s['gross_r']:+.2f} R) | Gross PF: {s['gross_pf']:.2f}")
    print(f"Total Charges   : Rs {df['charges_inr'].sum():,.2f}  (Avg Rs {s['avg_chg_inr']:.2f}/trade)")
    print(f"Net PnL / R     : Rs {s['net_pnl']:,.2f}  ({s['net_r']:+.2f} R) | Net PF  : {s['net_pf']:.2f}")
    print(f"Expectancy      : {s['exp_r']:+.3f} R/trade")
    print(f"Max Drawdown    : Rs {dd_inr:,.2f}  ({s['dd_r']:.2f} R) | Max Loss Streak: {s['max_streak']}")
    print(
        f"Avg 1R SL Width : {s['avg_sl_pct']:.2f}%  "
        f"(Floor bound: {(df['sl_binding_rule'].str.startswith('FLOOR_')).mean()*100:.1f}%)"
    )
    print("\nExit Breakdown:")
    print(df.groupby("exit_reason")[["net_pnl", "net_r"]].agg(["count", "sum", "mean"]).to_string())
    print("\nDirection Breakdown:")
    print(df.groupby("direction")[["net_pnl", "net_r"]].agg(["count", "sum", "mean"]).to_string())
    print(f"\nSaved trade ledger: {csv_path}")
    print("=================================================================\n")


def _print_slice_table(df: pd.DataFrame, group_col: str, title: str) -> None:
    print(f"\n-- {title} --")
    rows = []
    for key, grp in df.groupby(group_col, observed=True):
        n = len(grp)
        wr = (grp["net_pnl"] > 0).mean() * 100.0
        rows.append({
            "Bucket": str(key),
            "N": n,
            "WR%": round(wr, 1),
            "NetR": round(float(grp["net_r"].sum()), 2),
            "ExpR": round(float(grp["net_r"].mean()), 3),
        })
    print(pd.DataFrame(rows).to_string(index=False))


def run_diagnostic_suite(
    dataset: PrecomputedDataset,
    industry_map: Dict[str, str],
    base_cfg: StrategyConfig,
    test_days: int,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dates = get_eval_dates(dataset, base_cfg, test_days)
    mid = len(eval_dates) // 2
    h1_dates = set(eval_dates[:mid])
    h2_dates = set(eval_dates[mid:])

    base_trades, base_diag = simulate_portfolio(dataset, industry_map, base_cfg, test_days)
    print_audit_report(base_trades, base_diag, out_dir)

    if base_trades:
        df = pd.DataFrame([asdict(t) for t in base_trades])
        print("================ PART A: BASELINE TRADE ANATOMY ================")

        def _time_bucket(hhmm: str) -> str:
            if hhmm <= "09:55":
                return "09:30-09:55"
            if hhmm <= "10:25":
                return "10:00-10:25"
            return "10:30-11:25"

        df["time_bucket"] = df["signal_bar"].map(_time_bucket)
        _print_slice_table(df, "time_bucket", "Signal Time Window")

        df["rank_bucket"] = df["scanner_rank"].map(lambda r: f"Rank #{r}" if r <= 2 else "Rank #3-5")
        _print_slice_table(df, "rank_bucket", "09:30 Scanner Rank")

        df["adr_bucket"] = pd.cut(
            df["adr_consumed_at_signal"],
            bins=[0.0, 0.55, 0.75, 1.05],
            labels=["<=0.55x", "0.55-0.75x", "0.75-1.00x"],
            include_lowest=True,
        )
        _print_slice_table(df, "adr_bucket", "ADR Consumed at Signal")

        df["vol_bucket"] = pd.cut(
            df["vol_ratio_at_signal"],
            bins=[1.0, 1.5, 2.5, np.inf],
            labels=["1.0-1.5x", "1.5-2.5x", ">2.5x"],
            include_lowest=True,
        )
        _print_slice_table(df, "vol_bucket", "5m Volume / SMA20")

        stops = df[df["exit_reason"].str.startswith("STOP_LOSS")]
        if not stops.empty:
            reached_05 = (stops["mfe_r"] >= 0.50).sum()
            reached_10 = (stops["mfe_r"] >= 1.00).sum()
            reached_15 = (stops["mfe_r"] >= 1.50).sum()
            print("\n-- Stop-Out MFE Check (Did losers run in profit first?) --")
            print(
                f"Total SL Exits: {len(stops)} | "
                f"MFE>=0.5R: {reached_05} ({reached_05/len(stops)*100:.0f}%) | "
                f"MFE>=1.0R: {reached_10} ({reached_10/len(stops)*100:.0f}%) | "
                f"MFE>=1.5R: {reached_15} ({reached_15/len(stops)*100:.0f}%) | "
                f"Median MFE: {stops['mfe_r'].median():.2f}R"
            )
        wins = df[df["net_pnl"] > 0]
        if not wins.empty:
            print(
                f"Winning Trades: {len(wins)} | "
                f"Median MAE: {wins['mae_r'].median():.2f}R | "
                f"Worst MAE: {wins['mae_r'].min():.2f}R"
            )

    variants: List[Tuple[str, StrategyConfig]] = [
        ("00_BASELINE", base_cfg),
        ("01_LONG_ONLY", replace(base_cfg, direction_filter="LONG_ONLY")),
        ("02_SHORT_ONLY", replace(base_cfg, direction_filter="SHORT_ONLY")),
        ("03_BREADTH_55_45", replace(base_cfg, use_breadth_filter=True, breadth_long_min=0.55, breadth_short_max=0.45)),
        ("04_SL_FLOOR_1.00%", replace(base_cfg, min_sl_floor_pct=0.0100)),
        ("05_SL_FLOOR_1.25%", replace(base_cfg, min_sl_floor_pct=0.0125)),
        ("06_SL_FLOOR_1.50%", replace(base_cfg, min_sl_floor_pct=0.0150)),
        ("07_SL_ADR_0.35x", replace(base_cfg, sl_mode="ADR_MULT", sl_adr_mult=0.35)),
        ("08_SL_ADR_0.45x", replace(base_cfg, sl_mode="ADR_MULT", sl_adr_mult=0.45)),
        ("09_SL_ORB_OPP", replace(base_cfg, sl_mode="ORB_OPP")),
        ("10_TGT_1.5R", replace(base_cfg, target_r_multiple=1.5)),
        ("11_TGT_2.5R", replace(base_cfg, target_r_multiple=2.5)),
        ("12_TGT_3.0R", replace(base_cfg, target_r_multiple=3.0)),
        ("13_TRAIL_VWAP", replace(base_cfg, exit_mode="TRAIL_VWAP")),
        ("14_TRAIL_EMA20", replace(base_cfg, exit_mode="TRAIL_EMA20")),
        ("15_WIN_0930_1015", replace(base_cfg, last_signal_bar="10:10")),
        ("16_WIN_0930_1030", replace(base_cfg, last_signal_bar="10:25")),
        ("17_TOP2_RANK", replace(base_cfg, top_n_watchlist=2)),
        ("18_FRESH_ORB_CROSS", replace(base_cfg, require_prior_session_extreme=False)),
    ]

    summary_rows: List[dict] = []
    for name, v_cfg in variants:
        v_trades, _ = simulate_portfolio(dataset, industry_map, v_cfg, test_days)
        m = summarize_trades(v_trades)
        h1_m = summarize_trades([t for t in v_trades if t.date in h1_dates])
        h2_m = summarize_trades([t for t in v_trades if t.date in h2_dates])
        summary_rows.append({
            "Variant": name,
            "N": m["n"],
            "WR%": m["wr_pct"],
            "NetPF": m["net_pf"],
            "NetR": m["net_r"],
            "H1_R": h1_m["net_r"],
            "H2_R": h2_m["net_r"],
            "ExpR": m["exp_r"],
            "DD_R": m["dd_r"],
            "SL%": m["avg_sl_pct"],
        })

    sum_df = pd.DataFrame(summary_rows)
    diag_csv = out_dir / "diagnose_summary.csv"
    sum_df.to_csv(diag_csv, index=False)

    print(
        f"\n================ PART B: ABLATIONS (H1: {eval_dates[0]}..{eval_dates[mid-1]} | "
        f"H2: {eval_dates[mid]}..{eval_dates[-1]}) ================"
    )
    print(sum_df.to_string(index=False))
    print(f"\nSaved ablation matrix to: {diag_csv}")
    print("===================================================================\n")


# =============================================================================
# 9. CLI ENTRYPOINT
# =============================================================================

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Causal Nifty 200 6-Gate 5m ORB Backtester")
    parser.add_argument("--baseline-csv", type=str, default="data/nifty200_baseline.csv")
    parser.add_argument("--days", type=int, default=120, help="Trailing calendar days to sync")
    parser.add_argument("--eval-trading-days", type=int, default=100, help="Trading days to score after warmup (0=all)")
    parser.add_argument("--cache-dir", type=str, default="data_cache/nifty200_5m")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--offline-cache", action="store_true", help="Skip SmartAPI calls and use cached CSVs only")
    parser.add_argument("--diagnose", action="store_true", help="Run baseline trade anatomy + single-variable ablations")
    args = parser.parse_args()

    cfg = StrategyConfig()
    universe = load_universe_from_baseline(Path(args.baseline_csv))
    industry_map = {u["symbol"]: u["industry"] for u in universe}

    print(f"Loaded {len(universe)} Nifty 200 equities from {args.baseline_csv}.")
    raw_data = load_or_fetch_universe_data(
        universe=universe,
        cache_dir=Path(args.cache_dir),
        lookback_calendar_days=args.days,
        offline_cache=args.offline_cache,
    )
    print(f"Precomputing chart-parity indicators across {len(raw_data)} symbols...")
    dataset = precompute_dataset(raw_data, cfg)

    if args.diagnose:
        run_diagnostic_suite(dataset, industry_map, cfg, test_days=args.eval_trading_days, out_dir=Path(args.out_dir))
    else:
        trades, diag = simulate_portfolio(dataset, industry_map, cfg, test_days=args.eval_trading_days)
        print_audit_report(trades, diag, Path(args.out_dir))


if __name__ == "__main__":
    main()
