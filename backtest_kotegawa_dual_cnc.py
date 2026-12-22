#!/usr/bin/env python3
"""
Self-Contained Dual-Engine Kotegawa CNC Swing Backtest (NSE Daily)
-----------------------------------------------------------------
Ready for GitHub Actions & local runs with zero pre-existing data required:
  - Auto-fetches NSE daily OHLCV (2012-01-01 -> 2026-12-22) via yfinance
    with local Parquet caching (or uses --data-dir / --combined-file offline).
  - Engine A: Volatility-Normalized Dislocation (25-DMA / ATR14 + RSI2 + CIR)
  - Engine B: Filtered Sector-Laggard Catch-Up (Median/MAD z-score + sympathy rev)
  - 3-Layer Exit Engine:
      Layer 1: Intraday Hard Stop (honest gap-through-stop fill at Open)
      Layer 2: Partial Snapback Exit (Close signal -> Next-Day Open fill)
      Layer 3: Unconditional 6-Session Time Stop (Next-Day Open fill)
      Force Exit: Delisted/final-bar liquidation with 5% penalty slippage
  - Zero-lookahead execution (signals at Close(t), entries/signal-exits at Open(t+1))
  - Open-price + split/corporate-action glitch guard (25-day quarantine)
  - FY26-27 NSE delivery friction model (STT, Stamp, Exch, SEBI, GST, Rs 15.93 DP)
  - 5-variant falsification matrix + Kill Gates + optional Telegram report
    using TELEGRAM_BOT_TOKEN and TELEGRAM_ID.

Usage:
  python backtest_kotegawa_dual_cnc.py
  python backtest_kotegawa_dual_cnc.py --cache-dir ./kotegawa_cache --out-dir ./kotegawa_results
  python backtest_kotegawa_dual_cnc.py --data-dir ./data/daily --out-dir ./kotegawa_results
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants & Canonical NSE Sector Map (Liquid NIFTY 200 + Fallen Angels)
# ---------------------------------------------------------------------------

START_DATE = "2013-01-01"
END_DATE = "2026-12-22"
OOS_START = "2025-01-01"

INITIAL_CAPITAL = 500_000.0
MAX_SLOTS = 5
MAX_POS_PCT = 0.20
MIN_TICKET_INR = 25_000.0
RISK_ON_BUDGET_PCT = 0.015
RISK_OFF_BUDGET_PCT = 0.0075
MAX_ENGINE_A_RESERVED = 3
MAX_ENGINE_B_RESERVED = 2
MAX_SECTOR_POS_ENGINE_B = 2
TIME_STOP_SESSIONS = 6

MED_VAL_FLOOR_INR = 50e7  # Rs 50 Cr = 500,000,000
SPLIT_GUARD_RET = 0.22
SPLIT_QUARANTINE_DAYS = 25
LOWER_CIRCUIT_RET = -0.049
BLOWUP_ATR_MULT = 4.5
DELIST_EXTRA_SLIPPAGE = 0.05
MIN_SECTOR_ELIGIBLE = 4
FALLBACK_CASH_YIELD_ANNUAL = 0.0575

INDEX_SYMBOLS = ("NIFTYBEES", "NIFTY50", "NIFTY_50", "^NSEI")
CASH_SYMBOLS = ("LIQUIDBEES", "LIQUIDCASE")

FALLEN_ANGELS = {
    "YESBANK", "DHFL", "IBULHSGFIN", "RELCAPITAL",
    "RCOM", "RELINFRA", "RPOWER", "SUZLON",
    "PCJEWELLER", "VAKRANGEE", "IDEA", "JPASSOCIAT",
    "UNITECH", "GTLINFRA", "SINTEX", "JETAIRWAYS",
}

SECTOR_MAP: Dict[str, str] = {
    # PVT_BANK
    "HDFCBANK": "PVT_BANK", "ICICIBANK": "PVT_BANK", "KOTAKBANK": "PVT_BANK",
    "AXISBANK": "PVT_BANK", "INDUSINDBK": "PVT_BANK", "FEDERALBNK": "PVT_BANK",
    "IDFCFIRSTB": "PVT_BANK", "BANDHANBNK": "PVT_BANK", "RBLBANK": "PVT_BANK",
    "AUBANK": "PVT_BANK", "YESBANK": "PVT_BANK",
    # PSU_BANK
    "SBIN": "PSU_BANK", "BANKBARODA": "PSU_BANK", "PNB": "PSU_BANK",
    "CANBK": "PSU_BANK", "UNIONBANK": "PSU_BANK", "INDIANB": "PSU_BANK",
    "BANKINDIA": "PSU_BANK",
    # NBFC_FIN
    "BAJFINANCE": "NBFC_FIN", "BAJAJFINSV": "NBFC_FIN", "CHOLAFIN": "NBFC_FIN",
    "SHRIRAMFIN": "NBFC_FIN", "MUTHOOTFIN": "NBFC_FIN", "SBILIFE": "NBFC_FIN",
    "HDFCLIFE": "NBFC_FIN", "ICICIGI": "NBFC_FIN", "ICICIPRULI": "NBFC_FIN",
    "RECLTD": "NBFC_FIN", "PFC": "NBFC_FIN", "SBICARD": "NBFC_FIN",
    "HDFCAMC": "NBFC_FIN", "LICHSGFIN": "NBFC_FIN", "M&MFIN": "NBFC_FIN",
    "DHFL": "NBFC_FIN", "IBULHSGFIN": "NBFC_FIN", "RELCAPITAL": "NBFC_FIN",
    # IT_TECH
    "TCS": "IT_TECH", "INFY": "IT_TECH", "HCLTECH": "IT_TECH",
    "WIPRO": "IT_TECH", "TECHM": "IT_TECH", "LTIM": "IT_TECH",
    "PERSISTENT": "IT_TECH", "COFORGE": "IT_TECH", "MPHASIS": "IT_TECH",
    "NAUKRI": "IT_TECH", "LTTS": "IT_TECH", "TATAELXSI": "IT_TECH",
    "KPITTECH": "IT_TECH", "OFSS": "IT_TECH",
    # AUTO_ANC
    "MARUTI": "AUTO_ANC", "TATAMOTORS": "AUTO_ANC", "M&M": "AUTO_ANC",
    "BAJAJ-AUTO": "AUTO_ANC", "EICHERMOT": "AUTO_ANC", "HEROMOTOCO": "AUTO_ANC",
    "TVSMOTOR": "AUTO_ANC", "BHARATFORG": "AUTO_ANC", "MOTHERSON": "AUTO_ANC",
    "ASHOKLEY": "AUTO_ANC", "BALKRISIND": "AUTO_ANC", "MRF": "AUTO_ANC",
    "BOSCHLTD": "AUTO_ANC", "ESCORTS": "AUTO_ANC", "EXIDEIND": "AUTO_ANC",
    # PHARMA_HC
    "SUNPHARMA": "PHARMA_HC", "DRREDDY": "PHARMA_HC", "CIPLA": "PHARMA_HC",
    "DIVISLAB": "PHARMA_HC", "LUPIN": "PHARMA_HC", "AUROPHARMA": "PHARMA_HC",
    "TORNTPHARM": "PHARMA_HC", "APOLLOHOSP": "PHARMA_HC", "MAXHEALTH": "PHARMA_HC",
    "ALKEM": "PHARMA_HC", "ZYDUSLIFE": "PHARMA_HC", "BIOCON": "PHARMA_HC",
    "GLENMARK": "PHARMA_HC", "LAURUSLABS": "PHARMA_HC", "FORTIS": "PHARMA_HC",
    # METALS_MIN
    "TATASTEEL": "METALS_MIN", "HINDALCO": "METALS_MIN", "JSWSTEEL": "METALS_MIN",
    "VEDL": "METALS_MIN", "COALINDIA": "METALS_MIN", "NMDC": "METALS_MIN",
    "JINDALSTEL": "METALS_MIN", "SAIL": "METALS_MIN", "NATIONALUM": "METALS_MIN",
    "HINDZINC": "METALS_MIN", "APLAPOLLO": "METALS_MIN",
    # ENERGY_UTIL
    "RELIANCE": "ENERGY_UTIL", "ONGC": "ENERGY_UTIL", "NTPC": "ENERGY_UTIL",
    "POWERGRID": "ENERGY_UTIL", "BPCL": "ENERGY_UTIL", "IOC": "ENERGY_UTIL",
    "GAIL": "ENERGY_UTIL", "TATAPOWER": "ENERGY_UTIL", "ADANIPOWER": "ENERGY_UTIL",
    "ADANIGREEN": "ENERGY_UTIL", "ADANIENT": "ENERGY_UTIL", "HINDPETRO": "ENERGY_UTIL",
    "IGL": "ENERGY_UTIL", "PETRONET": "ENERGY_UTIL", "JSWENERGY": "ENERGY_UTIL",
    "NHPC": "ENERGY_UTIL", "TORNTPOWER": "ENERGY_UTIL", "OIL": "ENERGY_UTIL",
    "RCOM": "ENERGY_UTIL", "RELINFRA": "ENERGY_UTIL", "RPOWER": "ENERGY_UTIL",
    "SUZLON": "ENERGY_UTIL",
    # FMCG_CONS
    "HINDUNILVR": "FMCG_CONS", "ITC": "FMCG_CONS", "NESTLEIND": "FMCG_CONS",
    "BRITANNIA": "FMCG_CONS", "TITAN": "FMCG_CONS", "ASIANPAINT": "FMCG_CONS",
    "PIDILITIND": "FMCG_CONS", "DABUR": "FMCG_CONS", "MARICO": "FMCG_CONS",
    "TRENT": "FMCG_CONS", "GODREJCP": "FMCG_CONS", "COLPAL": "FMCG_CONS",
    "TATACONSUM": "FMCG_CONS", "BERGEPAINT": "FMCG_CONS", "HAVELLS": "FMCG_CONS",
    "DMART": "FMCG_CONS", "UNITDSPR": "FMCG_CONS", "VBL": "FMCG_CONS",
    "JUBLFOOD": "FMCG_CONS", "VOLTAS": "FMCG_CONS", "PAGEIND": "FMCG_CONS",
    "PCJEWELLER": "FMCG_CONS", "VAKRANGEE": "FMCG_CONS",
    # CAPGOODS_IND
    "LT": "CAPGOODS_IND", "SIEMENS": "CAPGOODS_IND", "ABB": "CAPGOODS_IND",
    "HAL": "CAPGOODS_IND", "BEL": "CAPGOODS_IND", "BHEL": "CAPGOODS_IND",
    "CUMMINSIND": "CAPGOODS_IND", "ULTRACEMCO": "CAPGOODS_IND",
    "AMBUJACEM": "CAPGOODS_IND", "GRASIM": "CAPGOODS_IND", "ACC": "CAPGOODS_IND",
    "SHREECEM": "CAPGOODS_IND", "DALBHARAT": "CAPGOODS_IND", "DLF": "CAPGOODS_IND",
    "GODREJPROP": "CAPGOODS_IND", "OBEROIRLTY": "CAPGOODS_IND", "IRCTC": "CAPGOODS_IND",
    "INDIGO": "CAPGOODS_IND", "ADANIPORTS": "CAPGOODS_IND", "CONCOR": "CAPGOODS_IND",
    "CGPOWER": "CAPGOODS_IND", "DIXON": "CAPGOODS_IND", "POLYCAB": "CAPGOODS_IND",
    "SRF": "CAPGOODS_IND", "UPL": "CAPGOODS_IND", "PIIND": "CAPGOODS_IND",
    "DEEPAKNTR": "CAPGOODS_IND", "ASTRAL": "CAPGOODS_IND", "SUPREMEIND": "CAPGOODS_IND",
    "JPASSOCIAT": "CAPGOODS_IND",
    # TELECOM_MEDIA
    "BHARTIARTL": "TELECOM_MEDIA", "IDEA": "TELECOM_MEDIA",
    "INDUSTOWER": "TELECOM_MEDIA", "ZEEL": "TELECOM_MEDIA", "SUNTV": "TELECOM_MEDIA",
}


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VariantConfig:
    name: str
    enable_a: bool = True
    enable_b: bool = True
    slippage_bps: float = 10.0
    use_anti_knife: bool = True


@dataclass
class PendingOrder:
    symbol: str
    engine: str
    sector: Optional[str]
    signal_date: pd.Timestamp
    signal_close: float
    signal_low: float
    signal_sma25: float
    signal_atr14: float
    risk_on: bool
    rank_score: float
    med_val20: float


@dataclass
class Position:
    symbol: str
    engine: str
    sector: Optional[str]
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    entry_fill: float
    shares: int
    buy_cost: float
    stop_price: float
    signal_close: float
    signal_sma25: float
    signal_atr14: float
    hold_days: int = 0
    pending_exit_reason: Optional[str] = None


@dataclass
class TradeRecord:
    variant: str
    symbol: str
    engine: str
    sector: str
    is_fallen_angel: bool
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: int
    hold_days: int
    exit_reason: str
    gross_pnl: float
    buy_friction: float
    sell_friction: float
    total_friction: float
    net_pnl: float


# ---------------------------------------------------------------------------
# Friction Model (FY26-27 NSE Cash Delivery)
# ---------------------------------------------------------------------------

def calc_delivery_friction(notional: float, side: str, slippage_bps: float) -> float:
    if notional <= 0.0:
        return 0.0
    stt = 0.0010 * notional
    stamp = 0.00015 * notional if side == "BUY" else 0.0
    exch = 0.0000297 * notional
    sebi = 0.000001 * notional
    gst = 0.18 * (exch + sebi)
    dp = 15.93 if side == "SELL" else 0.0
    slippage = (slippage_bps / 10_000.0) * notional
    return stt + stamp + exch + sebi + gst + dp + slippage


# ---------------------------------------------------------------------------
# Indicator Helpers (Strictly Causal)
# ---------------------------------------------------------------------------

def normalize_symbol(raw: str) -> str:
    s = raw.strip().upper()
    s = re.sub(r"\.(NS|BO|CSV|PARQUET)$", "", s)
    s = re.sub(r"-EQ$", "", s)
    return s


def wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def wilder_rsi(close: pd.Series, period: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_loss == 0.0) & (avg_gain > 0.0), 100.0, rsi)
    rsi = np.where((avg_gain == 0.0) & (avg_loss == 0.0), 50.0, rsi)
    return pd.Series(rsi, index=close.index)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_index()
    open_p = out["Open"]
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    vol = out["Volume"]

    out["Ret1d"] = close.pct_change()
    out["SMA20"] = close.rolling(20, min_periods=20).mean()
    out["SMA25"] = close.rolling(25, min_periods=25).mean()
    out["SMA200"] = close.rolling(200, min_periods=200).mean()
    out["SMA200_Prev20"] = out["SMA200"].shift(20)
    out["ATR14"] = wilder_atr(high, low, close, 14)
    out["ATR14_Prev1"] = out["ATR14"].shift(1)
    out["RSI2"] = wilder_rsi(close, 2)
    out["VolSMA20"] = vol.rolling(20, min_periods=20).mean()
    out["MedVal20"] = (close * vol).rolling(20, min_periods=20).median()
    out["R5"] = close / close.shift(5) - 1.0
    out["R10"] = close / close.shift(10) - 1.0
    out["R126"] = close / close.shift(126) - 1.0
    out["PrevLow"] = low.shift(1)
    out["PrevClose"] = close.shift(1)

    rng = (high - low).replace(0.0, np.nan)
    out["CIR"] = (close - low) / rng
    out["Dislocation"] = (close - out["SMA25"]) / out["ATR14"].replace(0.0, np.nan)

    # Open-price sanity + Split / corporate-action glitch guard (25-day quarantine)
    bad_open = (open_p <= 0.0) | (open_p > high * 1.05) | (open_p < low * 0.95)
    glitch_flag = ((out["Ret1d"].abs() > SPLIT_GUARD_RET) | bad_open).fillna(False).astype(int)
    out["Quarantined"] = glitch_flag.rolling(SPLIT_QUARANTINE_DAYS, min_periods=1).max().astype(bool)

    # Lower-circuit proxy
    out["LowerCircuit"] = ((close <= low * 1.0001) & (out["Ret1d"] <= LOWER_CIRCUIT_RET)) | (high <= low)

    bar_count = np.arange(1, len(out) + 1)
    out["Eligible"] = (
        (bar_count >= 200)
        & (vol > 0)
        & (high > low)
        & (out["MedVal20"] >= MED_VAL_FLOOR_INR)
        & (~out["Quarantined"])
        & (~out["LowerCircuit"])
        & out["SMA200"].notna()
        & out["ATR14"].notna()
        & out["RSI2"].notna()
    )
    return out


# ---------------------------------------------------------------------------
# Data Loading (Auto-Fetch via yfinance + Local Cache OR Offline Directory)
# ---------------------------------------------------------------------------

def _standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in ("date", "datetime", "timestamp", "time"):
            col_map[c] = "Date"
        elif cl == "open":
            col_map[c] = "Open"
        elif cl == "high":
            col_map[c] = "High"
        elif cl == "low":
            col_map[c] = "Low"
        elif cl in ("close", "adj close", "adj_close"):
            if "Close" not in col_map.values():
                col_map[c] = "Close"
        elif cl in ("volume", "vol"):
            col_map[c] = "Volume"

    df = df.rename(columns=col_map)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
        df = df.set_index("Date")
    else:
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df.index.name = "Date"

    required = ["Open", "High", "Low", "Close", "Volume"]
    for r in required:
        if r not in df.columns:
            raise ValueError(f"Missing required column '{r}' (found: {list(df.columns)})")

    df = df[required].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Open"] > 0) & (df["Close"] > 0) & (df["High"] >= df["Low"])]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def fetch_yfinance_universe(
    cache_dir: Path,
    start_date: str,
    end_date: str,
    force_refresh: bool = False,
) -> Dict[str, pd.DataFrame]:
    import yfinance as yf

    cache_dir.mkdir(parents=True, exist_ok=True)
    warmup_start = (pd.Timestamp(start_date) - pd.Timedelta(days=450)).strftime("%Y-%m-%d")
    end_plus = (pd.Timestamp(end_date) + pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    all_syms = sorted(set(SECTOR_MAP.keys()) | {"NIFTYBEES", "LIQUIDBEES"})
    raw: Dict[str, pd.DataFrame] = {}
    to_fetch: List[str] = []

    for sym in all_syms:
        cpath = cache_dir / f"{sym}.parquet"
        if cpath.exists() and not force_refresh:
            try:
                raw[sym] = _standardize_ohlcv(pd.read_parquet(cpath))
                continue
            except Exception:
                pass
        to_fetch.append(sym)

    if to_fetch:
        print(f"[INFO] Downloading {len(to_fetch)} NSE symbols via yfinance ({warmup_start} -> {end_plus})...")
        chunk_size = 25
        for i in range(0, len(to_fetch), chunk_size):
            chunk = to_fetch[i : i + chunk_size]
            tickers = [f"{s}.NS" for s in chunk]
            try:
                data = yf.download(
                    tickers=tickers,
                    start=warmup_start,
                    end=end_plus,
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    progress=False,
                    threads=True,
                )
            except Exception as exc:
                print(f"[WARN] Chunk download failed ({chunk[0]}..{chunk[-1]}): {exc}")
                continue

            if data is None or data.empty:
                continue

            for sym, tk in zip(chunk, tickers):
                try:
                    if isinstance(data.columns, pd.MultiIndex):
                        if tk in data.columns.get_level_values(0):
                            sub = data[tk].dropna(how="all")
                        elif tk in data.columns.get_level_values(1):
                            sub = data.xs(tk, axis=1, level=1).dropna(how="all")
                        else:
                            continue
                    else:
                        sub = data.dropna(how="all")

                    if sub.empty or len(sub) < 20:
                        continue
                    clean = _standardize_ohlcv(sub)
                    if len(clean) >= 20:
                        raw[sym] = clean
                        clean.to_parquet(cache_dir / f"{sym}.parquet")
                except Exception as exc:
                    if len(raw) == 0:
                        print(f"[WARN] Parse error on {sym}: {type(exc).__name__}: {exc}")
                    continue
            time.sleep(0.4)

    print(f"[INFO] Universe loaded: {len(raw)}/{len(all_syms)} symbols available.")
    return raw


def load_universe(
    data_dir: Optional[str],
    combined_file: Optional[str],
    cache_dir: Path,
    start_date: str,
    end_date: str,
    force_refresh: bool,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, Optional[pd.DataFrame]]:
    raw: Dict[str, pd.DataFrame] = {}

    if combined_file:
        path = Path(combined_file)
        df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
        sym_col = next(
            (c for c in df.columns if str(c).strip().lower() in ("symbol", "ticker", "tradingsymbol")),
            None,
        )
        if not sym_col:
            raise ValueError("Combined file must contain a Symbol/Ticker column.")
        for sym, grp in df.groupby(sym_col):
            norm = normalize_symbol(str(sym))
            clean = _standardize_ohlcv(grp.drop(columns=[sym_col]))
            if len(clean) > 0:
                raw[norm] = clean
    elif data_dir:
        base = Path(data_dir)
        files = sorted(list(base.glob("*.parquet")) + list(base.glob("*.csv")))
        if not files:
            raise FileNotFoundError(f"No .parquet or .csv files found in {base}")
        for f in files:
            norm = normalize_symbol(f.stem)
            df = pd.read_parquet(f) if f.suffix.lower() == ".parquet" else pd.read_csv(f)
            clean = _standardize_ohlcv(df)
            if len(clean) > 0:
                raw[norm] = clean
    else:
        raw = fetch_yfinance_universe(cache_dir, start_date, end_date, force_refresh=force_refresh)

    index_df = None
    for idx_sym in INDEX_SYMBOLS:
        if idx_sym in raw:
            index_df = raw.pop(idx_sym)
            print(f"[INFO] Using regime index: {idx_sym} ({len(index_df)} bars)")
            break

    cash_df = None
    for c_sym in CASH_SYMBOLS:
        if c_sym in raw:
            cash_df = raw.pop(c_sym)
            print(f"[INFO] Using idle cash ETF: {c_sym} ({len(cash_df)} bars)")
            break

    warmup_start = pd.Timestamp(start_date) - pd.Timedelta(days=450)
    end_ts = pd.Timestamp(end_date)

    equities: Dict[str, pd.DataFrame] = {}
    for sym, df in raw.items():
        sliced = df[(df.index >= warmup_start) & (df.index <= end_ts)]
        if len(sliced) >= 20:
            equities[sym] = compute_indicators(sliced)

    if index_df is not None:
        index_df = index_df[(index_df.index >= warmup_start) & (index_df.index <= end_ts)].copy()
        index_df["SMA200"] = index_df["Close"].rolling(200, min_periods=200).mean()
    else:
        print("[WARN] NIFTYBEES/NIFTY50 missing; using equal-weight universe proxy for regime gate.")
        all_closes = pd.DataFrame({s: d["Close"] for s, d in equities.items()}).pct_change().mean(axis=1)
        proxy_close = (1.0 + all_closes.fillna(0.0)).cumprod() * 100.0
        index_df = pd.DataFrame({"Close": proxy_close})
        index_df["SMA200"] = index_df["Close"].rolling(200, min_periods=200).mean()

    return equities, index_df, cash_df


# ---------------------------------------------------------------------------
# Simulation Engine
# ---------------------------------------------------------------------------

def build_date_lookup(equities: Dict[str, pd.DataFrame]) -> Tuple[Dict[str, pd.Timestamp], List[pd.Timestamp]]:
    last_bar: Dict[str, pd.Timestamp] = {}
    dates_set = set()
    for sym, df in equities.items():
        last_bar[sym] = df.index[-1]
        dates_set.update(df.index.tolist())
    return last_bar, sorted(dates_set)


def run_variant(
    cfg: VariantConfig,
    equities: Dict[str, pd.DataFrame],
    index_df: pd.DataFrame,
    cash_df: Optional[pd.DataFrame],
    last_bar: Dict[str, pd.Timestamp],
    sim_dates: Sequence[pd.Timestamp],
) -> Tuple[List[TradeRecord], pd.DataFrame]:
    cash = INITIAL_CAPITAL
    positions: Dict[str, Position] = {}
    pending_orders: List[PendingOrder] = []
    trades: List[TradeRecord] = []
    equity_rows = []

    if cash_df is not None:
        cr = cash_df["Close"].pct_change().fillna(0.0)
        cash_ret_map = {dt: float(val) for dt, val in cr.items()}
    else:
        daily_flat = (1.0 + FALLBACK_CASH_YIELD_ANNUAL) ** (1.0 / 252.0) - 1.0
        cash_ret_map = {dt: daily_flat for dt in sim_dates}

    sector_members: Dict[str, List[str]] = {}
    for sym in equities:
        sec = SECTOR_MAP.get(sym)
        if sec is not None:
            sector_members.setdefault(sec, []).append(sym)

    idx_close = index_df["Close"].to_dict()
    idx_sma200 = index_df["SMA200"].to_dict()

    for dt in sim_dates:
        # Step A: Accrue idle cash yield
        if cash > 0.0:
            r_cash = cash_ret_map.get(dt, 0.0)
            if -0.05 < r_cash < 0.05:
                cash *= (1.0 + r_cash)

        # Step B: Process pending Open(t) exits queued at Close(t-1)
        for sym in list(positions.keys()):
            pos = positions[sym]
            if pos.pending_exit_reason is None:
                continue
            df = equities[sym]
            if dt not in df.index:
                continue
            fill_price = float(df.at[dt, "Open"])
            notional = fill_price * pos.shares
            sell_cost = calc_delivery_friction(notional, "SELL", cfg.slippage_bps)
            gross_pnl = (fill_price - pos.entry_fill) * pos.shares
            net_pnl = gross_pnl - pos.buy_cost - sell_cost
            cash += notional - sell_cost
            trades.append(
                TradeRecord(
                    variant=cfg.name,
                    symbol=sym,
                    engine=pos.engine,
                    sector=pos.sector or "UNMAPPED",
                    is_fallen_angel=sym in FALLEN_ANGELS,
                    signal_date=pos.signal_date,
                    entry_date=pos.entry_date,
                    exit_date=dt,
                    entry_price=pos.entry_fill,
                    exit_price=fill_price,
                    shares=pos.shares,
                    hold_days=pos.hold_days,
                    exit_reason=pos.pending_exit_reason,
                    gross_pnl=gross_pnl,
                    buy_friction=pos.buy_cost,
                    sell_friction=sell_cost,
                    total_friction=pos.buy_cost + sell_cost,
                    net_pnl=net_pnl,
                )
            )
            del positions[sym]

        # Step C: Execute pending Open(t) entries queued at Close(t-1)
        open_eq_est = cash
        for sym, pos in positions.items():
            df = equities[sym]
            px = float(df.at[dt, "Open"]) if dt in df.index else float(df.loc[:dt, "Close"].iloc[-1])
            open_eq_est += px * pos.shares

        for order in pending_orders:
            if len(positions) >= MAX_SLOTS:
                break
            if order.symbol in positions:
                continue
            df = equities[order.symbol]
            if dt not in df.index:
                continue
            if order.engine == "B" and order.sector is not None:
                sec_open = sum(1 for p in positions.values() if p.engine == "B" and p.sector == order.sector)
                if sec_open >= MAX_SECTOR_POS_ENGINE_B:
                    continue

            entry_fill = float(df.at[dt, "Open"])
            if entry_fill <= 0.0:
                continue

            stop_price = max(entry_fill - 2.0 * order.signal_atr14, order.signal_low)
            risk_per_share = max(entry_fill - stop_price, 0.5 * order.signal_atr14)
            risk_pct = RISK_ON_BUDGET_PCT if order.risk_on else RISK_OFF_BUDGET_PCT
            risk_budget = risk_pct * open_eq_est
            max_notional = MAX_POS_PCT * open_eq_est

            shares = int(math.floor(min(risk_budget / risk_per_share, max_notional / entry_fill)))
            if shares <= 0:
                continue

            notional = shares * entry_fill
            if notional < MIN_TICKET_INR:
                continue
            buy_cost = calc_delivery_friction(notional, "BUY", cfg.slippage_bps)
            if notional + buy_cost > cash:
                adj_notional = cash / (1.0 + 0.0025 + cfg.slippage_bps / 10_000.0)
                shares = int(math.floor(adj_notional / entry_fill))
                if shares <= 0 or shares * entry_fill < MIN_TICKET_INR:
                    continue
                notional = shares * entry_fill
                buy_cost = calc_delivery_friction(notional, "BUY", cfg.slippage_bps)
                if notional + buy_cost > cash:
                    continue

            cash -= (notional + buy_cost)
            positions[order.symbol] = Position(
                symbol=order.symbol,
                engine=order.engine,
                sector=order.sector,
                signal_date=order.signal_date,
                entry_date=dt,
                entry_fill=entry_fill,
                shares=shares,
                buy_cost=buy_cost,
                stop_price=stop_price,
                signal_close=order.signal_close,
                signal_sma25=order.signal_sma25,
                signal_atr14=order.signal_atr14,
                hold_days=0,
            )
        pending_orders = []

        # Step D & E: Intraday Hard Stop (Layer 1) + Delist Force Exit
        for sym in list(positions.keys()):
            pos = positions[sym]
            df = equities[sym]
            if dt not in df.index:
                continue
            pos.hold_days += 1
            open_px = float(df.at[dt, "Open"])
            low_px = float(df.at[dt, "Low"])
            close_px = float(df.at[dt, "Close"])

            stop_hit = False
            exit_px = 0.0
            exit_reason = ""

            if open_px <= pos.stop_price:
                stop_hit = True
                exit_px = open_px
                exit_reason = "L1_GAP_STOP"
            elif low_px <= pos.stop_price:
                stop_hit = True
                exit_px = pos.stop_price
                exit_reason = "L1_HARD_STOP"
            elif dt == last_bar[sym] and dt < sim_dates[-1]:
                stop_hit = True
                exit_px = close_px * (1.0 - DELIST_EXTRA_SLIPPAGE)
                exit_reason = "DELIST_FORCE_EXIT"

            if stop_hit:
                notional = exit_px * pos.shares
                sell_cost = calc_delivery_friction(notional, "SELL", cfg.slippage_bps)
                gross_pnl = (exit_px - pos.entry_fill) * pos.shares
                net_pnl = gross_pnl - pos.buy_cost - sell_cost
                cash += notional - sell_cost
                trades.append(
                    TradeRecord(
                        variant=cfg.name,
                        symbol=sym,
                        engine=pos.engine,
                        sector=pos.sector or "UNMAPPED",
                        is_fallen_angel=sym in FALLEN_ANGELS,
                        signal_date=pos.signal_date,
                        entry_date=pos.entry_date,
                        exit_date=dt,
                        entry_price=pos.entry_fill,
                        exit_price=exit_px,
                        shares=pos.shares,
                        hold_days=pos.hold_days,
                        exit_reason=exit_reason,
                        gross_pnl=gross_pnl,
                        buy_friction=pos.buy_cost,
                        sell_friction=sell_cost,
                        total_friction=pos.buy_cost + sell_cost,
                        net_pnl=net_pnl,
                    )
                )
                del positions[sym]

        # Step F: Mark-to-Market Equity at Close(t)
        mtm_equity = cash
        for sym, pos in positions.items():
            df = equities[sym]
            px = float(df.at[dt, "Close"]) if dt in df.index else float(df.loc[:dt, "Close"].iloc[-1])
            mtm_equity += px * pos.shares

        ic = idx_close.get(dt, np.nan)
        is200 = idx_sma200.get(dt, np.nan)
        risk_on = bool(pd.notna(ic) and pd.notna(is200) and ic > is200)

        equity_rows.append(
            {
                "Date": dt,
                "Equity": mtm_equity,
                "Cash": cash,
                "OpenPositions": len(positions),
                "RiskOn": int(risk_on),
            }
        )

        if dt == sim_dates[-1]:
            break

        # Precompute sector stats for Engine B
        sector_r5_med: Dict[str, float] = {}
        sector_r5_mad: Dict[str, float] = {}
        sector_r10_med: Dict[str, float] = {}
        sector_pct_gt_sma20: Dict[str, float] = {}
        sector_eligible_syms: Dict[str, List[str]] = {}

        if cfg.enable_b:
            for sec, syms in sector_members.items():
                r5_vals, r10_vals, gt20_flags, elig_syms = [], [], [], []
                for sym in syms:
                    df = equities[sym]
                    if dt not in df.index:
                        continue
                    row = df.loc[dt]
                    if not bool(row["Eligible"]):
                        continue
                    if pd.isna(row["R5"]) or pd.isna(row["R10"]) or pd.isna(row["SMA20"]):
                        continue
                    r5_vals.append(float(row["R5"]))
                    r10_vals.append(float(row["R10"]))
                    gt20_flags.append(float(row["Close"] > row["SMA20"]))
                    elig_syms.append(sym)
                if len(elig_syms) >= MIN_SECTOR_ELIGIBLE:
                    med5 = float(np.median(r5_vals))
                    mad5 = 1.4826 * float(np.median(np.abs(np.array(r5_vals) - med5)))
                    sector_r5_med[sec] = med5
                    sector_r5_mad[sec] = max(mad5, 0.01)
                    sector_r10_med[sec] = float(np.median(r10_vals))
                    sector_pct_gt_sma20[sec] = float(np.mean(gt20_flags))
                    sector_eligible_syms[sec] = elig_syms

        # Step G: Queue Layer 2 & Layer 3 Exits
        queued_exit_count = 0
        for sym, pos in positions.items():
            df = equities[sym]
            if dt not in df.index:
                continue
            row = df.loc[dt]
            close_px = float(row["Close"])
            rsi2 = float(row["RSI2"]) if pd.notna(row["RSI2"]) else 50.0

            if pos.engine == "A":
                snap_target = pos.signal_close + 0.55 * (pos.signal_sma25 - pos.signal_close)
                if close_px >= snap_target or rsi2 > 75.0:
                    pos.pending_exit_reason = "L2_SNAPBACK_A"
                elif pos.hold_days >= TIME_STOP_SESSIONS:
                    pos.pending_exit_reason = "L3_TIME_STOP"
            else:
                sec_med5 = sector_r5_med.get(pos.sector or "", np.nan)
                r5_sym = float(row["R5"]) if pd.notna(row["R5"]) else -999.0
                if (pd.notna(sec_med5) and r5_sym >= sec_med5) or rsi2 > 80.0:
                    pos.pending_exit_reason = "L2_CATCHUP_B"
                elif pos.hold_days >= TIME_STOP_SESSIONS:
                    pos.pending_exit_reason = "L3_TIME_STOP"

            if pos.pending_exit_reason is not None:
                queued_exit_count += 1

        # Step H: Queue New Entry Signals
        free_slots = MAX_SLOTS - (len(positions) - queued_exit_count)
        if free_slots <= 0:
            continue

        cands_a: List[PendingOrder] = []
        cands_b: List[PendingOrder] = []

        if cfg.enable_a:
            disloc_thresh = -2.5 if risk_on else -3.5
            for sym, df in equities.items():
                if sym in positions or dt not in df.index or dt == last_bar[sym]:
                    continue
                row = df.loc[dt]
                if not bool(row["Eligible"]):
                    continue
                if pd.isna(row["SMA200_Prev20"]) or pd.isna(row["ATR14_Prev1"]):
                    continue
                if not (row["Close"] > row["SMA200"] and row["SMA200"] >= row["SMA200_Prev20"]):
                    continue
                drop_atr = (row["PrevClose"] - row["Close"]) / max(float(row["ATR14_Prev1"]), 1e-9)
                if drop_atr > BLOWUP_ATR_MULT:
                    continue
                if not (row["Dislocation"] <= disloc_thresh and row["RSI2"] < 10.0):
                    continue
                if cfg.use_anti_knife:
                    cir = float(row["CIR"]) if pd.notna(row["CIR"]) else 0.0
                    up_close = bool(pd.notna(row["PrevClose"]) and row["Close"] > row["PrevClose"])
                    if not (cir >= 0.50 or up_close):
                        continue

                cands_a.append(
                    PendingOrder(
                        symbol=sym,
                        engine="A",
                        sector=SECTOR_MAP.get(sym),
                        signal_date=dt,
                        signal_close=float(row["Close"]),
                        signal_low=float(row["Low"]),
                        signal_sma25=float(row["SMA25"]),
                        signal_atr14=float(row["ATR14"]),
                        risk_on=risk_on,
                        rank_score=float(row["Dislocation"]),
                        med_val20=float(row["MedVal20"]),
                    )
                )

        if cfg.enable_b and risk_on and sector_r10_med:
            qualifying_secs = [
                (sec, r10)
                for sec, r10 in sector_r10_med.items()
                if r10 > 0.0 and sector_pct_gt_sma20.get(sec, 0.0) >= 0.60
            ]
            qualifying_secs.sort(key=lambda x: x[1], reverse=True)
            top_secs = [s for s, _ in qualifying_secs[:2]]

            for sec in top_secs:
                med5 = sector_r5_med[sec]
                mad5 = sector_r5_mad[sec]
                for sym in sector_eligible_syms[sec]:
                    if sym in positions or dt == last_bar[sym]:
                        continue
                    row = equities[sym].loc[dt]
                    if pd.isna(row["R126"]) or pd.isna(row["VolSMA20"]) or pd.isna(row["PrevLow"]):
                        continue
                    if not (row["Close"] > row["SMA200"] and row["R126"] > 0.0):
                        continue
                    z_lag = (float(row["R5"]) - med5) / mad5
                    if z_lag > -1.5:
                        continue
                    if not (
                        row["Close"] > row["Open"]
                        and row["Close"] > row["PrevLow"]
                        and row["Volume"] >= row["VolSMA20"]
                    ):
                        continue

                    cands_b.append(
                        PendingOrder(
                            symbol=sym,
                            engine="B",
                            sector=sec,
                            signal_date=dt,
                            signal_close=float(row["Close"]),
                            signal_low=float(row["Low"]),
                            signal_sma25=float(row["SMA25"]),
                            signal_atr14=float(row["ATR14"]),
                            risk_on=True,
                            rank_score=z_lag,
                            med_val20=float(row["MedVal20"]),
                        )
                    )

        cands_a.sort(key=lambda o: (o.rank_score, -o.med_val20))
        cands_b.sort(key=lambda o: (o.rank_score, -o.med_val20))

        chosen: List[PendingOrder] = []
        chosen_syms = set()
        for o in cands_a[:MAX_ENGINE_A_RESERVED]:
            if len(chosen) < free_slots and o.symbol not in chosen_syms:
                chosen.append(o)
                chosen_syms.add(o.symbol)
        for o in cands_b[:MAX_ENGINE_B_RESERVED]:
            if len(chosen) < free_slots and o.symbol not in chosen_syms:
                chosen.append(o)
                chosen_syms.add(o.symbol)

        leftovers = sorted(
            [o for o in (cands_a + cands_b) if o.symbol not in chosen_syms],
            key=lambda o: (o.rank_score, -o.med_val20),
        )
        for o in leftovers:
            if len(chosen) >= free_slots:
                break
            if o.symbol not in chosen_syms:
                chosen.append(o)
                chosen_syms.add(o.symbol)

        pending_orders = chosen

    eq_df = pd.DataFrame(equity_rows).set_index("Date")
    return trades, eq_df


# ---------------------------------------------------------------------------
# Metrics & Telegram Reporter
# ---------------------------------------------------------------------------

def profit_factor(pnls: Sequence[float]) -> float:
    arr = np.asarray(pnls, dtype=float)
    if len(arr) == 0:
        return 0.0
    wins = arr[arr > 0].sum()
    losses = -arr[arr < 0].sum()
    if losses == 0.0:
        return float("inf") if wins > 0 else 0.0
    return float(wins / losses)


def ex_top5_pf(pnls: Sequence[float]) -> float:
    if len(pnls) <= 5:
        return 0.0
    return profit_factor(sorted(pnls)[:-5])


def cagr_and_maxdd(eq: pd.Series) -> Tuple[float, float, float]:
    if len(eq) < 2:
        return 0.0, 0.0, 0.0
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-6)
    cagr = (float(eq.iloc[-1]) / float(eq.iloc[0])) ** (1.0 / years) - 1.0
    peak = eq.cummax()
    max_dd = float(((eq / peak) - 1.0).min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
    return cagr, max_dd, calmar


def summarize_variant(
    name: str,
    trades: List[TradeRecord],
    eq_df: pd.DataFrame,
    oos_start: str,
) -> Dict[str, object]:
    net_pnls = [t.net_pnl for t in trades]
    gross_pnls = [t.gross_pnl for t in trades]
    frictions = [t.total_friction for t in trades]

    oos_ts = pd.Timestamp(oos_start)
    oos_trades = [t for t in trades if t.exit_date >= oos_ts]
    oos_eq = eq_df[eq_df.index >= oos_ts]["Equity"]

    full_cagr, full_dd, full_calmar = cagr_and_maxdd(eq_df["Equity"])
    oos_cagr, oos_dd, _ = cagr_and_maxdd(oos_eq) if len(oos_eq) >= 2 else (0.0, 0.0, 0.0)

    fa_trades = [t for t in trades if t.is_fallen_angel]
    fa_net = sum(t.net_pnl for t in fa_trades)

    return {
        "Variant": name,
        "Trades": len(trades),
        "Gross_PF": round(profit_factor(gross_pnls), 3),
        "Net_PF": round(profit_factor(net_pnls), 3),
        "ExTop5_Net_PF": round(ex_top5_pf(net_pnls), 3),
        "OOS_Trades": len(oos_trades),
        "OOS_Net_PF": round(profit_factor([t.net_pnl for t in oos_trades]), 3),
        "CAGR_Pct": round(full_cagr * 100.0, 2),
        "MaxDD_Pct": round(full_dd * 100.0, 2),
        "Calmar": round(full_calmar, 2),
        "OOS_CAGR_Pct": round(oos_cagr * 100.0, 2),
        "OOS_MaxDD_Pct": round(oos_dd * 100.0, 2),
        "Total_Friction_INR": round(sum(frictions), 0),
        "Final_Equity_INR": round(float(eq_df["Equity"].iloc[-1]), 0),
        "FA_Trades": len(fa_trades),
        "FA_Net_PnL_INR": round(fa_net, 0),
    }


def send_telegram_report(summary_rows: List[Dict[str, object]], gates: Dict[str, bool]) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_ID", "").strip()
    if not token or not chat_id:
        print("[INFO] Telegram env vars not set; skipping notification.")
        return

    lines = ["*Kotegawa Dual-Engine CNC Falsification*"]
    for r in summary_rows:
        lines.append(
            f"• `{r['Variant']}`: N={r['Trades']} | NetPF={r['Net_PF']} | "
            f"ExTop5={r['ExTop5_Net_PF']} | OOS_PF={r['OOS_Net_PF']} | "
            f"CAGR={r['CAGR_Pct']}% | DD={r['MaxDD_Pct']}%"
        )
    lines.append("\n*Kill Gates*")
    for k, v in gates.items():
        lines.append(f"{'PASS' if v else 'FAIL'} — {k}")

    text = "\n".join(lines)
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = urllib.parse.urlencode(
        {"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}
    ).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=payload, method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status == 200:
                print("[INFO] Telegram summary sent.")
    except Exception as exc:
        print(f"[WARN] Telegram send failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-Contained Dual-Engine Kotegawa CNC Backtest")
    parser.add_argument("--data-dir", type=str, default=None, help="Optional offline directory of CSV/Parquet files")
    parser.add_argument("--combined-file", type=str, default=None, help="Optional offline single multi-symbol file")
    parser.add_argument("--cache-dir", type=str, default="./kotegawa_cache", help="Local Parquet cache for yfinance")
    parser.add_argument("--out-dir", type=str, default="./kotegawa_results", help="Output directory for CSV reports")
    parser.add_argument("--start-date", type=str, default=START_DATE)
    parser.add_argument("--end-date", type=str, default=END_DATE)
    parser.add_argument("--oos-start", type=str, default=OOS_START)
    parser.add_argument("--force-refresh", action="store_true", help="Ignore cache and re-download from yfinance")
    parser.add_argument("--strict-sectors", action="store_true", help="Abort if any symbol is unmapped in SECTOR_MAP")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    equities, index_df, cash_df = load_universe(
        data_dir=args.data_dir,
        combined_file=args.combined_file,
        cache_dir=Path(args.cache_dir),
        start_date=args.start_date,
        end_date=args.end_date,
        force_refresh=args.force_refresh,
    )

    unmapped = sorted([s for s in equities if s not in SECTOR_MAP])
    if unmapped:
        msg = f"Unmapped symbols ({len(unmapped)}): {', '.join(unmapped[:25])}"
        if args.strict_sectors:
            raise SystemExit(f"[ERROR] {msg}")
        print(f"[WARN] {msg} -> eligible for Engine A only, excluded from Engine B.")

    last_bar, all_dates = build_date_lookup(equities)
    start_ts = pd.Timestamp(args.start_date)
    end_ts = pd.Timestamp(args.end_date)
    sim_dates = [d for d in all_dates if start_ts <= d <= end_ts]
    if len(sim_dates) < 2:
        raise SystemExit("[ERROR] Insufficient simulation dates in requested window.")

    print(
        f"[INFO] Running {len(equities)} equities | "
        f"{sim_dates[0].date()} -> {sim_dates[-1].date()} ({len(sim_dates)} sessions)"
    )

    variants = [
        VariantConfig("A_SOLO", enable_a=True, enable_b=False, slippage_bps=10.0, use_anti_knife=True),
        VariantConfig("B_SOLO", enable_a=False, enable_b=True, slippage_bps=10.0, use_anti_knife=True),
        VariantConfig("DUAL_BASE", enable_a=True, enable_b=True, slippage_bps=10.0, use_anti_knife=True),
        VariantConfig("DUAL_STRESS_15BPS", enable_a=True, enable_b=True, slippage_bps=15.0, use_anti_knife=True),
        VariantConfig("DUAL_NO_KNIFE_ABLATION", enable_a=True, enable_b=True, slippage_bps=10.0, use_anti_knife=False),
    ]

    summary_rows = []
    for cfg in variants:
        trades, eq_df = run_variant(cfg, equities, index_df, cash_df, last_bar, sim_dates)
        row = summarize_variant(cfg.name, trades, eq_df, args.oos_start)
        summary_rows.append(row)

        if cfg.name == "DUAL_BASE":
            eq_df.to_csv(out_dir / "kotegawa_equity_dual_base.csv")
            if trades:
                pd.DataFrame([t.__dict__ for t in trades]).to_csv(
                    out_dir / "kotegawa_trades_dual_base.csv", index=False
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "kotegawa_summary.csv", index=False)

    print("\n=== KOTEGAWA DUAL-ENGINE FALSIFICATION MATRIX ===")
    print(summary_df.to_string(index=False))

    base_row = next(r for r in summary_rows if r["Variant"] == "DUAL_BASE")
    stress_row = next(r for r in summary_rows if r["Variant"] == "DUAL_STRESS_15BPS")

    gates = {
        "Base Net PF > 1.30": float(base_row["Net_PF"]) > 1.30,
        "OOS Net PF > 1.15": float(base_row["OOS_Net_PF"]) > 1.15,
        "Stress 15bps Net PF > 1.10": float(stress_row["Net_PF"]) > 1.10,
        "Ex-Top-5 Net PF > 1.05": float(base_row["ExTop5_Net_PF"]) > 1.05,
    }
    print("\n=== KILL GATES ===")
    for label, passed in gates.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}")

    send_telegram_report(summary_rows, gates)
    print(f"\n[INFO] Saved reports to {out_dir.resolve()}")


if __name__ == "__main__":
    main()