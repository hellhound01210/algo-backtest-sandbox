#!/usr/bin/env python3
"""
Standalone 3-Engine Daily Episodic-Shock Backtester (NSE)
---------------------------------------------------------
Engine 1 : Bullish CNC Delivery (NIFTY 500)
Engine 2 : Bullish F&O Futures (F&O Universe, incl. 0.05% STT & monthly rollover)
Engine 3A: Bearish F&O Single-Stock Shock Breakdowns (Wide vs Fast/Asymmetric exits)
Engine 3B: Broad NIFTY 50 Bear-Regime Index Short (NIFTY < 200-DMA & Breadth < 35%)

Sends mobile-friendly Telegram reports using HTML <pre><code class="language-text">
blocks so Telegram renders the native COPY CODE button.
"""

import argparse
import html
import io
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# -----------------------------
# Configuration & Realistic FY27 Costs
# -----------------------------
INITIAL_CAPITAL = 500_000.0
RISK_PER_TRADE_PCT = 0.01       # 1% capital risked per trade
MAX_POS_ALLOC_PCT = 0.12        # Cap single position at 12% of equity
MAX_CONCURRENT_SLOTS = 8        # Max simultaneous trades per side

# Friction models (round-trip % unless noted)
CNC_RT_COST = 0.0045            # 0.20% STT (buy+sell) + 0.05% charges + 0.20% RT slippage
FUT_LONG_RT_COST = 0.0028       # 0.05% sell STT + 0.03% charges + 0.20% RT slippage
FUT_SHORT_RT_COST = 0.0038      # 0.05% sell STT + 0.03% charges + 0.30% RT slippage (squeeze risk)
FUT_INDEX_RT_COST = 0.0017      # 0.05% sell STT + 0.02% charges + 0.10% RT slippage
FUT_MONTHLY_ROLL_COST = 0.0010  # 0.05% roll STT + 0.05% spread every 21 trading days
GAP_EXTRA_SLIPPAGE = 0.0025     # Extra slippage when price gaps directly through hard stop

# Fallback liquid F&O stocks if NSE blocks GitHub Actions datacenter IP
FALLBACK_FNO = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL",
    "ITC", "KOTAKBANK", "LT", "AXISBANK", "BAJFINANCE", "MARUTI", "SUNPHARMA",
    "TITAN", "ADANIENT", "ADANIPORTS", "HCLTECH", "WIPRO", "NTPC", "ONGC",
    "TATAMOTORS", "TATASTEEL", "JSWSTEEL", "HINDALCO", "M&M", "BAJAJ-AUTO",
    "EICHERMOT", "DRREDDY", "CIPLA", "DIVISLAB", "LUPIN", "AUROPHARMA",
    "INDUSINDBK", "FEDERALBNK", "BANKBARODA", "PNB", "CANBK", "IDFCFIRSTB",
    "RBLBANK", "BANDHANBNK", "AUBANK", "CHOLAFIN", "SHRIRAMFIN", "MUTHOOTFIN",
    "MANAPPURAM", "LICHSGFIN", "PFC", "RECLTD", "IRCTC", "HAL", "BEL", "BHEL",
    "SIEMENS", "ABB", "CUMMINSIND", "TRENT", "DLF", "GODREJPROP", "OBEROIRLTY",
    "INDIGO", "DIXON", "COFORGE", "PERSISTENT", "MPHASIS", "LTIM", "TECHM",
    "POLYCAB", "HAVELLS", "VOLTAS", "CROMPTON", "TATAPOWER", "POWERGRID",
    "COALINDIA", "BPCL", "IOC", "GAIL", "IGL", "MGL", "UPL", "PIIND", "SRF",
    "DEEPAKNTR", "NAVINFLUOR", "AARTIIND", "ASHOKLEY", "TVSMOTOR", "HEROMOTOCO",
    "BHARATFORG", "MOTHERSON", "BALKRISIND", "MRF", "APOLLOTYRE", "JUBLFOOD",
    "UNITDSPR", "DABUR", "GODREJCP", "MARICO", "COLPAL", "BRITANNIA", "NESTLEIND",
    "TATACONSUM", "HINDUNILVR", "ASIANPAINT", "BERGEPAINT", "PIDILITIND",
    "ULTRACEMCO", "AMBUJACEM", "ACC", "SHREECEM", "DALBHARAT", "GRASIM",
    "ZEEL", "SUNTV", "PVRINOX", "IDEA", "INDUSTOWER", "SAIL", "NMDC", "VEDL",
    "NATIONALUM", "JINDALSTEL", "HINDPETRO", "BIOCON", "GLENMARK", "LAURUSLABS",
    "GRANULES", "ALKEM", "TORNTPHARM", "APOLLOHOSP", "SYNGENE", "METROPOLIS",
    "LALPATHLAB", "IPCALAB", "ZYDUSLIFE", "EXIDEIND", "AMARAJABAT", "BATAINDIA",
    "PAGEIND", "ABFRL", "MCX", "BSE", "CDSL", "ANGELONE", "IEX", "SBICARD",
    "SBILIFE", "HDFCLIFE", "ICICIPRULI", "ICICIGI", "HDFCAMC", "MFSL",
    "BAJAJFINSV", "PATANJALI", "CUPID", "KPITTECH", "TATACOMM", "TATAELXSI",
    "SONACOMS", "KALYANKJIL", "ZOMATO", "PAYTM", "NYKAA", "POLICYBZR", "DELHIVERY"
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


@dataclass
class Trade:
    ticker: str
    side: str          # "LONG" or "SHORT"
    engine: str
    strategy: str
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    initial_sl: float
    risk_pct: float    # Initial risk % (e.g. 0.08 = 8%)
    gross_ret: float
    net_ret: float
    r_mult: float
    hold_days: int
    exit_reason: str


# -----------------------------
# Universe Fetching
# -----------------------------
def fetch_nifty500_symbols(local_csv: Optional[str] = None) -> Tuple[List[str], str]:
    if local_csv and os.path.exists(local_csv):
        df = pd.read_csv(local_csv)
        col = [c for c in df.columns if c.strip().lower() == "symbol"][0]
        syms = sorted(df[col].dropna().astype(str).str.strip().unique().tolist())
        return syms, f"local:{local_csv}"

    url = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        col = [c for c in df.columns if c.strip().lower() == "symbol"][0]
        syms = sorted(df[col].dropna().astype(str).str.strip().unique().tolist())
        syms = [s for s in syms if not s.startswith("DUMMY")]
        if len(syms) >= 400:
            return syms, "nsearchives:ind_nifty500list.csv"
    except Exception as e:
        print(f"[WARN] Could not fetch NIFTY 500 CSV from nsearchives: {e}")

    return sorted(list(set(FALLBACK_FNO))), "fallback:fno_core"


def fetch_fno_symbols(local_csv: Optional[str] = None) -> Tuple[List[str], str]:
    if local_csv and os.path.exists(local_csv):
        df = pd.read_csv(local_csv)
        col = [c for c in df.columns if "symbol" in c.strip().lower()][0]
        syms = sorted(df[col].dropna().astype(str).str.strip().unique().tolist())
        return syms, f"local:{local_csv}"

    # Source 1: nsearchives fo_mktlots.csv
    url_lots = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
    try:
        r = requests.get(url_lots, headers=HEADERS, timeout=20)
        if r.status_code == 200 and "SYMBOL" in r.text.upper():
            df = pd.read_csv(io.StringIO(r.text))
            sym_col = [c for c in df.columns if "SYMBOL" in c.strip().upper()][0]
            raw = df[sym_col].dropna().astype(str).str.strip().unique().tolist()
            skip_idx = {
                "SYMBOL", "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY",
                "NIFTYNXT50", "NIFTYIT", ""
            }
            syms = sorted([s for s in raw if s.upper() not in skip_idx and " " not in s])
            if len(syms) >= 120:
                return syms, "nsearchives:fo_mktlots.csv"
    except Exception as e:
        print(f"[WARN] fo_mktlots.csv fetch failed: {e}")

    # Source 2: NSE JSON API
    try:
        sess = requests.Session()
        sess.headers.update(HEADERS)
        sess.get("https://www.nseindia.com", timeout=10)
        r = sess.get(
            "https://www.nseindia.com/api/equity-stockIndices?index=SECURITIES%20IN%20F%26O",
            timeout=15,
        )
        if r.status_code == 200:
            data = r.json().get("data", [])
            syms = sorted([
                row["symbol"].strip()
                for row in data
                if row.get("symbol") and row.get("priority", 0) != 1
            ])
            if len(syms) >= 120:
                return syms, "nse_api:SECURITIES_IN_FO"
    except Exception as e:
        print(f"[WARN] NSE F&O JSON API fetch failed: {e}")

    return sorted(list(set(FALLBACK_FNO))), "fallback:curated_fno_170"


# -----------------------------
# Data Download & Indicator Prep
# -----------------------------
def download_ohlcv_batches(
    symbols: List[str], years: int = 5, batch_size: int = 80
) -> Dict[str, pd.DataFrame]:
    period_str = f"{years + 1}y"  # Extra year for 200-DMA warmup
    ns_tickers = [f"{s}.NS" for s in symbols]
    data_map: Dict[str, pd.DataFrame] = {}

    print(f"[INFO] Downloading {len(ns_tickers)} NSE stocks ({period_str}) in batches of {batch_size}...")
    for i in range(0, len(ns_tickers), batch_size):
        batch = ns_tickers[i : i + batch_size]
        try:
            raw = yf.download(
                batch,
                period=period_str,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if raw is None or raw.empty:
                continue

            if isinstance(raw.columns, pd.MultiIndex):
                available = set(raw.columns.get_level_values(0))
                for t in batch:
                    if t not in available:
                        continue
                    df = raw[t].copy()
                    df = clean_ohlcv(df)
                    if len(df) >= 260:
                        data_map[t.replace(".NS", "")] = df
            else:
                # Single ticker fallback
                df = clean_ohlcv(raw.copy())
                if len(df) >= 260:
                    data_map[batch[0].replace(".NS", "")] = df
        except Exception as e:
            print(f"[WARN] Batch {i}-{i+len(batch)} error: {e}")
        time.sleep(0.4)

    print(f"[INFO] Successfully loaded {len(data_map)} valid stock histories.")
    return data_map


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()
    df = df[needed].copy()
    for c in needed:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Close"] > 0) & (df["Open"] > 0) & (df["High"] >= df["Low"])]
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"]

    df["prev_close"] = c.shift(1)
    df["ret_1d"] = c / df["prev_close"] - 1.0
    df["dma10"] = c.rolling(10).mean()
    df["dma20"] = c.rolling(20).mean()
    df["dma50"] = c.rolling(50).mean()
    df["dma200"] = c.rolling(200).mean()

    tr = pd.concat(
        [(h - l), (h - df["prev_close"]).abs(), (l - df["prev_close"]).abs()],
        axis=1,
    ).max(axis=1)
    df["atr14"] = tr.rolling(14).mean()
    df["vol_ma20"] = v.shift(1).rolling(20).mean()
    df["rvol"] = v / df["vol_ma20"].replace(0, np.nan)
    df["turnover_cr"] = (c * v) / 1e7

    day_range = (h - l).replace(0, np.nan)
    df["range_pos"] = (c - l) / day_range

    # 14-day RSI (Wilder-style EMA)
    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi14"] = 100.0 - (100.0 / (1.0 + rs))
    return df


def build_nifty_and_breadth(
    stock_map: Dict[str, pd.DataFrame], years: int = 5
) -> pd.DataFrame:
    raw = yf.download("^NSEI", period=f"{years + 1}y", interval="1d", auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    nifty = add_indicators(clean_ohlcv(raw))

    # Build daily market breadth (% of loaded universe closing above 50-DMA)
    above_50 = {}
    valid_50 = {}
    for sym, df in stock_map.items():
        if "dma50" not in df.columns:
            continue
        cond_valid = df["dma50"].notna()
        above_50[sym] = (df["Close"] > df["dma50"]).where(cond_valid)
        valid_50[sym] = cond_valid.astype(float)

    above_df = pd.DataFrame(above_50)
    valid_df = pd.DataFrame(valid_50)
    breadth = (above_df.sum(axis=1) / valid_df.sum(axis=1).replace(0, np.nan)) * 100.0
    nifty["breadth_50"] = breadth.reindex(nifty.index).ffill()
    return nifty


# -----------------------------
# Trade Simulation Engines (Single-Stock)
# -----------------------------
def simulate_stock_trades(
    ticker: str,
    df: pd.DataFrame,
    start_cutoff: pd.Timestamp,
    side: str,
    engine_name: str,
    strategy: str,
    rt_cost: float,
    monthly_roll_cost: float,
    max_sl_pct: float = 0.12,
    min_turnover_cr: float = 5.0,
) -> List[Trade]:
    """
    Zero-lookahead trade simulation:
      - Signal on day i (Close)
      - Entry on day i+1 (Open)
      - Hard/ATR stops checked intraday (Low/High), respecting open gaps
      - DMA close exits executed on next day's Open
    """
    trades: List[Trade] = []
    n = len(df)
    if n < 220:
        return trades

    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    atrs = df["atr14"].values
    rets = df["ret_1d"].values
    rvols = df["rvol"].values
    rpos = df["range_pos"].values
    tcr = df["turnover_cr"].values
    d10 = df["dma10"].values
    d20 = df["dma20"].values
    d50 = df["dma50"].values
    rsis = df["rsi14"].values
    dates = df.index

    i = 200
    while i < n - 2:
        if dates[i] < start_cutoff:
            i += 1
            continue

        if np.isnan(atrs[i]) or np.isnan(rvols[i]) or np.isnan(rpos[i]) or np.isnan(d50[i]):
            i += 1
            continue

        atr_move = (closes[i] - closes[i - 1]) / atrs[i] if atrs[i] > 0 else 0.0

        # Episodic shock detection on day i
        if side == "LONG":
            is_shock = (
                (rets[i] >= 0.06 or atr_move >= 2.5)
                and rvols[i] >= 3.0
                and rpos[i] >= 0.70
                and closes[i] > d50[i]
                and tcr[i] >= min_turnover_cr
            )
        else:
            is_shock = (
                (rets[i] <= -0.06 or atr_move <= -2.5)
                and rvols[i] >= 3.0
                and rpos[i] <= 0.30
                and tcr[i] >= min_turnover_cr
            )

        if not is_shock:
            i += 1
            continue

        entry_idx = i + 1
        entry_price = opens[entry_idx]
        if entry_price <= 0:
            i += 1
            continue

        # Anchor hard SL to event-day extreme, capped at max_sl_pct
        if side == "LONG":
            raw_sl = lows[i] * 0.995
            sl = max(raw_sl, entry_price * (1.0 - max_sl_pct))
            # Skip if already gapped below stop or extended > 8% above signal close
            if entry_price <= sl * 1.01 or entry_price > closes[i] * 1.08:
                i += 1
                continue
            risk_pct = (entry_price - sl) / entry_price
        else:
            raw_sl = highs[i] * 1.005
            sl = min(raw_sl, entry_price * (1.0 + max_sl_pct))
            # Skip if already gapped above stop or gapped down > 8% past signal close
            if entry_price >= sl * 0.99 or entry_price < closes[i] * 0.92:
                i += 1
                continue
            risk_pct = (sl - entry_price) / entry_price

        if risk_pct < 0.02:
            risk_pct = 0.02

        # Walk forward day by day
        peak_close = entry_price
        trough_close = entry_price
        current_sl = sl
        half_booked = False
        half_gross_ret = 0.0
        exit_idx = n - 1
        exit_price = closes[n - 1]
        exit_reason = "EOD_END"
        pending_dma_exit = False

        for j in range(entry_idx, n):
            # Execute pending next-open DMA exit
            if pending_dma_exit:
                exit_idx = j
                exit_price = opens[j]
                exit_reason = f"{strategy}_DMA"
                break

            # 1) Check hard / trailing stop hit (skip open check on entry bar's exact open)
            if side == "LONG":
                if j > entry_idx and opens[j] <= current_sl:
                    exit_idx = j
                    exit_price = opens[j] * (1.0 - GAP_EXTRA_SLIPPAGE)
                    exit_reason = "GAP_SL"
                    break
                if lows[j] <= current_sl:
                    exit_idx = j
                    exit_price = current_sl
                    exit_reason = "HARD_OR_TRAIL_SL"
                    break
            else:
                if j > entry_idx and opens[j] >= current_sl:
                    exit_idx = j
                    exit_price = opens[j] * (1.0 + GAP_EXTRA_SLIPPAGE)
                    exit_reason = "GAP_SL"
                    break
                if highs[j] >= current_sl:
                    exit_idx = j
                    exit_price = current_sl
                    exit_reason = "HARD_OR_TRAIL_SL"
                    break

            # 2) Partial booking for FreeRoll / PanicBook50
            if strategy == "FreeRoll_50_DMA20" and side == "LONG" and not half_booked:
                target_2r = entry_price * (1.0 + 2.0 * risk_pct)
                if highs[j] >= target_2r:
                    half_booked = True
                    half_gross_ret = (target_2r - entry_price) / entry_price
                    current_sl = max(current_sl, entry_price * 1.002)

            if strategy == "PanicBook50_DMA10" and side == "SHORT" and not half_booked:
                target_2r = entry_price * (1.0 - 2.0 * risk_pct)
                if lows[j] <= target_2r:
                    half_booked = True
                    half_gross_ret = (entry_price - target_2r) / entry_price
                    current_sl = min(current_sl, entry_price * 0.998)
                elif not np.isnan(rsis[j]) and rsis[j] < 20.0 and closes[j] < entry_price * 0.95:
                    half_booked = True
                    half_gross_ret = (entry_price - closes[j]) / entry_price
                    current_sl = min(current_sl, entry_price * 0.998)

            # 3) Update trailing stops on close for next session
            peak_close = max(peak_close, closes[j])
            trough_close = min(trough_close, closes[j])
            cur_atr = atrs[j] if not np.isnan(atrs[j]) else atrs[i]

            if strategy == "ATR_3.5x":
                if side == "LONG":
                    current_sl = max(current_sl, peak_close - 3.5 * cur_atr)
                else:
                    current_sl = min(current_sl, trough_close + 3.5 * cur_atr)

            elif strategy == "DMA20":
                if side == "LONG" and not np.isnan(d20[j]) and closes[j] < d20[j]:
                    pending_dma_exit = True
                elif side == "SHORT" and not np.isnan(d20[j]) and closes[j] > d20[j]:
                    pending_dma_exit = True

            elif strategy == "DMA50":
                if side == "LONG" and not np.isnan(d50[j]) and closes[j] < d50[j]:
                    pending_dma_exit = True
                elif side == "SHORT" and not np.isnan(d50[j]) and closes[j] > d50[j]:
                    pending_dma_exit = True

            elif strategy == "DMA10":
                if side == "SHORT" and not np.isnan(d10[j]) and closes[j] > d10[j]:
                    pending_dma_exit = True

            elif strategy == "FreeRoll_50_DMA20":
                if not np.isnan(d20[j]) and closes[j] < d20[j]:
                    pending_dma_exit = True

            elif strategy == "PanicBook50_DMA10":
                if not np.isnan(d10[j]) and closes[j] > d10[j]:
                    pending_dma_exit = True

        # Compute gross & net returns
        if side == "LONG":
            rem_gross = (exit_price - entry_price) / entry_price
        else:
            rem_gross = (entry_price - exit_price) / entry_price

        gross_ret = 0.5 * half_gross_ret + 0.5 * rem_gross if half_booked else rem_gross
        hold_days = max(1, exit_idx - entry_idx)
        rolls = hold_days // 21
        total_cost = rt_cost + (rolls * monthly_roll_cost)
        net_ret = gross_ret - total_cost
        r_mult = net_ret / risk_pct

        trades.append(
            Trade(
                ticker=ticker,
                side=side,
                engine=engine_name,
                strategy=strategy,
                signal_date=dates[i],
                entry_date=dates[entry_idx],
                exit_date=dates[exit_idx],
                entry_price=float(entry_price),
                exit_price=float(exit_price),
                initial_sl=float(sl),
                risk_pct=float(risk_pct),
                gross_ret=float(gross_ret),
                net_ret=float(net_ret),
                r_mult=float(r_mult),
                hold_days=int(hold_days),
                exit_reason=exit_reason,
            )
        )
        i = exit_idx + 1  # No re-entry while already in the same stock

    return trades


# -----------------------------
# Engine 3B: Broad NIFTY Bear-Regime Short
# -----------------------------
def simulate_nifty_bear_regime(nifty: pd.DataFrame, start_cutoff: pd.Timestamp) -> List[Trade]:
    """
    Short NIFTY Futures when:
      - Close < 200-DMA AND Breadth (% > 50-DMA) < 35%
    Exit at next Open when:
      - Close > 50-DMA OR Breadth > 50%, OR protective 3.0x ATR trailing stop hits.
    """
    trades: List[Trade] = []
    n = len(nifty)
    opens = nifty["Open"].values
    highs = nifty["High"].values
    closes = nifty["Close"].values
    d50 = nifty["dma50"].values
    d200 = nifty["dma200"].values
    atrs = nifty["atr14"].values
    b50 = nifty["breadth_50"].values
    dates = nifty.index

    i = 200
    while i < n - 2:
        if dates[i] < start_cutoff:
            i += 1
            continue
        if np.isnan(d200[i]) or np.isnan(b50[i]) or np.isnan(atrs[i]):
            i += 1
            continue

        if closes[i] < d200[i] and b50[i] < 35.0:
            entry_idx = i + 1
            entry_price = opens[entry_idx]
            sl = entry_price + 3.0 * atrs[i]
            risk_pct = max(0.02, (sl - entry_price) / entry_price)
            trough_close = entry_price
            current_sl = sl
            exit_idx = n - 1
            exit_price = closes[n - 1]
            exit_reason = "EOD_END"
            pending_exit = False

            for j in range(entry_idx, n):
                if pending_exit:
                    exit_idx = j
                    exit_price = opens[j]
                    exit_reason = "REGIME_RECOVER"
                    break
                if j > entry_idx and opens[j] >= current_sl:
                    exit_idx = j
                    exit_price = opens[j] * (1.0 + 0.001)
                    exit_reason = "GAP_SL"
                    break
                if highs[j] >= current_sl:
                    exit_idx = j
                    exit_price = current_sl
                    exit_reason = "ATR_TRAIL_SL"
                    break

                trough_close = min(trough_close, closes[j])
                cur_atr = atrs[j] if not np.isnan(atrs[j]) else atrs[i]
                current_sl = min(current_sl, trough_close + 3.0 * cur_atr)

                if (not np.isnan(d50[j]) and closes[j] > d50[j]) or (
                    not np.isnan(b50[j]) and b50[j] > 50.0
                ):
                    pending_exit = True

            gross_ret = (entry_price - exit_price) / entry_price
            hold_days = max(1, exit_idx - entry_idx)
            rolls = hold_days // 21
            net_ret = gross_ret - (FUT_INDEX_RT_COST + rolls * 0.0008)
            r_mult = net_ret / risk_pct

            trades.append(
                Trade(
                    ticker="NIFTY_FUT",
                    side="SHORT",
                    engine="E3B_NIFTY_BEAR",
                    strategy="BearRegime_200DMA",
                    signal_date=dates[i],
                    entry_date=dates[entry_idx],
                    exit_date=dates[exit_idx],
                    entry_price=float(entry_price),
                    exit_price=float(exit_price),
                    initial_sl=float(sl),
                    risk_pct=float(risk_pct),
                    gross_ret=float(gross_ret),
                    net_ret=float(net_ret),
                    r_mult=float(r_mult),
                    hold_days=int(hold_days),
                    exit_reason=exit_reason,
                )
            )
            i = exit_idx + 1
        else:
            i += 1
    return trades


# -----------------------------
# Metrics & Portfolio Equity Curve
# -----------------------------
def compute_trade_stats(trades: List[Trade]) -> Dict[str, float]:
    if not trades:
        return {
            "n": 0, "wr": 0.0, "pf": 0.0, "pf_ex5": 0.0,
            "payoff": 0.0, "avg_r": 0.0, "med_ret": 0.0, "avg_hold": 0.0
        }

    rs = np.array([t.r_mult for t in trades], dtype=float)
    rets = np.array([t.net_ret for t in trades], dtype=float)
    holds = np.array([t.hold_days for t in trades], dtype=float)

    wins = rs[rs > 0]
    losses = rs[rs <= 0]
    wr = (len(wins) / len(rs)) * 100.0
    gross_win = wins.sum() if len(wins) else 0.0
    gross_loss = abs(losses.sum()) if len(losses) else 0.0
    pf = gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

    # PF excluding top 5 winners (outlier dependency test)
    if len(rs) > 5:
        rs_sorted = np.sort(rs)[:-5]
        w2 = rs_sorted[rs_sorted > 0].sum()
        l2 = abs(rs_sorted[rs_sorted <= 0].sum())
        pf_ex5 = w2 / l2 if l2 > 0 else (99.0 if w2 > 0 else 0.0)
    else:
        pf_ex5 = pf

    avg_w = wins.mean() if len(wins) else 0.0
    avg_l = abs(losses.mean()) if len(losses) else 0.0
    payoff = avg_w / avg_l if avg_l > 0 else 0.0

    return {
        "n": len(trades),
        "wr": wr,
        "pf": pf,
        "pf_ex5": pf_ex5,
        "payoff": payoff,
        "avg_r": float(rs.mean()),
        "med_ret": float(np.median(rets) * 100.0),
        "avg_hold": float(holds.mean()),
    }


def simulate_portfolio(
    trades: List[Trade],
    all_dates: pd.DatetimeIndex,
    max_slots: int = MAX_CONCURRENT_SLOTS,
    risk_pct_cap: float = RISK_PER_TRADE_PCT,
    max_alloc: float = MAX_POS_ALLOC_PCT,
) -> Dict[str, float]:
    """
    Event-driven fixed-risk portfolio simulator with realistic slot limits.
    """
    if not trades:
        return {"ret_pct": 0.0, "cagr": 0.0, "max_dd": 0.0, "taken": 0, "pf": 0.0}

    sorted_trades = sorted(trades, key=lambda t: (t.entry_date, t.ticker))
    equity = INITIAL_CAPITAL
    peak_eq = equity
    max_dd = 0.0

    active: List[Tuple[Trade, float]] = []  # (trade, allocated_rupees)
    taken_pnls: List[float] = []
    t_idx = 0
    total_t = len(sorted_trades)

    for dt in all_dates:
        # 1) Close trades exiting on or before dt
        still_active = []
        for tr, alloc in active:
            if tr.exit_date <= dt:
                pnl = alloc * tr.net_ret
                equity += pnl
                taken_pnls.append(pnl)
            else:
                still_active.append((tr, alloc))
        active = still_active

        # 2) Open new trades entering on dt
        while t_idx < total_t and sorted_trades[t_idx].entry_date <= dt:
            cand = sorted_trades[t_idx]
            t_idx += 1
            if cand.entry_date < dt:
                continue
            if len(active) >= max_slots:
                continue
            if any(a[0].ticker == cand.ticker for a in active):
                continue

            # Size by 1% equity risk, capped at max_alloc of equity
            risk_rupees = equity * risk_pct_cap
            alloc = min(risk_rupees / max(cand.risk_pct, 0.02), equity * max_alloc)
            if alloc > 0:
                active.append((cand, alloc))

        peak_eq = max(peak_eq, equity)
        dd = (peak_eq - equity) / peak_eq * 100.0 if peak_eq > 0 else 0.0
        max_dd = max(max_dd, dd)

    # Flush remaining open trades
    for tr, alloc in active:
        pnl = alloc * tr.net_ret
        equity += pnl
        taken_pnls.append(pnl)

    peak_eq = max(peak_eq, equity)
    max_dd = max(max_dd, (peak_eq - equity) / peak_eq * 100.0 if peak_eq > 0 else 0.0)

    ret_pct = (equity / INITIAL_CAPITAL - 1.0) * 100.0
    yrs = max(0.5, (all_dates[-1] - all_dates[0]).days / 365.25)
    cagr = ((equity / INITIAL_CAPITAL) ** (1.0 / yrs) - 1.0) * 100.0 if equity > 0 else -100.0

    arr = np.array(taken_pnls, dtype=float)
    gw = arr[arr > 0].sum() if len(arr) else 0.0
    gl = abs(arr[arr <= 0].sum()) if len(arr) else 0.0
    pf = gw / gl if gl > 0 else (99.0 if gw > 0 else 0.0)

    return {
        "ret_pct": float(ret_pct),
        "cagr": float(cagr),
        "max_dd": float(max_dd),
        "taken": len(taken_pnls),
        "pf": float(pf),
        "end_eq": float(equity),
    }


# -----------------------------
# Telegram Sender with Native COPY CODE Button
# -----------------------------
def send_telegram_code_blocks(report_text: str, max_chars: int = 3600) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_ID", "").strip()
    if not token or not chat_id:
        print("[INFO] TELEGRAM_BOT_TOKEN / TELEGRAM_ID not set; skipping Telegram delivery.")
        return

    # Split cleanly on line boundaries so every chunk renders a clean COPY CODE block
    lines = report_text.splitlines()
    chunks: List[str] = []
    cur_lines: List[str] = []
    cur_len = 0

    for ln in lines:
        add_len = len(ln) + 1
        if cur_lines and cur_len + add_len > max_chars:
            chunks.append("\n".join(cur_lines))
            cur_lines = [ln]
            cur_len = add_len
        else:
            cur_lines.append(ln)
            cur_len += add_len
    if cur_lines:
        chunks.append("\n".join(cur_lines))

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for idx, chunk in enumerate(chunks, 1):
        safe_body = html.escape(chunk)
        # language-text triggers Telegram's native "Text" header + "COPY CODE" button
        payload = {
            "chat_id": chat_id,
            "text": f'<pre><code class="language-text">{safe_body}</code></pre>',
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        try:
            r = requests.post(url, json=payload, timeout=20)
            if r.status_code != 200:
                print(f"[WARN] Telegram chunk {idx}/{len(chunks)} failed: {r.status_code} {r.text}")
            else:
                print(f"[INFO] Sent Telegram COPY CODE chunk {idx}/{len(chunks)}")
        except Exception as e:
            print(f"[WARN] Telegram send error on chunk {idx}: {e}")
        time.sleep(0.5)


# -----------------------------
# Formatting Helpers
# -----------------------------
def fmt_stat_line(label: str, st: Dict[str, float]) -> str:
    return (
        f"{label:<16} N={st['n']:<4} WR={st['wr']:4.1f}% "
        f"PF={st['pf']:4.2f} (ex5={st['pf_ex5']:4.2f}) "
        f"Pay={st['payoff']:4.2f} AvgR={st['avg_r']:+5.2f} Hold={st['avg_hold']:4.1f}d"
    )


def format_top_trades(trades: List[Trade], top_n: int = 5) -> List[str]:
    out = []
    for t in sorted(trades, key=lambda x: x.r_mult, reverse=True)[:top_n]:
        out.append(
            f"  {t.ticker:<11} {t.entry_date.strftime('%Y-%m-%d')}->{t.exit_date.strftime('%Y-%m-%d')} "
            f"Net={t.net_ret*100:+6.1f}% ({t.r_mult:+5.1f}R) [{t.exit_reason}]"
        )
    return out


# -----------------------------
# Main Orchestrator
# -----------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="NSE 3-Engine Episodic Shock Backtester")
    parser.add_argument("--years", type=int, default=5, help="Lookback years (default: 5)")
    parser.add_argument("--send-telegram", action="store_true", help="Send report to Telegram")
    parser.add_argument("--nifty500-csv", type=str, default="", help="Optional local NIFTY 500 CSV")
    parser.add_argument("--fno-csv", type=str, default="", help="Optional local F&O CSV")
    args = parser.parse_args()

    n500_syms, n500_src = fetch_nifty500_symbols(args.nifty500_csv or None)
    fno_syms, fno_src = fetch_fno_symbols(args.fno_csv or None)

    all_syms = sorted(list(set(n500_syms) | set(fno_syms)))
    print(f"[INFO] NIFTY500={len(n500_syms)} ({n500_src}) | F&O={len(fno_syms)} ({fno_src})")

    stock_map = download_ohlcv_batches(all_syms, years=args.years)
    for sym in list(stock_map.keys()):
        stock_map[sym] = add_indicators(stock_map[sym])

    nifty = build_nifty_and_breadth(stock_map, years=args.years)
    end_dt = nifty.index[-1]
    start_cutoff = end_dt - pd.DateOffset(years=args.years)
    eval_dates = nifty.index[nifty.index >= start_cutoff]

    n500_set = set(n500_syms)
    fno_set = set(fno_syms)

    # --- ENGINE 1: BULLISH CNC (NIFTY 500) ---
    e1_strats = ["ATR_3.5x", "DMA20", "DMA50", "FreeRoll_50_DMA20"]
    e1_trades: Dict[str, List[Trade]] = {s: [] for s in e1_strats}
    for sym, df in stock_map.items():
        if sym not in n500_set:
            continue
        for s in e1_strats:
            e1_trades[s].extend(
                simulate_stock_trades(
                    sym, df, start_cutoff, "LONG", "E1_BULL_CNC", s,
                    rt_cost=CNC_RT_COST, monthly_roll_cost=0.0, max_sl_pct=0.12
                )
            )

    # --- ENGINE 2: BULLISH F&O (F&O UNIVERSE) ---
    e2_strats = ["ATR_3.5x", "DMA20", "DMA50", "FreeRoll_50_DMA20"]
    e2_trades: Dict[str, List[Trade]] = {s: [] for s in e2_strats}
    for sym, df in stock_map.items():
        if sym not in fno_set:
            continue
        for s in e2_strats:
            e2_trades[s].extend(
                simulate_stock_trades(
                    sym, df, start_cutoff, "LONG", "E2_BULL_FNO", s,
                    rt_cost=FUT_LONG_RT_COST, monthly_roll_cost=FUT_MONTHLY_ROLL_COST, max_sl_pct=0.12
                )
            )

    # --- ENGINE 3A: BEARISH F&O SINGLE-STOCK BREAKDOWNS ---
    e3a_strats = ["ATR_3.5x", "DMA20", "DMA10", "PanicBook50_DMA10"]
    e3a_trades: Dict[str, List[Trade]] = {s: [] for s in e3a_strats}
    for sym, df in stock_map.items():
        if sym not in fno_set:
            continue
        for s in e3a_strats:
            cap_sl = 0.10 if "10" in s else 0.12
            e3a_trades[s].extend(
                simulate_stock_trades(
                    sym, df, start_cutoff, "SHORT", "E3A_BEAR_FNO", s,
                    rt_cost=FUT_SHORT_RT_COST, monthly_roll_cost=FUT_MONTHLY_ROLL_COST, max_sl_pct=cap_sl
                )
            )

    # --- ENGINE 3B: BROAD NIFTY BEAR-REGIME SHORT ---
    e3b_trades = simulate_nifty_bear_regime(nifty, start_cutoff)

    # Pick best strategy per engine by PF (with minimum 20 trades)
    def pick_best(tdict: Dict[str, List[Trade]]) -> Tuple[str, List[Trade]]:
        best_s = max(
            tdict.keys(),
            key=lambda s: compute_trade_stats(tdict[s])["pf"] if len(tdict[s]) >= 15 else -1.0,
        )
        return best_s, tdict[best_s]

    best_e1_name, best_e1 = pick_best(e1_trades)
    best_e2_name, best_e2 = pick_best(e2_trades)
    best_e3a_name, best_e3a = pick_best(e3a_trades)

    # Portfolio simulations (Rs 5,00,000 base, 1% risk/trade, max 8 slots)
    p_e1 = simulate_portfolio(best_e1, eval_dates, max_slots=8)
    p_e2 = simulate_portfolio(best_e2, eval_dates, max_slots=8)
    p_e3a = simulate_portfolio(best_e3a, eval_dates, max_slots=6)
    p_e3_all = simulate_portfolio(best_e3a + e3b_trades, eval_dates, max_slots=7)
    p_hybrid = simulate_portfolio(best_e1 + best_e3a + e3b_trades, eval_dates, max_slots=12)

    # NIFTY Buy & Hold benchmark over exact window
    bh_start = nifty.loc[eval_dates[0], "Close"]
    bh_end = nifty.loc[eval_dates[-1], "Close"]
    nifty_bh_ret = (bh_end / bh_start - 1.0) * 100.0

    # Save full trade log CSV as artifact
    all_out = []
    for dct in (e1_trades, e2_trades, e3a_trades):
        for tlist in dct.values():
            all_out.extend(tlist)
    all_out.extend(e3b_trades)
    if all_out:
        pd.DataFrame([t.__dict__ for t in all_out]).to_csv("episodic_backtest_trades.csv", index=False)

    # Build clean monospace report
    lines = [
        f"NSE EPISODIC SHOCK BACKTEST ({args.years}Y)",
        f"Window: {eval_dates[0].strftime('%Y-%m-%d')} to {eval_dates[-1].strftime('%Y-%m-%d')}",
        f"Loaded: {len(stock_map)} stocks | N500={len(n500_set)} | F&O={len(fno_set)}",
        f"Sources: N500({n500_src}) | F&O({fno_src})",
        f"NIFTY 50 Buy&Hold Benchmark: {nifty_bh_ret:+.1f}%",
        "-" * 52,
        "ENGINE 1: BULLISH CNC (NIFTY 500 | 0.45% RT cost)",
    ]
    for s in e1_strats:
        lines.append(fmt_stat_line(s, compute_trade_stats(e1_trades[s])))

    lines += [
        "-" * 52,
        "ENGINE 2: BULLISH F&O (0.28% RT + 0.10%/mo roll)",
    ]
    for s in e2_strats:
        lines.append(fmt_stat_line(s, compute_trade_stats(e2_trades[s])))

    lines += [
        "-" * 52,
        "ENGINE 3A: BEARISH F&O STOCKS (0.38% RT + roll)",
    ]
    for s in e3a_strats:
        lines.append(fmt_stat_line(s, compute_trade_stats(e3a_trades[s])))

    lines += [
        "-" * 52,
        "ENGINE 3B: NIFTY 50 BEAR-REGIME SHORT (<200DMA & B<35%)",
        fmt_stat_line("BearRegime", compute_trade_stats(e3b_trades)),
        "-" * 52,
        "PORTFOLIO SIM (Rs 5L | 1% Risk | Cap 12%/slot)",
        f"Best E1 Bull CNC ({best_e1_name}):",
        f"  Ret={p_e1['ret_pct']:+6.1f}% CAGR={p_e1['cagr']:+5.1f}% MaxDD={p_e1['max_dd']:4.1f}% PF={p_e1['pf']:.2f} (N={p_e1['taken']})",
        f"Best E2 Bull F&O ({best_e2_name}):",
        f"  Ret={p_e2['ret_pct']:+6.1f}% CAGR={p_e2['cagr']:+5.1f}% MaxDD={p_e2['max_dd']:4.1f}% PF={p_e2['pf']:.2f} (N={p_e2['taken']})",
        f"Best E3A Bear Stocks ({best_e3a_name}):",
        f"  Ret={p_e3a['ret_pct']:+6.1f}% CAGR={p_e3a['cagr']:+5.1f}% MaxDD={p_e3a['max_dd']:4.1f}% PF={p_e3a['pf']:.2f} (N={p_e3a['taken']})",
        f"Bear Combined (E3A + NIFTY Regime):",
        f"  Ret={p_e3_all['ret_pct']:+6.1f}% CAGR={p_e3_all['cagr']:+5.1f}% MaxDD={p_e3_all['max_dd']:4.1f}% PF={p_e3_all['pf']:.2f} (N={p_e3_all['taken']})",
        f"HYBRID (Best Bull CNC + Bear Stocks + NIFTY):",
        f"  Ret={p_hybrid['ret_pct']:+6.1f}% CAGR={p_hybrid['cagr']:+5.1f}% MaxDD={p_hybrid['max_dd']:4.1f}% PF={p_hybrid['pf']:.2f} (N={p_hybrid['taken']})",
        "-" * 52,
        f"TOP 5 BULL CNC MONSTERS ({best_e1_name}):",
    ]
    lines.extend(format_top_trades(best_e1, 5))
    lines.append(f"TOP 5 BEAR F&O CRASHES ({best_e3a_name}):")
    lines.extend(format_top_trades(best_e3a, 5))

    report = "\n".join(lines)
    print("\n" + report + "\n")

    if args.send_telegram:
        send_telegram_code_blocks(report)


if __name__ == "__main__":
    main()
