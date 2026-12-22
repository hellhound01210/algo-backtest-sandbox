#!/usr/bin/env python3
"""
Adversarial Backtest Engine v2: NIFTY 500 Momentum with Continuous Drawdown Control
===================================================================================
Replaces tombstoned binary 40% breadth switches (V2/V3 whipsaw failures) with
continuous, non-whipsaw drawdown controls on top of V1_N500_NIFTY:

  - V0_CTRL_N200      : NIFTY 200 + Fallen Angels, NIFTYBEES > SMA200, Top 10 / Hold 20, 10 bps
  - V1_N500_NIFTY     : NIFTY 500 + Fallen Angels, NIFTYBEES > SMA200, Top 10 / Hold 20, 20 bps
  - V1A_VOL_TARGET    : V1 + Continuous 18% Portfolio Vol Target (scales equity 25%-100%, rest LIQUIDBEES)
  - V1B_HALF_THROTTLE : V1 + Soft 50% Exposure Cap when Equal-Weight NIFTY 500 Proxy < SMA200
  - V1C_VOL_AND_HALF  : V1 + Combined min(Vol Target, 50% Equal-Weight Throttle)
  - Stress Runs       : 40 bps/side slippage + Low[t+k] trapped exit + 80% delisting haircut

Adversarial Mechanics:
  1. Point-in-Time Liquidity Gate (20d MDTV >= ₹10 Cr entry / ₹5 Cr hold, 0 zero-vol days in 63d, Price >= ₹20)
  2. Fallen-Angel Injection + Delisting Terminal Haircut (-50% base / -80% stress)
  3. OHLC Circuit-Lock Simulator (rejects Upper-Circuit buys; defers Lower-Circuit sells/trims until unlocked)
  4. Split/Bonus Glitch Guard (masks unadjusted >+40% / <-35% single-day jumps)
  5. FY26-27 NSE Delivery Cost Model (0.10% STT/side + txn + SEBI + 0.015% stamp + GST + ₹15.93 DP/sell)
  6. Strict IS (2013-2024) / Locked OOS (2025-2026) Split & 6 Unchanged Kill Gates
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration Constants
# ---------------------------------------------------------------------------
START_DATE = "2013-01-01"
END_DATE = "2026-12-22"
OOS_START = "2025-01-01"
WINTER_START = "2018-01-01"
WINTER_END = "2019-12-31"
INITIAL_CAPITAL = 500_000.0  # ₹5,00,000

# FY26-27 NSE CNC Delivery Costs
STT_RATE = 0.0010          # 0.10% on both buy and sell
NSE_TXN_RATE = 0.0000325   # 0.00325%
SEBI_RATE = 0.0000010      # ₹10 per crore
STAMP_BUY_RATE = 0.00015   # 0.015% buy side only
GST_RATE = 0.18            # 18% on txn + SEBI
DP_SELL_CHARGE = 15.93     # ₹15.93 flat per sell order

FALLBACK_LIQUID_DAILY_RET = (1.065 ** (1.0 / 252.0)) - 1.0  # 6.5% p.a. fallback

# Mandatory Fallen-Angel Injection (2013-2025 NSE blowups, governance crashes & delistings)
FALLEN_ANGELS: List[str] = [
    "DHFL.NS", "RELCAPITAL.NS", "RCOM.NS", "RELINFRA.NS", "RPOWER.NS",
    "PCJEWELLER.NS", "VAKRANGEE.NS", "JETAIRWAYS.NS", "SINTEX.NS", "HDIL.NS",
    "COFFEEDAY.NS", "FRETAIL.NS", "YESBANK.NS", "IDEA.NS", "BCG.NS",
    "GENSOL.NS", "SUZLON.NS", "JPASSOCIAT.NS", "JPPOWER.NS", "UNITECH.NS",
    "MCLEODRUSS.NS", "SREINFRA.NS", "DISHTV.NS", "ALOKINDS.NS", "WOCKPHARMA.NS",
    "GTLINFRA.NS", "CGPOWER.NS", "INDUSINDBK.NS", "PAYTM.NS", "ZEEL.NS",
    "BANDHANBNK.NS", "RBLBANK.NS", "STLTECH.NS", "TANLA.NS", "IEX.NS",
    "VAIBHAVGBL.NS", "TRIDENT.NS", "NETWORK18.NS", "SADBHAV.NS", "PATELENG.NS",
]

NSE_CSV_URLS = {
    "nifty200": "https://archives.nseindia.com/content/indices/ind_nifty200list.csv",
    "nifty500": "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
}


@dataclass
class VariantConfig:
    name: str
    universe_key: str               # "nifty200" or "nifty500"
    top_k: int = 10
    hold_buffer: int = 20
    use_vol_target: bool = False
    target_vol: float = 0.18        # 18% annualized portfolio vol target
    min_vol_exposure: float = 0.25  # Floor equity allocation when risk-on
    use_ew_half_throttle: bool = False
    ew_throttle_cap: float = 0.50   # 50% equity cap when EW NIFTY 500 < SMA200
    slippage_bps: float = 20.0
    delist_haircut: float = 0.50
    stress_exit_at_low: bool = False


@dataclass
class Position:
    symbol: str
    shares: float
    entry_price: float
    entry_cost: float
    entry_date: pd.Timestamp
    pending_exit: bool = False
    trap_days: int = 0


@dataclass
class TradeRecord:
    symbol: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    gross_pnl: float
    friction: float
    net_pnl: float
    exit_reason: str
    trap_days: int = 0


# ---------------------------------------------------------------------------
# Universe & Data Loading
# ---------------------------------------------------------------------------
def fetch_nse_constituents(index_key: str) -> List[str]:
    url = NSE_CSV_URLS[index_key]
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
            "Accept": "text/csv,*/*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        df = pd.read_csv(io.StringIO(raw))
        sym_col = next((c for c in df.columns if c.strip().lower() == "symbol"), None)
        if not sym_col:
            raise ValueError(f"Symbol column not found in {url}")
        syms = [
            f"{str(s).strip().upper()}.NS"
            for s in df[sym_col].dropna().unique()
            if str(s).strip() and not str(s).strip().startswith("DUMMY")
        ]
        print(f"[UNIVERSE] Fetched {len(syms)} symbols from {index_key}")
        return syms
    except Exception as exc:
        print(f"[WARN] Failed fetching {index_key} CSV ({exc}).")
        return []


def download_ohlcv_bundle(
    symbols: List[str],
    cache_dir: Path,
    start: str = "2011-06-01",
    end: str = END_DATE,
) -> Dict[str, pd.DataFrame]:
    import yfinance as yf  # Imported lazily so --selftest works offline

    cache_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = cache_dir / "nse500_ohlcv_cache.pkl"
    data: Dict[str, pd.DataFrame] = {}

    if bundle_path.exists():
        try:
            data = pd.read_pickle(bundle_path)
            print(f"[CACHE] Loaded {len(data)} symbols from {bundle_path}")
        except Exception as exc:
            print(f"[WARN] Cache load failed ({exc}), re-downloading.")

    missing = [s for s in symbols if s not in data]
    batch_size = 50
    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        print(f"[DOWNLOAD] Batch {i // batch_size + 1}/{(len(missing) + batch_size - 1) // batch_size} ({len(batch)} symbols)")
        try:
            raw = yf.download(
                batch,
                start=start,
                end=end,
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if raw.empty:
                continue
            if len(batch) == 1:
                sym = batch[0]
                df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
                if len(df) >= 20:
                    data[sym] = df
            else:
                top_levels = set(raw.columns.get_level_values(0))
                for sym in batch:
                    if sym not in top_levels:
                        continue
                    df = raw[sym][["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
                    if len(df) >= 20:
                        data[sym] = df
        except Exception as exc:
            print(f"[WARN] Batch download error: {exc}")
        time.sleep(0.5)

    try:
        pd.to_pickle(data, bundle_path)
    except Exception as exc:
        print(f"[WARN] Could not save cache: {exc}")
    return data


# ---------------------------------------------------------------------------
# Precomputation: Split-Glitch Guard, Circuit-Lock Matrix, Equal-Weight Index
# ---------------------------------------------------------------------------
def build_aligned_panels(
    raw_data: Dict[str, pd.DataFrame],
    symbols: List[str],
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> Dict:
    if "NIFTYBEES.NS" in raw_data and len(raw_data["NIFTYBEES.NS"]) > 100:
        all_dates = raw_data["NIFTYBEES.NS"].index.sort_values().unique()
    else:
        all_dates = pd.DatetimeIndex(sorted({d for df in raw_data.values() for d in df.index}))

    if all_dates.tz is not None:
        all_dates = all_dates.tz_localize(None)

    valid_syms = []
    opens, highs, lows, closes, vols = {}, {}, {}, {}, {}
    last_valid_dates: Dict[str, pd.Timestamp] = {}

    for sym in symbols:
        df = raw_data.get(sym)
        if df is None or df.empty:
            continue
        df = df.copy()
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = df[(df["Close"] > 0) & (df["Open"] > 0)]
        if len(df) < 30:
            continue

        ret1d = df["Close"].pct_change()
        glitches = (ret1d > 0.40) | (ret1d < -0.35)
        if int(glitches.sum()) > 3:
            continue

        re = df.reindex(all_dates)
        opens[sym] = re["Open"]
        highs[sym] = re["High"]
        lows[sym] = re["Low"]
        closes[sym] = re["Close"]
        vols[sym] = re["Volume"].fillna(0.0)
        last_valid_dates[sym] = df.index[-1]
        valid_syms.append(sym)

    p_open = pd.DataFrame(opens, index=all_dates)
    p_high = pd.DataFrame(highs, index=all_dates)
    p_low = pd.DataFrame(lows, index=all_dates)
    p_close = pd.DataFrame(closes, index=all_dates)
    p_vol = pd.DataFrame(vols, index=all_dates)

    prev_close = p_close.shift(1)
    ret_1d = (p_close / prev_close) - 1.0
    glitch_mask = (ret_1d > 0.40) | (ret_1d < -0.35)

    locked_ohlc = (p_open == p_high) & (p_high == p_low) & (p_low == p_close) & p_close.notna()
    tight_band = (
        ((p_high - p_low) / p_close < 0.002)
        & (ret_1d.abs() >= 0.048)
        & p_close.notna()
    )
    is_locked = locked_ohlc | tight_band
    locked_up = is_locked & (p_close > prev_close)
    locked_down = is_locked & (p_close < prev_close)

    # Zero-lookahead Equal-Weight Universe Proxy Index (clipped daily returns)
    clean_ret = ret_1d.mask(glitch_mask).clip(-0.20, 0.20)
    ew_daily_ret = clean_ret.mean(axis=1, skipna=True).fillna(0.0)
    ew_index = 100.0 * (1.0 + ew_daily_ret).cumprod()
    ew_sma200 = ew_index.rolling(200, min_periods=200).mean()

    traded_val = p_close * p_vol
    mdtv_20 = traded_val.rolling(20, min_periods=20).median()
    zero_vol_63 = (p_vol <= 0).rolling(63, min_periods=63).sum()
    valid_days_252 = p_close.notna().rolling(252, min_periods=1).sum()
    sma_200 = p_close.rolling(200, min_periods=200).mean()

    mom_6m = (p_close.shift(5) / p_close.shift(126)) - 1.0
    mom_12m = (p_close.shift(5) / p_close.shift(252)) - 1.0
    vol_126 = ret_1d.rolling(126, min_periods=100).std() * math.sqrt(252.0)

    raw_mom = 0.5 * (mom_6m + mom_12m)
    voladj_score = raw_mom / vol_126.replace(0.0, np.nan)
    recent_glitch = glitch_mask.rolling(20, min_periods=1).max().fillna(0.0) > 0
    voladj_score = voladj_score.mask(recent_glitch)

    sim_mask = (all_dates >= pd.Timestamp(start_date)) & (all_dates <= pd.Timestamp(end_date))
    sim_dates = all_dates[sim_mask]

    return {
        "dates": sim_dates,
        "all_dates": all_dates,
        "symbols": valid_syms,
        "open": p_open,
        "high": p_high,
        "low": p_low,
        "close": p_close,
        "mdtv_20": mdtv_20,
        "zero_vol_63": zero_vol_63,
        "valid_days_252": valid_days_252,
        "sma_200": sma_200,
        "vol_126": vol_126,
        "score": voladj_score,
        "locked_up": locked_up,
        "locked_down": locked_down,
        "ew_index": ew_index,
        "ew_sma200": ew_sma200,
        "last_valid_dates": last_valid_dates,
    }


def compute_buy_cost(notional: float, slippage_bps: float) -> float:
    slip = notional * (slippage_bps / 10_000.0)
    stt = notional * STT_RATE
    txn_sebi = notional * (NSE_TXN_RATE + SEBI_RATE)
    gst = txn_sebi * GST_RATE
    stamp = notional * STAMP_BUY_RATE
    return slip + stt + txn_sebi + gst + stamp


def compute_sell_cost(notional: float, slippage_bps: float) -> float:
    slip = notional * (slippage_bps / 10_000.0)
    stt = notional * STT_RATE
    txn_sebi = notional * (NSE_TXN_RATE + SEBI_RATE)
    gst = txn_sebi * GST_RATE
    return slip + stt + txn_sebi + gst + DP_SELL_CHARGE


# ---------------------------------------------------------------------------
# Core Adversarial Backtest Simulator (With Partial Trim / Top-Up for Throttles)
# ---------------------------------------------------------------------------
def run_backtest(
    cfg: VariantConfig,
    panels: Dict,
    nifty_series: pd.Series,
    liquid_series: Optional[pd.Series],
) -> Dict:
    sim_dates: pd.DatetimeIndex = panels["dates"]
    all_dates: pd.DatetimeIndex = panels["all_dates"]
    p_open = panels["open"]
    p_low = panels["low"]
    p_close = panels["close"]
    mdtv_20 = panels["mdtv_20"]
    zero_vol_63 = panels["zero_vol_63"]
    valid_days_252 = panels["valid_days_252"]
    sma_200 = panels["sma_200"]
    vol_126 = panels["vol_126"]
    score_df = panels["score"]
    locked_up = panels["locked_up"]
    locked_down = panels["locked_down"]
    ew_index = panels["ew_index"]
    ew_sma200 = panels["ew_sma200"]
    last_valid_dates = panels["last_valid_dates"]

    nifty_close = nifty_series.reindex(all_dates).ffill()
    nifty_sma200 = nifty_close.rolling(200, min_periods=200).mean()

    if liquid_series is not None and len(liquid_series.dropna()) > 100:
        liq_ret = liquid_series.reindex(all_dates).ffill().pct_change().fillna(FALLBACK_LIQUID_DAILY_RET)
        liq_ret = liq_ret.clip(-0.01, 0.01)
    else:
        liq_ret = pd.Series(FALLBACK_LIQUID_DAILY_RET, index=all_dates)

    month_series = pd.Series(sim_dates, index=sim_dates)
    rebal_signal_dates = set(pd.DatetimeIndex(month_series.groupby([sim_dates.year, sim_dates.month]).last()))

    cash = INITIAL_CAPITAL
    positions: Dict[str, Position] = {}
    trades: List[TradeRecord] = []
    equity_curve: List[Tuple[pd.Timestamp, float]] = []
    daily_eq_vals: List[float] = []

    blocked_buys = 0
    trapped_exits = 0
    max_trap_days = 0
    delist_hits = 0
    total_friction = 0.0
    pending_target_weights: Optional[Dict[str, float]] = None

    final_sim_date = sim_dates[-1]

    for idx, dt in enumerate(sim_dates):
        # 1. Accrue LIQUIDBEES return on idle cash
        if idx > 0 and cash > 0:
            cash *= 1.0 + float(liq_ret.loc[dt])

        # 2. Check delistings on held positions
        for sym in list(positions.keys()):
            pos = positions[sym]
            last_dt = last_valid_dates.get(sym)
            if last_dt is not None and dt > last_dt and last_dt < final_sim_date:
                last_px = float(p_close.loc[last_dt, sym])
                exit_px = last_px * (1.0 - cfg.delist_haircut)
                gross_proceeds = pos.shares * exit_px
                sell_cost = compute_sell_cost(gross_proceeds, cfg.slippage_bps)
                cash += max(0.0, gross_proceeds - sell_cost)
                total_friction += sell_cost
                gross_pnl = (exit_px - pos.entry_price) * pos.shares
                net_pnl = gross_pnl - pos.entry_cost - sell_cost
                trades.append(TradeRecord(sym, pos.entry_date, dt, gross_pnl, pos.entry_cost + sell_cost, net_pnl, "DELIST_HAIRCUT", pos.trap_days))
                del positions[sym]
                delist_hits += 1

        # 3. Execute pending trapped exits at Open[dt]
        for sym in list(positions.keys()):
            pos = positions[sym]
            if not pos.pending_exit:
                continue
            opx = p_open.loc[dt, sym]
            lpx = p_low.loc[dt, sym]
            if pd.isna(opx) or opx <= 0:
                pos.trap_days += 1
                continue
            if bool(locked_down.loc[dt, sym]):
                pos.trap_days += 1
                max_trap_days = max(max_trap_days, pos.trap_days)
                continue
            exit_px = float(lpx) if (cfg.stress_exit_at_low and pos.trap_days > 0 and pd.notna(lpx) and lpx > 0) else float(opx)
            gross_proceeds = pos.shares * exit_px
            sell_cost = compute_sell_cost(gross_proceeds, cfg.slippage_bps)
            cash += max(0.0, gross_proceeds - sell_cost)
            total_friction += sell_cost
            if pos.trap_days > 0:
                trapped_exits += 1
            gross_pnl = (exit_px - pos.entry_price) * pos.shares
            net_pnl = gross_pnl - pos.entry_cost - sell_cost
            trades.append(TradeRecord(sym, pos.entry_date, dt, gross_pnl, pos.entry_cost + sell_cost, net_pnl, "TRAPPED_EXIT" if pos.trap_days > 0 else "REBALANCE", pos.trap_days))
            del positions[sym]

        # 4. Execute scheduled rebalance orders at Open[dt]
        if pending_target_weights is not None:
            targets = pending_target_weights
            pending_target_weights = None

            # 4a. Full exits for symbols dropped from target set
            for sym in list(positions.keys()):
                if sym in targets:
                    continue
                pos = positions[sym]
                opx = p_open.loc[dt, sym]
                if pd.isna(opx) or opx <= 0 or bool(locked_down.loc[dt, sym]):
                    pos.pending_exit = True
                    pos.trap_days += 1
                    max_trap_days = max(max_trap_days, pos.trap_days)
                    continue
                exit_px = float(opx)
                gross_proceeds = pos.shares * exit_px
                sell_cost = compute_sell_cost(gross_proceeds, cfg.slippage_bps)
                cash += max(0.0, gross_proceeds - sell_cost)
                total_friction += sell_cost
                gross_pnl = (exit_px - pos.entry_price) * pos.shares
                net_pnl = gross_pnl - pos.entry_cost - sell_cost
                trades.append(TradeRecord(sym, pos.entry_date, dt, gross_pnl, pos.entry_cost + sell_cost, net_pnl, "REBALANCE", 0))
                del positions[sym]

            # 4b. Compute current total equity at Open[dt]
            open_eq = cash
            for sym, pos in positions.items():
                px = p_open.loc[dt, sym]
                if pd.isna(px) or px <= 0:
                    prev_vals = p_close.loc[:dt, sym].dropna()
                    px = float(prev_vals.iloc[-1]) if len(prev_vals) else pos.entry_price
                open_eq += pos.shares * float(px)

            # 4c. Partial trims on retained positions when vol/throttle cuts target weight by >20% relative
            if cfg.use_vol_target or cfg.use_ew_half_throttle:
                for sym, pos in list(positions.items()):
                    if sym not in targets or pos.pending_exit:
                        continue
                    opx = p_open.loc[dt, sym]
                    if pd.isna(opx) or opx <= 0 or bool(locked_down.loc[dt, sym]):
                        continue
                    cur_val = pos.shares * float(opx)
                    tgt_val = open_eq * targets[sym]
                    if cur_val > tgt_val * 1.20 and (cur_val - tgt_val) >= 5_000.0:
                        trim_val = cur_val - tgt_val
                        trim_shares = trim_val / float(opx)
                        frac = min(1.0, trim_shares / pos.shares)
                        sell_cost = compute_sell_cost(trim_val, cfg.slippage_bps)
                        cash += max(0.0, trim_val - sell_cost)
                        total_friction += sell_cost
                        alloc_entry_cost = pos.entry_cost * frac
                        gross_pnl = (float(opx) - pos.entry_price) * trim_shares
                        net_pnl = gross_pnl - alloc_entry_cost - sell_cost
                        trades.append(TradeRecord(sym, pos.entry_date, dt, gross_pnl, alloc_entry_cost + sell_cost, net_pnl, "THROTTLE_TRIM", 0))
                        pos.shares -= trim_shares
                        pos.entry_cost -= alloc_entry_cost

            # 4d. Buy new entries & partial top-ups when throttle releases (blocked if Locked Up)
            for sym, wt in targets.items():
                opx = p_open.loc[dt, sym]
                if sym in positions:
                    if not (cfg.use_vol_target or cfg.use_ew_half_throttle):
                        continue
                    if pd.isna(opx) or opx <= 0 or bool(locked_up.loc[dt, sym]):
                        continue
                    pos = positions[sym]
                    cur_val = pos.shares * float(opx)
                    tgt_val = open_eq * wt
                    if tgt_val > cur_val * 1.25:
                        add_alloc = min(tgt_val - cur_val, cash * 0.995)
                        if add_alloc >= 5_000.0:
                            est_cost = compute_buy_cost(add_alloc, cfg.slippage_bps)
                            net_add = add_alloc - est_cost
                            if net_add > 0 and add_alloc <= cash:
                                add_shares = net_add / float(opx)
                                total_shares = pos.shares + add_shares
                                pos.entry_price = (pos.entry_price * pos.shares + float(opx) * add_shares) / total_shares
                                pos.shares = total_shares
                                pos.entry_cost += est_cost
                                cash -= add_alloc
                                total_friction += est_cost
                    continue

                if pd.isna(opx) or opx <= 0 or bool(locked_up.loc[dt, sym]):
                    blocked_buys += 1
                    continue
                target_alloc = min(open_eq * wt, cash * 0.995)
                if target_alloc < 5_000.0:
                    continue
                est_cost = compute_buy_cost(target_alloc, cfg.slippage_bps)
                net_invest = target_alloc - est_cost
                if net_invest <= 0 or target_alloc > cash:
                    continue
                shares = net_invest / float(opx)
                cash -= target_alloc
                total_friction += est_cost
                positions[sym] = Position(sym, shares, float(opx), est_cost, dt)

        # 5. Mark-to-Market Equity at Close[dt]
        mtm_equity = cash
        for sym, pos in positions.items():
            cpx = p_close.loc[dt, sym]
            if pd.isna(cpx) or cpx <= 0:
                prev_vals = p_close.loc[:dt, sym].dropna()
                cpx = float(prev_vals.iloc[-1]) if len(prev_vals) else pos.entry_price
            mtm_equity += pos.shares * float(cpx)
        equity_curve.append((dt, mtm_equity))
        daily_eq_vals.append(mtm_equity)

        # 6. Generate Rebalance Signal strictly at Close[dt] for Open[dt+1]
        if dt in rebal_signal_dates and dt < final_sim_date:
            n_px = float(nifty_close.loc[dt]) if pd.notna(nifty_close.loc[dt]) else np.nan
            n_sma = float(nifty_sma200.loc[dt]) if pd.notna(nifty_sma200.loc[dt]) else np.nan
            nifty_ok = pd.notna(n_px) and pd.notna(n_sma) and (n_px > n_sma)

            if not nifty_ok:
                pending_target_weights = {}
            else:
                # Compute continuous exposure scalar (1.0 default)
                exposure = 1.0

                if cfg.use_vol_target and len(daily_eq_vals) >= 22:
                    recent_eq = np.array(daily_eq_vals[-21:], dtype=float)
                    recent_rets = np.diff(recent_eq) / recent_eq[:-1]
                    realized_vol = float(np.std(recent_rets, ddof=1) * math.sqrt(252.0))
                    if realized_vol > 1e-6:
                        vol_scalar = min(1.0, max(cfg.min_vol_exposure, cfg.target_vol / realized_vol))
                        exposure = min(exposure, vol_scalar)

                if cfg.use_ew_half_throttle:
                    ew_px = float(ew_index.loc[dt]) if pd.notna(ew_index.loc[dt]) else np.nan
                    ew_s = float(ew_sma200.loc[dt]) if pd.notna(ew_sma200.loc[dt]) else np.nan
                    if pd.notna(ew_px) and pd.notna(ew_s) and (ew_px < ew_s):
                        exposure = min(exposure, cfg.ew_throttle_cap)

                c_row = p_close.loc[dt]
                sma_row = sma_200.loc[dt]
                mdtv_row = mdtv_20.loc[dt]
                zvol_row = zero_vol_63.loc[dt]
                vdays_row = valid_days_252.loc[dt]
                v126_row = vol_126.loc[dt]
                sc_row = score_df.loc[dt]

                base_elig = (
                    c_row.notna()
                    & sma_row.notna()
                    & (vdays_row >= 252)
                    & (c_row >= 20.0)
                    & (zvol_row == 0)
                )
                hold_elig = base_elig & (mdtv_row >= 5e7)
                entry_elig = base_elig & (mdtv_row >= 10e7)

                trend_pass = (c_row > sma_row) & sc_row.notna() & v126_row.notna() & (v126_row > 0)
                ranked_hold = sc_row[trend_pass & hold_elig].sort_values(ascending=False)
                ranked_entry = sc_row[trend_pass & entry_elig].sort_values(ascending=False)

                top_buffer_set = set(ranked_hold.head(cfg.hold_buffer).index)
                selected: List[str] = []

                for sym in positions.keys():
                    if sym in top_buffer_set and not positions[sym].pending_exit:
                        selected.append(sym)

                for sym in ranked_entry.index:
                    if len(selected) >= cfg.top_k:
                        break
                    if sym not in selected:
                        selected.append(sym)

                if selected:
                    inv_vols = {s: 1.0 / max(0.05, float(v126_row[s])) for s in selected}
                    total_iv = sum(inv_vols.values())
                    pending_target_weights = {s: (v / total_iv) * exposure for s, v in inv_vols.items()}
                else:
                    pending_target_weights = {}

    for sym, pos in list(positions.items()):
        cpx = p_close.loc[final_sim_date, sym]
        if pd.isna(cpx) or cpx <= 0:
            prev_vals = p_close.loc[:final_sim_date, sym].dropna()
            cpx = float(prev_vals.iloc[-1]) if len(prev_vals) else pos.entry_price
        gross_pnl = (float(cpx) - pos.entry_price) * pos.shares
        est_sell_cost = compute_sell_cost(pos.shares * float(cpx), cfg.slippage_bps)
        trades.append(TradeRecord(sym, pos.entry_date, final_sim_date, gross_pnl, pos.entry_cost + est_sell_cost, gross_pnl - pos.entry_cost - est_sell_cost, "EOD_MARK", pos.trap_days))

    eq_s = pd.Series({d: v for d, v in equity_curve}).sort_index()
    return summarize_metrics(cfg, eq_s, trades, blocked_buys, trapped_exits, max_trap_days, delist_hits, total_friction)


# ---------------------------------------------------------------------------
# Metrics & Automated 6 Kill Gates (Native Python Types Only)
# ---------------------------------------------------------------------------
def calc_cagr(eq: pd.Series) -> float:
    if len(eq) < 2 or eq.iloc[0] <= 0 or eq.iloc[-1] <= 0:
        return -1.0
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    if years <= 0:
        return 0.0
    return float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0)


def calc_max_dd(eq: pd.Series) -> float:
    if len(eq) < 2:
        return 0.0
    peak = eq.cummax()
    dd = (eq / peak) - 1.0
    return float(dd.min())


def calc_profit_factor(pnls: List[float]) -> float:
    gains = float(sum(x for x in pnls if x > 0))
    losses = float(abs(sum(x for x in pnls if x < 0)))
    if losses == 0:
        return 99.0 if gains > 0 else 0.0
    return float(gains / losses)


def summarize_metrics(
    cfg: VariantConfig,
    eq: pd.Series,
    trades: List[TradeRecord],
    blocked_buys: int,
    trapped_exits: int,
    max_trap_days: int,
    delist_hits: int,
    total_friction: float,
) -> Dict:
    full_cagr = calc_cagr(eq)
    full_dd = calc_max_dd(eq)
    full_calmar = full_cagr / abs(full_dd) if full_dd < 0 else 0.0

    net_pnls = [float(t.net_pnl) for t in trades]
    net_pf = calc_profit_factor(net_pnls)
    ex_top5_pnls = sorted(net_pnls)[:-5] if len(net_pnls) > 5 else net_pnls
    ex_top5_pf = calc_profit_factor(ex_top5_pnls)

    w_eq = eq[(eq.index >= pd.Timestamp(WINTER_START)) & (eq.index <= pd.Timestamp(WINTER_END))]
    winter_dd = calc_max_dd(w_eq) if len(w_eq) > 5 else 0.0

    oos_eq = eq[eq.index >= pd.Timestamp(OOS_START)]
    oos_cagr = calc_cagr(oos_eq) if len(oos_eq) > 5 else 0.0
    oos_dd = calc_max_dd(oos_eq) if len(oos_eq) > 5 else 0.0
    oos_pnls = [float(t.net_pnl) for t in trades if t.exit_date >= pd.Timestamp(OOS_START)]
    oos_pf = calc_profit_factor(oos_pnls)

    return {
        "variant": str(cfg.name),
        "slippage_bps": float(cfg.slippage_bps),
        "final_equity": round(float(eq.iloc[-1]), 2),
        "full_cagr_pct": round(float(full_cagr) * 100.0, 2),
        "full_maxdd_pct": round(float(full_dd) * 100.0, 2),
        "full_calmar": round(float(full_calmar), 2),
        "net_pf": round(float(net_pf), 2),
        "ex_top5_net_pf": round(float(ex_top5_pf), 2),
        "winter_18_19_dd_pct": round(float(winter_dd) * 100.0, 2),
        "oos_cagr_pct": round(float(oos_cagr) * 100.0, 2),
        "oos_maxdd_pct": round(float(oos_dd) * 100.0, 2),
        "oos_net_pf": round(float(oos_pf), 2),
        "trades": int(len(trades)),
        "blocked_buys": int(blocked_buys),
        "trapped_exits": int(trapped_exits),
        "max_trap_days": int(max_trap_days),
        "delist_hits": int(delist_hits),
        "total_friction_inr": round(float(total_friction), 2),
    }


def evaluate_kill_gates(base: Dict, stress: Optional[Dict]) -> Dict[str, bool]:
    g1 = bool(base["full_cagr_pct"] >= 27.0)
    g2 = bool((base["full_calmar"] >= 1.05) and (base["full_maxdd_pct"] >= -28.0))
    g3 = bool(
        stress is not None
        and stress["full_cagr_pct"] >= 24.0
        and stress["net_pf"] >= 2.00
    )
    g4 = bool(base["ex_top5_net_pf"] >= 1.60)
    g5 = bool(base["winter_18_19_dd_pct"] >= -22.0)
    g6 = bool(
        base["oos_cagr_pct"] >= 5.0
        and base["oos_maxdd_pct"] >= -12.0
        and base["oos_net_pf"] >= 1.30
    )
    return {
        "G1_Alpha_27pct": g1,
        "G2_Calmar_DD": g2,
        "G3_Stress_40bps": g3,
        "G4_ExTop5_PF": g4,
        "G5_Winter1819": g5,
        "G6_OOS_2526": g6,
        "ALL_PASSED": bool(all([g1, g2, g3, g4, g5, g6])),
    }


def send_telegram(message: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_ID", "").strip()
    if not token or not chat_id:
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": chat_id, "text": message[:4000]}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
    except Exception as exc:
        print(f"[WARN] Telegram alert failed: {exc}")


# ---------------------------------------------------------------------------
# Offline Deterministic Self-Test
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    print("[SELFTEST] Generating synthetic 14-year NSE dataset with circuit traps & delisting...")
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2011-06-01", "2026-12-22")
    n = len(dates)

    def make_series(drift: float, vol: float, start_px: float = 100.0, vol_shares: float = 2_000_000.0) -> pd.DataFrame:
        rets = rng.normal(drift / 252.0, vol / math.sqrt(252.0), size=n)
        close = start_px * np.exp(np.cumsum(rets))
        open_p = close * (1.0 + rng.normal(0.0, 0.002, size=n))
        high_p = np.maximum(open_p, close) * 1.01
        low_p = np.minimum(open_p, close) * 0.99
        return pd.DataFrame({"Open": open_p, "High": high_p, "Low": low_p, "Close": close, "Volume": vol_shares}, index=dates)

    raw: Dict[str, pd.DataFrame] = {
        "NIFTYBEES.NS": make_series(0.12, 0.16, 150.0, 5_000_000.0),
        "LIQUIDBEES.NS": make_series(0.065, 0.002, 1000.0, 1_000_000.0),
    }

    syms = []
    for i in range(30):
        sym = f"SYN{i:02d}.NS"
        syms.append(sym)
        df = make_series(0.18 + (i % 5) * 0.04, 0.25 + (i % 3) * 0.05, 100.0 + i * 5)
        if i == 0:
            idx0 = dates.get_indexer([pd.Timestamp("2020-04-01")], method="nearest")[0]
            for k in range(4):
                px = df["Close"].iloc[idx0 + k - 1] * 0.95
                df.iloc[idx0 + k, df.columns.get_indexer(["Open", "High", "Low", "Close"])] = px
        if i == 1:
            df = df.loc[: "2022-06-15"]
        raw[sym] = df

    panels = build_aligned_panels(raw, syms)
    cfg = VariantConfig("SELFTEST_V1C", "nifty500", top_k=10, hold_buffer=20, use_vol_target=True, use_ew_half_throttle=True, slippage_bps=20.0)
    res = run_backtest(cfg, panels, raw["NIFTYBEES.NS"]["Close"], raw["LIQUIDBEES.NS"]["Close"])
    gates = evaluate_kill_gates(res, res)
    json.dumps({"base": res, "gates": gates})
    print("[SELFTEST] Result:", json.dumps(res, indent=2))
    assert res["trades"] > 0, "Expected trades in self-test"
    assert res["total_friction_inr"] > 0, "Expected positive friction"
    print("[SELFTEST] PASSED.")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Engine 1 v2 Adversarial Backtest (Vol Target & Half Throttle)")
    parser.add_argument("--selftest", action="store_true", help="Run offline synthetic verification")
    parser.add_argument("--cache-dir", type=str, default="data_cache", help="Directory for OHLCV cache")
    parser.add_argument("--out", type=str, default="results_engine1_n500.json", help="Output JSON report path")
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
        return

    n200 = fetch_nse_constituents("nifty200")
    n500 = fetch_nse_constituents("nifty500")
    if not n500:
        print("[ERROR] Could not fetch NSE 500 constituents CSV. Aborting.")
        sys.exit(1)

    all_symbols = sorted(set(n200) | set(n500) | set(FALLEN_ANGELS) | {"NIFTYBEES.NS", "LIQUIDBEES.NS"})
    raw_data = download_ohlcv_bundle(all_symbols, Path(args.cache_dir))

    if "NIFTYBEES.NS" not in raw_data:
        print("[ERROR] NIFTYBEES.NS missing from downloaded data. Aborting.")
        sys.exit(1)

    nifty_close = raw_data["NIFTYBEES.NS"]["Close"]
    liquid_close = raw_data["LIQUIDBEES.NS"]["Close"] if "LIQUIDBEES.NS" in raw_data else None

    n200_pool = sorted((set(n200) | set(FALLEN_ANGELS)) - {"NIFTYBEES.NS", "LIQUIDBEES.NS"})
    n500_pool = sorted((set(n500) | set(FALLEN_ANGELS)) - {"NIFTYBEES.NS", "LIQUIDBEES.NS"})

    print(f"[BUILD] Building NIFTY 200 panel ({len(n200_pool)} candidates)...")
    panel_n200 = build_aligned_panels(raw_data, n200_pool)
    print(f"[BUILD] Building NIFTY 500 panel ({len(n500_pool)} candidates)...")
    panel_n500 = build_aligned_panels(raw_data, n500_pool)

    variants = [
        VariantConfig("V0_CTRL_N200", "nifty200", top_k=10, hold_buffer=20, slippage_bps=10.0),
        VariantConfig("V1_N500_NIFTY", "nifty500", top_k=10, hold_buffer=20, slippage_bps=20.0),
        VariantConfig("V1A_VOL_TARGET", "nifty500", top_k=10, hold_buffer=20, use_vol_target=True, target_vol=0.18, slippage_bps=20.0),
        VariantConfig("V1B_HALF_THROTTLE", "nifty500", top_k=10, hold_buffer=20, use_ew_half_throttle=True, ew_throttle_cap=0.50, slippage_bps=20.0),
        VariantConfig("V1C_VOL_AND_HALF", "nifty500", top_k=10, hold_buffer=20, use_vol_target=True, target_vol=0.18, use_ew_half_throttle=True, ew_throttle_cap=0.50, slippage_bps=20.0),
    ]

    report = {"variants": {}, "kill_gates": {}}
    lines = ["ENGINE 1 v2 ADVERSARIAL BACKTEST (2013-2026 | OOS 2025-2026)"]

    for cfg in variants:
        panel = panel_n200 if cfg.universe_key == "nifty200" else panel_n500
        base_res = run_backtest(cfg, panel, nifty_close, liquid_close)

        stress_res = None
        if cfg.universe_key == "nifty500":
            stress_cfg = VariantConfig(
                name=f"{cfg.name}_STRESS40",
                universe_key=cfg.universe_key,
                top_k=cfg.top_k,
                hold_buffer=cfg.hold_buffer,
                use_vol_target=cfg.use_vol_target,
                target_vol=cfg.target_vol,
                min_vol_exposure=cfg.min_vol_exposure,
                use_ew_half_throttle=cfg.use_ew_half_throttle,
                ew_throttle_cap=cfg.ew_throttle_cap,
                slippage_bps=40.0,
                delist_haircut=0.80,
                stress_exit_at_low=True,
            )
            stress_res = run_backtest(stress_cfg, panel, nifty_close, liquid_close)

        gates = evaluate_kill_gates(base_res, stress_res) if cfg.universe_key == "nifty500" else None
        report["variants"][cfg.name] = {"base": base_res, "stress": stress_res}
        if gates is not None:
            report["kill_gates"][cfg.name] = gates

        status = "CONTROL" if gates is None else ("PASS" if gates["ALL_PASSED"] else "FAIL")
        lines.append(
            f"{cfg.name} [{status}] | CAGR {base_res['full_cagr_pct']}% | DD {base_res['full_maxdd_pct']}% | "
            f"Calmar {base_res['full_calmar']} | NetPF {base_res['net_pf']} | ExTop5 {base_res['ex_top5_net_pf']} | "
            f"18-19DD {base_res['winter_18_19_dd_pct']}% | OOS {base_res['oos_cagr_pct']}% (DD {base_res['oos_maxdd_pct']}%, PF {base_res['oos_net_pf']}) | "
            f"Blocked {base_res['blocked_buys']} | Trapped {base_res['trapped_exits']} | Delist {base_res['delist_hits']}"
        )
        if stress_res:
            lines.append(
                f"   -> STRESS(40bps): CAGR {stress_res['full_cagr_pct']}% | DD {stress_res['full_maxdd_pct']}% | NetPF {stress_res['net_pf']}"
            )
        if gates:
            failed = [k for k, v in gates.items() if k != "ALL_PASSED" and not v]
            lines.append(f"   -> KILL GATES: {'ALL 6 PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}")

    summary_text = "\n".join(lines)
    print("\n" + summary_text)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\n[SAVED] {args.out}")
    send_telegram(summary_text)


if __name__ == "__main__":
    main()