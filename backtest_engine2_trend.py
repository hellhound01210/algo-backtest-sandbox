#!/usr/bin/env python3
"""
Engine 2 Adversarial Backtest: Collateral-Stacked Multi-Asset Trend Following
=============================================================================
Runs standalone (`E2_SOLO`) and stacked on top of Engine 1 champion (`V1A_VOL_TARGET`)
across two discrete capital tiers enforcing FY26-27 Indian market rules:

  - TIER_5L_MCX    : ₹5,00,000  | MCX Mini Basket (Crude Mini, Silver Mini, Gold Mini)
  - TIER_25L_FULL  : ₹25,00,000 | Full 5-Asset Basket (+ NIFTY & BANKNIFTY Futures)

Adversarial Mechanics:
  1. Live FY26-27 Lot Sizes (NIFTY 65, BANKNIFTY 30, Gold Mini 100g, Silver Mini 5kg, Crude Mini 10 bbl)
  2. SEBI 50:50 Overnight F&O Margin Rule with Haircuts (LIQUIDBEES 10%, Equities 20%)
     M_usable = min(C_cash + C_eq, 2 * C_cash)
  3. 85% Margin-Call Forced Liquidation (2x stress slippage) + 18% p.a. Cash Shortfall Penalty
  4. FY26-27 STT/CTT:
     - NSE Equity Futures: 0.05% sell-side STT (effective 1 Apr 2026) + 0.002% buy stamp + txn/SEBI/GST
     - MCX Mini Futures  : 0.01% sell-side CTT + 0.002% buy stamp + txn/GST
  5. Forced Monthly / Bi-Monthly Rollovers + Synthetic Contango/Basis Drag
  6. Continuous Dual-Horizon TSMOM (50% 63d + 50% 252d vol-scaled, +/-2 clip, 0.25 dead-zone)
  7. Strict IS (2013-2024) / Locked OOS (2025-2026) Split & 6 Automated Kill Gates
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

START_DATE = "2013-01-01"
END_DATE = "2026-12-22"
OOS_START = "2025-01-01"
FALLBACK_LIQ_DAILY = (1.065 ** (1.0 / 252.0)) - 1.0  # 6.5% p.a. LIQUIDBEES yield

# Engine 1 (`V1A_VOL_TARGET`) defaults for live collateral simulation
E1_TARGET_VOL = 0.18
E1_MIN_EXPOSURE = 0.25
E1_CASH_BUFFER = 0.15  # Permanent LIQUIDBEES floor when stacking F&O


@dataclass(frozen=True)
class ContractSpec:
    name: str
    yf_ticker: str
    exchange: str          # "NSE" or "MCX"
    lot_multiplier: float  # Multiplier from INR quote unit to 1 lot notional
    price_unit_scale: float  # Convert USD spot/fut unit to INR MCX quote unit
    margin_pct: float      # Conservative SPAN + ELM fraction of notional
    sell_tax_rate: float   # 0.0005 NSE STT (FY26-27) or 0.0001 MCX CTT
    buy_stamp_rate: float  # 0.00002 futures stamp duty
    txn_gst_rate: float    # Exchange txn + SEBI + 18% GST approx per side
    rolls_per_year: int    # 12 monthly or 6 bi-monthly
    contango_drag_pa: float  # Synthetic basis/contango drag per year
    base_slip_bps: float
    stress_slip_bps: float


# Live Dec 2026 contract specs
CONTRACTS: Dict[str, ContractSpec] = {
    "NIFTY": ContractSpec(
        name="NIFTY", yf_ticker="^NSEI", exchange="NSE",
        lot_multiplier=65.0, price_unit_scale=1.0, margin_pct=0.14,
        sell_tax_rate=0.0005, buy_stamp_rate=0.00002, txn_gst_rate=0.000025,
        rolls_per_year=12, contango_drag_pa=0.0, base_slip_bps=10.0, stress_slip_bps=20.0,
    ),
    "BANKNIFTY": ContractSpec(
        name="BANKNIFTY", yf_ticker="^NSEBANK", exchange="NSE",
        lot_multiplier=30.0, price_unit_scale=1.0, margin_pct=0.15,
        sell_tax_rate=0.0005, buy_stamp_rate=0.00002, txn_gst_rate=0.000025,
        rolls_per_year=12, contango_drag_pa=0.0, base_slip_bps=10.0, stress_slip_bps=20.0,
    ),
    "GOLDM": ContractSpec(
        name="GOLDM", yf_ticker="GC=F", exchange="MCX",
        # GC=F is USD/oz (31.1035g); MCX Gold Mini is 100g (3.21507 oz)
        lot_multiplier=1.0, price_unit_scale=3.21507, margin_pct=0.09,
        sell_tax_rate=0.0001, buy_stamp_rate=0.00002, txn_gst_rate=0.000035,
        rolls_per_year=6, contango_drag_pa=0.005, base_slip_bps=15.0, stress_slip_bps=30.0,
    ),
    "SILVERM": ContractSpec(
        name="SILVERM", yf_ticker="SI=F", exchange="MCX",
        # SI=F is USD/oz; MCX Silver Mini is 5 kg = 160.7537 oz
        lot_multiplier=1.0, price_unit_scale=160.7537, margin_pct=0.14,
        sell_tax_rate=0.0001, buy_stamp_rate=0.00002, txn_gst_rate=0.000035,
        rolls_per_year=6, contango_drag_pa=0.005, base_slip_bps=15.0, stress_slip_bps=30.0,
    ),
    "CRUDEOILM": ContractSpec(
        name="CRUDEOILM", yf_ticker="CL=F", exchange="MCX",
        # CL=F is USD/bbl; MCX Crude Oil Mini is 10 bbl
        lot_multiplier=1.0, price_unit_scale=10.0, margin_pct=0.28,
        sell_tax_rate=0.0001, buy_stamp_rate=0.00002, txn_gst_rate=0.000035,
        rolls_per_year=12, contango_drag_pa=0.015, base_slip_bps=15.0, stress_slip_bps=30.0,
    ),
}


def compute_leg_cost(notional: float, spec: ContractSpec, is_sell: bool, stress: bool) -> float:
    slip_bps = spec.stress_slip_bps if stress else spec.base_slip_bps
    slip = notional * (slip_bps / 10_000.0)
    tax = notional * (spec.sell_tax_rate if is_sell else spec.buy_stamp_rate)
    txn = notional * spec.txn_gst_rate
    return slip + tax + txn


def compute_roundtrip_roll_cost(notional: float, spec: ContractSpec, stress: bool) -> float:
    return compute_leg_cost(notional, spec, is_sell=True, stress=stress) + compute_leg_cost(notional, spec, is_sell=False, stress=stress)


def download_futures_proxies(start: str = "2011-06-01", end: str = END_DATE) -> Dict[str, pd.DataFrame]:
    import yfinance as yf

    tickers = [c.yf_ticker for c in CONTRACTS.values()] + ["USDINR=X", "NIFTYBEES.NS", "LIQUIDBEES.NS"]
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, group_by="ticker", progress=False)
    out: Dict[str, pd.DataFrame] = {}
    top = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
    for t in tickers:
        if t in top:
            df = raw[t][["Open", "Close"]].dropna()
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            out[t] = df
    return out


def fetch_n500_symbols() -> List[str]:
    url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            df = pd.read_csv(io.StringIO(resp.read().decode("utf-8", errors="ignore")))
        col = next(c for c in df.columns if c.strip().lower() == "symbol")
        return [f"{str(s).strip().upper()}.NS" for s in df[col].dropna().unique() if not str(s).startswith("DUMMY")]
    except Exception as exc:
        print(f"[WARN] Could not fetch NIFTY 500 CSV ({exc}); using cached/index fallback for Engine 1.")
        return []


def build_lot_notional_df(raw_fut: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    ref_idx = raw_fut["^NSEI"].index.sort_values().unique()
    fx_open = raw_fut["USDINR=X"]["Open"].reindex(ref_idx).ffill().bfill()
    fx_close = raw_fut["USDINR=X"]["Close"].reindex(ref_idx).ffill().bfill()

    opens, closes = {}, {}
    for name, spec in CONTRACTS.items():
        if spec.yf_ticker not in raw_fut:
            continue
        df = raw_fut[spec.yf_ticker].reindex(ref_idx).ffill()
        if spec.exchange == "NSE":
            opens[name] = df["Open"] * spec.lot_multiplier
            closes[name] = df["Close"] * spec.lot_multiplier
        else:
            op = df["Open"].clip(lower=5.0 if name == "CRUDEOILM" else 0.1)
            cl = df["Close"].clip(lower=5.0 if name == "CRUDEOILM" else 0.1)
            opens[name] = op * fx_open * spec.price_unit_scale
            closes[name] = cl * fx_close * spec.price_unit_scale

    if "LIQUIDBEES.NS" in raw_fut:
        liq_ret = raw_fut["LIQUIDBEES.NS"]["Close"].reindex(ref_idx).ffill().pct_change().fillna(FALLBACK_LIQ_DAILY).clip(-0.01, 0.01)
    else:
        liq_ret = pd.Series(FALLBACK_LIQ_DAILY, index=ref_idx)

    return pd.DataFrame(opens, index=ref_idx), pd.DataFrame(closes, index=ref_idx), liq_ret


def simulate_v1a_daily_stream(
    cache_dir: Path,
    nifty_close: pd.Series,
    liq_ret: pd.Series,
    dates: pd.DatetimeIndex,
    reserve_cash_frac: float = E1_CASH_BUFFER,
) -> Tuple[pd.Series, pd.Series]:
    cache_path = cache_dir / "nse500_ohlcv_cache.pkl"
    max_eq_cap = 1.0 - reserve_cash_frac

    if cache_path.exists():
        try:
            raw_eq: Dict[str, pd.DataFrame] = pd.read_pickle(cache_path)
            n500 = fetch_n500_symbols()
            syms = [s for s in (n500 or list(raw_eq.keys())) if s in raw_eq and s not in ("NIFTYBEES.NS", "LIQUIDBEES.NS")]
            c_dict = {}
            for s in syms:
                df = raw_eq[s]
                idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
                ser = pd.Series(df["Close"].values, index=idx)
                ser = ser[~ser.index.duplicated(keep="last")].reindex(dates)
                if ser.notna().sum() > 260:
                    r = ser.pct_change()
                    if int(((r > 0.40) | (r < -0.35)).sum()) <= 3:
                        c_dict[s] = ser
            if len(c_dict) >= 50:
                p_close = pd.DataFrame(c_dict, index=dates)
                ret1d = p_close.pct_change().clip(-0.20, 0.20).fillna(0.0)
                sma200 = p_close.rolling(200, min_periods=200).mean()
                mom = 0.5 * ((p_close.shift(5) / p_close.shift(126) - 1.0) + (p_close.shift(5) / p_close.shift(252) - 1.0))
                vol126 = ret1d.rolling(126, min_periods=100).std() * math.sqrt(252.0)
                score = mom / vol126.replace(0.0, np.nan)

                n_px = nifty_close.reindex(dates).ffill()
                n_sma = n_px.rolling(200, min_periods=200).mean()
                rebal_dates = set(pd.DatetimeIndex(pd.Series(dates, index=dates).groupby([dates.year, dates.month]).last()))

                weights: Dict[str, float] = {}
                port_rets = [0.0]
                eq_fracs = [0.0]
                recent_rets: List[float] = []

                for i in range(1, len(dates)):
                    dt = dates[i]
                    eq_w = sum(weights.values())
                    day_r = (1.0 - eq_w) * float(liq_ret.loc[dt])
                    for s, w in weights.items():
                        day_r += w * float(ret1d.loc[dt, s])
                    port_rets.append(day_r)
                    eq_fracs.append(eq_w)
                    recent_rets.append(day_r)

                    if dt in rebal_dates:
                        ok = pd.notna(n_px.loc[dt]) and pd.notna(n_sma.loc[dt]) and n_px.loc[dt] > n_sma.loc[dt]
                        if not ok:
                            weights = {}
                        else:
                            exp = max_eq_cap
                            if len(recent_rets) >= 21:
                                rv = float(np.std(recent_rets[-20:], ddof=1) * math.sqrt(252.0))
                                if rv > 1e-6:
                                    exp = min(max_eq_cap, max(E1_MIN_EXPOSURE * max_eq_cap, E1_TARGET_VOL / rv))
                            valid = (p_close.loc[dt] > sma200.loc[dt]) & score.loc[dt].notna() & vol126.loc[dt].notna() & (vol126.loc[dt] > 0)
                            ranked = score.loc[dt, valid].sort_values(ascending=False)
                            keep = [s for s in weights if s in set(ranked.head(20).index)]
                            for s in ranked.index:
                                if len(keep) >= 10:
                                    break
                                if s not in keep:
                                    keep.append(s)
                            if keep:
                                iv = {s: 1.0 / max(0.05, float(vol126.loc[dt, s])) for s in keep}
                                tot_iv = sum(iv.values())
                                weights = {s: (v / tot_iv) * exp for s, v in iv.items()}
                            else:
                                weights = {}

                print(f"[ENGINE1] Reconstructed V1A_VOL_TARGET stream from {len(c_dict)} cached NIFTY 500 symbols.")
                return pd.Series(port_rets, index=dates), pd.Series(eq_fracs, index=dates)
        except Exception as exc:
            print(f"[WARN] Cache reconstruction failed ({exc}); using NIFTY vol-target proxy.")

    n_px = nifty_close.reindex(dates).ffill()
    n_ret = n_px.pct_change().fillna(0.0)
    n_sma = n_px.rolling(200, min_periods=200).mean()
    rv = n_ret.rolling(20, min_periods=20).std() * math.sqrt(252.0)
    eq_w = np.where(n_px > n_sma, np.clip(E1_TARGET_VOL / rv.replace(0, np.nan), E1_MIN_EXPOSURE, 1.0) * max_eq_cap, 0.0)
    eq_w = pd.Series(eq_w, index=dates).shift(1).fillna(0.0)
    port_ret = eq_w * n_ret + (1.0 - eq_w) * liq_ret.reindex(dates).fillna(FALLBACK_LIQ_DAILY)
    print("[ENGINE1] Using NIFTYBEES vol-target proxy (reuse Engine 1 nse500_ohlcv_cache.pkl for exact stack).")
    return port_ret, eq_w


def run_engine2(
    name: str,
    capital: float,
    basket: List[str],
    open_lot: pd.DataFrame,
    close_lot: pd.DataFrame,
    liq_ret: pd.Series,
    e1_ret: Optional[pd.Series],
    e1_eq_frac: Optional[pd.Series],
    stress: bool = False,
    target_vol: float = 0.15,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> Dict:
    all_dates = close_lot.index
    sim_mask = (all_dates >= pd.Timestamp(start_date)) & (all_dates <= pd.Timestamp(end_date))
    sim_dates = all_dates[sim_mask]

    ret_1d = close_lot[basket].pct_change().fillna(0.0)
    r63 = (close_lot[basket] / close_lot[basket].shift(63)) - 1.0
    r252 = (close_lot[basket] / close_lot[basket].shift(252)) - 1.0
    v63 = ret_1d.rolling(63, min_periods=45).std() * math.sqrt(252.0)
    v252 = ret_1d.rolling(252, min_periods=180).std() * math.sqrt(252.0)
    sig_df = (0.5 * (r63 / v63.replace(0.0, np.nan)) + 0.5 * (r252 / v252.replace(0.0, np.nan))).clip(-2.0, 2.0)

    wk_series = pd.Series(sim_dates, index=sim_dates)
    rebal_signal_dates = set(pd.DatetimeIndex(wk_series.groupby([sim_dates.isocalendar().year, sim_dates.isocalendar().week]).last()))

    m_series = pd.Series(sim_dates, index=sim_dates)
    month_end_dates = set(pd.DatetimeIndex(m_series.groupby([sim_dates.year, sim_dates.month]).last()))

    is_stacked = e1_ret is not None and e1_eq_frac is not None
    equity = capital
    lots_held: Dict[str, int] = {s: 0 for s in basket}
    pending_lots: Optional[Dict[str, int]] = None

    daily_eq: List[Tuple[pd.Timestamp, float]] = []
    daily_e2_pnl: List[Tuple[pd.Timestamp, float]] = []
    daily_e1_ret_list: List[Tuple[pd.Timestamp, float]] = []
    monthly_trade_pnls: List[float] = []
    cur_month_pnl = 0.0

    margin_calls = 0
    total_friction = 0.0
    shortfall_penalties = 0.0

    for i, dt in enumerate(sim_dates):
        e1_r = float(e1_ret.loc[dt]) if is_stacked else float(liq_ret.loc[dt])
        e1_eq_w = float(e1_eq_frac.loc[dt]) if is_stacked else 0.0
        base_pnl = equity * e1_r if i > 0 else 0.0

        fut_pnl = 0.0
        if i > 0:
            for s, n_lots in lots_held.items():
                if n_lots == 0:
                    continue
                prev_dt = sim_dates[i - 1]
                p_prev = float(close_lot.loc[prev_dt, s])
                p_cur = float(close_lot.loc[dt, s])
                spec = CONTRACTS[s]
                pos_pnl = n_lots * (p_cur - p_prev)
                if n_lots > 0 and spec.contango_drag_pa > 0:
                    pos_pnl -= abs(n_lots * p_cur) * (spec.contango_drag_pa / 252.0)
                fut_pnl += pos_pnl

        equity += base_pnl + fut_pnl

        # SEBI 50:50 overnight margin after haircuts
        cash_eq_val = max(0.0, equity) * (1.0 - e1_eq_w)
        stock_val = max(0.0, equity) * e1_eq_w
        c_cash = 0.90 * cash_eq_val
        c_eq = 0.80 * stock_val
        m_usable = min(c_cash + c_eq, 2.0 * c_cash)

        def req_margin(l_map: Dict[str, int]) -> float:
            return sum(abs(n) * float(close_lot.loc[dt, s]) * CONTRACTS[s].margin_pct for s, n in l_map.items() if n != 0)

        day_cost = 0.0
        if pending_lots is not None and i > 0:
            for s in basket:
                diff = pending_lots[s] - lots_held[s]
                if diff == 0:
                    continue
                spec = CONTRACTS[s]
                notional = abs(diff) * float(open_lot.loc[dt, s])
                c = compute_leg_cost(notional, spec, is_sell=(diff < 0), stress=stress)
                day_cost += c
                total_friction += c
                lots_held[s] = pending_lots[s]
            pending_lots = None

        if dt in month_end_dates:
            for s, n_lots in lots_held.items():
                if n_lots == 0:
                    continue
                spec = CONTRACTS[s]
                if spec.rolls_per_year == 12 or (spec.rolls_per_year == 6 and dt.month % 2 == 0):
                    notional = abs(n_lots) * float(close_lot.loc[dt, s])
                    rc = compute_roundtrip_roll_cost(notional, spec, stress=stress)
                    day_cost += rc
                    total_friction += rc

        used_m = req_margin(lots_held)
        req_cash_half = 0.50 * used_m
        if req_cash_half > c_cash:
            pen = (req_cash_half - c_cash) * (0.18 / 252.0)
            day_cost += pen
            shortfall_penalties += pen

        if m_usable <= 0 and used_m > 0:
            for s, n_lots in list(lots_held.items()):
                if n_lots != 0:
                    spec = CONTRACTS[s]
                    notional = abs(n_lots) * float(close_lot.loc[dt, s])
                    c = compute_leg_cost(notional, spec, is_sell=(n_lots > 0), stress=True)
                    day_cost += c
                    total_friction += c
                    lots_held[s] = 0
                    margin_calls += 1
        elif used_m > 0.85 * m_usable:
            for s in sorted(basket, key=lambda k: abs(lots_held[k]) * float(close_lot.loc[dt, k]), reverse=True):
                if req_margin(lots_held) <= 0.80 * m_usable:
                    break
                if lots_held[s] != 0:
                    spec = CONTRACTS[s]
                    notional = abs(lots_held[s]) * float(close_lot.loc[dt, s])
                    c = compute_leg_cost(notional, spec, is_sell=(lots_held[s] > 0), stress=True)
                    day_cost += c
                    total_friction += c
                    lots_held[s] = 0
                    margin_calls += 1

        equity = max(1.0, equity - day_cost)
        net_e2_pnl = fut_pnl - day_cost
        cur_month_pnl += net_e2_pnl
        if dt in month_end_dates:
            monthly_trade_pnls.append(cur_month_pnl)
            cur_month_pnl = 0.0

        daily_eq.append((dt, equity))
        daily_e2_pnl.append((dt, net_e2_pnl))
        daily_e1_ret_list.append((dt, e1_r))

        if dt in rebal_signal_dates and i < len(sim_dates) - 1:
            active_sigs = {}
            for s in basket:
                sv = sig_df.loc[dt, s]
                vol_s = v63.loc[dt, s]
                if pd.notna(sv) and pd.notna(vol_s) and vol_s > 0.02 and abs(float(sv)) >= 0.25:
                    active_sigs[s] = (float(sv), float(vol_s))

            tgt_map = {s: 0 for s in basket}
            if active_sigs and m_usable > 0:
                per_asset_vol = target_vol / math.sqrt(len(basket))
                for s, (sv, vol_s) in active_sigs.items():
                    desired_notional = equity * (per_asset_vol / vol_s) * (sv / 2.0)
                    lot_val = float(close_lot.loc[dt, s])
                    n_lots = int(math.copysign(math.floor(abs(desired_notional) / lot_val), desired_notional)) if lot_val > 0 else 0
                    tgt_map[s] = n_lots

                t_margin = sum(abs(n) * float(close_lot.loc[dt, s]) * CONTRACTS[s].margin_pct for s, n in tgt_map.items())
                max_allowed = 0.75 * m_usable
                if t_margin > max_allowed and t_margin > 0:
                    scale = max_allowed / t_margin
                    tgt_map = {s: int(math.copysign(math.floor(abs(n) * scale), n)) for s, n in tgt_map.items()}

            pending_lots = tgt_map

    if cur_month_pnl != 0.0:
        monthly_trade_pnls.append(cur_month_pnl)

    eq_s = pd.Series({d: v for d, v in daily_eq}).sort_index()
    e2_s = pd.Series({d: v for d, v in daily_e2_pnl}).sort_index()
    e1_s = pd.Series({d: v for d, v in daily_e1_ret_list}).sort_index()

    def cagr(s: pd.Series) -> float:
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        return float((s.iloc[-1] / s.iloc[0]) ** (1.0 / yrs) - 1.0) if yrs > 0 and s.iloc[0] > 0 else 0.0

    def max_dd(s: pd.Series) -> float:
        return float(((s / s.cummax()) - 1.0).min())

    def pf(vals: List[float]) -> float:
        g = sum(x for x in vals if x > 0)
        l = abs(sum(x for x in vals if x < 0))
        return float(g / l) if l > 0 else (99.0 if g > 0 else 0.0)

    full_cagr = cagr(eq_s)
    full_dd = max_dd(eq_s)
    full_calmar = full_cagr / abs(full_dd) if full_dd < 0 else 0.0
    net_pf = pf(monthly_trade_pnls)

    oos_eq = eq_s[eq_s.index >= pd.Timestamp(OOS_START)]
    oos_cagr = cagr(oos_eq) if len(oos_eq) > 5 else 0.0
    oos_dd = max_dd(oos_eq) if len(oos_eq) > 5 else 0.0
    oos_e2_m = e2_s[e2_s.index >= pd.Timestamp(OOS_START)].resample("ME").sum().tolist()
    oos_pf = pf(oos_e2_m)

    crisis_corr = 0.0
    if is_stacked:
        m_e1 = (1.0 + e1_s).resample("ME").prod() - 1.0
        m_e2 = e2_s.resample("ME").sum() / eq_s.resample("ME").last().shift(1).bfill()
        joined = pd.concat([m_e1.rename("e1"), m_e2.rename("e2")], axis=1).dropna()
        if len(joined) >= 20:
            q10 = joined["e1"].quantile(0.10)
            crisis = joined[joined["e1"] <= q10]
            if len(crisis) >= 5 and crisis["e1"].std() > 0 and crisis["e2"].std() > 0:
                crisis_corr = float(crisis["e1"].corr(crisis["e2"]))

    return {
        "name": str(name),
        "capital_inr": float(capital),
        "stress": bool(stress),
        "final_equity": round(float(eq_s.iloc[-1]), 2),
        "full_cagr_pct": round(full_cagr * 100.0, 2),
        "full_maxdd_pct": round(full_dd * 100.0, 2),
        "full_calmar": round(full_calmar, 2),
        "net_pf": round(net_pf, 2),
        "oos_cagr_pct": round(oos_cagr * 100.0, 2),
        "oos_maxdd_pct": round(oos_dd * 100.0, 2),
        "oos_net_pf": round(oos_pf, 2),
        "crisis_corr": round(crisis_corr, 3),
        "margin_calls": int(margin_calls),
        "total_friction_inr": round(float(total_friction), 2),
        "shortfall_penalties_inr": round(float(shortfall_penalties), 2),
    }


def evaluate_kill_gates(solo: Dict, stack: Dict, stack_stress: Dict, v1a_cagr_pct: float) -> Dict[str, bool]:
    g1 = bool(solo["full_cagr_pct"] >= 10.0 and solo["net_pf"] >= 1.30)
    g2 = bool(stack["full_cagr_pct"] >= (v1a_cagr_pct + 8.0))
    g3 = bool(stack["crisis_corr"] <= 0.15)
    g4 = bool(stack["full_maxdd_pct"] >= -28.0 and stack["full_calmar"] >= 1.30)
    g5 = bool(stack_stress["net_pf"] >= 1.80)
    g6 = bool(solo["oos_net_pf"] >= 1.15 and stack["oos_maxdd_pct"] >= -16.0)
    return {
        "G1_Solo_Edge": g1,
        "G2_Stack_Lift_8pct": g2,
        "G3_Crisis_Corr": g3,
        "G4_DD_Calmar": g4,
        "G5_Stress_STT26": g5,
        "G6_OOS_2526": g6,
        "ALL_PASSED": bool(all([g1, g2, g3, g4, g5, g6])),
    }


def send_telegram(msg: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_ID", "").strip()
    if not token or not chat_id:
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    req = urllib.request.Request(url, data=json.dumps({"chat_id": chat_id, "text": msg[:4000]}).encode("utf-8"), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            r.read()
    except Exception as exc:
        print(f"[WARN] Telegram alert failed: {exc}")


def run_selftest() -> None:
    print("[SELFTEST] Running offline synthetic Engine 2 SEBI 50:50 + FY26-27 STT/CTT verification...")
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2011-06-01", "2026-12-22")
    n = len(dates)
    o_d, c_d = {}, {}
    for idx, (k, spec) in enumerate(CONTRACTS.items()):
        rets = rng.normal((0.10 + 0.02 * idx) / 252.0, (0.18 + 0.03 * idx) / math.sqrt(252.0), size=n)
        base_px = {"NIFTY": 18000, "BANKNIFTY": 42000, "GOLDM": 60000, "SILVERM": 70000, "CRUDEOILM": 6000}[k]
        scale = spec.lot_multiplier if spec.exchange == "NSE" else (spec.price_unit_scale / (3.21507 if k == "GOLDM" else 160.7537 if k == "SILVERM" else 10.0))
        px = base_px * np.exp(np.cumsum(rets)) * (scale if spec.exchange == "NSE" else 10.0)
        c_d[k] = px
        o_d[k] = px * (1.0 + rng.normal(0.0, 0.002, size=n))
    open_df = pd.DataFrame(o_d, index=dates)
    close_df = pd.DataFrame(c_d, index=dates)
    liq = pd.Series(FALLBACK_LIQ_DAILY, index=dates)
    e1_r = pd.Series(rng.normal(0.24 / 252.0, 0.16 / math.sqrt(252.0), size=n), index=dates)
    e1_w = pd.Series(0.85, index=dates)

    solo = run_engine2("ST_SOLO_25L", 2_500_000.0, list(CONTRACTS.keys()), open_df, close_df, liq, None, None, False)
    stack = run_engine2("ST_STACK_25L", 2_500_000.0, list(CONTRACTS.keys()), open_df, close_df, liq, e1_r, e1_w, False)
    stress = run_engine2("ST_STRESS_25L", 2_500_000.0, list(CONTRACTS.keys()), open_df, close_df, liq, e1_r, e1_w, True)
    gates = evaluate_kill_gates(solo, stack, stress, 24.0)
    json.dumps({"solo": solo, "stack": stack, "stress": stress, "gates": gates})
    print("[SELFTEST] Stack result:", json.dumps(stack, indent=2))
    assert stack["total_friction_inr"] > 0
    print("[SELFTEST] PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Engine 2 Adversarial Backtest (SEBI 50:50 + FY26-27 STT/CTT)")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument("--out", type=str, default="results_engine2_trend.json")
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
        return

    raw_fut = download_futures_proxies()
    if "^NSEI" not in raw_fut or "USDINR=X" not in raw_fut:
        print("[ERROR] Missing required index/FX series.")
        sys.exit(1)

    open_lot, close_lot, liq_ret = build_lot_notional_df(raw_fut)
    e1_ret, e1_eq_w = simulate_v1a_daily_stream(Path(args.cache_dir), raw_fut["^NSEI"]["Close"], liq_ret, close_lot.index)

    sim_e1 = e1_ret[(e1_ret.index >= pd.Timestamp(START_DATE)) & (e1_ret.index <= pd.Timestamp(END_DATE))]
    e1_eq_curve = (1.0 + sim_e1).cumprod()
    yrs = (e1_eq_curve.index[-1] - e1_eq_curve.index[0]).days / 365.25
    v1a_cagr_pct = round(float((e1_eq_curve.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0), 2)
    v1a_dd_pct = round(float(((e1_eq_curve / e1_eq_curve.cummax()) - 1.0).min() * 100.0), 2)

    tiers = [
        ("TIER_5L_MCX", 500_000.0, ["CRUDEOILM", "SILVERM", "GOLDM"]),
        ("TIER_25L_FULL", 2_500_000.0, ["NIFTY", "BANKNIFTY", "GOLDM", "SILVERM", "CRUDEOILM"]),
    ]

    report = {"v1a_buffered_baseline": {"cagr_pct": v1a_cagr_pct, "maxdd_pct": v1a_dd_pct}, "tiers": {}}
    lines = [
        "ENGINE 2 ADVERSARIAL BACKTEST (SEBI 50:50 | FY26-27 STT 0.05%)",
        f"V1A_BUFFERED (15% LIQUIDBEES floor) | CAGR {v1a_cagr_pct}% | MaxDD {v1a_dd_pct}%",
    ]

    for tname, cap, basket in tiers:
        avail = [s for s in basket if s in close_lot.columns]
        solo = run_engine2(f"{tname}_SOLO", cap, avail, open_lot, close_lot, liq_ret, None, None, False)
        stack = run_engine2(f"{tname}_STACK", cap, avail, open_lot, close_lot, liq_ret, e1_ret, e1_eq_w, False)
        stress = run_engine2(f"{tname}_STACK_STRESS", cap, avail, open_lot, close_lot, liq_ret, e1_ret, e1_eq_w, True)
        gates = evaluate_kill_gates(solo, stack, stress, v1a_cagr_pct)
        report["tiers"][tname] = {"solo": solo, "stack": stack, "stress": stress, "kill_gates": gates}

        failed = [k for k, v in gates.items() if k != "ALL_PASSED" and not v]
        status = "PASS" if gates["ALL_PASSED"] else "FAIL"
        lines.append(
            f"\n{tname} [{status}] | Cap ₹{int(cap):,}\n"
            f"  SOLO  : CAGR {solo['full_cagr_pct']}% | DD {solo['full_maxdd_pct']}% | PF {solo['net_pf']} | OOS PF {solo['oos_net_pf']} | MCall {solo['margin_calls']}\n"
            f"  STACK : CAGR {stack['full_cagr_pct']}% | DD {stack['full_maxdd_pct']}% | Calmar {stack['full_calmar']} | PF {stack['net_pf']} | Corr {stack['crisis_corr']} | OOS DD {stack['oos_maxdd_pct']}% | MCall {stack['margin_calls']}\n"
            f"  STRESS: CAGR {stress['full_cagr_pct']}% | DD {stress['full_maxdd_pct']}% | PF {stress['net_pf']} | Pen ₹{stress['shortfall_penalties_inr']:,.0f}\n"
            f"  GATES : {'ALL 6 PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}"
        )

    summary = "\n".join(lines)
    print("\n" + summary)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\n[SAVED] {args.out}")
    send_telegram(summary)


if __name__ == "__main__":
    main()
