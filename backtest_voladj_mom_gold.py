#!/usr/bin/env python3
"""
backtest_voladj_mom_gold.py — 13-Year (2013–2026) Multi-Regime CNC Stress Test
==============================================================================
Benchmarks Volatility-Adjusted Momentum + Capped Fast-Exit Gold/Liquid Defense
(50% GOLDBEES / 50% LIQUIDBEES with 50d & 100d SMA gold exits) against
100% Liquid Defense and Raw Momentum across 13+ years of NSE data.

Includes:
  - Two-Pass Corporate-Action + Pass 3 Open-Price Glitch Repair
  - Leading-NaN backfill for LIQUIDBEES (6.2% annual liquid-fund proxy prior to listing)
  - 11 active historical NSE fallen-angel / ex-NIFTY 100 losers to reduce survivorship bias
  - Exact FY 2026-27 Indian Equity Delivery (CNC) + ETF costs + Rs 15.93 DP + 10 bps slippage
  - 5-Regime Stress Table + OOS Max-DD Peak-to-Trough Holding Diagnostics

Usage:
  python3 backtest_voladj_mom_gold.py --start 2013-01-01 --oos-start 2025-01-01 --capital 500000
  python3 backtest_voladj_mom_gold.py --self-test
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("voladj_mom_gold")

BENCHMARK = "NIFTYBEES"
GOLD_ETF = "GOLDBEES"
LIQUID_ETF = "LIQUIDBEES"
ETFS = {BENCHMARK, GOLD_ETF, LIQUID_ETF}

# Liquid NSE Large + Midcap Universe + 11 active historical fallen-angel/ex-NIFTY100 losers
DEFAULT_UNIVERSE = [
    "ABB", "ADANIENT", "ADANIGREEN", "ADANIPORTS", "ADANIPOWER", "AMBUJACEM",
    "APOLLOHOSP", "ASIANPAINT", "ATGL", "AXISBANK", "BAJAJ-AUTO", "BAJAJFINSV",
    "BAJAJHLDNG", "BAJFINANCE", "BANKBARODA", "BEL", "BERGEPAINT", "BHARTIARTL",
    "BOSCHLTD", "BPCL", "BRITANNIA", "CANBK", "CHOLAFIN", "CIPLA",
    "COALINDIA", "COLPAL", "DABUR", "DIVISLAB", "DLF", "DMART",
    "DRREDDY", "EICHERMOT", "ETERNAL", "GAIL", "GODREJCP", "GRASIM",
    "HAL", "HAVELLS", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "ICICIGI", "ICICIPRULI", "INDIGO",
    "INDUSINDBK", "INFY", "IOC", "IRCTC", "ITC", "JINDALSTEL",
    "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LICI", "LT",
    "M&M", "MARICO", "MARUTI", "MOTHERSON", "NAUKRI", "NESTLEIND",
    "NTPC", "ONGC", "PFC", "PIDILITIND", "PNB", "POWERGRID",
    "RECLTD", "RELIANCE", "SBICARD", "SBILIFE", "SBIN", "SHREECEM",
    "SHRIRAMFIN", "SIEMENS", "SRF", "SUNPHARMA", "TATACONSUM", "TATAPOWER",
    "TATASTEEL", "TCS", "TECHM", "TITAN", "TORNTPHARM", "TRENT",
    "TVSMOTOR", "ULTRACEMCO", "UNITDSPR", "VBL", "VEDL", "WIPRO", "ZYDUSLIFE",
    # Historical NSE fallen-angels / severe drawdown names (2013-2024)
    "YESBANK", "IDEA", "ZEEL", "BHEL", "SAIL", "BANDHANBNK",
    "RBLBANK", "PAYTM", "DISHTV", "SUZLON", "RPOWER",
]

STRESS_REGIMES = [
    ("2013-2016 GoldBear", "2013-01-01", "2016-12-31"),
    ("2018-2019 NBFCBear", "2018-01-01", "2019-12-31"),
    ("2020 COVID",         "2020-01-01", "2020-12-31"),
    ("2021-2024 Bull",     "2021-01-01", "2024-12-31"),
    ("2025-2026 OOS",      "2025-01-01", "2026-12-31"),
]


@dataclass(frozen=True)
class CNCCostConfig:
    """FY 2026-27 Indian Equity Delivery (CNC) + ETF statutory charges."""
    equity_stt_rate: float = 0.001        # 0.10% both buy and sell on equity delivery
    etf_stt_sell_rate: float = 0.00001    # 0.001% sell-side STT on ETFs
    exchange_txn_rate: float = 0.0000307  # Rs 306.99/cr NSE cash
    sebi_fee_rate: float = 0.000001       # Rs 10/cr
    stamp_duty_buy_rate: float = 0.00015  # 0.015% buy side for delivery
    gst_rate: float = 0.18
    brokerage_per_order: float = 0.0      # Rs 0 Angel One CNC delivery
    dp_charge_per_sell: float = 15.93     # Rs 13.50 + 18% GST per sell scrip
    equity_slippage_bps: float = 10.0     # 10 bps per side on stocks
    etf_slippage_bps: float = 5.0         # 5 bps per side on ETFs

    def leg_cost(self, symbol: str, side: str, notional: float) -> float:
        if notional <= 0:
            return 0.0
        is_etf = symbol in ETFS
        if is_etf:
            stt = notional * self.etf_stt_sell_rate if side == "SELL" else 0.0
            slip = notional * (self.etf_slippage_bps / 10_000.0)
        else:
            stt = notional * self.equity_stt_rate
            slip = notional * (self.equity_slippage_bps / 10_000.0)

        exch = notional * self.exchange_txn_rate
        sebi = notional * self.sebi_fee_rate
        stamp = notional * self.stamp_duty_buy_rate if side == "BUY" else 0.0
        brok = self.brokerage_per_order
        gst = self.gst_rate * (brok + exch + sebi)
        dp = self.dp_charge_per_sell if side == "SELL" else 0.0
        return stt + exch + sebi + stamp + brok + gst + dp + slip


@dataclass(frozen=True)
class StrategySpec:
    name: str
    vol_adjusted: bool
    inv_vol_weight: bool
    top_n: int = 10
    hold_buffer_rank: int = 10
    gold_cap_fraction: float = 0.0        # Fraction of defensive sleeve allowed in GOLDBEES
    gold_sma_window: int = 200            # Trend filter SMA window for GOLDBEES
    permanent_defensive_wt: float = 0.0


def repair_price_series(sym: str, o_ser: pd.Series, c_ser: pd.Series) -> Tuple[pd.Series, pd.Series, int]:
    """Two-pass corporate-action + Open-price glitch repair for Yahoo Finance .NS data."""
    c = c_ser.astype("float64").copy()
    o = o_ser.astype("float64").fillna(c).copy()
    repaired_dates: List[str] = []

    # Pass 1: Isolated 1..5-day spike-and-revert glitches in Close
    roll_med = c.rolling(11, center=True, min_periods=3).median()
    ratio = c / roll_med
    glitch_mask = (ratio > 2.2) | (ratio < 0.45)
    if glitch_mask.any():
        bad_idx = np.where(glitch_mask.values)[0]
        for idx in bad_idx:
            med_val = float(roll_med.iloc[idx])
            if np.isfinite(med_val) and med_val > 0:
                scale = float(c.iloc[idx]) / med_val
                c.iloc[idx] = float(c.iloc[idx]) / scale
                o.iloc[idx] = float(o.iloc[idx]) / scale
                repaired_dates.append(f"{c.index[idx].date()}(C)")

    # Pass 2: Permanent unadjusted split step in Close
    vals_c = c.values
    vals_o = o.values
    for i in range(1, len(vals_c)):
        prev_c = vals_c[i - 1]
        cur_c = vals_c[i]
        if not (np.isfinite(prev_c) and np.isfinite(cur_c) and prev_c > 0 and cur_c > 0):
            continue
        r = (cur_c / prev_c) - 1.0
        if r > 1.50 or r < -0.55:
            fwd = vals_c[i : min(len(vals_c), i + 4)]
            if np.nanmedian(fwd) > 0 and abs((np.nanmedian(fwd) / cur_c) - 1.0) < 0.25:
                factor = cur_c / prev_c
                vals_c[:i] *= factor
                vals_o[:i] *= factor
                repaired_dates.append(f"{c.index[i].date()}(STEP)")

    # Pass 3: Corrupted Open-price guard (Open diverging >25% from same-day Close or <=0)
    bad_open = (
        (vals_o <= 0)
        | (vals_o / np.where(vals_c > 0, vals_c, np.nan) > 1.25)
        | (vals_o / np.where(vals_c > 0, vals_c, np.nan) < 0.75)
    )
    if np.any(bad_open):
        for idx in np.where(bad_open)[0]:
            vals_o[idx] = vals_c[idx]
            repaired_dates.append(f"{c.index[idx].date()}(O)")

    if repaired_dates and sym in ETFS:
        logger.info("Repaired %d bar(s) in %s: %s", len(repaired_dates), sym, ", ".join(repaired_dates[:10]))

    return pd.Series(vals_o, index=o.index), pd.Series(vals_c, index=c.index), len(repaired_dates)


def backfill_liquid_etf(open_df: pd.DataFrame, close_df: pd.DataFrame, annual_rate: float = 0.062) -> None:
    """Ensure LIQUIDBEES has continuous prices back to index[0] using a 6.2% annual liquid-fund proxy."""
    daily_r = (1.0 + annual_rate) ** (1.0 / 252.0) - 1.0
    n = len(close_df)
    if LIQUID_ETF not in close_df.columns or close_df[LIQUID_ETF].dropna().empty:
        px = 1000.0 * ((1.0 + daily_r) ** np.arange(n))
        close_df[LIQUID_ETF] = px
        open_df[LIQUID_ETF] = px
        return

    c = close_df[LIQUID_ETF].ffill().copy()
    first_valid = c.first_valid_index()
    if first_valid is not None:
        pos = close_df.index.get_loc(first_valid)
        if isinstance(pos, int) and pos > 0:
            for k in range(pos - 1, -1, -1):
                c.iloc[k] = c.iloc[k + 1] / (1.0 + daily_r)
            logger.info("Backfilled %d leading LIQUIDBEES days prior to %s at %.1f%% p.a.", pos, first_valid.date(), annual_rate * 100.0)
    close_df[LIQUID_ETF] = c
    open_df[LIQUID_ETF] = open_df[LIQUID_ETF].fillna(c)


def fetch_yfinance_daily(symbols: List[str], fetch_start: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Download auto-adjusted daily Open & Close matrices from Yahoo Finance (.NS)."""
    import yfinance as yf

    all_syms = sorted(set(symbols) | ETFS)
    tickers = [f"{s}.NS" for s in all_syms]
    logger.info("Downloading daily OHLC for %d NSE tickers from %s...", len(tickers), fetch_start)

    raw = yf.download(
        tickers,
        start=fetch_start,
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="ticker",
    )

    opens: Dict[str, pd.Series] = {}
    closes: Dict[str, pd.Series] = {}

    for sym in all_syms:
        tkr = f"{sym}.NS"
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if tkr not in raw.columns.get_level_values(0):
                    continue
                sub = raw[tkr]
            else:
                sub = raw
            if "Close" not in sub or "Open" not in sub:
                continue
            c = pd.to_numeric(sub["Close"], errors="coerce")
            o = pd.to_numeric(sub["Open"], errors="coerce").fillna(c)
            if c.dropna().shape[0] < 260:
                continue

            o_clean, c_clean, _ = repair_price_series(sym, o, c)
            ret = c_clean.pct_change()
            if (ret > 1.50).any() or (ret < -0.60).any():
                logger.warning("Skipping %s even after repair (max %.1f%% / min %.1f%%).",
                               sym, ret.max() * 100.0, ret.min() * 100.0)
                continue

            opens[sym] = o_clean
            closes[sym] = c_clean
        except Exception:
            continue

    open_df = pd.DataFrame(opens).sort_index()
    close_df = pd.DataFrame(closes).sort_index()
    open_df.index = pd.to_datetime(open_df.index).tz_localize(None)
    close_df.index = pd.to_datetime(close_df.index).tz_localize(None)

    for req in (BENCHMARK, GOLD_ETF):
        if req not in close_df.columns:
            raise RuntimeError(f"Required benchmark/ETF {req} missing from downloaded data.")
        close_df[req] = close_df[req].ffill()
        open_df[req] = open_df[req].fillna(close_df[req])

    backfill_liquid_etf(open_df, close_df)
    logger.info("Loaded %d clean NSE symbols (%s -> %s).", close_df.shape[1], close_df.index[0].date(), close_df.index[-1].date())
    return open_df, close_df


def compute_scores(
    close_df: pd.DataFrame,
    date_idx: int,
    tradable_syms: List[str],
    vol_adjusted: bool,
) -> Tuple[pd.Series, pd.Series]:
    """Strictly causal momentum score & 6m annualized vol using closes up to date_idx."""
    end_i = date_idx - 5 if vol_adjusted else date_idx
    if end_i < 252:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    c_now = close_df.iloc[date_idx][tradable_syms]
    c_end = close_df.iloc[end_i][tradable_syms]
    c_6m = close_df.iloc[end_i - 126][tradable_syms]
    c_12m = close_df.iloc[end_i - 252][tradable_syms]
    sma_200 = close_df.iloc[date_idx - 199 : date_idx + 1][tradable_syms].mean()

    ret_6m = (c_end / c_6m) - 1.0
    ret_12m = (c_end / c_12m) - 1.0
    blend_ret = 0.5 * ret_6m + 0.5 * ret_12m

    daily_rets = close_df.iloc[date_idx - 126 : date_idx + 1][tradable_syms].pct_change().dropna(how="all")
    ann_vol = daily_rets.std() * math.sqrt(252.0)

    valid = (c_now > sma_200) & (blend_ret > 0) & (ann_vol > 0.05) & c_now.notna() & c_12m.notna()
    if not valid.any():
        return pd.Series(dtype=float), pd.Series(dtype=float)

    if vol_adjusted:
        score = (blend_ret[valid] / ann_vol[valid]).dropna().sort_values(ascending=False)
    else:
        score = blend_ret[valid].dropna().sort_values(ascending=False)

    return score, ann_vol[score.index]


def calc_period_stats(series: pd.Series) -> Tuple[float, float, float]:
    if len(series) < 20:
        return 0.0, 0.0, 0.0
    yrs = (series.index[-1] - series.index[0]).days / 365.25
    cagr = ((series.iloc[-1] / series.iloc[0]) ** (1.0 / max(yrs, 0.1)) - 1.0) * 100.0
    dd = ((series / series.cummax()) - 1.0).min() * 100.0
    calmar = cagr / abs(dd) if dd < 0 else 0.0
    return cagr, dd, calmar


def run_backtest(
    spec: StrategySpec,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    start_date: str,
    oos_start: str,
    initial_capital: float,
    costs: CNCCostConfig,
) -> Tuple[Dict[str, object], pd.Series, Dict[str, str]]:
    """Run strictly causal monthly-rebalanced CNC backtest (signal at T close, fill at T+1 open)."""
    dates = close_df.index
    tradable_syms = [c for c in close_df.columns if c not in ETFS]

    bench_sma200 = close_df[BENCHMARK].rolling(200).mean()
    gold_sma = close_df[GOLD_ETF].rolling(spec.gold_sma_window).mean()

    start_ts = pd.Timestamp(start_date)
    oos_ts = pd.Timestamp(oos_start)
    start_pos = int(dates.searchsorted(start_ts))
    if start_pos < 260:
        start_pos = 260

    month_ids = pd.Series(dates.to_period("M"), index=dates)
    rebal_flags = (month_ids != month_ids.shift(-1)).values

    cash = float(initial_capital)
    holdings: Dict[str, int] = {}
    avg_entry: Dict[str, float] = {}
    total_friction = 0.0
    closed_pnls: List[float] = []
    pending_target_weights: Optional[Dict[str, float]] = None

    eq_dates: List[pd.Timestamp] = []
    eq_vals: List[float] = []
    holdings_log: Dict[pd.Timestamp, List[str]] = {}

    for i in range(start_pos, len(dates)):
        dt = dates[i]

        # 1) Execute pending rebalance at today's OPEN
        if pending_target_weights is not None:
            open_px = open_df.iloc[i]
            port_open_val = cash
            for sym, qty in holdings.items():
                px = float(open_px.get(sym, np.nan))
                if np.isnan(px):
                    px = float(close_df.iloc[i - 1][sym])
                port_open_val += qty * px

            target_shares: Dict[str, int] = {}
            for sym, wt in pending_target_weights.items():
                px = float(open_px.get(sym, np.nan))
                if np.isnan(px) or px <= 0:
                    continue
                target_shares[sym] = int((port_open_val * 0.995 * wt) // px)

            for sym in list(holdings.keys()):
                cur_q = holdings[sym]
                tgt_q = target_shares.get(sym, 0)
                if tgt_q < cur_q:
                    sell_q = cur_q - tgt_q
                    px = float(open_px.get(sym, close_df.iloc[i - 1][sym]))
                    notional = sell_q * px
                    c_fee = costs.leg_cost(sym, "SELL", notional)
                    cash += notional - c_fee
                    total_friction += c_fee

                    entry_p = avg_entry.get(sym, px)
                    buy_fee_est = costs.leg_cost(sym, "BUY", sell_q * entry_p)
                    closed_pnls.append((px - entry_p) * sell_q - c_fee - buy_fee_est)

                    if tgt_q == 0:
                        del holdings[sym]
                        avg_entry.pop(sym, None)
                    else:
                        holdings[sym] = tgt_q

            for sym, tgt_q in target_shares.items():
                cur_q = holdings.get(sym, 0)
                if tgt_q > cur_q:
                    buy_q = tgt_q - cur_q
                    px = float(open_px.get(sym, np.nan))
                    if np.isnan(px) or px <= 0:
                        continue
                    notional = buy_q * px
                    c_fee = costs.leg_cost(sym, "BUY", notional)
                    if notional + c_fee > cash:
                        buy_q = int((cash * 0.996) // px)
                        if buy_q <= 0:
                            continue
                        notional = buy_q * px
                        c_fee = costs.leg_cost(sym, "BUY", notional)
                    cash -= (notional + c_fee)
                    total_friction += c_fee

                    old_val = cur_q * avg_entry.get(sym, px)
                    new_q = cur_q + buy_q
                    avg_entry[sym] = (old_val + notional) / new_q
                    holdings[sym] = new_q

            pending_target_weights = None

        # 2) Mark-to-market at today's CLOSE
        close_px = close_df.iloc[i]
        mtm = cash
        for sym, qty in holdings.items():
            px = float(close_px.get(sym, np.nan))
            if np.isnan(px):
                px = float(close_df[sym].iloc[: i + 1].dropna().iloc[-1])
            mtm += qty * px
        eq_dates.append(dt)
        eq_vals.append(mtm)
        holdings_log[dt] = sorted(holdings.keys())

        # 3) Compute next-day rebalance target weights on month-end close
        if i == start_pos or (rebal_flags[i] and i + 1 < len(dates)):
            bench_ok = float(close_df[BENCHMARK].iloc[i]) > float(bench_sma200.iloc[i])
            gold_ok = float(close_df[GOLD_ETF].iloc[i]) > float(gold_sma.iloc[i])

            target_w: Dict[str, float] = {}
            eq_alloc = (1.0 - spec.permanent_defensive_wt) if bench_ok else 0.0
            def_alloc = 1.0 - eq_alloc

            if eq_alloc > 0:
                scores, vols = compute_scores(close_df, i, tradable_syms, spec.vol_adjusted)
                ranked = list(scores.index)
                kept = [s for s in holdings if s not in ETFS and s in ranked[: spec.hold_buffer_rank]]
                selected = list(kept[: spec.top_n])
                for s in ranked:
                    if len(selected) >= spec.top_n:
                        break
                    if s not in selected:
                        selected.append(s)

                if selected:
                    if spec.inv_vol_weight:
                        inv_v = 1.0 / vols.loc[selected].clip(lower=0.10)
                        w_series = inv_v / inv_v.sum()
                        for s in selected:
                            target_w[s] = eq_alloc * float(w_series.loc[s])
                    else:
                        w_each = eq_alloc / len(selected)
                        for s in selected:
                            target_w[s] = w_each
                else:
                    def_alloc += eq_alloc

            if def_alloc > 0:
                if spec.gold_cap_fraction > 0 and gold_ok:
                    g_wt = def_alloc * spec.gold_cap_fraction
                    l_wt = def_alloc - g_wt
                    target_w[GOLD_ETF] = target_w.get(GOLD_ETF, 0.0) + g_wt
                    if l_wt > 0:
                        target_w[LIQUID_ETF] = target_w.get(LIQUID_ETF, 0.0) + l_wt
                else:
                    target_w[LIQUID_ETF] = target_w.get(LIQUID_ETF, 0.0) + def_alloc

            pending_target_weights = target_w

    eq = pd.Series(eq_vals, index=eq_dates, name=spec.name)
    full_cagr, full_dd, full_calmar = calc_period_stats(eq)
    oos_eq = eq[eq.index >= oos_ts]
    oos_cagr, oos_dd, _ = calc_period_stats(oos_eq)

    # Diagnostic: OOS Max-DD peak -> trough date & holdings
    dd_diag = {"Strategy": spec.name, "OOS Peak->Trough": "N/A", "Trough Holdings": ""}
    if len(oos_eq) >= 5:
        dd_ser = (oos_eq / oos_eq.cummax()) - 1.0
        trough_dt = dd_ser.idxmin()
        peak_dt = oos_eq.loc[:trough_dt].idxmax()
        h_list = holdings_log.get(trough_dt, [])
        dd_diag = {
            "Strategy": spec.name,
            "OOS Peak->Trough": f"{peak_dt.date()} -> {trough_dt.date()} ({dd_ser.loc[trough_dt]*100:.1f}%)",
            "Trough Holdings": ",".join(h_list[:6]) + ("..." if len(h_list) > 6 else ""),
        }

    gross_wins = sum(p for p in closed_pnls if p > 0)
    gross_losses = abs(sum(p for p in closed_pnls if p < 0))
    net_pf = (gross_wins / gross_losses) if gross_losses > 0 else float("inf")

    row = {
        "Strategy": spec.name,
        "Full CAGR%": round(full_cagr, 2),
        "Full MaxDD%": round(full_dd, 2),
        "Calmar": round(full_calmar, 2),
        "OOS CAGR%": round(oos_cagr, 2),
        "OOS MaxDD%": round(oos_dd, 2),
        "Net PF": round(net_pf, 2),
        "Friction (Rs)": round(total_friction, 0),
        "Final Eq (Rs)": round(float(eq.iloc[-1]), 0),
    }
    return row, eq, dd_diag


def build_regime_table(eq_curves: Dict[str, pd.Series]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for label, s_dt, e_dt in STRESS_REGIMES:
        row: Dict[str, object] = {"Regime": label}
        has_data = False
        for name, eq in eq_curves.items():
            sub = eq[(eq.index >= pd.Timestamp(s_dt)) & (eq.index <= pd.Timestamp(e_dt))]
            if len(sub) >= 20:
                has_data = True
                cagr, dd, _ = calc_period_stats(sub)
                short = name.split("_")[0] + "_" + name.split("_")[-1]
                row[f"{short} (CAGR/DD)"] = f"{cagr:+.1f}% / {dd:.1f}%"
        if has_data:
            rows.append(row)
    return pd.DataFrame(rows)


def get_specs() -> List[StrategySpec]:
    return [
        StrategySpec("A_BASELINE_MOM10_LIQ", vol_adjusted=False, inv_vol_weight=False, top_n=10, hold_buffer_rank=10, gold_cap_fraction=0.0, gold_sma_window=200),
        StrategySpec("B_VOLADJ_MOM10_LIQ", vol_adjusted=True, inv_vol_weight=True, top_n=10, hold_buffer_rank=20, gold_cap_fraction=0.0, gold_sma_window=200),
        StrategySpec("E_CAP50_GOLD_SMA50", vol_adjusted=True, inv_vol_weight=True, top_n=10, hold_buffer_rank=20, gold_cap_fraction=0.50, gold_sma_window=50),
        StrategySpec("F_CAP50_GOLD_SMA100", vol_adjusted=True, inv_vol_weight=True, top_n=10, hold_buffer_rank=20, gold_cap_fraction=0.50, gold_sma_window=100),
    ]


def run_self_test() -> None:
    dates = pd.bdate_range("2024-01-01", periods=100)
    c = pd.Series(60.0 + np.linspace(0, 10, 100), index=dates)
    o = c.copy()
    o.iloc[40] = 95.0  # +50% corrupted Yahoo Open tick
    o_fix, c_fix, n_fix = repair_price_series("GOLDBEES", o, c)
    assert n_fix == 1 and abs(o_fix.iloc[40] - c_fix.iloc[40]) < 1e-6
    specs = get_specs()
    assert len(specs) == 4 and specs[2].gold_cap_fraction == 0.50 and specs[2].gold_sma_window == 50
    print("SELF-TEST PASSED: Open-price guard & capped fast-exit Gold specs verified.")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="13-Year Multi-Regime CNC Vol-Adjusted Momentum + Capped Gold Stress Test")
    ap.add_argument("--start", type=str, default="2013-01-01", help="Backtest start date (default: 2013-01-01)")
    ap.add_argument("--oos-start", type=str, default="2025-01-01", help="Out-of-sample split date (default: 2025-01-01)")
    ap.add_argument("--capital", type=float, default=500_000.0, help="Initial capital in INR (default: 500000)")
    ap.add_argument("--export-csv", type=Path, default=Path("voladj_mom_gold_summary.csv"), help="Output summary CSV")
    ap.add_argument("--self-test", action="store_true", help="Run offline self-test and exit")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    fetch_start = (pd.Timestamp(args.start) - pd.Timedelta(days=420)).strftime("%Y-%m-%d")
    open_df, close_df = fetch_yfinance_daily(DEFAULT_UNIVERSE, fetch_start)
    costs = CNCCostConfig()

    results = []
    eq_curves: Dict[str, pd.Series] = {}
    dd_diags = []
    for spec in get_specs():
        row, eq, diag = run_backtest(spec, open_df, close_df, args.start, args.oos_start, args.capital, costs)
        results.append(row)
        eq_curves[spec.name] = eq
        dd_diags.append(diag)

    summary_df = pd.DataFrame(results)
    summary_df.to_csv(args.export_csv, index=False)
    regime_df = build_regime_table(eq_curves)
    diag_df = pd.DataFrame(dd_diags)

    print("=" * 102)
    print(f"NSE 13-YEAR CNC STRESS TEST ({args.start} -> {close_df.index[-1].date()} | OOS from {args.oos_start} | Cap: Rs {args.capital:,.0f})")
    print("Costs: FY26-27 Delivery STT (0.10% both sides eq / 0.001% sell ETF) + Stamp + Exch + GST + Rs 15.93 DP + 10bps slip")
    print("=" * 102)
    print(summary_df.to_string(index=False))
    print("\n--- REGIME-BY-REGIME STRESS BREAKDOWN (CAGR% / MaxDD%) ---")
    print(regime_df.to_string(index=False))
    print("\n--- OOS MAX-DD DIAGNOSTIC (PEAK -> TROUGH & HOLDINGS) ---")
    print(diag_df.to_string(index=False))
    print("=" * 102)


if __name__ == "__main__":
    main()
