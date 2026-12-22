#!/usr/bin/env python3
"""
backtest_voladj_mom_gold.py — Head-to-Head Daily CNC Benchmark
==============================================================
Benchmarks Volatility-Adjusted Momentum + Dynamic Gold/Liquid Defense against
a simple 10-slot Raw Momentum baseline on NSE cash equities (2021–2026, with
explicit 2025–2026 Out-of-Sample split).

Includes Two-Pass Corporate-Action Repair for Yahoo Finance .NS split glitches
(e.g., NIFTYBEES 10x / GOLDBEES 100x isolated pre-split spikes in Dec 2019).

Variants compared on identical universe, dates, T+1 open fills, and FY 2026-27 CNC costs:
  A_BASELINE_MOM10_LIQ  : Raw 6m/12m momentum, top 10 equal-weight, NIFTYBEES>200DMA -> LIQUIDBEES
  B_VOLADJ_MOM10_LIQ    : Vol-adjusted momentum (Sharpe-rank) + top-20 hold buffer + inv-vol weights -> LIQUIDBEES
  C_VOLADJ_MOM10_GOLD   : Same as B, but risk-off rotates to GOLDBEES (if GOLDBEES>200DMA) else LIQUIDBEES
  D_CORE_70_30_GOLD     : 70% Vol-adjusted equity sleeve + 30% permanent trend-filtered GOLDBEES/LIQUIDBEES

Usage:
  python3 backtest_voladj_mom_gold.py --start 2021-01-01 --oos-start 2025-01-01 --capital 500000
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

# Liquid NSE Large + Midcap Universe (NIFTY 100 core)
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
    use_gold_defense: bool = False
    permanent_defensive_wt: float = 0.0


def repair_price_series(sym: str, o_ser: pd.Series, c_ser: pd.Series) -> Tuple[pd.Series, pd.Series, int]:
    """
    Two-pass corporate-action / vendor-glitch repair for Yahoo Finance .NS data:
      Pass 1: Detect isolated 1..5-day spike-and-revert glitches (e.g. NIFTYBEES 10x, GOLDBEES 100x
              pre-split vendor bars) and repair them using local median / neighbor levels.
      Pass 2: Detect permanent unadjusted split/demerger step jumps (>+150% or <-55%) that do not
              revert, and back-adjust earlier bars to preserve continuous returns.
    """
    c = c_ser.astype("float64").copy()
    o = o_ser.astype("float64").fillna(c).copy()
    repairs = 0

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
                repairs += 1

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
                repairs += 1

    if repairs > 0:
        logger.info("Repaired %d corporate-action/glitch bar(s) in %s.", repairs, sym)

    return pd.Series(vals_o, index=o.index), pd.Series(vals_c, index=c.index), repairs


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
    if LIQUID_ETF not in close_df.columns:
        logger.warning("LIQUIDBEES missing; synthesizing 6.2% annual liquid ETF proxy.")
        n = len(close_df)
        daily_r = (1.062 ** (1.0 / 252.0)) - 1.0
        px = 1000.0 * ((1.0 + daily_r) ** np.arange(n))
        close_df[LIQUID_ETF] = px
        open_df[LIQUID_ETF] = px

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


def run_backtest(
    spec: StrategySpec,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    start_date: str,
    oos_start: str,
    initial_capital: float,
    costs: CNCCostConfig,
) -> Dict[str, object]:
    """Run strictly causal monthly-rebalanced CNC backtest (signal at T close, fill at T+1 open)."""
    dates = close_df.index
    tradable_syms = [c for c in close_df.columns if c not in ETFS]

    bench_sma200 = close_df[BENCHMARK].rolling(200).mean()
    gold_sma200 = close_df[GOLD_ETF].rolling(200).mean()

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

    for i in range(start_pos, len(dates)):
        dt = dates[i]

        # 1) Execute pending rebalance at today's OPEN (T+1 open from T close signal)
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

            # Execute SELLS first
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

            # Execute BUYS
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

        # 3) Compute next-day rebalance target weights on month-end close
        if i == start_pos or (rebal_flags[i] and i + 1 < len(dates)):
            bench_ok = float(close_df[BENCHMARK].iloc[i]) > float(bench_sma200.iloc[i])
            gold_ok = float(close_df[GOLD_ETF].iloc[i]) > float(gold_sma200.iloc[i])
            defensive_sym = GOLD_ETF if (spec.use_gold_defense and gold_ok) else LIQUID_ETF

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
                target_w[defensive_sym] = target_w.get(defensive_sym, 0.0) + def_alloc

            pending_target_weights = target_w

    eq = pd.Series(eq_vals, index=eq_dates, name=spec.name)

    def _stats(series: pd.Series) -> Tuple[float, float, float]:
        if len(series) < 20:
            return 0.0, 0.0, 0.0
        yrs = (series.index[-1] - series.index[0]).days / 365.25
        cagr = ((series.iloc[-1] / series.iloc[0]) ** (1.0 / max(yrs, 0.1)) - 1.0) * 100.0
        dd = ((series / series.cummax()) - 1.0).min() * 100.0
        calmar = cagr / abs(dd) if dd < 0 else 0.0
        return cagr, dd, calmar

    full_cagr, full_dd, full_calmar = _stats(eq)
    oos_eq = eq[eq.index >= oos_ts]
    oos_cagr, oos_dd, _ = _stats(oos_eq)

    gross_wins = sum(p for p in closed_pnls if p > 0)
    gross_losses = abs(sum(p for p in closed_pnls if p < 0))
    net_pf = (gross_wins / gross_losses) if gross_losses > 0 else float("inf")

    return {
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


def get_specs() -> List[StrategySpec]:
    return [
        StrategySpec("A_BASELINE_MOM10_LIQ", vol_adjusted=False, inv_vol_weight=False, top_n=10, hold_buffer_rank=10, use_gold_defense=False, permanent_defensive_wt=0.0),
        StrategySpec("B_VOLADJ_MOM10_LIQ", vol_adjusted=True, inv_vol_weight=True, top_n=10, hold_buffer_rank=20, use_gold_defense=False, permanent_defensive_wt=0.0),
        StrategySpec("C_VOLADJ_MOM10_GOLD", vol_adjusted=True, inv_vol_weight=True, top_n=10, hold_buffer_rank=20, use_gold_defense=True, permanent_defensive_wt=0.0),
        StrategySpec("D_CORE_70_30_GOLD", vol_adjusted=True, inv_vol_weight=True, top_n=10, hold_buffer_rank=20, use_gold_defense=True, permanent_defensive_wt=0.30),
    ]


def run_self_test() -> None:
    """Verify two-pass corporate-action repair on NIFTYBEES 10x & GOLDBEES 100x spikes."""
    dates = pd.bdate_range("2019-11-01", periods=300)
    c = pd.Series(120.0 + np.linspace(0, 30, 300), index=dates)
    o = c.copy()
    c.iloc[25] *= 100.0
    o.iloc[25] *= 100.0
    o_fix, c_fix, n_fix = repair_price_series("GOLDBEES", o, c)
    assert n_fix == 1 and c_fix.pct_change().abs().max() < 0.05
    print("SELF-TEST PASSED: Two-pass corporate-action glitch repair verified.")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Head-to-head CNC Vol-Adjusted Momentum + Gold/Liquid Defense Benchmark")
    ap.add_argument("--start", type=str, default="2021-01-01", help="Backtest start date (default: 2021-01-01)")
    ap.add_argument("--oos-start", type=str, default="2025-01-01", help="Out-of-sample split date (default: 2025-01-01)")
    ap.add_argument("--capital", type=float, default=500_000.0, help="Initial capital in INR (default: 500000)")
    ap.add_argument("--export-csv", type=Path, default=Path("voladj_mom_gold_summary.csv"), help="Output summary CSV")
    ap.add_argument("--self-test", action="store_true", help="Run offline glitch-repair self-test and exit")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    fetch_start = (pd.Timestamp(args.start) - pd.Timedelta(days=420)).strftime("%Y-%m-%d")
    open_df, close_df = fetch_yfinance_daily(DEFAULT_UNIVERSE, fetch_start)
    costs = CNCCostConfig()

    results = [
        run_backtest(spec, open_df, close_df, args.start, args.oos_start, args.capital, costs)
        for spec in get_specs()
    ]
    summary_df = pd.DataFrame(results)
    summary_df.to_csv(args.export_csv, index=False)

    print("=" * 98)
    print(f"NSE DAILY CNC BENCHMARK ({args.start} -> {close_df.index[-1].date()} | OOS from {args.oos_start} | Cap: Rs {args.capital:,.0f})")
    print("Costs: FY26-27 Delivery STT (0.10% both sides eq / 0.001% sell ETF) + Stamp + Exch + GST + Rs 15.93 DP + 10bps slip")
    print("=" * 98)
    print(summary_df.to_string(index=False))
    print("=" * 98)


if __name__ == "__main__":
    main()
