#!/usr/bin/env python3
"""
Audited Multi-Stock NSE Daily Backtest: Donchian (#1) vs AlphaTrend (#2)
- Strict chronological daily engine (zero intraday-to-open lookahead)
- Exact TradingView Pine v6 parity (SMA-seeded EMA/RMA, NaN-safe MFI, AlphaTrend carry-forward)
- Verified 2026 NSE CNC delivery + same-day intraday charges, nearest-rupee STT, SEBI 80/20 T+1 holdback
- Exact unrounded equity-to-ledger reconciliation assertion
- Disjoint Half-1 / Half-2 splits, Nifty 50 benchmark, and EMA-conditioned 20-seed Coin-Flip baseline
"""

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import yfinance as yf

# =============================================================================
# 1. DEFAULT CONFIGURATION
# =============================================================================
# Note: Any static list of current large-caps carries survivorship bias.
# Judge each strategy strictly against the EMA-conditioned Coin-Flip baseline below.
WATCHLIST = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "SBIN.NS", "BHARTIARTL.NS", "LT.NS", "ITC.NS", "AXISBANK.NS",
    "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS", "M&M.NS", "TITAN.NS",
    "TATASTEEL.NS", "NTPC.NS", "POWERGRID.NS", "HINDUNILVR.NS", "KOTAKBANK.NS",
]
BENCHMARK_TICKER = "^NSEI"

START_DATE = "2018-10-01"       # >250 trading days warmup before EVAL_START
EVAL_START = "2020-01-01"
END_DATE: Optional[str] = None  # None = latest available trading day

INITIAL_CAPITAL = 500_000.0
MAX_SLOTS = 5
RISK_PER_TRADE = 0.015          # 1.5% equity risk per trade (capped by slot capital)
SEBI_T1_HOLDBACK_PCT = 0.20     # 20% of CNC delivery sale proceeds held until T+1

# Strategy Parameters (Long-Only for Indian CNC Cash Delivery)
USE_EMA200_FILTER = True
EMA_LEN = 200
ATR_LEN = 14
SL_ATR_MULT = 1.5
USE_FIXED_TP = False            # False = opposite signal exit; True = fixed RR target
TP_RR = 2.0

DC_LEN = 20                     # Donchian lookback
DC_STATE_FLIP = True            # True = TradeIQ state-flip signal; False = every breakout bar
AT_PERIOD = 14                  # AlphaTrend period
AT_COEFF = 1.0                  # AlphaTrend ATR multiplier
COIN_FLIP_SEEDS = 20            # Monte Carlo seeds for coin-flip hurdle

# Broker & Verified 2026 NSE Cash Equity Statutory Charges
BROKER_PROFILE = "ANGEL_ONE"    # "ANGEL_ONE" (Rs.20 CNC + Rs.23.60 DP) or "ZERODHA" (Rs.0 CNC + Rs.15.93 DP)
DELIVERY_BROKERAGE_FLAT = 20.0
DP_CHARGE_SELL = 23.60

DELIVERY_STT_PCT = 0.0010       # 0.10% on both buy and sell
DELIVERY_STAMP_BUY_PCT = 0.00015# 0.015% on buy only
INTRADAY_STT_SELL_PCT = 0.00025 # 0.025% on sell only (same-day EntryBarStop/Target)
INTRADAY_STAMP_BUY_PCT = 0.00003# 0.003% on buy only
NSE_TXN_IPFT_PCT = 0.0000317    # 0.00307% NSE txn + 0.0001% IPFT
SEBI_FEE_PCT = 0.000001         # Rs.10 / crore = 0.0001%
GST_RATE = 0.18                 # 18% GST on brokerage + exchange + SEBI charges

INTRADAY_BROKERAGE_PCT = 0.0003 # 0.03% capped at Rs.20/order on same-day exits
INTRADAY_BROKERAGE_CAP = 20.0
SLIPPAGE_PCT = 0.0005           # 0.05% per side


@dataclass
class Position:
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: int
    stop_price: float
    target_price: Optional[float]
    signal_atr: float
    buy_cost: float
    exit_next_open: bool = False


def apply_broker_profile(profile: str) -> None:
    global BROKER_PROFILE, DELIVERY_BROKERAGE_FLAT, DP_CHARGE_SELL
    BROKER_PROFILE = profile.upper()
    if BROKER_PROFILE == "ZERODHA":
        DELIVERY_BROKERAGE_FLAT = 0.0
        DP_CHARGE_SELL = 15.93
    elif BROKER_PROFILE == "ANGEL_ONE":
        DELIVERY_BROKERAGE_FLAT = 20.0
        DP_CHARGE_SELL = 23.60
    else:
        raise ValueError(f"Unsupported broker profile: {profile}")


# =============================================================================
# 2. PINE-PARITY INDICATORS (EXACT SMA-SEEDED EMA/RMA & NaN-SAFE MFI)
# =============================================================================
def pine_ema(series: pd.Series, length: int) -> pd.Series:
    vals = series.to_numpy(dtype=float)
    n = len(vals)
    out = np.full(n, np.nan, dtype=float)
    alpha = 2.0 / (length + 1.0)
    valid_idx = np.flatnonzero(~np.isnan(vals))
    if len(valid_idx) < length:
        return pd.Series(out, index=series.index)

    seed_pos = valid_idx[length - 1]
    out[seed_pos] = np.mean(vals[valid_idx[:length]])
    for i in range(seed_pos + 1, n):
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1] if not np.isnan(vals[i]) else out[i - 1]
    return pd.Series(out, index=series.index)


def pine_rma(series: pd.Series, length: int) -> pd.Series:
    vals = series.to_numpy(dtype=float)
    n = len(vals)
    out = np.full(n, np.nan, dtype=float)
    alpha = 1.0 / length
    valid_idx = np.flatnonzero(~np.isnan(vals))
    if len(valid_idx) < length:
        return pd.Series(out, index=series.index)

    seed_pos = valid_idx[length - 1]
    out[seed_pos] = np.mean(vals[valid_idx[:length]])
    for i in range(seed_pos + 1, n):
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1] if not np.isnan(vals[i]) else out[i - 1]
    return pd.Series(out, index=series.index)


def pine_mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int) -> pd.Series:
    tp = (high + low + close) / 3.0
    tp_diff = tp.diff()  # Bar 0 is NaN, matching Pine ta.change(hlc3)
    rmf = tp * volume

    pos_mf = pd.Series(np.where(tp_diff.isna(), np.nan, np.where(tp_diff > 0, rmf, 0.0)), index=close.index)
    neg_mf = pd.Series(np.where(tp_diff.isna(), np.nan, np.where(tp_diff < 0, rmf, 0.0)), index=close.index)

    pos_sum = pos_mf.rolling(period, min_periods=period).sum()
    neg_sum = neg_mf.rolling(period, min_periods=period).sum()

    mfi = pd.Series(np.nan, index=close.index, dtype=float)
    valid = pos_sum.notna() & neg_sum.notna()
    neg_zero = valid & (neg_sum == 0) & (pos_sum > 0)
    pos_zero = valid & (pos_sum == 0) & (neg_sum > 0)
    normal = valid & (pos_sum > 0) & (neg_sum > 0)

    # Zero-volume / flat-price windows (both sums == 0) stay NaN, matching Pine 0/0 -> na
    mfi.loc[neg_zero] = 100.0
    mfi.loc[pos_zero] = 0.0
    mfr = pos_sum.loc[normal] / neg_sum.loc[normal]
    mfi.loc[normal] = 100.0 - (100.0 / (1.0 + mfr))
    return mfi


def download_nse_data(tickers: List[str], start: str, end: Optional[str]) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    all_syms = tickers + [BENCHMARK_TICKER]
    print(f"Downloading daily OHLCV for {len(tickers)} NSE equities + {BENCHMARK_TICKER}...")
    raw = yf.download(
        tickers=all_syms,
        start=start,
        end=end,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )

    def clean_df(sym: str) -> Optional[pd.DataFrame]:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if sym not in raw.columns.get_level_values(0):
                    return None
                df = raw[sym].copy()
            else:
                df = raw.copy()
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df[~df.index.duplicated(keep="last")].sort_index()
            return df if len(df) >= EMA_LEN + 50 else None
        except Exception as exc:
            print(f"Skipping {sym}: {exc}")
            return None

    data: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        cleaned = clean_df(t)
        if cleaned is not None:
            data[t] = cleaned

    bench_df = clean_df(BENCHMARK_TICKER)
    if bench_df is None:
        bench_df = pd.DataFrame()

    print(f"Loaded {len(data)} valid equities.\n")
    return data, bench_df


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    prev_close = out["Close"].shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    out["ema200"] = pine_ema(out["Close"], EMA_LEN)
    out["atr14"] = pine_rma(tr, ATR_LEN)
    vol_sma20 = out["Volume"].rolling(20, min_periods=20).mean()
    out["rvol20"] = (out["Volume"] / vol_sma20.replace(0, np.nan)).fillna(1.0)

    # --- #1 Donchian Channels (strictly shifted by 1 bar) ---
    out["dc_upper"] = out["High"].shift(1).rolling(DC_LEN, min_periods=DC_LEN).max()
    out["dc_lower"] = out["Low"].shift(1).rolling(DC_LEN, min_periods=DC_LEN).min()
    dc_break_up = (out["Close"] > out["dc_upper"]).fillna(False).to_numpy()
    dc_break_dn = (out["Close"] < out["dc_lower"]).fillna(False).to_numpy()

    n = len(out)
    if DC_STATE_FLIP:
        dc_long = np.zeros(n, dtype=bool)
        dc_short = np.zeros(n, dtype=bool)
        dc_dir = 0
        for i in range(n):
            if dc_break_up[i] and dc_dir != 1:
                dc_long[i] = True
                dc_dir = 1
            elif dc_break_dn[i] and dc_dir != -1:
                dc_short[i] = True
                dc_dir = -1
        out["dc_raw_long"] = dc_long
        out["dc_raw_short"] = dc_short
    else:
        out["dc_raw_long"] = dc_break_up
        out["dc_raw_short"] = dc_break_dn

    # --- #2 AlphaTrend (Pine v6 parity with NaN MFI carry-forward) ---
    at_atr = tr.rolling(AT_PERIOD, min_periods=AT_PERIOD).mean()
    mfi = pine_mfi(out["High"], out["Low"], out["Close"], out["Volume"], AT_PERIOD)
    up_t = (out["Low"] - at_atr * AT_COEFF).to_numpy()
    dn_t = (out["High"] + at_atr * AT_COEFF).to_numpy()
    at_atr_arr = at_atr.to_numpy()
    mfi_arr = mfi.to_numpy()

    at_vals = np.full(n, np.nan, dtype=float)
    for i in range(n):
        if np.isnan(at_atr_arr[i]) or np.isnan(mfi_arr[i]):
            if i > 0:
                at_vals[i] = at_vals[i - 1]  # Matches Pine `var float alphaTrend`
            continue
        bull = mfi_arr[i] >= 50.0
        if i == 0 or np.isnan(at_vals[i - 1]):
            at_vals[i] = up_t[i] if bull else dn_t[i]
        elif bull:
            at_vals[i] = max(up_t[i], at_vals[i - 1])
        else:
            at_vals[i] = min(dn_t[i], at_vals[i - 1])

    at_series = pd.Series(at_vals, index=out.index)
    at_lag2 = at_series.shift(2)
    cross_up = ((at_series > at_lag2) & (at_series.shift(1) <= at_lag2.shift(1))).fillna(False).to_numpy()
    cross_dn = ((at_series < at_lag2) & (at_series.shift(1) >= at_lag2.shift(1))).fillna(False).to_numpy()

    at_long = np.zeros(n, dtype=bool)
    at_short = np.zeros(n, dtype=bool)
    at_dir = 0
    for i in range(n):
        if cross_up[i] and at_dir != 1:
            at_long[i] = True
            at_dir = 1
        elif cross_dn[i] and at_dir != -1:
            at_short[i] = True
            at_dir = -1

    out["at_raw_long"] = at_long
    out["at_raw_short"] = at_short
    return out


# =============================================================================
# 3. 2026 NSE COST MODEL (NEAREST-RUPEE STT, CNC & SAME-DAY INTRADAY)
# =============================================================================
def round_stt(val: float) -> float:
    return float(int(val + 0.5))


def calc_delivery_buy_cost(notional: float) -> float:
    stt = round_stt(notional * DELIVERY_STT_PCT)
    stamp = notional * DELIVERY_STAMP_BUY_PCT
    services = DELIVERY_BROKERAGE_FLAT + notional * (NSE_TXN_IPFT_PCT + SEBI_FEE_PCT)
    return stt + stamp + services * (1.0 + GST_RATE)


def calc_delivery_sell_cost(notional: float) -> float:
    stt = round_stt(notional * DELIVERY_STT_PCT)
    services = DELIVERY_BROKERAGE_FLAT + notional * (NSE_TXN_IPFT_PCT + SEBI_FEE_PCT)
    return stt + services * (1.0 + GST_RATE) + DP_CHARGE_SELL


def calc_intraday_buy_cost(notional: float) -> float:
    brok = min(notional * INTRADAY_BROKERAGE_PCT, INTRADAY_BROKERAGE_CAP)
    stamp = notional * INTRADAY_STAMP_BUY_PCT
    services = brok + notional * (NSE_TXN_IPFT_PCT + SEBI_FEE_PCT)
    return stamp + services * (1.0 + GST_RATE)


def calc_intraday_sell_cost(notional: float) -> float:
    brok = min(notional * INTRADAY_BROKERAGE_PCT, INTRADAY_BROKERAGE_CAP)
    stt = round_stt(notional * INTRADAY_STT_SELL_PCT)
    services = brok + notional * (NSE_TXN_IPFT_PCT + SEBI_FEE_PCT)
    return stt + services * (1.0 + GST_RATE)


# =============================================================================
# 4. CHRONOLOGICAL PORTFOLIO SIMULATION ENGINE (ZERO LOOKAHEAD)
# =============================================================================
def run_portfolio_backtest(
    prepared_data: Dict[str, pd.DataFrame],
    long_col: str,
    short_col: str,
    strategy_label: str,
    sim_dates: List[pd.Timestamp],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cash = INITIAL_CAPITAL
    pending_t1_cash = 0.0
    exact_net_pnl_sum = 0.0
    positions: Dict[str, Position] = {}
    pending_entries: List[Tuple[str, float, float]] = []
    last_close_cache: Dict[str, float] = {}

    trades = []
    equity_records = []

    def close_position(pos: Position, exit_date: pd.Timestamp, raw_exit_px: float, reason: str, is_final_bar: bool = False):
        nonlocal cash, pending_t1_cash, exact_net_pnl_sum
        fill_px = raw_exit_px * (1.0 - SLIPPAGE_PCT)
        buy_notional = pos.entry_price * pos.shares
        sell_notional = fill_px * pos.shares

        same_day = exit_date == pos.entry_date
        if same_day:
            # Exchange settles same-day CNC buy+sell as intraday (refund delivery buy-cost excess)
            true_buy_cost = calc_intraday_buy_cost(buy_notional)
            true_sell_cost = calc_intraday_sell_cost(sell_notional)
            buy_cost_adj = pos.buy_cost - true_buy_cost
            net_proceeds = sell_notional - true_sell_cost + buy_cost_adj
            total_costs = true_buy_cost + true_sell_cost
            cash += net_proceeds
        else:
            sell_cost = calc_delivery_sell_cost(sell_notional)
            net_proceeds = sell_notional - sell_cost
            total_costs = pos.buy_cost + sell_cost
            if SEBI_T1_HOLDBACK_PCT > 0 and not is_final_bar and net_proceeds > 0:
                hold = net_proceeds * SEBI_T1_HOLDBACK_PCT
                cash += net_proceeds - hold
                pending_t1_cash += hold
            else:
                cash += net_proceeds

        gross_pnl = (fill_px - pos.entry_price) * pos.shares
        net_pnl = gross_pnl - total_costs
        exact_net_pnl_sum += net_pnl
        init_risk = max(1e-6, (pos.entry_price - pos.stop_price) * pos.shares)
        trades.append(
            {
                "strategy": strategy_label,
                "ticker": pos.ticker,
                "entry_date": pos.entry_date,
                "exit_date": exit_date,
                "shares": pos.shares,
                "entry_price": round(pos.entry_price, 2),
                "exit_price": round(fill_px, 2),
                "gross_pnl": round(gross_pnl, 2),
                "costs": round(total_costs, 2),
                "net_pnl": round(net_pnl, 2),
                "r_mult": round(net_pnl / init_risk, 3),
                "hold_days": (exit_date - pos.entry_date).days,
                "reason": reason,
            }
        )

    buy_fee_rate = DELIVERY_STT_PCT + DELIVERY_STAMP_BUY_PCT + (NSE_TXN_IPFT_PCT + SEBI_FEE_PCT) * (1.0 + GST_RATE)
    fixed_buy_fee = DELIVERY_BROKERAGE_FLAT * (1.0 + GST_RATE) + 1.0  # +Rs.1 buffer for nearest-rupee STT

    for idx, dt in enumerate(sim_dates):
        is_final = idx == len(sim_dates) - 1

        # STEP 0 (Pre-Open): Unlock T+1 settled cash from previous trading day
        cash += pending_t1_cash
        pending_t1_cash = 0.0

        # STEP 1 (9:15 AM Open Exits): ONLY OppSignal & Overnight Gap stops/targets
        for t in list(positions.keys()):
            pos = positions[t]
            df = prepared_data[t]
            if dt not in df.index:
                continue
            open_px = float(df.at[dt, "Open"])
            if pos.exit_next_open:
                close_position(pos, dt, open_px, "OppSignal", is_final)
                del positions[t]
            elif open_px <= pos.stop_price:
                close_position(pos, dt, open_px, "StopGap", is_final)
                del positions[t]
            elif pos.target_price is not None and open_px >= pos.target_price:
                close_position(pos, dt, open_px, "TargetGap", is_final)
                del positions[t]

        # STEP 2 (9:15 AM Open Entries): Uses ONLY slots & cash available at 9:15 AM
        if pending_entries and not is_final:
            open_mkt_val = 0.0
            for t, pos in positions.items():
                px = float(prepared_data[t].at[dt, "Open"]) if dt in prepared_data[t].index else last_close_cache.get(t, pos.entry_price)
                open_mkt_val += px * pos.shares
            est_equity = cash + pending_t1_cash + open_mkt_val

            pending_entries.sort(key=lambda x: x[1], reverse=True)
            for t, _score, sig_atr in pending_entries:
                if len(positions) >= MAX_SLOTS:
                    break
                if t in positions or dt not in prepared_data[t].index:
                    continue
                if np.isnan(sig_atr) or sig_atr <= 0:
                    continue

                open_px = float(prepared_data[t].at[dt, "Open"])
                fill_px = open_px * (1.0 + SLIPPAGE_PCT)
                stop_dist = SL_ATR_MULT * sig_atr
                if fill_px <= stop_dist:
                    continue

                risk_qty = int((est_equity * RISK_PER_TRADE) / stop_dist)
                slot_cap = est_equity / MAX_SLOTS
                slot_qty = int(max(0.0, slot_cap - fixed_buy_fee) / (fill_px * (1.0 + buy_fee_rate)))
                cash_qty = int(max(0.0, cash - fixed_buy_fee) / (fill_px * (1.0 + buy_fee_rate)))
                shares = min(risk_qty, slot_qty, cash_qty)
                if shares <= 0:
                    continue

                notional = fill_px * shares
                buy_cost = calc_delivery_buy_cost(notional)
                while shares > 0 and (notional + buy_cost > cash):
                    shares -= 1
                    notional = fill_px * shares
                    buy_cost = calc_delivery_buy_cost(notional)
                if shares <= 0:
                    continue

                cash -= notional + buy_cost
                stop_px = fill_px - stop_dist
                target_px = (fill_px + stop_dist * TP_RR) if USE_FIXED_TP else None

                positions[t] = Position(
                    ticker=t,
                    entry_date=dt,
                    entry_price=fill_px,
                    shares=shares,
                    stop_price=stop_px,
                    target_price=target_px,
                    signal_atr=sig_atr,
                    buy_cost=buy_cost,
                )

        pending_entries = []

        # STEP 3 (9:15 AM - 3:30 PM Intraday): Stops & targets on ALL open positions
        for t in list(positions.keys()):
            pos = positions[t]
            df = prepared_data[t]
            if dt not in df.index:
                continue
            row = df.loc[dt]
            high_px, low_px = float(row["High"]), float(row["Low"])
            same_day = pos.entry_date == dt

            # Conservative precedence: stop checked before target on same daily bar
            if low_px <= pos.stop_price:
                close_position(pos, dt, pos.stop_price, "EntryBarStop" if same_day else "StopHit", is_final)
                del positions[t]
            elif pos.target_price is not None and high_px >= pos.target_price:
                close_position(pos, dt, pos.target_price, "EntryBarTarget" if same_day else "TargetHit", is_final)
                del positions[t]

        # STEP 4 (3:30 PM Close): Cache closes, liquidate on final bar, or MTM & scan for T+1
        for t, df in prepared_data.items():
            if dt in df.index:
                last_close_cache[t] = float(df.at[dt, "Close"])

        if is_final:
            for t in list(positions.keys()):
                pos = positions[t]
                close_position(pos, dt, last_close_cache.get(t, pos.entry_price), "EndOfTest", is_final_bar=True)
                del positions[t]
            cash += pending_t1_cash
            pending_t1_cash = 0.0
            equity_records.append({"date": dt, "equity": cash, "cash": cash, "open_slots": 0})
            break

        mkt_val = 0.0
        for t, pos in positions.items():
            mkt_val += last_close_cache.get(t, pos.entry_price) * pos.shares
            df = prepared_data[t]
            if dt in df.index and bool(df.at[dt, short_col]):
                pos.exit_next_open = True

        equity_records.append(
            {"date": dt, "equity": cash + pending_t1_cash + mkt_val, "cash": cash, "open_slots": len(positions)}
        )

        # Realistic EOD order queue: scan only if a slot is open or scheduled to vacate at T+1 Open
        if len(positions) < MAX_SLOTS or any(p.exit_next_open for p in positions.values()):
            for t, df in prepared_data.items():
                if t in positions or dt not in df.index:
                    continue
                row = df.loc[dt]
                if not bool(row[long_col]):
                    continue
                ema_ok = (not USE_EMA200_FILTER) or (not np.isnan(row["ema200"]) and row["Close"] > row["ema200"])
                if ema_ok and not np.isnan(row["atr14"]) and row["atr14"] > 0:
                    pending_entries.append((t, float(row["rvol20"]), float(row["atr14"])))

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_records).set_index("date")

    # Exact Unrounded Equity-to-Ledger Reconciliation Assertion
    final_eq = float(equity_df["equity"].iloc[-1])
    diff = abs((INITIAL_CAPITAL + exact_net_pnl_sum) - final_eq)
    assert diff < 1e-4, f"Accounting mismatch for {strategy_label}: diff=INR {diff:.6f}"

    return trades_df, equity_df


# =============================================================================
# 5. EMA-CONDITIONED COIN-FLIP BASELINE & REPORTING
# =============================================================================
def run_coin_flip_baseline(
    prepared_data: Dict[str, pd.DataFrame],
    ref_long_col: str,
    ref_short_col: str,
    sim_dates: List[pd.Timestamp],
    label: str,
) -> dict:
    start_ts, end_ts = sim_dates[0], sim_dates[-1]
    elig_long_bars, n_long = 0, 0
    total_valid_bars, n_short = 0, 0

    for df in prepared_data.values():
        sub = df.loc[(df.index >= start_ts) & (df.index <= end_ts)]
        valid = sub["atr14"].notna() & (True if not USE_EMA200_FILTER else sub["ema200"].notna())
        ema_long_mask = valid & (True if not USE_EMA200_FILTER else (sub["Close"] > sub["ema200"]))

        elig_long_bars += int(ema_long_mask.sum())
        n_long += int(sub.loc[ema_long_mask, ref_long_col].sum())
        total_valid_bars += int(valid.sum())
        n_short += int(sub.loc[valid, ref_short_col].sum())

    p_long = n_long / max(1, elig_long_bars)
    p_short = n_short / max(1, total_valid_bars)

    metrics_list = []
    try:
        for seed in range(COIN_FLIP_SEEDS):
            rng = np.random.default_rng(1000 + seed)
            for df in prepared_data.values():
                r = rng.random(len(df))
                df["cf_long"] = r < p_long
                df["cf_short"] = (r >= p_long) & (r < (p_long + p_short))
            t_cf, eq_cf = run_portfolio_backtest(prepared_data, "cf_long", "cf_short", f"CF_{seed}", sim_dates)
            metrics_list.append(summarize_results(t_cf, eq_cf, label))
    finally:
        for df in prepared_data.values():
            df.drop(columns=["cf_long", "cf_short"], errors="ignore", inplace=True)

    agg = {"Label": label}
    for key in ["Trades", "Win%", "PF", "Avg_R", "CAGR%", "TotRet%", "MaxDD%", "Sharpe", "Costs(INR)"]:
        vals = [m[key] for m in metrics_list if np.isfinite(m[key])]
        agg[key] = round(float(np.mean(vals)), 2 if key not in ("Trades", "Costs(INR)") else 0) if vals else 0.0
    return agg


def summarize_results(trades_df: pd.DataFrame, equity_df: pd.DataFrame, label: str) -> dict:
    if equity_df.empty:
        return {"Label": label, "Trades": 0}

    end_eq = float(equity_df["equity"].iloc[-1])
    total_ret = (end_eq / INITIAL_CAPITAL - 1.0) * 100.0

    days = max(1, (equity_df.index[-1] - equity_df.index[0]).days)
    years = days / 365.25
    cagr = ((end_eq / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0 if years > 0 else 0.0

    eq_anchored = pd.concat([pd.Series([INITIAL_CAPITAL]), equity_df["equity"].reset_index(drop=True)])
    roll_max = eq_anchored.cummax()
    max_dd = float(((eq_anchored / roll_max) - 1.0).min() * 100.0)

    daily_ret = equity_df["equity"].pct_change().dropna()
    sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0.0

    n_trades = len(trades_df)
    if n_trades > 0:
        wins = trades_df[trades_df["net_pnl"] > 0]
        losses = trades_df[trades_df["net_pnl"] <= 0]
        win_rate = len(wins) / n_trades * 100.0
        gross_profit = float(wins["net_pnl"].sum())
        gross_loss = abs(float(losses["net_pnl"].sum()))
        pf = gross_profit / gross_loss if gross_loss > 0 else np.inf
        avg_r = float(trades_df["r_mult"].mean())
        total_costs = float(trades_df["costs"].sum())
    else:
        win_rate, pf, avg_r, total_costs = 0.0, 0.0, 0.0, 0.0

    return {
        "Label": label,
        "Trades": n_trades,
        "Win%": round(win_rate, 1),
        "PF": round(pf, 2),
        "Avg_R": round(avg_r, 2),
        "CAGR%": round(cagr, 2),
        "TotRet%": round(total_ret, 2),
        "MaxDD%": round(max_dd, 2),
        "Sharpe": round(sharpe, 2),
        "Costs(INR)": round(total_costs, 0),
    }


def summarize_benchmark(bench_df: pd.DataFrame, sim_dates: List[pd.Timestamp], label: str) -> dict:
    sub = bench_df.loc[(bench_df.index >= sim_dates[0]) & (bench_df.index <= sim_dates[-1])]
    if len(sub) < 2:
        return {"Label": label, "Trades": 1}
    eq = INITIAL_CAPITAL * (sub["Close"] / sub["Close"].iloc[0])
    eq_df = pd.DataFrame({"equity": eq}, index=sub.index)
    res = summarize_results(pd.DataFrame(), eq_df, label)
    res["Trades"] = 1
    return res


def print_yearly_returns(equity_df: pd.DataFrame, title: str) -> None:
    yearly_end = equity_df["equity"].groupby(equity_df.index.year).last()
    prev_eq = INITIAL_CAPITAL
    print(f"\n--- {title}: Year-by-Year Return (%) ---")
    for yr, end_eq in yearly_end.items():
        ret = (end_eq / prev_eq - 1.0) * 100.0
        print(f"  {yr}: {ret:+.2f}%")
        prev_eq = end_eq


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audited NSE Daily Backtest: Donchian vs AlphaTrend")
    p.add_argument("--broker", default="ANGEL_ONE", choices=["ANGEL_ONE", "ZERODHA"])
    p.add_argument("--ema-filter", default="true", choices=["true", "false"])
    p.add_argument("--fixed-tp", default="false", choices=["true", "false"])
    p.add_argument("--max-slots", type=int, default=5)
    p.add_argument("--output-dir", default="outputs_top2_nse")
    return p.parse_args()


def main() -> None:
    global USE_EMA200_FILTER, USE_FIXED_TP, MAX_SLOTS
    args = parse_args()
    apply_broker_profile(args.broker)
    USE_EMA200_FILTER = args.ema_filter == "true"
    USE_FIXED_TP = args.fixed_tp == "true"
    MAX_SLOTS = args.max_slots
    os.makedirs(args.output_dir, exist_ok=True)

    print(
        f"Config | Broker: {BROKER_PROFILE} (CNC Rs.{DELIVERY_BROKERAGE_FLAT:.0f}, DP Rs.{DP_CHARGE_SELL:.2f}) "
        f"| 200EMA: {USE_EMA200_FILTER} | FixedTP(2R): {USE_FIXED_TP} | Slots: {MAX_SLOTS}\n"
    )

    raw_data, bench_df = download_nse_data(WATCHLIST, START_DATE, END_DATE)
    prepared = {t: prepare_indicators(df) for t, df in raw_data.items()}

    all_eval_dates = sorted(
        d for d in set().union(*(df.index for df in prepared.values()))
        if d >= pd.Timestamp(EVAL_START) and (END_DATE is None or d <= pd.Timestamp(END_DATE))
    )
    mid_idx = len(all_eval_dates) // 2
    h1_dates = all_eval_dates[:mid_idx]
    h2_dates = all_eval_dates[mid_idx:]

    print(
        f"Evaluation Window : {all_eval_dates[0].date()} to {all_eval_dates[-1].date()}\n"
        f"Disjoint Half 1   : {h1_dates[0].date()} to {h1_dates[-1].date()} ({len(h1_dates)} days)\n"
        f"Disjoint Half 2   : {h2_dates[0].date()} to {h2_dates[-1].date()} ({len(h2_dates)} days)\n"
    )

    summary_rows = []
    if not bench_df.empty:
        summary_rows.append(summarize_benchmark(bench_df, all_eval_dates, "NIFTY50 B&H [Full]"))
        summary_rows.append(summarize_benchmark(bench_df, h1_dates, "NIFTY50 B&H [H1]"))
        summary_rows.append(summarize_benchmark(bench_df, h2_dates, "NIFTY50 B&H [H2]"))

    configs = [
        ("DONCHIAN", "dc_raw_long", "dc_raw_short"),
        ("ALPHATREND", "at_raw_long", "at_raw_short"),
    ]

    for name, l_col, s_col in configs:
        t_full, eq_full = run_portfolio_backtest(prepared, l_col, s_col, name, all_eval_dates)
        t_h1, eq_h1 = run_portfolio_backtest(prepared, l_col, s_col, name, h1_dates)
        t_h2, eq_h2 = run_portfolio_backtest(prepared, l_col, s_col, name, h2_dates)

        summary_rows.append(summarize_results(t_full, eq_full, f"{name} [Full]"))
        summary_rows.append(summarize_results(t_h1, eq_h1, f"{name} [H1]"))
        summary_rows.append(summarize_results(t_h2, eq_h2, f"{name} [H2]"))
        summary_rows.append(run_coin_flip_baseline(prepared, l_col, s_col, all_eval_dates, f"COIN_FLIP ({name})"))

        t_full.to_csv(os.path.join(args.output_dir, f"ledger_{name.lower()}_nse.csv"), index=False)
        print_yearly_returns(eq_full, name)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(args.output_dir, "summary_top2_nse.csv"), index=False)

    print("\n" + "=" * 106)
    print(f"AUDITED SUMMARY ({BROKER_PROFILE} | LONG-ONLY NSE CNC | 2026 STATUTORY FEES + 80/20 T+1 | RECONCILED)")
    print("=" * 106)
    print(summary_df.to_string(index=False))
    print(f"\nSaved artifacts to: {args.output_dir}/")


if __name__ == "__main__":
    main()
