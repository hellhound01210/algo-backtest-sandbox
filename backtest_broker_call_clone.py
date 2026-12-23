#!/usr/bin/env python3
"""
NIFTY 500 CNC Backtest:
  Variant A (BROKER_CLONE) : Angel One-style fixed bracket (-3.3% SL / +6.0% Target / 15D time stop), no regime gate.
  Variant B (ATR_TRAILING) : NIFTYBEES > SMA200 regime gate + 1.5x ATR initial SL + 2.5x ATR Chandelier trailing stop (uncapped).

Execution:
  - Signals evaluated strictly on Day t Close; entries executed on Day t+1 Open (zero lookahead).
  - Conservative intraday bar resolution: if both SL and Target fall inside a bar's [Low, High], SL triggers first.
  - Idle cash earns LIQUIDBEES annualized rate (6.5% / 252 daily).
"""

import argparse
import glob
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None


LIQUIDBEES_DAILY_RATE = (1.065 ** (1.0 / 252.0)) - 1.0
MAX_POSITIONS = 10


@dataclass
class Trade:
    symbol: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    weight: float
    net_ret: float
    hold_days: int
    exit_reason: str


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    close = d["Close"].astype(float)
    high = d["High"].astype(float)
    low = d["Low"].astype(float)
    vol = d["Volume"].astype(float)

    d["EMA20"] = close.ewm(span=20, adjust=False).mean()
    d["EMA50"] = close.ewm(span=50, adjust=False).mean()
    d["SMA200"] = close.rolling(200).mean()

    # Wilder RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    d["RSI14"] = 100.0 - (100.0 / (1.0 + rs))
    d["RSI14_5D_AGO"] = d["RSI14"].shift(5)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_SIG"] = d["MACD"].ewm(span=9, adjust=False).mean()

    # Wilder ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    # Breakout & participation
    d["HIGH20_PREV"] = high.shift(1).rolling(20).max()
    d["VOL20"] = vol.rolling(20).mean()
    d["RVOL"] = vol / d["VOL20"].replace(0.0, np.nan)
    d["ROC21"] = close.pct_change(21)
    d["EXT_EMA20"] = (close / d["EMA20"]) - 1.0

    # Entry signal evaluated strictly at Day t Close
    d["SIGNAL"] = (
        (close > d["EMA20"])
        & (d["EMA20"] > d["EMA50"])
        & (d["EMA50"] > d["SMA200"])
        & (d["RSI14"] >= 55.0)
        & (d["RSI14"] <= 70.0)
        & (d["RSI14"] > d["RSI14_5D_AGO"])
        & (d["MACD"] > d["MACD_SIG"])
        & (d["MACD"] > 0.0)
        & (close >= d["HIGH20_PREV"] * 0.995)
        & (d["RVOL"] >= 1.5)
        & (d["EXT_EMA20"] <= 0.15)
        & (d["ATR14"] > 0.0)
    )
    d["SCORE"] = (d["RVOL"].clip(upper=5.0) * d["ROC21"].clip(lower=0.0)).fillna(0.0)
    return d


def _normalize_ohlcv(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    col_map = {c.lower(): c for c in df.columns}
    needed = ["open", "high", "low", "close", "volume"]
    if not all(k in col_map for k in needed):
        return None
    out = df[[col_map[k] for k in needed]].copy()
    out.columns = ["Open", "High", "Low", "Close", "Volume"]
    if not isinstance(out.index, pd.DatetimeIndex):
        if "date" in col_map:
            out.index = pd.to_datetime(df[col_map["date"]])
        else:
            out.index = pd.to_datetime(out.index)
    out.index = out.index.tz_localize(None)
    out = out[~out.index.duplicated(keep="last")].sort_index().dropna()
    return out if len(out) >= 220 else None


def load_universe(
    data_dir: Optional[str],
    symbols_csv: Optional[str],
    start: str,
    end: str,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    universe: Dict[str, pd.DataFrame] = {}

    if data_dir and os.path.isdir(data_dir):
        files = sorted(
            glob.glob(os.path.join(data_dir, "*.parquet"))
            + glob.glob(os.path.join(data_dir, "*.csv"))
        )
        for fp in files:
            sym = os.path.splitext(os.path.basename(fp))[0].upper()
            raw = pd.read_parquet(fp) if fp.endswith(".parquet") else pd.read_csv(fp)
            df = _normalize_ohlcv(raw)
            if df is not None:
                df = df.loc[start:end]
                if len(df) >= 220:
                    universe[sym] = compute_indicators(df)
    else:
        if yf is None:
            raise RuntimeError("yfinance is required when --data-dir is not provided.")
        if symbols_csv and os.path.isfile(symbols_csv):
            sdf = pd.read_csv(symbols_csv)
            sym_col = next((c for c in sdf.columns if "symbol" in c.lower()), sdf.columns[0])
            symbols = [str(s).strip().upper() for s in sdf[sym_col].dropna().unique()]
        else:
            # Fallback sample if no NIFTY 500 CSV is passed
            symbols = [
                "ENGINERSIN", "UNIPARTS", "RELIANCE", "TCS", "INFY", "HDFCBANK",
                "ICICIBANK", "SBIN", "LT", "BHARTIARTL", "BEL", "HAL", "TRENT",
                "CUMMINSIND", "DIXON", "POLYCAB", "CGPOWER", "SIEMENS", "ABB", "BHEL",
            ]
        tickers = [s if s.endswith(".NS") else f"{s}.NS" for s in symbols]
        raw_all = yf.download(
            tickers,
            start=start,
            end=end,
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        for s, t in zip(symbols, tickers):
            sub = raw_all[t] if isinstance(raw_all.columns, pd.MultiIndex) and t in raw_all.columns.get_level_values(0) else raw_all
            df = _normalize_ohlcv(sub)
            if df is not None:
                universe[s] = compute_indicators(df)

    # Load NIFTYBEES benchmark for regime gate & correlation
    nifty = universe.pop("NIFTYBEES", None)
    if nifty is None:
        if yf is None:
            raise RuntimeError("NIFTYBEES not found in --data-dir and yfinance unavailable.")
        nb_raw = yf.download("NIFTYBEES.NS", start=start, end=end, auto_adjust=True, progress=False)
        nb = _normalize_ohlcv(nb_raw)
        if nb is None:
            raise RuntimeError("Could not load NIFTYBEES.NS data.")
        nifty = nb
    nifty = nifty.copy()
    nifty["SMA200"] = nifty["Close"].rolling(200).mean()
    nifty["REGIME_ON"] = nifty["Close"] > nifty["SMA200"]
    return universe, nifty


def run_backtest(
    universe: Dict[str, pd.DataFrame],
    nifty: pd.DataFrame,
    variant: str,
    rt_cost_bps: float = 20.0,
) -> Tuple[pd.Series, List[Trade]]:
    """
    variant: 'BROKER_CLONE' or 'ATR_TRAILING'
    rt_cost_bps: round-trip friction in bps (split equally on entry & exit).
    """
    side_cost = (rt_cost_bps / 2.0) / 10000.0
    dates = nifty.index
    equity = 1.0
    eq_curve = []
    positions: Dict[str, dict] = {}
    trades: List[Trade] = []

    for i in range(1, len(dates)):
        prev_dt = dates[i - 1]
        dt = dates[i]

        # 1. Mark-to-market & exit checks on Day dt for open positions
        closed_today = []
        daily_pnl = 0.0
        invested_weight = sum(p["weight"] for p in positions.values())

        for sym, pos in positions.items():
            df = universe[sym]
            if dt not in df.index:
                continue
            row = df.loc[dt]
            o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            pos["hold_days"] += 1

            exit_price = None
            exit_reason = None

            if variant == "BROKER_CLONE":
                sl = pos["sl"]
                tgt = pos["target"]
                if o <= sl:
                    exit_price, exit_reason = o, "GAP_SL"
                elif o >= tgt:
                    exit_price, exit_reason = o, "GAP_TGT"
                elif l <= sl:
                    # Conservative: SL checked before Target if both touched intraday
                    exit_price, exit_reason = sl, "SL"
                elif h >= tgt:
                    exit_price, exit_reason = tgt, "TGT"
                elif pos["hold_days"] >= 15:
                    exit_price, exit_reason = c, "TIME_15D"
            else:  # ATR_TRAILING
                sl = pos["sl"]
                if o <= sl:
                    exit_price, exit_reason = o, "GAP_SL"
                elif l <= sl:
                    exit_price, exit_reason = sl, "TRAIL_SL"
                else:
                    # Ratchet Chandelier trailing stop using Day dt High for Day dt+1
                    pos["hh"] = max(pos["hh"], h)
                    trail = pos["hh"] - 2.5 * pos["atr_entry"]
                    pos["sl"] = max(pos["sl"], trail)

            if exit_price is not None:
                exec_exit = exit_price * (1.0 - side_cost)
                bar_ret = (exec_exit / pos["last_mark"]) - 1.0
                daily_pnl += pos["weight"] * bar_ret
                net_trade_ret = (exec_exit / pos["entry_price"]) - 1.0
                trades.append(
                    Trade(
                        symbol=sym,
                        entry_date=pos["entry_date"],
                        exit_date=dt,
                        entry_price=pos["entry_price"],
                        exit_price=exec_exit,
                        weight=pos["weight"],
                        net_ret=net_trade_ret,
                        hold_days=pos["hold_days"],
                        exit_reason=exit_reason,
                    )
                )
                closed_today.append(sym)
            else:
                bar_ret = (c / pos["last_mark"]) - 1.0
                daily_pnl += pos["weight"] * bar_ret
                pos["last_mark"] = c

        for sym in closed_today:
            del positions[sym]

        # Idle cash earns LIQUIDBEES
        idle_weight = max(0.0, 1.0 - invested_weight)
        daily_pnl += idle_weight * LIQUIDBEES_DAILY_RATE

        # 2. New entries on Day dt Open from Day prev_dt Close signals
        regime_ok = True if variant == "BROKER_CLONE" else bool(nifty.loc[prev_dt, "REGIME_ON"])
        free_slots = MAX_POSITIONS - len(positions)

        if regime_ok and free_slots > 0:
            candidates = []
            for sym, df in universe.items():
                if sym in positions or prev_dt not in df.index or dt not in df.index:
                    continue
                prev_row = df.loc[prev_dt]
                if bool(prev_row["SIGNAL"]):
                    candidates.append((float(prev_row["SCORE"]), sym, float(prev_row["ATR14"])))

            candidates.sort(reverse=True)
            for _, sym, atr_sig in candidates[:free_slots]:
                row = universe[sym].loc[dt]
                o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
                if o <= 0.0:
                    continue
                entry_px = o * (1.0 + side_cost)
                w = 1.0 / MAX_POSITIONS

                if variant == "BROKER_CLONE":
                    sl_px = entry_px * (1.0 - 0.033)
                    tgt_px = entry_px * (1.0 + 0.060)
                else:
                    sl_px = entry_px - 1.5 * atr_sig
                    tgt_px = None

                # Entry-day mark from Open to Close (and check same-day stop)
                if l <= sl_px:
                    exec_exit = sl_px * (1.0 - side_cost)
                    net_ret = (exec_exit / entry_px) - 1.0
                    daily_pnl += w * net_ret
                    trades.append(
                        Trade(sym, dt, dt, entry_px, exec_exit, w, net_ret, 1, "ENTRY_DAY_SL")
                    )
                elif tgt_px is not None and h >= tgt_px:
                    exec_exit = tgt_px * (1.0 - side_cost)
                    net_ret = (exec_exit / entry_px) - 1.0
                    daily_pnl += w * net_ret
                    trades.append(
                        Trade(sym, dt, dt, entry_px, exec_exit, w, net_ret, 1, "ENTRY_DAY_TGT")
                    )
                else:
                    daily_pnl += w * ((c / entry_px) - 1.0)
                    hh = max(entry_px, h)
                    if variant == "ATR_TRAILING":
                        sl_px = max(sl_px, hh - 2.5 * atr_sig)
                    positions[sym] = {
                        "entry_date": dt,
                        "entry_price": entry_px,
                        "last_mark": c,
                        "weight": w,
                        "sl": sl_px,
                        "target": tgt_px,
                        "atr_entry": atr_sig,
                        "hh": hh,
                        "hold_days": 1,
                    }

        equity *= (1.0 + daily_pnl)
        eq_curve.append((dt, equity))

    eq_series = pd.Series({d: v for d, v in eq_curve}).sort_index()
    return eq_series, trades


def summarize(eq: pd.Series, trades: List[Trade], label: str, bench: pd.Series) -> dict:
    rets = eq.pct_change().dropna()
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-6)
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0
    dd = (eq / eq.cummax()) - 1.0
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan
    sharpe = (rets.mean() / rets.std()) * math.sqrt(252.0) if rets.std() > 0 else np.nan

    t_rets = np.array([t.net_ret for t in trades], dtype=float)
    gross_win = t_rets[t_rets > 0].sum()
    gross_loss = abs(t_rets[t_rets < 0].sum())
    net_pf = gross_win / gross_loss if gross_loss > 0 else np.nan

    # Ex-Top5 Net PF
    if len(t_rets) > 5:
        ex5 = np.sort(t_rets)[:-5]
        ex5_loss = abs(ex5[ex5 < 0].sum())
        ex5_pf = ex5[ex5 > 0].sum() / ex5_loss if ex5_loss > 0 else np.nan
    else:
        ex5_pf = np.nan

    bench_rets = bench.pct_change().reindex(rets.index).dropna()
    corr_bench = float(rets.reindex(bench_rets.index).corr(bench_rets))
    avg_hold = float(np.mean([t.hold_days for t in trades])) if trades else 0.0

    return {
        "Run": label,
        "CAGR%": round(cagr * 100, 2),
        "MaxDD%": round(max_dd * 100, 2),
        "Calmar": round(calmar, 2),
        "Sharpe": round(sharpe, 2),
        "NetPF": round(net_pf, 2),
        "ExTop5_PF": round(ex5_pf, 2),
        "Trades": len(trades),
        "AvgHoldD": round(avg_hold, 1),
        "Corr_NIFTY": round(corr_bench, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Backtest Broker-Call Clone vs ATR-Trailing on NIFTY 500.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with daily .parquet/.csv files")
    parser.add_argument("--symbols-csv", type=str, default=None, help="CSV with Symbol column (e.g. ind_nifty500list.csv)")
    parser.add_argument("--start", type=str, default="2018-01-01")
    parser.add_argument("--end", type=str, default="2026-12-23")
    parser.add_argument("--oos-start", type=str, default="2025-01-01")
    args = parser.parse_args()

    print("Loading universe...")
    universe, nifty = load_universe(args.data_dir, args.symbols_csv, args.start, args.end)
    print(f"Loaded {len(universe)} symbols + NIFTYBEES ({nifty.index[0].date()} to {nifty.index[-1].date()}).")

    rows = []
    curves = {}
    for variant in ["BROKER_CLONE", "ATR_TRAILING"]:
        for bps in [20.0, 40.0]:
            eq, trades = run_backtest(universe, nifty, variant=variant, rt_cost_bps=bps)
            tag = f"{variant}_{int(bps)}bps"
            curves[tag] = eq
            rows.append(summarize(eq, trades, f"{tag}_FULL", nifty["Close"]))

            # Locked OOS slice
            eq_oos = eq.loc[args.oos_start:]
            if len(eq_oos) > 20:
                trades_oos = [t for t in trades if t.entry_date >= pd.Timestamp(args.oos_start)]
                rows.append(summarize(eq_oos, trades_oos, f"{tag}_OOS", nifty["Close"]))

    res = pd.DataFrame(rows)
    print("\n=== BACKTEST COMPARISON ===")
    print(res.to_string(index=False))

    r_a = curves["BROKER_CLONE_20bps"].pct_change().dropna()
    r_b = curves["ATR_TRAILING_20bps"].pct_change().dropna()
    print(f"\nDaily Return Correlation (BROKER_CLONE vs ATR_TRAILING): {r_a.corr(r_b):.2f}")


if __name__ == "__main__":
    main()
