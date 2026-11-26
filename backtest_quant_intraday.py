import argparse
import warnings
from dataclasses import dataclass, field
from datetime import time

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

UNIVERSE = [
    "RELIANCE.NS", "SBIN.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "TCS.NS", "AXISBANK.NS", "BAJFINANCE.NS", "JINDALSTEL.NS", "SHRIRAMFIN.NS",
    "POLICYBZR.NS", "CDSL.NS", "LT.NS", "SUNPHARMA.NS", "M&M.NS",
    "TRENT.NS", "DLF.NS", "BEL.NS", "HAL.NS", "TATAMOTORS.NS",
]
BENCHMARK = "^NSEI"

# NSE session constants (IST)
OR_END = time(9, 30)       # 15-min Opening Range: 09:15 - 09:30
LAST_ENTRY = time(14, 45)  # No new entries after 14:45
EOD_EXIT = time(15, 15)    # Hard intraday square-off


@dataclass
class Position:
    symbol: str
    engine: str
    side: str                  # "BUY" or "SELL"
    entry_time: pd.Timestamp
    entry_price: float
    shares: int
    initial_shares: int
    stop_loss: float
    initial_risk: float        # 1R per share
    scale_target: float
    time_stop_bars: int
    bars_held: int = 0
    scaled_out: bool = False
    realized_pnl: float = 0.0
    total_costs: float = 0.0
    peak_price: float = 0.0    # Highest high (long) or lowest low (short)


def calc_nse_intraday_cost(qty: int, price: float, is_sell: bool) -> float:
    """Exact 2026 NSE equity intraday brokerage + statutory charges for one leg."""
    turnover = qty * price
    brokerage = min(20.0, 0.0003 * turnover)
    stt = 0.00025 * turnover if is_sell else 0.0
    exch_sebi = 0.0000307 * turnover
    stamp = 0.00003 * turnover if not is_sell else 0.0
    gst = 0.18 * (brokerage + exch_sebi)
    return brokerage + stt + exch_sebi + stamp + gst


def download_5m_data(symbols: list[str], period: str = "59d") -> dict[str, pd.DataFrame]:
    """Downloads 5m OHLCV data from yfinance and normalizes to IST."""
    data = {}
    for sym in symbols:
        try:
            df = yf.download(
                sym, period=period, interval="5m",
                auto_adjust=True, progress=False, threads=False,
            )
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC")
            df.index = df.index.tz_convert("Asia/Kolkata")
            df = df.between_time("09:15", "15:25")
            if len(df) > 200:
                data[sym] = df
        except Exception as e:
            print(f"[WARN] Failed {sym}: {e}")
    return data


def precompute_features(df: pd.DataFrame, bench_ret: pd.Series) -> pd.DataFrame:
    """Computes strictly causal intraday features (zero lookahead)."""
    d = df.copy()
    d["date"] = d.index.date
    d["hhmm"] = d.index.strftime("%H:%M")

    # 1. True Range & 14-bar ATR (5m)
    prev_close = d["Close"].shift(1)
    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - prev_close).abs(),
        (d["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14, min_periods=14).mean()

    # 2. Kaufman Efficiency Ratio (KER) over 12 bars (1 hour on 5m)
    period_ker = 12
    direction = (d["Close"] - d["Close"].shift(period_ker)).abs()
    volatility = d["Close"].diff().abs().rolling(period_ker).sum()
    d["ker"] = np.where(volatility > 0, direction / volatility, 0.0)

    # 3. Bar-level Microstructure Proxies (CLV Delta Z-Score & 3-bar OFI)
    bar_range = d["High"] - d["Low"]
    clv = np.where(bar_range > 0, ((d["Close"] - d["Low"]) - (d["High"] - d["Close"])) / bar_range, 0.0)
    bar_delta = d["Volume"].values * clv
    d["bar_delta"] = bar_delta
    delta_mean = d["bar_delta"].rolling(12, min_periods=8).mean()
    delta_std = d["bar_delta"].rolling(12, min_periods=8).std()
    d["cvd_z"] = np.where(delta_std > 0, (d["bar_delta"] - delta_mean) / delta_std, 0.0)

    buy_vol = np.where(bar_range > 0, d["Volume"] * (d["Close"] - d["Low"]) / bar_range, d["Volume"] * 0.5)
    sell_vol = d["Volume"].values - buy_vol
    b_roll = pd.Series(buy_vol, index=d.index).rolling(3, min_periods=3).sum()
    s_roll = pd.Series(sell_vol, index=d.index).rolling(3, min_periods=3).sum()
    d["ofi"] = np.where((b_roll + s_roll) > 0, (b_roll - s_roll) / (b_roll + s_roll), 0.0)

    # 4. Session VWAP, VWAP StdDev, Opening Range (09:15-09:30), Cumulative Volume
    typical = (d["High"] + d["Low"] + d["Close"]) / 3.0
    d["cum_vol"] = d.groupby("date")["Volume"].cumsum()
    d["cum_pv"] = (typical * d["Volume"]).groupby(d["date"]).cumsum()
    d["vwap"] = np.where(d["cum_vol"] > 0, d["cum_pv"] / d["cum_vol"], d["Close"])

    d["sq_diff_v"] = ((typical - d["vwap"]) ** 2) * d["Volume"]
    cum_sq_diff_v = d.groupby("date")["sq_diff_v"].cumsum()
    d["vwap_std"] = np.where(d["cum_vol"] > 0, np.sqrt(cum_sq_diff_v / d["cum_vol"]), 0.0)

    # Opening range (first 3 bars: 09:15, 09:20, 09:25 -> complete by 09:30)
    or_mask = d.index.time < OR_END
    or_high_day = d[or_mask].groupby("date")["High"].max()
    or_low_day = d[or_mask].groupby("date")["Low"].min()
    day_open = d.groupby("date")["Open"].first()
    d["or_high"] = d["date"].map(or_high_day)
    d["or_low"] = d["date"].map(or_low_day)
    d["day_open"] = d["date"].map(day_open)

    # 5. Strictly Causal Time-of-Day RVOL (median of prior 10-20 days at exact HH:MM)
    d["tod_median_vol"] = (
        d.groupby("hhmm")["cum_vol"]
        .transform(lambda s: s.shift(1).rolling(20, min_periods=8).median())
    )
    d["tod_rvol"] = np.where(d["tod_median_vol"] > 0, d["cum_vol"] / d["tod_median_vol"], np.nan)

    # 6. Compression box (prior 6 bars = 30m range vs Opening Range)
    d["box_high"] = d["High"].shift(1).rolling(6).max()
    d["box_low"] = d["Low"].shift(1).rolling(6).min()
    d["recent_range"] = d["High"].rolling(6).max() - d["Low"].rolling(6).min()

    # 7. Intraday Relative Strength vs Nifty 50
    d["stock_ret"] = (d["Close"] - d["day_open"]) / d["day_open"]
    d["bench_ret"] = bench_ret.reindex(d.index).ffill().fillna(0.0)
    d["rel_alpha"] = d["stock_ret"] - d["bench_ret"]

    # 8. Next bar open for realistic zero-lookahead execution
    d["next_open"] = d.groupby("date")["Open"].shift(-1)

    return d


def run_backtest(
    feat_map: dict[str, pd.DataFrame],
    initial_capital: float = 500_000.0,
    risk_per_trade: float = 0.0035,
    slippage_bps: float = 3.0,
    max_positions: int = 4,
    active_engines: set[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    if active_engines is None:
        active_engines = {"trend", "mean_reversion", "squeeze"}

    slip_frac = slippage_bps / 10_000.0
    equity = initial_capital
    peak_equity = initial_capital
    max_dd = 0.0

    # Collect sorted unique trading dates after warmup
    all_dates = sorted({dt for df in feat_map.values() for dt in df["date"].unique()})
    active_dates = all_dates[10:]  # First 10 days reserved for ToD-RVOL warmup

    trades_log = []
    daily_returns = []
    zero_trade_days = 0

    for trade_date in active_dates:
        day_start_equity = equity
        daily_pnl = 0.0
        max_daily_dd = -0.015 * day_start_equity
        consecutive_losses = 0
        positions: dict[str, Position] = {}
        day_trades = 0

        # Gather all timestamps for this day across symbols
        day_slices = {
            sym: df[df["date"] == trade_date]
            for sym, df in feat_map.items()
        }
        day_slices = {k: v for k, v in day_slices.items() if not v.empty}
        timestamps = sorted({ts for df in day_slices.values() for ts in df.index})

        for ts in timestamps:
            bar_t = ts.time()

            # --- A. Manage Open Positions ---
            for sym in list(positions.keys()):
                if sym not in day_slices or ts not in day_slices[sym].index:
                    continue
                row = day_slices[sym].loc[ts]
                pos = positions[sym]
                pos.bars_held += 1

                hi, lo, cl, atr = row["High"], row["Low"], row["Close"], row["atr"]
                vwap = row["vwap"]
                if pos.side == "BUY":
                    pos.peak_price = max(pos.peak_price, hi)
                else:
                    pos.peak_price = min(pos.peak_price, lo)

                exit_price = None
                exit_reason = None

                # 1. Hard EOD Square-Off
                if bar_t >= EOD_EXIT:
                    exit_price = cl * (1 - slip_frac) if pos.side == "BUY" else cl * (1 + slip_frac)
                    exit_reason = "EOD"

                # 2. Hard Stop-Loss (checked before targets - conservative)
                elif pos.side == "BUY" and lo <= pos.stop_loss:
                    exit_price = pos.stop_loss * (1 - slip_frac)
                    exit_reason = "STOP"
                elif pos.side == "SELL" and hi >= pos.stop_loss:
                    exit_price = pos.stop_loss * (1 + slip_frac)
                    exit_reason = "STOP"

                # 3. Partial Scale-Out (50% at +1.5R, move SL to breakeven)
                elif not pos.scaled_out:
                    hit_scale = (
                        (pos.side == "BUY" and hi >= pos.scale_target)
                        or (pos.side == "SELL" and lo <= pos.scale_target)
                    )
                    if hit_scale and pos.shares >= 2:
                        half = pos.shares // 2
                        fill = pos.scale_target * (1 - slip_frac if pos.side == "BUY" else 1 + slip_frac)
                        gross = (fill - pos.entry_price) * half if pos.side == "BUY" else (pos.entry_price - fill) * half
                        cost = calc_nse_intraday_cost(half, fill, is_sell=(pos.side == "BUY"))
                        pos.realized_pnl += gross - cost
                        pos.total_costs += cost
                        pos.shares -= half
                        pos.scaled_out = True
                        pos.stop_loss = pos.entry_price  # Shift stop to breakeven

                # 4. Time-Decay Stop ("Dead Money" Rule)
                if exit_price is None and not pos.scaled_out and pos.bars_held >= pos.time_stop_bars:
                    unrealized_r = (
                        (cl - pos.entry_price) / pos.initial_risk
                        if pos.side == "BUY"
                        else (pos.entry_price - cl) / pos.initial_risk
                    )
                    if unrealized_r < 0.5:
                        exit_price = cl * (1 - slip_frac) if pos.side == "BUY" else cl * (1 + slip_frac)
                        exit_reason = "TIME_STOP"

                # 5. Post-Scale Chandelier Trail / VWAP Cross Exit
                if exit_price is None and pos.scaled_out and pd.notna(atr):
                    if pos.side == "BUY":
                        chand = pos.peak_price - 1.8 * atr
                        pos.stop_loss = max(pos.stop_loss, chand)
                        if cl < vwap:
                            exit_price = cl * (1 - slip_frac)
                            exit_reason = "VWAP_TRAIL"
                    else:
                        chand = pos.peak_price + 1.8 * atr
                        pos.stop_loss = min(pos.stop_loss, chand)
                        if cl > vwap:
                            exit_price = cl * (1 + slip_frac)
                            exit_reason = "VWAP_TRAIL"

                # 6. Mean-Reversion Target (Session VWAP)
                if exit_price is None and pos.engine == "mean_reversion":
                    if (pos.side == "BUY" and hi >= vwap) or (pos.side == "SELL" and lo <= vwap):
                        exit_price = vwap * (1 - slip_frac if pos.side == "BUY" else 1 + slip_frac)
                        exit_reason = "VWAP_TARGET"

                if exit_price is not None:
                    gross = (
                        (exit_price - pos.entry_price) * pos.shares
                        if pos.side == "BUY"
                        else (pos.entry_price - exit_price) * pos.shares
                    )
                    cost = calc_nse_intraday_cost(pos.shares, exit_price, is_sell=(pos.side == "BUY"))
                    net_pnl = pos.realized_pnl + (gross - cost)
                    total_costs = pos.total_costs + cost

                    equity += net_pnl
                    daily_pnl += net_pnl
                    if net_pnl < 0:
                        consecutive_losses += 1
                    else:
                        consecutive_losses = 0

                    r_mult = net_pnl / (pos.initial_risk * pos.initial_shares) if pos.initial_risk > 0 else 0.0
                    trades_log.append({
                        "date": trade_date,
                        "symbol": sym,
                        "engine": pos.engine,
                        "side": pos.side,
                        "entry_time": pos.entry_time,
                        "exit_time": ts,
                        "entry_price": round(pos.entry_price, 2),
                        "exit_price": round(exit_price, 2),
                        "shares": pos.initial_shares,
                        "net_pnl": round(net_pnl, 2),
                        "costs": round(total_costs, 2),
                        "r_mult": round(r_mult, 2),
                        "reason": exit_reason,
                    })
                    del positions[sym]

            # --- B. Evaluate New Entries ---
            if bar_t < OR_END or bar_t > LAST_ENTRY:
                continue
            if daily_pnl <= max_daily_dd or consecutive_losses >= 3:
                continue
            if len(positions) >= max_positions:
                continue

            for sym, df_day in day_slices.items():
                if len(positions) >= max_positions:
                    break
                if sym in positions or ts not in df_day.index:
                    continue

                row = df_day.loc[ts]
                if pd.isna(row["tod_rvol"]) or pd.isna(row["atr"]) or pd.isna(row["next_open"]):
                    continue
                if row["atr"] <= 0 or row["tod_rvol"] < 1.8:
                    continue

                price = row["Close"]
                atr = row["atr"]
                vwap = row["vwap"]
                vwap_std = row["vwap_std"]
                or_high = row["or_high"]
                or_low = row["or_low"]
                ker = row["ker"]
                cvd_z = row["cvd_z"]
                ofi = row["ofi"]
                tod_rvol = row["tod_rvol"]
                rel_alpha = row["rel_alpha"]

                # Regime classification
                open_range = or_high - or_low
                is_squeezed = (open_range > 0) and (row["recent_range"] < 0.45 * open_range)

                regime = "no_trade"
                if is_squeezed and tod_rvol >= 1.8:
                    regime = "squeeze"
                elif ker >= 0.55 and (price > or_high or price < or_low):
                    regime = "trend"
                elif ker <= 0.30:
                    regime = "mean_reversion"

                if regime not in active_engines:
                    continue

                side, stop_dist, conviction = None, 0.0, 0.0

                # Engine 1: Volatility-Adjusted ORB + VWAP Continuation
                if regime == "trend":
                    dist_vwap = abs(price - vwap)
                    if price > or_high and price > vwap and dist_vwap <= 2.0 * atr:
                        if cvd_z >= 1.2 and ofi >= 0.25 and rel_alpha > 0.002:
                            side = "BUY"
                            stop_dist = max(price - vwap, 1.2 * atr)
                            conviction = min(1.25, 0.65 + 0.15 * min(tod_rvol, 4.0) / 2.0 + 0.20 * ofi)
                    elif price < or_low and price < vwap and dist_vwap <= 2.0 * atr:
                        if cvd_z <= -1.2 and ofi <= -0.25 and rel_alpha < -0.002:
                            side = "SELL"
                            stop_dist = max(vwap - price, 1.2 * atr)
                            conviction = min(1.25, 0.65 + 0.15 * min(tod_rvol, 4.0) / 2.0 + 0.20 * abs(ofi))

                # Engine 2: Mean-Reversion VWAP Band Fade
                elif regime == "mean_reversion" and vwap_std > 0:
                    z_price = (price - vwap) / vwap_std
                    if z_price >= 2.2 and cvd_z < 0 and ofi <= -0.20:
                        side = "SELL"
                        stop_dist = 1.2 * atr
                        conviction = 0.85
                    elif z_price <= -2.2 and cvd_z > 0 and ofi >= 0.20:
                        side = "BUY"
                        stop_dist = 1.2 * atr
                        conviction = 0.85

                # Engine 3: Microstructure Squeeze Breakout
                elif regime == "squeeze" and pd.notna(row["box_high"]):
                    if price > row["box_high"] and cvd_z >= 1.5 and ofi >= 0.35:
                        side = "BUY"
                        stop_dist = max(price - row["box_low"], 1.2 * atr)
                        conviction = 1.10
                    elif price < row["box_low"] and cvd_z <= -1.5 and ofi <= -0.35:
                        side = "SELL"
                        stop_dist = max(row["box_high"] - price, 1.2 * atr)
                        conviction = 1.10

                if not side or stop_dist <= 0:
                    continue

                # Execute at next bar open + slippage (strictly zero lookahead)
                fill_price = row["next_open"] * (1 + slip_frac if side == "BUY" else 1 - slip_frac)
                risk_inr = equity * risk_per_trade * conviction
                shares = int(risk_inr // stop_dist)

                # Cap single position notional to 25% of equity (cash intraday margin safety)
                max_shares = int((equity * 0.25) // fill_price)
                shares = min(shares, max_shares)
                if shares <= 0:
                    continue

                entry_cost = calc_nse_intraday_cost(shares, fill_price, is_sell=(side == "SELL"))
                stop_loss = fill_price - stop_dist if side == "BUY" else fill_price + stop_dist
                scale_target = fill_price + 1.5 * stop_dist if side == "BUY" else fill_price - 1.5 * stop_dist

                positions[sym] = Position(
                    symbol=sym,
                    engine=regime,
                    side=side,
                    entry_time=ts,
                    entry_price=fill_price,
                    shares=shares,
                    initial_shares=shares,
                    stop_loss=stop_loss,
                    initial_risk=stop_dist,
                    scale_target=scale_target,
                    time_stop_bars=3 if regime != "mean_reversion" else 5,
                    realized_pnl=-entry_cost,
                    total_costs=entry_cost,
                    peak_price=fill_price,
                )
                day_trades += 1

        if day_trades == 0:
            zero_trade_days += 1

        peak_equity = max(peak_equity, equity)
        dd = (equity - peak_equity) / peak_equity
        max_dd = min(max_dd, dd)
        daily_returns.append((equity - day_start_equity) / day_start_equity)

    trades_df = pd.DataFrame(trades_log)
    daily_ret_s = pd.Series(daily_returns)
    sharpe = (
        float(np.sqrt(252) * daily_ret_s.mean() / daily_ret_s.std())
        if len(daily_ret_s) > 1 and daily_ret_s.std() > 0
        else 0.0
    )

    total_trades = len(trades_df)
    wins = trades_df[trades_df["net_pnl"] > 0] if total_trades else pd.DataFrame()
    losses = trades_df[trades_df["net_pnl"] <= 0] if total_trades else pd.DataFrame()
    gross_profit = float(wins["net_pnl"].sum()) if len(wins) else 0.0
    gross_loss = abs(float(losses["net_pnl"].sum())) if len(losses) else 0.0
    pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    summary = {
        "days": len(active_dates),
        "zero_trade_days": zero_trade_days,
        "trades": total_trades,
        "win_rate": (len(wins) / total_trades * 100.0) if total_trades else 0.0,
        "profit_factor": pf,
        "avg_r": float(trades_df["r_mult"].mean()) if total_trades else 0.0,
        "net_pnl": equity - initial_capital,
        "ret_pct": (equity - initial_capital) / initial_capital * 100.0,
        "max_dd_pct": max_dd * 100.0,
        "sharpe": sharpe,
        "total_costs": float(trades_df["costs"].sum()) if total_trades else 0.0,
    }
    return trades_df, summary


def main():
    parser = argparse.ArgumentParser(description="Institutional Multi-Engine Intraday Backtest")
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--slippage-bps", type=float, default=3.0)
    parser.add_argument("--engines", type=str, default="all", help="all, trend, mean_reversion, squeeze")
    args = parser.parse_args()

    active_engines = (
        {"trend", "mean_reversion", "squeeze"}
        if args.engines == "all"
        else {e.strip() for e in args.engines.split(",")}
    )

    print(f"Downloading 5m NSE data (59d) for {len(UNIVERSE)} stocks + {BENCHMARK}...")
    raw = download_5m_data(UNIVERSE + [BENCHMARK], period="59d")
    if BENCHMARK not in raw:
        raise RuntimeError("Failed to download benchmark ^NSEI data.")

    bench = raw.pop(BENCHMARK)
    bench["date"] = bench.index.date
    bench_open = bench.groupby("date")["Open"].transform("first")
    bench_ret = (bench["Close"] - bench_open) / bench_open

    feat_map = {sym: precompute_features(df, bench_ret) for sym, df in raw.items()}
    print(f"Loaded & precomputed features for {len(feat_map)} NSE stocks.\n")

    trades_df, stats = run_backtest(
        feat_map,
        initial_capital=args.capital,
        slippage_bps=args.slippage_bps,
        active_engines=active_engines,
    )

    print("=" * 72)
    print(f"QUANT INTRADAY ENGINE | Capital: INR {args.capital:,.0f} | Slippage: {args.slippage_bps} bps/side")
    print("=" * 72)
    print(f"Active Trading Days : {stats['days']} (Zero-Trade Days: {stats['zero_trade_days']})")
    print(f"Total Trades        : {stats['trades']} ({stats['trades'] / max(stats['days'], 1):.2f}/day)")
    print(f"Win Rate            : {stats['win_rate']:.2f}%")
    print(f"Profit Factor       : {stats['profit_factor']:.2f}")
    print(f"Expectancy (Avg R)  : {stats['avg_r']:+.3f}R")
    print(f"Net PnL             : INR {stats['net_pnl']:+,.2f} ({stats['ret_pct']:+.2f}%)")
    print(f"Total Costs (Taxes) : INR {stats['total_costs']:,.2f}")
    print(f"Max Drawdown        : {stats['max_dd_pct']:.2f}%")
    print(f"Annualized Sharpe   : {stats['sharpe']:.2f}")

    if not trades_df.empty:
        print("\n--- Breakdown by Engine ---")
        for eng, grp in trades_df.groupby("engine"):
            wr = (grp["net_pnl"] > 0).mean() * 100
            gp = grp.loc[grp["net_pnl"] > 0, "net_pnl"].sum()
            gl = abs(grp.loc[grp["net_pnl"] <= 0, "net_pnl"].sum())
            pf = gp / gl if gl > 0 else float("inf")
            print(
                f"  {eng:<15} | Trades: {len(grp):>3} | WR: {wr:>5.1f}% | "
                f"PF: {pf:>5.2f} | Avg R: {grp['r_mult'].mean():+.2f}R | "
                f"Net: INR {grp['net_pnl'].sum():+,.2f}"
            )

        print("\n--- Breakdown by Exit Reason ---")
        for reason, grp in trades_df.groupby("reason"):
            print(f"  {reason:<12} | Count: {len(grp):>3} | Net: INR {grp['net_pnl'].sum():+,.2f}")

        trades_df.to_csv("quant_intraday_trades.csv", index=False)
        print("\nSaved trade log to quant_intraday_trades.csv")

    print("\n--- Slippage Stress Test (0 / 3 / 8 bps per side) ---")
    for slip in [0.0, 3.0, 8.0]:
        _, s = run_backtest(
            feat_map,
            initial_capital=args.capital,
            slippage_bps=slip,
            active_engines=active_engines,
        )
        print(
            f"  Slip {slip:>3.1f} bps | Net: INR {s['net_pnl']:+10,.2f} ({s['ret_pct']:+6.2f}%) | "
            f"PF: {s['profit_factor']:>5.2f} | MaxDD: {s['max_dd_pct']:>6.2f}% | Sharpe: {s['sharpe']:>5.2f}"
        )


if __name__ == "__main__":
    main()
