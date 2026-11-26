import argparse
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

UNIVERSE_SECTORS: Dict[str, str] = {
    # Banking & Financials
    "HDFCBANK.NS": "FIN", "ICICIBANK.NS": "FIN", "SBIN.NS": "FIN", "AXISBANK.NS": "FIN",
    "KOTAKBANK.NS": "FIN", "BAJFINANCE.NS": "FIN", "BAJAJFINSV.NS": "FIN", "SHRIRAMFIN.NS": "FIN",
    "CHOLAFIN.NS": "FIN", "INDUSINDBK.NS": "FIN", "SBILIFE.NS": "FIN", "HDFCLIFE.NS": "FIN",
    "PFC.NS": "FIN", "RECLTD.NS": "FIN", "CDSL.NS": "FIN", "BANKBARODA.NS": "FIN",
    "PNB.NS": "FIN", "CANBK.NS": "FIN", "MUTHOOTFIN.NS": "FIN", "ICICIGI.NS": "FIN",
    "FEDERALBNK.NS": "FIN", "AUBANK.NS": "FIN",
    # IT
    "TCS.NS": "IT", "INFY.NS": "IT", "HCLTECH.NS": "IT", "WIPRO.NS": "IT",
    "TECHM.NS": "IT", "PERSISTENT.NS": "IT", "COFORGE.NS": "IT", "TATAELXSI.NS": "IT",
    # Energy, Oil & Power
    "RELIANCE.NS": "ENERGY", "ONGC.NS": "ENERGY", "NTPC.NS": "ENERGY", "POWERGRID.NS": "ENERGY",
    "COALINDIA.NS": "ENERGY", "BPCL.NS": "ENERGY", "TATAPOWER.NS": "ENERGY",
    "IOC.NS": "ENERGY", "GAIL.NS": "ENERGY",
    # Auto
    "M&M.NS": "AUTO", "MARUTI.NS": "AUTO", "BAJAJ-AUTO.NS": "AUTO", "EICHERMOT.NS": "AUTO",
    "HEROMOTOCO.NS": "AUTO", "TVSMOTOR.NS": "AUTO",
    # Metals, Materials & Chemicals
    "TATASTEEL.NS": "METALS", "JSWSTEEL.NS": "METALS", "HINDALCO.NS": "METALS",
    "JINDALSTEL.NS": "METALS", "VEDL.NS": "METALS", "ULTRACEMCO.NS": "METALS",
    "GRASIM.NS": "METALS", "PIDILITIND.NS": "METALS", "PIIND.NS": "METALS",
    # Pharma & Healthcare
    "SUNPHARMA.NS": "PHARMA", "DRREDDY.NS": "PHARMA", "CIPLA.NS": "PHARMA",
    "DIVISLAB.NS": "PHARMA", "APOLLOHOSP.NS": "PHARMA", "LUPIN.NS": "PHARMA",
    "TORNTPHARM.NS": "PHARMA", "AUROPHARMA.NS": "PHARMA",
    # FMCG & Consumer
    "ITC.NS": "FMCG", "HINDUNILVR.NS": "FMCG", "NESTLEIND.NS": "FMCG", "BRITANNIA.NS": "FMCG",
    "TITAN.NS": "FMCG", "TRENT.NS": "FMCG", "TATACONSUM.NS": "FMCG", "COLPAL.NS": "FMCG",
    "HAVELLS.NS": "FMCG", "DIXON.NS": "FMCG",
    # Industrials, Infra, Defense, Real Estate & Telecom
    "LT.NS": "INFRA", "BHARTIARTL.NS": "INFRA", "BEL.NS": "INFRA", "HAL.NS": "INFRA",
    "SIEMENS.NS": "INFRA", "ABB.NS": "INFRA", "CUMMINSIND.NS": "INFRA", "INDIGO.NS": "INFRA",
    "POLYCAB.NS": "INFRA", "BHEL.NS": "INFRA", "CGPOWER.NS": "INFRA",
    "DLF.NS": "REALTY", "GODREJPROP.NS": "REALTY", "OBEROIRLTY.NS": "REALTY",
}


@dataclass
class Position:
    ticker: str
    shares: int
    entry_price: float
    entry_idx: int
    catastrophe_stop: float


def download_market_data(years: int) -> Tuple[Dict[str, pd.DataFrame], pd.Series]:
    tickers = list(UNIVERSE_SECTORS.keys())
    period = f"{years + 1}y"
    print(f"Downloading {period} daily OHLCV for {len(tickers)} NSE stocks + ^NSEI...")

    raw = yf.download(
        tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    fields = {}
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df = raw[col].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[col]].copy()
        df = df.dropna(axis=1, thresh=260).ffill()
        fields[col] = df

    common_cols = sorted(set(fields["Close"].columns) & set(fields["Open"].columns) & set(fields["Low"].columns))
    for col in fields:
        fields[col] = fields[col][common_cols]

    bench_raw = yf.download("^NSEI", period=period, interval="1d", auto_adjust=True, progress=False, threads=False)
    bench_close = bench_raw["Close"].squeeze().dropna()
    bench_close = bench_close.reindex(fields["Close"].index).ffill()

    print(f"Loaded {len(common_cols)} valid tickers across {len(fields['Close'])} trading days.")
    return fields, bench_close


def rolling_log_r2(close: pd.DataFrame, window: int = 90) -> pd.DataFrame:
    log_p = np.log(close.replace(0, np.nan))
    x = np.arange(window, dtype=float)
    x_demean = x - x.mean()
    x_ss = np.sum(x_demean ** 2)

    out = np.full(log_p.shape, np.nan)
    vals = log_p.to_numpy()
    for i in range(window - 1, len(vals)):
        y = vals[i - window + 1 : i + 1]
        y_mean = np.nanmean(y, axis=0)
        y_demean = y - y_mean
        cov = np.sum(x_demean[:, None] * y_demean, axis=0)
        y_ss = np.sum(y_demean ** 2, axis=0)
        denom = np.sqrt(x_ss * y_ss)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where(denom > 1e-12, cov / denom, 0.0)
        out[i] = np.maximum(corr, 0.0) ** 2

    return pd.DataFrame(out, index=close.index, columns=close.columns)


def compute_indicators(fields: Dict[str, pd.DataFrame], bench_close: pd.Series) -> Dict[str, pd.DataFrame]:
    close = fields["Close"]
    rets = close.pct_change()

    vol_20 = rets.rolling(20).std() * np.sqrt(252)
    vol_63 = rets.rolling(63).std() * np.sqrt(252)
    vol_126 = rets.rolling(126).std() * np.sqrt(252)
    vol_252 = rets.rolling(252).std() * np.sqrt(252)

    ret_63 = close.shift(10) / close.shift(63) - 1.0
    ret_126 = close.shift(15) / close.shift(126) - 1.0
    ret_252 = close.shift(21) / close.shift(252) - 1.0

    raw_mom = (
        0.35 * (ret_63 / vol_63.replace(0, np.nan))
        + 0.40 * (ret_126 / vol_126.replace(0, np.nan))
        + 0.25 * (ret_252 / vol_252.replace(0, np.nan))
    )
    r2_90 = rolling_log_r2(close, window=90)
    mom_score = raw_mom * np.sqrt(r2_90)

    sma_100 = close.rolling(100).mean()
    bench_sma_200 = bench_close.rolling(200).mean()

    return {
        "vol_20": vol_20,
        "mom_score": mom_score,
        "sma_100": sma_100,
        "bench_regime_on": (bench_close > bench_sma_200),
    }


def run_momentum_engine(
    fields: Dict[str, pd.DataFrame],
    ind: Dict[str, pd.DataFrame],
    start_idx: int,
    initial_capital: float = 500_000.0,
    cost_per_side: float = 0.0022,
    slots: int = 5,
    hold_rank: int = 12,
    rebalance_days: int = 21,
    rebalance_offset: int = 0,
    target_vol: float = 0.18,
    sector_cap: float = 0.30,
    cash_yield_annual: float = 0.06,
    catastrophe_sl_pct: float = 0.15,
    banned_tickers: Optional[Set[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    opens = fields["Open"]
    lows = fields["Low"]
    closes = fields["Close"]
    dates = closes.index
    banned = banned_tickers or set()

    cash = initial_capital
    cash_daily_rate = cash_yield_annual / 252.0
    positions: Dict[str, Position] = {}
    equity_curve = []
    trades = []
    port_rets: List[float] = []
    total_costs = 0.0
    prev_equity = initial_capital

    for i in range(start_idx, len(dates)):
        dt = dates[i]
        sig_idx = i - 1
        open_row = opens.iloc[i]
        low_row = lows.iloc[i]
        close_row = closes.iloc[i]
        prev_close_row = closes.iloc[sig_idx]
        sma100_row = ind["sma_100"].iloc[sig_idx]
        vol20_row = ind["vol_20"].iloc[sig_idx]

        cash *= (1.0 + cash_daily_rate)

        vol_scale = 1.0
        if len(port_rets) >= 30:
            v10 = float(np.std(port_rets[-10:], ddof=1) * np.sqrt(252))
            v30 = float(np.std(port_rets[-30:], ddof=1) * np.sqrt(252))
            realized_vol = max(v10, v30)
            if realized_vol > 1e-6:
                vol_scale = min(1.0, target_vol / realized_vol)

        open_equity = cash + sum(
            pos.shares * float(open_row[t])
            for t, pos in positions.items()
            if pd.notna(open_row[t])
        )

        # Monthly Rebalance on shifted schedule
        regime_on = bool(ind["bench_regime_on"].iloc[sig_idx])
        if (i - start_idx) % rebalance_days == (rebalance_offset % rebalance_days):
            scores = ind["mom_score"].iloc[sig_idx].dropna()
            if banned:
                scores = scores.drop(labels=[t for t in banned if t in scores.index], errors="ignore")
            scores = scores[scores > 0].sort_values(ascending=False)
            ranks = {t: r + 1 for r, t in enumerate(scores.index)}

            for t in list(positions.keys()):
                pos = positions[t]
                prev_c = float(prev_close_row[t])
                prev_sma = float(sma100_row[t])
                broke_trend = pd.notna(prev_sma) and prev_c < prev_sma
                if t not in ranks or ranks[t] > hold_rank or broke_trend:
                    fill = float(open_row[t]) if pd.notna(open_row[t]) else prev_c
                    proceeds = pos.shares * fill
                    cost = proceeds * cost_per_side
                    cash += proceeds - cost
                    total_costs += cost
                    trades.append({
                        "entry_date": dates[pos.entry_idx], "exit_date": dt, "ticker": t,
                        "shares": pos.shares, "entry": pos.entry_price, "exit": fill,
                        "pnl": (fill - pos.entry_price) * pos.shares - cost - (pos.entry_price * pos.shares * cost_per_side),
                        "reason": "TREND_OR_RANK",
                    })
                    del positions[t]

            if regime_on:
                target_list = list(positions.keys())
                sector_counts: Dict[str, int] = {}
                for t in target_list:
                    sec = UNIVERSE_SECTORS.get(t, "OTHER")
                    sector_counts[sec] = sector_counts.get(sec, 0) + 1
                max_sector_slots = max(1, int(np.floor(slots * sector_cap)))

                for t in scores.index:
                    if len(target_list) >= slots:
                        break
                    if t in positions or t in banned:
                        continue
                    prev_c = float(prev_close_row[t])
                    prev_sma = float(sma100_row[t])
                    if pd.notna(prev_sma) and prev_c < prev_sma:
                        continue
                    sec = UNIVERSE_SECTORS.get(t, "OTHER")
                    if sector_counts.get(sec, 0) >= max_sector_slots:
                        continue
                    v20 = vol20_row[t]
                    if pd.isna(v20) or v20 <= 0.05:
                        continue
                    target_list.append(t)
                    sector_counts[sec] = sector_counts.get(sec, 0) + 1

                new_entries = [t for t in target_list if t not in positions]
                if new_entries:
                    inv_vols = {t: 1.0 / float(vol20_row[t]) for t in target_list}
                    total_inv = sum(inv_vols.values())
                    deploy_cap = open_equity * vol_scale

                    for t in new_entries:
                        fill = float(open_row[t])
                        if pd.isna(fill) or fill <= 0:
                            continue
                        alloc = min(deploy_cap * (inv_vols[t] / total_inv), cash / (1.0 + cost_per_side))
                        shares = int(alloc // fill)
                        if shares <= 0:
                            continue
                        notional = shares * fill
                        cost = notional * cost_per_side
                        cash -= notional + cost
                        total_costs += cost
                        positions[t] = Position(t, shares, fill, i, fill * (1.0 - catastrophe_sl_pct))

        # Hard Catastrophe Stop (-15% from entry)
        for t in list(positions.keys()):
            pos = positions[t]
            day_low = float(low_row[t])
            day_open = float(open_row[t])
            if pd.notna(day_low) and day_low <= pos.catastrophe_stop:
                fill = min(day_open, pos.catastrophe_stop) if pd.notna(day_open) else pos.catastrophe_stop
                proceeds = pos.shares * fill
                cost = proceeds * cost_per_side
                cash += proceeds - cost
                total_costs += cost
                trades.append({
                    "entry_date": dates[pos.entry_idx], "exit_date": dt, "ticker": t,
                    "shares": pos.shares, "entry": pos.entry_price, "exit": fill,
                    "pnl": (fill - pos.entry_price) * pos.shares - cost - (pos.entry_price * pos.shares * cost_per_side),
                    "reason": "CATASTROPHE_SL",
                })
                del positions[t]

        eod_pos_val = sum(
            pos.shares * float(close_row[t])
            for t, pos in positions.items()
            if pd.notna(close_row[t])
        )
        eod_equity = cash + eod_pos_val
        daily_ret = (eod_equity / prev_equity) - 1.0 if prev_equity > 0 else 0.0
        port_rets.append(daily_ret)
        prev_equity = eod_equity

        equity_curve.append({
            "date": dt,
            "equity": eod_equity,
            "exposure": eod_pos_val / eod_equity if eod_equity > 0 else 0.0,
            "vol_scale": vol_scale,
            "n_pos": len(positions),
        })

    return pd.DataFrame(equity_curve).set_index("date"), pd.DataFrame(trades), total_costs


def calc_metrics(eq: pd.Series) -> Dict[str, float]:
    rets = eq.pct_change().dropna()
    if len(rets) < 2:
        return {"total_ret": 0.0, "cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "max_dd": 0.0, "calmar": 0.0}
    total_ret = eq.iloc[-1] / eq.iloc[0] - 1.0
    n_years = len(rets) / 252.0
    cagr = (1.0 + total_ret) ** (1.0 / n_years) - 1.0 if n_years > 0 else 0.0
    vol = rets.std() * np.sqrt(252)
    sharpe = (rets.mean() * 252) / vol if vol > 1e-9 else 0.0
    max_dd = (eq / eq.cummax() - 1.0).min()
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0
    return {
        "total_ret": total_ret * 100,
        "cagr": cagr * 100,
        "vol": vol * 100,
        "sharpe": sharpe,
        "max_dd": max_dd * 100,
        "calmar": calmar,
    }


def print_row(label: str, m: Dict[str, float], extra: str = "") -> None:
    print(
        f"  {label:<26} | CAGR: {m['cagr']:6.2f}% | Vol: {m['vol']:5.2f}% | "
        f"Sharpe: {m['sharpe']:5.2f} | MaxDD: {m['max_dd']:7.2f}% | Calmar: {m['calmar']:5.2f}{extra}"
    )


def print_yearly_table(strat_eq: pd.Series, bench_eq: pd.Series) -> None:
    years = sorted(strat_eq.index.year.unique())
    print("\n[YEAR-BY-YEAR BREAKDOWN: 5-SLOT MOM v2 vs NIFTY 50]")
    print(f"  {'Year':<6} | {'Strat Ret':>10} | {'Strat DD':>9} | {'Nifty Ret':>10} | {'Nifty DD':>9} | {'Alpha':>8}")
    print("  " + "-" * 66)

    prev_s = strat_eq.iloc[0]
    prev_b = bench_eq.iloc[0]
    for yr in years:
        s_yr = strat_eq[strat_eq.index.year == yr]
        b_yr = bench_eq[bench_eq.index.year == yr]
        if len(s_yr) < 5:
            continue
        s_ret = (s_yr.iloc[-1] / prev_s - 1.0) * 100
        b_ret = (b_yr.iloc[-1] / prev_b - 1.0) * 100
        s_dd = (s_yr / s_yr.cummax() - 1.0).min() * 100
        b_dd = (b_yr / b_yr.cummax() - 1.0).min() * 100
        print(f"  {yr:<6} | {s_ret:9.2f}% | {s_dd:8.2f}% | {b_ret:9.2f}% | {b_dd:8.2f}% | {s_ret - b_ret:+7.2f}%")
        prev_s = s_yr.iloc[-1]
        prev_b = b_yr.iloc[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, default=10)
    parser.add_argument("--capital", type=float, default=500000.0)
    parser.add_argument("--target-vol", type=float, default=0.18)
    parser.add_argument("--cost-bps", type=float, default=22.0)
    args = parser.parse_args()

    fields, bench_close = download_market_data(args.years)
    ind = compute_indicators(fields, bench_close)
    start_idx = 260
    cost_rate = args.cost_bps / 10000.0

    # 1. Baseline 5-Slot 10-Year Run
    eq_base, tr_base, costs_base = run_momentum_engine(
        fields, ind, start_idx, args.capital, cost_rate,
        slots=5, hold_rank=12, rebalance_days=21, rebalance_offset=0, target_vol=args.target_vol,
    )
    bench_slice = bench_close.loc[eq_base.index]

    print("\n" + "=" * 104)
    print(f"ROBUSTNESS STRESS TEST: 5-SLOT MOM v2 | {eq_base.index[0].strftime('%Y-%m-%d')} to {eq_base.index[-1].strftime('%Y-%m-%d')}")
    print(f"Capital: INR {args.capital:,.0f} | Target Vol: {args.target_vol*100:.0f}% | Friction: {args.cost_bps:.0f} bps/side | Cash Carry: 6.0% p.a.")
    print("=" * 104)

    print("\n[TEST 1: 10-YEAR MULTI-CYCLE HEAD-TO-HEAD]")
    print_row("5-Slot Mom v2 (Offset 0)", calc_metrics(eq_base["equity"]), f" | Trades: {len(tr_base)}")
    print_row("Nifty 50 (^NSEI)", calc_metrics(bench_slice))
    print_yearly_table(eq_base["equity"], bench_slice)

    # 2. Rebalance-Date Offset Sweep
    print("\n[TEST 2: REBALANCE-DATE OFFSET SWEEP (21-Day Cycle)]")
    offset_sharpes = []
    for off in [0, 4, 8, 12, 16]:
        eq_off, tr_off, _ = run_momentum_engine(
            fields, ind, start_idx, args.capital, cost_rate,
            slots=5, hold_rank=12, rebalance_days=21, rebalance_offset=off, target_vol=args.target_vol,
        )
        m = calc_metrics(eq_off["equity"])
        offset_sharpes.append(m["sharpe"])
        print_row(f"Offset +{off:2d} Trading Days", m, f" | Trades: {len(tr_off)}")
    print(f"  -> Offset Sharpe Range: {min(offset_sharpes):.2f} to {max(offset_sharpes):.2f} (Avg: {np.mean(offset_sharpes):.2f})")

    # 3. Parameter Plateau Sweep (4 to 10 Slots)
    print("\n[TEST 3: SLOT CONCENTRATION PLATEAU (4 to 10 Slots)]")
    for sl in [4, 5, 6, 7, 8, 10]:
        hr = int(round(sl * 2.4))
        eq_sl, tr_sl, _ = run_momentum_engine(
            fields, ind, start_idx, args.capital, cost_rate,
            slots=sl, hold_rank=hr, rebalance_days=21, rebalance_offset=0, target_vol=args.target_vol,
        )
        print_row(f"{sl:2d} Slots (Hold <= {hr:2d})", calc_metrics(eq_sl["equity"]), f" | Trades: {len(tr_sl)}")

    # 4. Anti-Survivorship Check: Ban Top-3 Winning Tickers & Re-run
    print("\n[TEST 4: ANTI-SURVIVORSHIP CHECK (TOP-3 WINNERS BANNED)]")
    if not tr_base.empty:
        ticker_pnl = tr_base.groupby("ticker")["pnl"].sum().sort_values(ascending=False)
        top3 = list(ticker_pnl.head(3).index)
        top3_pnl = ticker_pnl.head(3).sum()
        total_pnl = tr_base["pnl"].sum()
        print(f"  Top-3 Contributors: {', '.join(top3)} (INR {top3_pnl:,.0f} of INR {total_pnl:,.0f} closed PnL)")

        eq_ban, tr_ban, _ = run_momentum_engine(
            fields, ind, start_idx, args.capital, cost_rate,
            slots=5, hold_rank=12, rebalance_days=21, rebalance_offset=0,
            target_vol=args.target_vol, banned_tickers=set(top3),
        )
        print_row("5-Slot (Top-3 Banned)", calc_metrics(eq_ban["equity"]), f" | Trades: {len(tr_ban)}")
        print_row("Nifty 50 (^NSEI)", calc_metrics(bench_slice))

    eq_base.to_csv("mom_v2_5slot_equity.csv")
    tr_base.to_csv("mom_v2_5slot_trades.csv", index=False)
    print(f"\nSaved mom_v2_5slot_equity.csv and mom_v2_5slot_trades.csv (Final Equity: INR {eq_base['equity'].iloc[-1]:,.0f}, Friction: INR {costs_base:,.0f}).")


if __name__ == "__main__":
    main()
