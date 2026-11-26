import argparse
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

UNIVERSE_SECTORS: Dict[str, str] = {
    "HDFCBANK.NS": "FIN", "ICICIBANK.NS": "FIN", "SBIN.NS": "FIN", "AXISBANK.NS": "FIN",
    "KOTAKBANK.NS": "FIN", "BAJFINANCE.NS": "FIN", "BAJAJFINSV.NS": "FIN", "SHRIRAMFIN.NS": "FIN",
    "CHOLAFIN.NS": "FIN", "INDUSINDBK.NS": "FIN", "SBILIFE.NS": "FIN", "HDFCLIFE.NS": "FIN",
    "PFC.NS": "FIN", "RECLTD.NS": "FIN", "CDSL.NS": "FIN", "BANKBARODA.NS": "FIN",
    "PNB.NS": "FIN", "CANBK.NS": "FIN", "MUTHOOTFIN.NS": "FIN", "ICICIGI.NS": "FIN",
    "FEDERALBNK.NS": "FIN", "AUBANK.NS": "FIN",
    "TCS.NS": "IT", "INFY.NS": "IT", "HCLTECH.NS": "IT", "WIPRO.NS": "IT",
    "TECHM.NS": "IT", "PERSISTENT.NS": "IT", "COFORGE.NS": "IT", "TATAELXSI.NS": "IT",
    "RELIANCE.NS": "ENERGY", "ONGC.NS": "ENERGY", "NTPC.NS": "ENERGY", "POWERGRID.NS": "ENERGY",
    "COALINDIA.NS": "ENERGY", "BPCL.NS": "ENERGY", "TATAPOWER.NS": "ENERGY",
    "IOC.NS": "ENERGY", "GAIL.NS": "ENERGY",
    "M&M.NS": "AUTO", "MARUTI.NS": "AUTO", "BAJAJ-AUTO.NS": "AUTO", "EICHERMOT.NS": "AUTO",
    "HEROMOTOCO.NS": "AUTO", "TVSMOTOR.NS": "AUTO",
    "TATASTEEL.NS": "METALS", "JSWSTEEL.NS": "METALS", "HINDALCO.NS": "METALS",
    "JINDALSTEL.NS": "METALS", "VEDL.NS": "METALS", "ULTRACEMCO.NS": "METALS",
    "GRASIM.NS": "METALS", "PIDILITIND.NS": "METALS", "PIIND.NS": "METALS",
    "SUNPHARMA.NS": "PHARMA", "DRREDDY.NS": "PHARMA", "CIPLA.NS": "PHARMA",
    "DIVISLAB.NS": "PHARMA", "APOLLOHOSP.NS": "PHARMA", "LUPIN.NS": "PHARMA",
    "TORNTPHARM.NS": "PHARMA", "AUROPHARMA.NS": "PHARMA",
    "ITC.NS": "FMCG", "HINDUNILVR.NS": "FMCG", "NESTLEIND.NS": "FMCG", "BRITANNIA.NS": "FMCG",
    "TITAN.NS": "FMCG", "TRENT.NS": "FMCG", "TATACONSUM.NS": "FMCG", "COLPAL.NS": "FMCG",
    "HAVELLS.NS": "FMCG", "DIXON.NS": "FMCG",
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

    raw = yf.download(tickers, period=period, interval="1d", auto_adjust=True, progress=False, threads=False)
    fields = {}
    for col in ["Open", "Low", "Close"]:
        df = raw[col].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[col]].copy()
        fields[col] = df.dropna(axis=1, thresh=260).ffill()

    common = sorted(set(fields["Close"].columns) & set(fields["Open"].columns) & set(fields["Low"].columns))
    for col in fields:
        fields[col] = fields[col][common]

    bench_raw = yf.download("^NSEI", period=period, interval="1d", auto_adjust=True, progress=False, threads=False)
    bench_close = bench_raw["Close"].squeeze().dropna().reindex(fields["Close"].index).ffill()
    print(f"Loaded {len(common)} valid tickers across {len(fields['Close'])} trading days.")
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
        y_demean = y - np.nanmean(y, axis=0)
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
    mom_score = raw_mom * np.sqrt(rolling_log_r2(close, window=90))

    sma_100 = close.rolling(100).mean()
    valid_mask = sma_100.notna() & close.notna()
    breadth_100 = ((close > sma_100) & valid_mask).sum(axis=1) / valid_mask.sum(axis=1).replace(0, np.nan)
    bench_regime_on = bench_close > bench_close.rolling(200).mean()

    return {
        "vol_20": vol_20,
        "mom_score": mom_score,
        "sma_100": sma_100,
        "breadth_100": breadth_100.fillna(0.0),
        "bench_regime_on": bench_regime_on,
    }


def run_single_tranche(
    fields: Dict[str, pd.DataFrame],
    ind: Dict[str, pd.DataFrame],
    start_idx: int,
    capital: float,
    cost_per_side: float,
    slots: int = 5,
    hold_rank: int = 12,
    rebalance_days: int = 21,
    rebalance_offset: int = 0,
    target_vol: float = 0.18,
    use_breadth_gate: bool = True,
    sector_cap: float = 0.30,
    cash_yield_annual: float = 0.06,
    catastrophe_sl_pct: float = 0.15,
    banned_tickers: Optional[Set[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    opens, lows, closes = fields["Open"], fields["Low"], fields["Close"]
    dates = closes.index
    banned = banned_tickers or set()

    cash = capital
    cash_daily = cash_yield_annual / 252.0
    positions: Dict[str, Position] = {}
    eq_rows, trades, port_rets = [], [], []
    total_costs = 0.0
    prev_equity = capital

    for i in range(start_idx, len(dates)):
        dt = dates[i]
        sig = i - 1
        open_r, low_r, close_r = opens.iloc[i], lows.iloc[i], closes.iloc[i]
        prev_c_r, sma100_r, vol20_r = closes.iloc[sig], ind["sma_100"].iloc[sig], ind["vol_20"].iloc[sig]

        cash *= (1.0 + cash_daily)

        vol_scale = 1.0
        if len(port_rets) >= 30:
            v10 = float(np.std(port_rets[-10:], ddof=1) * np.sqrt(252))
            v30 = float(np.std(port_rets[-30:], ddof=1) * np.sqrt(252))
            rvol = max(v10, v30)
            if rvol > 1e-6:
                vol_scale = min(1.0, target_vol / rvol)

        open_eq = cash + sum(p.shares * float(open_r[t]) for t, p in positions.items() if pd.notna(open_r[t]))

        if (i - start_idx) % rebalance_days == (rebalance_offset % rebalance_days):
            nifty_on = bool(ind["bench_regime_on"].iloc[sig])
            breadth = float(ind["breadth_100"].iloc[sig])

            if not nifty_on:
                regime_scale = 0.0
            elif not use_breadth_gate or breadth >= 0.50:
                regime_scale = 1.0
            elif breadth >= 0.35:
                regime_scale = 0.50
            else:
                regime_scale = 0.0

            scores = ind["mom_score"].iloc[sig].dropna()
            if banned:
                scores = scores.drop(labels=[t for t in banned if t in scores.index], errors="ignore")
            scores = scores[scores > 0].sort_values(ascending=False)
            ranks = {t: r + 1 for r, t in enumerate(scores.index)}

            for t in list(positions.keys()):
                pos = positions[t]
                pc, psma = float(prev_c_r[t]), float(sma100_r[t])
                broke = pd.notna(psma) and pc < psma
                if t not in ranks or ranks[t] > hold_rank or broke:
                    fill = float(open_r[t]) if pd.notna(open_r[t]) else pc
                    proceeds = pos.shares * fill
                    cost = proceeds * cost_per_side
                    cash += proceeds - cost
                    total_costs += cost
                    trades.append({
                        "entry_date": dates[pos.entry_idx], "exit_date": dt, "ticker": t,
                        "pnl": (fill - pos.entry_price) * pos.shares - cost - (pos.entry_price * pos.shares * cost_per_side),
                    })
                    del positions[t]

            if regime_scale > 0.0:
                target_list = list(positions.keys())
                sec_counts: Dict[str, int] = {}
                for t in target_list:
                    sec = UNIVERSE_SECTORS.get(t, "OTHER")
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                max_sec = max(1, int(np.floor(slots * sector_cap)))

                for t in scores.index:
                    if len(target_list) >= slots:
                        break
                    if t in positions or t in banned:
                        continue
                    pc, psma = float(prev_c_r[t]), float(sma100_r[t])
                    if pd.notna(psma) and pc < psma:
                        continue
                    sec = UNIVERSE_SECTORS.get(t, "OTHER")
                    if sec_counts.get(sec, 0) >= max_sec:
                        continue
                    v20 = vol20_r[t]
                    if pd.isna(v20) or v20 <= 0.05:
                        continue
                    target_list.append(t)
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1

                new_entries = [t for t in target_list if t not in positions]
                if new_entries:
                    inv_vols = {t: 1.0 / float(vol20_r[t]) for t in target_list}
                    total_inv = sum(inv_vols.values())
                    deploy_cap = open_eq * vol_scale * regime_scale

                    for t in new_entries:
                        fill = float(open_r[t])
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

        for t in list(positions.keys()):
            pos = positions[t]
            d_low, d_open = float(low_r[t]), float(open_r[t])
            if pd.notna(d_low) and d_low <= pos.catastrophe_stop:
                fill = min(d_open, pos.catastrophe_stop) if pd.notna(d_open) else pos.catastrophe_stop
                proceeds = pos.shares * fill
                cost = proceeds * cost_per_side
                cash += proceeds - cost
                total_costs += cost
                trades.append({
                    "entry_date": dates[pos.entry_idx], "exit_date": dt, "ticker": t,
                    "pnl": (fill - pos.entry_price) * pos.shares - cost - (pos.entry_price * pos.shares * cost_per_side),
                })
                del positions[t]

        pos_val = sum(p.shares * float(close_r[t]) for t, p in positions.items() if pd.notna(close_r[t]))
        eod_eq = cash + pos_val
        port_rets.append((eod_eq / prev_equity) - 1.0 if prev_equity > 0 else 0.0)
        prev_equity = eod_eq
        eq_rows.append({"date": dt, "equity": eod_eq, "pos_val": pos_val})

    return pd.DataFrame(eq_rows).set_index("date"), pd.DataFrame(trades), total_costs


def run_two_tranche(
    fields: Dict[str, pd.DataFrame],
    ind: Dict[str, pd.DataFrame],
    start_idx: int,
    capital: float,
    cost_rate: float,
    offset: int = 0,
    target_vol: float = 0.18,
    use_breadth_gate: bool = True,
    banned: Optional[Set[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    eq1, tr1, c1 = run_single_tranche(
        fields, ind, start_idx, capital * 0.5, cost_rate,
        rebalance_offset=offset, target_vol=target_vol,
        use_breadth_gate=use_breadth_gate, banned_tickers=banned,
    )
    eq2, tr2, c2 = run_single_tranche(
        fields, ind, start_idx, capital * 0.5, cost_rate,
        rebalance_offset=(offset + 10) % 21, target_vol=target_vol,
        use_breadth_gate=use_breadth_gate, banned_tickers=banned,
    )
    comb = pd.DataFrame(index=eq1.index)
    comb["equity"] = eq1["equity"] + eq2["equity"]
    comb["exposure"] = (eq1["pos_val"] + eq2["pos_val"]) / comb["equity"]
    tr_all = pd.concat([tr1, tr2], ignore_index=True) if (not tr1.empty or not tr2.empty) else pd.DataFrame()
    return comb, tr_all, c1 + c2


def calc_metrics(eq: pd.Series) -> Dict[str, float]:
    rets = eq.pct_change().dropna()
    if len(rets) < 2:
        return {"cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "max_dd": 0.0, "calmar": 0.0}
    total_ret = eq.iloc[-1] / eq.iloc[0] - 1.0
    n_years = len(rets) / 252.0
    cagr = (1.0 + total_ret) ** (1.0 / n_years) - 1.0
    vol = rets.std() * np.sqrt(252)
    sharpe = (rets.mean() * 252) / vol if vol > 1e-9 else 0.0
    max_dd = (eq / eq.cummax() - 1.0).min()
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0
    return {"cagr": cagr * 100, "vol": vol * 100, "sharpe": sharpe, "max_dd": max_dd * 100, "calmar": calmar}


def print_row(label: str, m: Dict[str, float], extra: str = "") -> None:
    print(
        f"  {label:<28} | CAGR: {m['cagr']:6.2f}% | Vol: {m['vol']:5.2f}% | "
        f"Sharpe: {m['sharpe']:5.2f} | MaxDD: {m['max_dd']:7.2f}% | Calmar: {m['calmar']:5.2f}{extra}"
    )


def print_yearly(strat_eq: pd.Series, bench_eq: pd.Series) -> None:
    print("\n[YEAR-BY-YEAR: MOM v3 (2-TRANCHE + BREADTH) vs NIFTY 50]")
    print(f"  {'Year':<6} | {'v3 Ret':>9} | {'v3 DD':>9} | {'Nifty Ret':>10} | {'Nifty DD':>9} | {'Alpha':>8}")
    print("  " + "-" * 65)
    prev_s, prev_b = strat_eq.iloc[0], bench_eq.iloc[0]
    for yr in sorted(strat_eq.index.year.unique()):
        s_yr, b_yr = strat_eq[strat_eq.index.year == yr], bench_eq[bench_eq.index.year == yr]
        if len(s_yr) < 5:
            continue
        s_ret = (s_yr.iloc[-1] / prev_s - 1.0) * 100
        b_ret = (b_yr.iloc[-1] / prev_b - 1.0) * 100
        s_dd = (s_yr / s_yr.cummax() - 1.0).min() * 100
        b_dd = (b_yr / b_yr.cummax() - 1.0).min() * 100
        print(f"  {yr:<6} | {s_ret:8.2f}% | {s_dd:8.2f}% | {b_ret:9.2f}% | {b_dd:8.2f}% | {s_ret - b_ret:+7.2f}%")
        prev_s, prev_b = s_yr.iloc[-1], b_yr.iloc[-1]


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

    eq_v2, tr_v2, _ = run_single_tranche(
        fields, ind, start_idx, args.capital, cost_rate,
        rebalance_offset=0, target_vol=args.target_vol, use_breadth_gate=False,
    )
    eq_v3_1t, tr_v3_1t, _ = run_single_tranche(
        fields, ind, start_idx, args.capital, cost_rate,
        rebalance_offset=0, target_vol=args.target_vol, use_breadth_gate=True,
    )
    eq_v3, tr_v3, c_v3 = run_two_tranche(
        fields, ind, start_idx, args.capital, cost_rate,
        offset=0, target_vol=args.target_vol, use_breadth_gate=True,
    )
    bench = bench_close.loc[eq_v3.index]

    print("\n" + "=" * 106)
    print(f"MOM v3 UPGRADE (BREADTH GATE + 2-TRANCHE) | {eq_v3.index[0].strftime('%Y-%m-%d')} to {eq_v3.index[-1].strftime('%Y-%m-%d')}")
    print(f"Capital: INR {args.capital:,.0f} | Target Vol: {args.target_vol*100:.0f}% | Friction: {args.cost_bps:.0f} bps/side | Cash Carry: 6.0%")
    print("=" * 106)

    print("\n[TEST 1: ABLATION HEAD-TO-HEAD (10-YEAR)]")
    print_row("v2 Baseline (1T, Nifty Only)", calc_metrics(eq_v2["equity"]), f" | Trades: {len(tr_v2)}")
    print_row("v3a (1T + Breadth Gate)", calc_metrics(eq_v3_1t["equity"]), f" | Trades: {len(tr_v3_1t)}")
    print_row("v3  (2T Stagger + Breadth)", calc_metrics(eq_v3["equity"]), f" | Trades: {len(tr_v3)} | Exp: {eq_v3['exposure'].mean()*100:.1f}%")
    print_row("Nifty 50 (^NSEI)", calc_metrics(bench))
    print_yearly(eq_v3["equity"], bench)

    print("\n[TEST 2: v3 2-TRANCHE OFFSET SWEEP (SHOULD BE TIGHT)]")
    sharpes, dds = [], []
    for off in [0, 4, 8, 12, 16]:
        eq_o, tr_o, _ = run_two_tranche(fields, ind, start_idx, args.capital, cost_rate, offset=off, target_vol=args.target_vol)
        m = calc_metrics(eq_o["equity"])
        sharpes.append(m["sharpe"])
        dds.append(m["max_dd"])
        print_row(f"Pair ({off:2d}, {(off+10)%21:2d})", m, f" | Trades: {len(tr_o)}")
    print(f"  -> Sharpe Range: {min(sharpes):.2f} to {max(sharpes):.2f} (Avg: {np.mean(sharpes):.2f}) | Worst MaxDD: {min(dds):.2f}%")

    print("\n[TEST 3: v3 ANTI-SURVIVORSHIP (TOP-3 WINNERS BANNED)]")
    if not tr_v3.empty:
        top3 = list(tr_v3.groupby("ticker")["pnl"].sum().sort_values(ascending=False).head(3).index)
        print(f"  Banned Top-3: {', '.join(top3)}")
        eq_ban, tr_ban, _ = run_two_tranche(fields, ind, start_idx, args.capital, cost_rate, offset=0, target_vol=args.target_vol, banned=set(top3))
        print_row("v3 (Top-3 Banned)", calc_metrics(eq_ban["equity"]), f" | Trades: {len(tr_ban)}")
        print_row("Nifty 50 (^NSEI)", calc_metrics(bench))

    eq_v3.to_csv("mom_v3_equity.csv")
    tr_v3.to_csv("mom_v3_trades.csv", index=False)
    print(f"\nSaved mom_v3_equity.csv & mom_v3_trades.csv (Final Equity: INR {eq_v3['equity'].iloc[-1]:,.0f}, Friction: INR {c_v3:,.0f}).")


if __name__ == "__main__":
    main()
