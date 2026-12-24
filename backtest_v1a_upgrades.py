#!/usr/bin/env python3
"""
V1A_VOL_TARGET Upgrade Ablation Backtest (NIFTY 500, Zero Lookahead)
====================================================================
Tests 5 single-variable upgrades strictly against BASE_V1A on identical data:
  1. BASE_V1A       : Top 10 / Hold 20, Monthly, LIQUIDBEES defense, 18% vol target (25% floor)
  2. TOP8_MONTHLY   : Top 8  / Hold 16, Monthly
  3. TOP6_MONTHLY   : Top 6  / Hold 12, Monthly
  4. TOP10_BIWEEKLY : Top 10 / Hold 20, Bi-weekly (every 10 trading days)
  5. TOP8_BIWEEKLY  : Top 8  / Hold 16, Bi-weekly
  6. GSEC_DEFENSE   : BASE_V1A + trend-filtered LTGILTBEES (> SMA100) for defensive cash slice

Promotion Gate (must beat BASE_V1A on ALL):
  - Higher Full Calmar
  - Higher 40 bps Stress CAGR
  - Higher Locked OOS (2025-2026) CAGR
  - MaxDD no worse than BASE_V1A by > 2.0%
  - Ex-Top5 Net PF >= 1.80
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


BENCHMARK = "NIFTYBEES"
GSEC_ETF = "LTGILTBEES"
LIQUID_DAILY_RET = (1.065 ** (1.0 / 252.0)) - 1.0

VOL_FLOOR = 0.10
TARGET_PORT_VOL = 0.18
MIN_EQ_EXPOSURE = 0.25
MAX_EQ_EXPOSURE = 1.00
MIN_MED_VAL_INR = 5e7  # Rs 5 Cr 20D median daily value


def repair_close_series(c_ser: pd.Series) -> pd.Series:
    c = c_ser.astype("float64").copy()
    roll_med = c.rolling(11, center=True, min_periods=3).median()
    ratio = c / roll_med
    glitch_mask = (ratio > 2.2) | (ratio < 0.45)
    if glitch_mask.any():
        for idx in np.where(glitch_mask.values)[0]:
            med_val = float(roll_med.iloc[idx])
            if np.isfinite(med_val) and med_val > 0:
                c.iloc[idx] = med_val

    vals = c.values
    for i in range(1, len(vals)):
        prev_c, cur_c = vals[i - 1], vals[i]
        if not (np.isfinite(prev_c) and np.isfinite(cur_c) and prev_c > 0 and cur_c > 0):
            continue
        r = (cur_c / prev_c) - 1.0
        if r > 1.50 or r < -0.55:
            fwd = vals[i : min(len(vals), i + 4)]
            if np.nanmedian(fwd) > 0 and abs((np.nanmedian(fwd) / cur_c) - 1.0) < 0.25:
                vals[:i] *= cur_c / prev_c
    return pd.Series(vals, index=c.index)


def load_symbols(symbols_csv: str) -> List[str]:
    if not os.path.isfile(symbols_csv):
        raise FileNotFoundError(f"{symbols_csv} not found.")
    sdf = pd.read_csv(symbols_csv)
    sym_col = next((c for c in sdf.columns if "symbol" in c.lower()), sdf.columns[0])
    return sorted({str(s).strip().upper() for s in sdf[sym_col].dropna().unique() if str(s).strip()})


def fetch_universe(
    symbols: List[str],
    start: str,
    end: str,
    chunk_size: int = 100,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    all_syms = sorted(set(symbols) | {BENCHMARK, GSEC_ETF})
    closes: Dict[str, pd.Series] = {}
    tvals: Dict[str, pd.Series] = {}

    for i in range(0, len(all_syms), chunk_size):
        batch = all_syms[i : i + chunk_size]
        tickers = [f"{s}.NS" for s in batch]
        raw = yf.download(
            tickers,
            start=start,
            end=end,
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if raw is None or raw.empty:
            continue
        for sym, tkr in zip(batch, tickers):
            try:
                if isinstance(raw.columns, pd.MultiIndex) and tkr in raw.columns.get_level_values(0):
                    sub = raw[tkr]
                elif len(batch) == 1:
                    sub = raw
                else:
                    continue
                if "Close" not in sub or "Volume" not in sub:
                    continue
                c = pd.to_numeric(sub["Close"], errors="coerce").dropna()
                if len(c) < 260:
                    continue
                c_clean = repair_close_series(c)
                ret = c_clean.pct_change()
                if (ret > 1.50).any() or (ret < -0.60).any():
                    continue
                v = pd.to_numeric(sub["Volume"], errors="coerce").reindex(c_clean.index).fillna(0.0)
                closes[sym] = c_clean
                tvals[sym] = c_clean * v
            except Exception:
                continue

    close_df = pd.DataFrame(closes).sort_index().ffill()
    close_df.index = pd.to_datetime(close_df.index).tz_localize(None)
    val_df = pd.DataFrame(tvals).reindex(close_df.index).fillna(0.0)
    if BENCHMARK not in close_df.columns:
        raise RuntimeError("NIFTYBEES missing.")
    return close_df, val_df


def get_rebalance_indices(dates: pd.DatetimeIndex, start_idx: int, cadence: str) -> set:
    rebal = set()
    if cadence == "monthly":
        for i in range(start_idx, len(dates) - 1):
            if dates[i].month != dates[i + 1].month:
                rebal.add(i)
    elif cadence == "biweekly":
        for i in range(start_idx, len(dates) - 1, 10):
            rebal.add(i)
    rebal.add(start_idx)
    return rebal


def simulate_variant(
    close_df: pd.DataFrame,
    val_df: pd.DataFrame,
    rets_df: pd.DataFrame,
    top_n: int,
    hold_buf: int,
    cadence: str,
    use_gsec: bool,
    rt_bps: float,
) -> Tuple[pd.Series, List[float], float]:
    side_cost = (rt_bps / 2.0) / 10000.0
    dates = close_df.index
    tradable = [c for c in close_df.columns if c not in (BENCHMARK, GSEC_ETF)]
    has_gsec = GSEC_ETF in close_df.columns

    # Precompute rolling stats cleanly (strictly causal)
    sma200 = close_df.rolling(200).mean()
    gsec_sma100 = close_df[GSEC_ETF].rolling(100).mean() if has_gsec else None
    med_val20 = val_df[tradable].rolling(20).median()
    ann_vol126 = rets_df[tradable].rolling(126).std() * math.sqrt(252.0)

    c_lag5 = close_df[tradable].shift(5)
    ret_6m = (c_lag5 / close_df[tradable].shift(131)) - 1.0
    ret_12m = (c_lag5 / close_df[tradable].shift(257)) - 1.0
    blend_ret = 0.5 * ret_6m + 0.5 * ret_12m

    start_idx = 260
    rebal_set = get_rebalance_indices(dates, start_idx, cadence)

    equity = 1.0
    eq_curve = {}
    weights: Dict[str, float] = {}  # equity & GSEC weights; remainder is LIQUIDBEES
    open_entry_px: Dict[str, float] = {}
    closed_trade_rets: List[float] = []
    total_turnover = 0.0

    for i in range(start_idx, len(dates) - 1):
        dt_now = dates[i]
        dt_next = dates[i + 1]

        # Rebalance decision at Close of day i (zero lookahead)
        if i in rebal_set:
            bench_ok = bool(close_df.loc[dt_now, BENCHMARK] > sma200.loc[dt_now, BENCHMARK])
            new_weights: Dict[str, float] = {}

            if bench_ok:
                c_now = close_df.loc[dt_now, tradable]
                s_now = sma200.loc[dt_now, tradable]
                b_now = blend_ret.loc[dt_now]
                v_now = ann_vol126.loc[dt_now]
                mv_now = med_val20.loc[dt_now]

                valid = (c_now > s_now) & (b_now > 0.0) & (v_now > 0.05) & (mv_now >= MIN_MED_VAL_INR) & c_now.notna()
                scores = (b_now[valid] / v_now[valid]).dropna().sort_values(ascending=False)
                ranked = list(scores.index)

                if ranked:
                    cur_eq = [s for s in weights.keys() if s != GSEC_ETF]
                    kept = [s for s in cur_eq if s in ranked[:hold_buf]]
                    selected = list(kept[:top_n])
                    for s in ranked:
                        if len(selected) >= top_n:
                            break
                        if s not in selected:
                            selected.append(s)

                    inv_v = 1.0 / v_now.loc[selected].clip(lower=VOL_FLOOR)
                    raw_w = inv_v / inv_v.sum()

                    # 63-day trailing realized portfolio volatility
                    sub_r = rets_df.iloc[i - 62 : i + 1][selected].dropna()
                    if len(sub_r) >= 20:
                        cov_ann = sub_r.cov().values * 252.0
                        w_vec = raw_w.values
                        port_vol = math.sqrt(max(float(w_vec @ cov_ann @ w_vec), 1e-8))
                    else:
                        port_vol = TARGET_PORT_VOL

                    eq_exp = float(np.clip(TARGET_PORT_VOL / port_vol, MIN_EQ_EXPOSURE, MAX_EQ_EXPOSURE))
                    for s in selected:
                        new_weights[s] = float(raw_w.loc[s]) * eq_exp

            # Defensive sleeve: LTGILTBEES if trending above SMA100, else LIQUIDBEES
            def_w = max(0.0, 1.0 - sum(new_weights.values()))
            if use_gsec and has_gsec and def_w > 0.01:
                g_c = close_df.loc[dt_now, GSEC_ETF]
                g_s = gsec_sma100.loc[dt_now]
                if np.isfinite(g_c) and np.isfinite(g_s) and g_c > g_s:
                    new_weights[GSEC_ETF] = def_w

            # Track round-trip equity/GSEC trades for Net PF
            for sym in list(open_entry_px.keys()):
                if sym not in new_weights:
                    px_out = float(close_df.loc[dt_now, sym])
                    net_r = (px_out * (1.0 - side_cost)) / (open_entry_px.pop(sym) * (1.0 + side_cost)) - 1.0
                    closed_trade_rets.append(net_r)
            for sym in new_weights:
                if sym not in open_entry_px:
                    open_entry_px[sym] = float(close_df.loc[dt_now, sym])

            # Apply turnover friction on traded equity + GSEC weights
            all_k = set(weights.keys()) | set(new_weights.keys())
            traded_w = sum(abs(new_weights.get(k, 0.0) - weights.get(k, 0.0)) for k in all_k)
            total_turnover += traded_w / 2.0
            equity *= (1.0 - traded_w * side_cost)
            weights = new_weights

        # Apply Day i -> i+1 return
        port_ret = 0.0
        invested = 0.0
        for sym, w in weights.items():
            r = float(rets_df.loc[dt_next, sym])
            if np.isfinite(r):
                port_ret += w * r
            invested += w
        idle = max(0.0, 1.0 - invested)
        port_ret += idle * LIQUID_DAILY_RET

        equity *= (1.0 + port_ret)
        eq_curve[dt_next] = equity

    # Close remaining open positions at final bar for PF accounting
    last_dt = dates[-1]
    for sym, ep in open_entry_px.items():
        px_out = float(close_df.loc[last_dt, sym])
        net_r = (px_out * (1.0 - side_cost)) / (ep * (1.0 + side_cost)) - 1.0
        closed_trade_rets.append(net_r)

    eq_s = pd.Series(eq_curve).sort_index()
    years = max((eq_s.index[-1] - eq_s.index[0]).days / 365.25, 1e-6)
    ann_turn = total_turnover / years
    return eq_s, closed_trade_rets, ann_turn


def calc_metrics(eq: pd.Series, trade_rets: List[float], ann_turn: float, label: str) -> dict:
    rets = eq.pct_change().dropna()
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-6)
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0
    max_dd = float(((eq / eq.cummax()) - 1.0).min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan
    sharpe = (rets.mean() / rets.std()) * math.sqrt(252.0) if rets.std() > 0 else np.nan

    arr = np.array(trade_rets, dtype=float)
    gl = abs(arr[arr < 0].sum())
    net_pf = arr[arr > 0].sum() / gl if gl > 0 else np.nan
    if len(arr) > 5:
        ex5 = np.sort(arr)[:-5]
        ex5_l = abs(ex5[ex5 < 0].sum())
        ex5_pf = ex5[ex5 > 0].sum() / ex5_l if ex5_l > 0 else np.nan
    else:
        ex5_pf = np.nan

    return {
        "Variant": label,
        "CAGR%": round(cagr * 100, 2),
        "MaxDD%": round(max_dd * 100, 2),
        "Calmar": round(calmar, 2),
        "Sharpe": round(sharpe, 2),
        "NetPF": round(net_pf, 2),
        "ExTop5_PF": round(ex5_pf, 2),
        "Turn/Yr": round(ann_turn, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="V1A_VOL_TARGET Upgrade Ablation Backtest")
    ap.add_argument("--symbols-csv", type=str, default="ind_nifty500list.csv")
    ap.add_argument("--start", type=str, default="2017-01-01")
    ap.add_argument("--end", type=str, default="2026-12-23")
    ap.add_argument("--oos-start", type=str, default="2025-01-01")
    args = ap.parse_args()

    symbols = load_symbols(args.symbols_csv)
    print(f"Downloading {len(symbols)} NIFTY 500 symbols + NIFTYBEES + LTGILTBEES...")
    close_df, val_df = fetch_universe(symbols, args.start, args.end)
    rets_df = close_df.pct_change().fillna(0.0)
    print(f"Loaded {len(close_df.columns)} series ({close_df.index[0].date()} to {close_df.index[-1].date()}).")
    print(f"LTGILTBEES available: {GSEC_ETF in close_df.columns}")

    specs = [
        ("BASE_V1A",       10, 20, "monthly",  False),
        ("TOP8_MONTHLY",    8, 16, "monthly",  False),
        ("TOP6_MONTHLY",    6, 12, "monthly",  False),
        ("TOP10_BIWEEKLY", 10, 20, "biweekly", False),
        ("TOP8_BIWEEKLY",   8, 16, "biweekly", False),
        ("GSEC_DEFENSE",   10, 20, "monthly",  True),
    ]

    summary_rows = []
    for name, top_n, hold_buf, cadence, use_gsec in specs:
        eq20, tr20, turn = simulate_variant(close_df, val_df, rets_df, top_n, hold_buf, cadence, use_gsec, 20.0)
        eq40, _, _ = simulate_variant(close_df, val_df, rets_df, top_n, hold_buf, cadence, use_gsec, 40.0)

        m_full = calc_metrics(eq20, tr20, turn, name)
        y40 = max((eq40.index[-1] - eq40.index[0]).days / 365.25, 1e-6)
        cagr40 = ((eq40.iloc[-1] / eq40.iloc[0]) ** (1.0 / y40) - 1.0) * 100.0

        eq_oos = eq20.loc[args.oos_start:]
        y_oos = max((eq_oos.index[-1] - eq_oos.index[0]).days / 365.25, 1e-6)
        oos_cagr = ((eq_oos.iloc[-1] / eq_oos.iloc[0]) ** (1.0 / y_oos) - 1.0) * 100.0
        oos_dd = float(((eq_oos / eq_oos.cummax()) - 1.0).min()) * 100.0

        m_full["40bps_CAGR%"] = round(cagr40, 2)
        m_full["OOS_CAGR%"] = round(oos_cagr, 2)
        m_full["OOS_DD%"] = round(oos_dd, 2)
        summary_rows.append(m_full)

    res = pd.DataFrame(summary_rows)
    base = res.iloc[0]

    verdicts = []
    for _, row in res.iterrows():
        if row["Variant"] == "BASE_V1A":
            verdicts.append("BASELINE")
        else:
            ok = (
                row["Calmar"] > base["Calmar"]
                and row["40bps_CAGR%"] > base["40bps_CAGR%"]
                and row["OOS_CAGR%"] > base["OOS_CAGR%"]
                and row["MaxDD%"] >= (base["MaxDD%"] - 2.0)
                and row["ExTop5_PF"] >= 1.80
            )
            verdicts.append("PROMOTE" if ok else "REJECT")
    res["Verdict"] = verdicts

    print("\n=== V1A_VOL_TARGET UPGRADE ABLATION (20bps BASE | 40bps STRESS | 2025-26 OOS) ===")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
