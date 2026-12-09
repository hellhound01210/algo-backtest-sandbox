import argparse
import json
import os
import warnings
from collections import Counter
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from backtest_orvwb_paper_parity import (
    CACHE_DIR,
    CAPITAL_PER_TRADE,
    ENTRY_END_BAR_HHMM,
    EOD_EXIT_BAR_HHMM,
    INSTITUTIONAL_UNIVERSE,
    IST,
    LIVE_START_CAPITAL_1X,
    MAX_DAILY_TRADES_CAP,
    MAX_SHARE_PRICE,
    MAX_SPLIT_GAP,
    MAX_WATCHLIST_STOCKS,
    MIN_SHARE_PRICE,
    PSU_GRINDERS,
    SmartAPIRateLimiter,
    _emit_github_output,
    _iter_90d_buckets,
    calc_tracker_stats,
    compute_real_trade_pnl_breakdown,
    get_angel_session,
    load_nse_token_map,
    load_or_fetch_5m,
    pf_of,
)

warnings.filterwarnings("ignore")

# Exact T-RVOL Screener Thresholds (matching orvwb_screener.py)
WARMUP_CAL_DAYS = 45           # ~30 trading sessions for 20d median baseline + 15d TOD entry warmup
BASELINE_SESSIONS = 20
MIN_BASELINE_SESSIONS = 12
MIN_BARS_PER_DAY = 60
MIN_DAILY_TURNOVER_CR = 50.0
MIN_ADR_PCT = 2.0
MIN_MORNING_TURNOVER_CR = 5.0
MIN_TRVOL = 1.50
MIN_DAY_RANGE_PCT = 0.15
MAX_ADR_USED_RATIO = 0.75
MIN_HEALTHY_COVERAGE = 0.90    # Flag symbols missing >10% of eval trading days


def compute_indicators_tod(df: pd.DataFrame) -> pd.DataFrame:
    """Exact copy of updated orvwb_bot.py: ATR(14), EMA(20), VWAP, and causal 15d TOD median volume."""
    df = df.copy()
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()

    hhmm = df.index.strftime("%H:%M")
    tod_vol = df.groupby(hhmm)["Volume"].transform(
        lambda s: s.shift(1).rolling(15, min_periods=5).median()
    )
    fallback_vol = df["Volume"].shift(1).rolling(20, min_periods=5).mean()
    df["AVG_VOL"] = tod_vol.fillna(fallback_vol)

    df["Date"] = df.index.date
    hlc3 = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["PV"] = hlc3 * df["Volume"]
    df["Cum_PV"] = df.groupby("Date")["PV"].cumsum()
    df["Cum_Vol"] = df.groupby("Date")["Volume"].cumsum()
    df["VWAP"] = np.where(df["Cum_Vol"] > 0, df["Cum_PV"] / df["Cum_Vol"], hlc3)
    return df


def simulate_orvwb_v6_tod(
    df: pd.DataFrame, symbol: str, exchange: str = "NSE", fill_mode: str = "bar_close"
) -> list:
    """Exact copy of updated orvwb_bot.py execution with causal TOD median volume."""
    if df.empty:
        return []
    df = compute_indicators_tod(df)
    use_eng_a = not any(psu in symbol.upper() for psu in PSU_GRINDERS)
    engine_name = "Engine A (35/65)" if use_eng_a else "Engine B (2.5R Run)"
    trades = []
    prev_day_close = None

    for trade_date, day_df in df.groupby("Date"):
        day_open = float(day_df["Open"].iloc[0])
        day_last = float(day_df["Close"].iloc[-1])

        if prev_day_close is not None and prev_day_close > 0:
            if abs(day_open / prev_day_close - 1.0) > MAX_SPLIT_GAP:
                prev_day_close = day_last
                continue
        prev_day_close = day_last

        or_bars = day_df.between_time("09:15", "09:25")
        if len(or_bars) < 3:
            continue

        or_high = float(or_bars["High"].max())
        or_low = float(or_bars["Low"].min())
        or_mid = (or_high + or_low) * 0.5
        or_width = or_high - or_low

        active_bars = day_df.between_time("09:30", EOD_EXIT_BAR_HHMM)
        if len(active_bars) < 1:
            continue

        pos = 0
        pending = None
        entry_price = active_stop = tp1_price = tp2_price = init_risk = 0.0
        tp1_hit = False
        entry_time = None
        realized_r = 0.0
        rem_weight = 1.0
        exit_reason = ""
        exit_price = 0.0
        last_close = 0.0
        orders_used = 2

        for ts, row in active_bars.iterrows():
            t_str = ts.strftime("%H:%M")
            c, h, l, o, v = (
                float(row["Close"]), float(row["High"]), float(row["Low"]),
                float(row["Open"]), float(row["Volume"]),
            )
            atr, vwap, ema20, avg_vol = (
                float(row["ATR"]), float(row["VWAP"]), float(row["EMA20"]), float(row["AVG_VOL"]),
            )
            last_close = c

            if np.isnan(atr) or np.isnan(avg_vol) or atr <= 0 or avg_vol <= 0:
                continue

            just_filled_at_open = False
            if pending is not None and pos == 0:
                p_side, p_sig_time, p_atr, p_sig_l, p_sig_h = pending
                pending = None
                if MIN_SHARE_PRICE <= o <= MAX_SHARE_PRICE:
                    pos = p_side
                    entry_time = p_sig_time
                    entry_price = o
                    if pos == 1:
                        raw_sl = min(or_mid - 0.75 * p_atr, p_sig_l - 0.30 * p_atr)
                        active_stop = min(raw_sl, entry_price - 0.75 * p_atr) if use_eng_a else (or_low - 1.0 * p_atr)
                        init_risk = max(entry_price - active_stop, 0.05)
                        tp1_price = entry_price + 1.0 * init_risk
                        tp2_price = entry_price + 2.5 * init_risk
                    else:
                        raw_sl = max(or_mid + 0.75 * p_atr, p_sig_h + 0.30 * p_atr)
                        active_stop = max(raw_sl, entry_price + 0.75 * p_atr) if use_eng_a else (or_high + 1.0 * p_atr)
                        init_risk = max(active_stop - entry_price, 0.05)
                        tp1_price = entry_price - 1.0 * init_risk
                        tp2_price = entry_price - 2.5 * init_risk
                    just_filled_at_open = True

            if pos != 0:
                if pos == 1:
                    if ((not just_filled_at_open) and o <= active_stop) or l <= active_stop:
                        fill_px = o if ((not just_filled_at_open) and o <= active_stop) else active_stop
                        realized_r += rem_weight * ((fill_px - entry_price) / init_risk)
                        exit_price = fill_px
                        exit_reason = "TP1 + BE Shield" if tp1_hit else "Stop Loss"
                        orders_used = 3 if tp1_hit else 2
                        pos = 0
                        break
                    if use_eng_a and not tp1_hit and h >= tp1_price:
                        realized_r += 0.35 * 1.0
                        rem_weight = 0.65
                        active_stop = entry_price + (0.15 * init_risk)
                        tp1_hit = True
                    if h >= tp2_price:
                        realized_r += rem_weight * 2.5
                        exit_price = tp2_price
                        exit_reason = "Full TP2 (+2.5R)"
                        orders_used = 3 if (use_eng_a and tp1_hit) else 2
                        pos = 0
                        break
                elif pos == -1:
                    if ((not just_filled_at_open) and o >= active_stop) or h >= active_stop:
                        fill_px = o if ((not just_filled_at_open) and o >= active_stop) else active_stop
                        realized_r += rem_weight * ((entry_price - fill_px) / init_risk)
                        exit_price = fill_px
                        exit_reason = "TP1 + BE Shield" if tp1_hit else "Stop Loss"
                        orders_used = 3 if tp1_hit else 2
                        pos = 0
                        break
                    if use_eng_a and not tp1_hit and l <= tp1_price:
                        realized_r += 0.35 * 1.0
                        rem_weight = 0.65
                        active_stop = entry_price - (0.15 * init_risk)
                        tp1_hit = True
                    if l <= tp2_price:
                        realized_r += rem_weight * 2.5
                        exit_price = tp2_price
                        exit_reason = "Full TP2 (-2.5R)"
                        orders_used = 3 if (use_eng_a and tp1_hit) else 2
                        pos = 0
                        break

                if t_str >= EOD_EXIT_BAR_HHMM:
                    move = (c - entry_price) if pos == 1 else (entry_price - c)
                    realized_r += rem_weight * (move / init_risk)
                    exit_price = c
                    exit_reason = "TP1 + 15:00 EOD" if tp1_hit else "15:00 EOD Square-Off"
                    orders_used = 3 if tp1_hit else 2
                    pos = 0
                    break

            if pos == 0 and pending is None and entry_time is None and t_str <= ENTRY_END_BAR_HHMM:
                if c < MIN_SHARE_PRICE or c > MAX_SHARE_PRICE:
                    continue

                bar_range = max(h - l, 0.05)
                body_pct = abs(c - o) / bar_range

                if use_eng_a:
                    or_valid = 0 < or_width <= (3.4 * atr)
                    has_vol = v >= (1.10 * avg_vol)
                    strong_body = body_pct >= 0.45
                    bull_top = ((h - c) / bar_range) <= 0.35
                    bear_bot = ((c - l) / bar_range) <= 0.35
                    long_sig = (
                        or_valid and has_vol and strong_body and bull_top
                        and (c > or_high) and (c > vwap) and (c > ema20)
                    )
                    short_sig = (
                        or_valid and has_vol and strong_body and bear_bot
                        and (c < or_low) and (c < vwap) and (c < ema20)
                    )
                else:
                    has_vol = v > (1.20 * avg_vol)
                    long_sig = has_vol and (c > or_high) and (c > vwap)
                    short_sig = has_vol and (c < or_low) and (c < vwap)

                if long_sig or short_sig:
                    sig_side = 1 if long_sig else -1
                    if fill_mode == "next_open":
                        pending = (sig_side, t_str, atr, l, h)
                    else:
                        pos = sig_side
                        entry_time = t_str
                        entry_price = c
                        if pos == 1:
                            raw_sl = min(or_mid - 0.75 * atr, l - 0.30 * atr)
                            active_stop = min(raw_sl, entry_price - 0.75 * atr) if use_eng_a else (or_low - 1.0 * atr)
                            init_risk = max(entry_price - active_stop, 0.05)
                            tp1_price = entry_price + 1.0 * init_risk
                            tp2_price = entry_price + 2.5 * init_risk
                        else:
                            raw_sl = max(or_mid + 0.75 * atr, h + 0.30 * atr)
                            active_stop = max(raw_sl, entry_price + 0.75 * atr) if use_eng_a else (or_high + 1.0 * atr)
                            init_risk = max(active_stop - entry_price, 0.05)
                            tp1_price = entry_price - 1.0 * init_risk
                            tp2_price = entry_price - 2.5 * init_risk

        if entry_time is not None and pos != 0 and exit_reason == "":
            move = (last_close - entry_price) if pos == 1 else (entry_price - last_close)
            realized_r += rem_weight * (move / init_risk)
            exit_price = last_close
            exit_reason = "TP1 + 15:00 EOD" if tp1_hit else "15:00 EOD Square-Off"
            orders_used = 3 if tp1_hit else 2

        if entry_time is not None and exit_reason != "":
            side_str = "LONG" if (tp2_price > entry_price) else "SHORT"
            per_share_gross = realized_r * init_risk
            g1, f1, s1, base_pnl = compute_real_trade_pnl_breakdown(
                entry_price, per_share_gross, side_str, exchange, exit_reason,
                CAPITAL_PER_TRADE, engine=engine_name, orders=orders_used,
            )
            g50, f50, s50, pnl_50k = compute_real_trade_pnl_breakdown(
                entry_price, per_share_gross, side_str, exchange, exit_reason,
                LIVE_START_CAPITAL_1X, engine=engine_name, orders=orders_used,
            )
            trades.append({
                "Date": str(trade_date),
                "Ticker": f"{symbol}.{exchange}",
                "Symbol": symbol,
                "Engine": engine_name,
                "Side": side_str,
                "Entry_Time": entry_time,
                "Entry_Price": round(entry_price, 2),
                "Stop_Loss": round(active_stop, 2),
                "Target_2.5R": round(tp2_price, 2),
                "Exit_Price": round(exit_price, 2),
                "Result_R": round(realized_r, 4),
                "Orders": orders_used,
                "Gross_1L": g1,
                "Fees_1L": f1,
                "Slip_1L": s1,
                "Net_PnL_INR": base_pnl,
                "Gross_50k": g50,
                "Fees_50k": f50,
                "Slip_50k": s50,
                "Net_PnL_50k_1x": pnl_50k,
                "Status": exit_reason,
            })
    return trades


def extract_daily_trvol_features(df_5m: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Causally computes each day's 09:30:00 IST T-RVOL snapshot against the prior 20-session medians.
    Strictly zero lookahead: baseline medians use days t-20..t-1; live snapshot uses 09:15..09:25 bars only.
    """
    if df_5m.empty:
        return pd.DataFrame()

    history = []  # Clean full-session records strictly before day t
    prev_day_close = None
    out_rows = []

    for d, day_df in sorted(df_5m.groupby(df_5m.index.date), key=lambda x: x[0]):
        d_str = str(d)
        day_open = float(day_df["Open"].iloc[0])
        day_close = float(day_df["Close"].iloc[-1])

        gap_pct = abs(day_open / prev_day_close - 1.0) if (prev_day_close is not None and prev_day_close > 0) else 0.0
        if gap_pct > MAX_SPLIT_GAP:
            history.clear()
            prev_day_close = day_close
            continue

        or_bars = day_df.between_time("09:15", "09:25")
        if len(or_bars) == 3 and len(history) >= MIN_BASELINE_SESSIONS and prev_day_close is not None:
            hist_win = history[-BASELINE_SESSIONS:]
            med_turnover_cr = float(np.median([r["Turnover_Cr"] for r in hist_win]))
            med_adr_pct = float(np.median([r["ADR_Pct"] for r in hist_win]))
            med_vol_0930 = float(np.median([r["Vol_0930"] for r in hist_win]))

            if (
                MIN_SHARE_PRICE <= prev_day_close <= MAX_SHARE_PRICE
                and med_turnover_cr >= MIN_DAILY_TURNOVER_CR
                and med_adr_pct >= MIN_ADR_PCT
                and med_vol_0930 > 0
            ):
                or_vol = float(or_bars["Volume"].sum())
                or_high = float(or_bars["High"].max())
                or_low = float(or_bars["Low"].min())
                or_ltp = float(or_bars["Close"].iloc[-1])
                or_hlc3 = (or_bars["High"] + or_bars["Low"] + or_bars["Close"]) / 3.0
                morning_turnover_cr = float((or_hlc3 * or_bars["Volume"]).sum() / 1e7)
                t_rvol = or_vol / med_vol_0930
                day_range_pct = ((or_high - or_low) / day_open) * 100.0 if day_open > 0 else 0.0
                adr_used_ratio = (day_range_pct / med_adr_pct) if med_adr_pct > 0 else 9.99

                passed = (
                    (MIN_SHARE_PRICE <= or_ltp <= MAX_SHARE_PRICE)
                    and (morning_turnover_cr >= MIN_MORNING_TURNOVER_CR)
                    and (t_rvol >= MIN_TRVOL)
                    and (day_range_pct >= MIN_DAY_RANGE_PCT)
                    and (adr_used_ratio <= MAX_ADR_USED_RATIO)
                    and (gap_pct <= MAX_SPLIT_GAP)
                )
                if passed:
                    out_rows.append({
                        "Date": d_str,
                        "Symbol": symbol,
                        "T_RVOL": round(t_rvol, 2),
                        "Morning_Turnover_Cr": round(morning_turnover_cr, 2),
                        "Med_ADR_Pct_20d": round(med_adr_pct, 2),
                        "ADR_Used_Ratio": round(adr_used_ratio, 3),
                    })

        # Update rolling history AFTER evaluating day t
        if len(day_df) >= MIN_BARS_PER_DAY and len(or_bars) == 3 and day_open > 0 and day_close > 0:
            day_high = float(day_df["High"].max())
            day_low = float(day_df["Low"].min())
            day_vol = float(day_df["Volume"].sum())
            if day_vol > 0:
                hlc3 = (day_df["High"] + day_df["Low"] + day_df["Close"]) / 3.0
                history.append({
                    "Turnover_Cr": float((hlc3 * day_df["Volume"]).sum() / 1e7),
                    "ADR_Pct": ((day_high - day_low) / day_open) * 100.0,
                    "Vol_0930": float(or_bars["Volume"].sum()),
                })
        prev_day_close = day_close

    return pd.DataFrame(out_rows)


def count_missing_buckets(sym: str, expected_buckets: list, cache_dir: str) -> int:
    """Counts how many expected 90d buckets failed to populate or stay current on disk."""
    b_dir = os.path.join(cache_dir, "5m_buckets", sym)
    missing = 0
    for bid, _, be, _ in expected_buckets:
        bpath = os.path.join(b_dir, f"b{bid}.pkl")
        mpath = os.path.join(b_dir, f"b{bid}.meta.json")
        be_str = be.strftime("%Y-%m-%d")
        ok = False
        if os.path.exists(bpath) and os.path.exists(mpath):
            try:
                with open(mpath, "r") as f:
                    meta = json.load(f)
                if meta.get("closed") is True or meta.get("to", "") >= be_str:
                    ok = True
            except Exception:
                ok = False
        if not ok:
            missing += 1
    return missing


def run_trvol_portfolio_backtest(
    eval_dates: list,
    pass_df: pd.DataFrame,
    trades_by_sym: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Selects daily Top 10 T-RVOL tickers and ranks Slot #1 strictly by Entry_Time -> T-RVOL Rank."""
    pass_by_date = {d: grp for d, grp in pass_df.groupby("Date")} if not pass_df.empty else {}
    ledger_parts = []
    daily_logs = []

    for d_str in eval_dates:
        day_pass = pass_by_date.get(d_str)
        if day_pass is None or day_pass.empty:
            daily_logs.append({"Date": d_str, "Pass_Count": 0, "Selected": ""})
            continue

        top_df = day_pass.sort_values(
            by=["T_RVOL", "Morning_Turnover_Cr"], ascending=[False, False]
        ).head(MAX_WATCHLIST_STOCKS)
        selected_syms = top_df["Symbol"].tolist()
        rank_map = {f"{sym}.NSE": idx for idx, sym in enumerate(selected_syms)}
        trvol_map = dict(zip(top_df["Symbol"], top_df["T_RVOL"]))

        daily_logs.append({
            "Date": d_str,
            "Pass_Count": len(selected_syms),
            "Selected": ",".join(selected_syms),
        })

        day_trades = []
        for sym in selected_syms:
            tdf = trades_by_sym.get(sym)
            if tdf is None or tdf.empty:
                continue
            sub = tdf[tdf["Date"] == d_str]
            if not sub.empty:
                day_trades.append(sub)

        if not day_trades:
            continue

        t_df = pd.concat(day_trades, ignore_index=True)
        t_df["T_RVOL"] = t_df["Symbol"].map(trvol_map)
        t_df["_Screener_Rank"] = t_df["Ticker"].map(rank_map).fillna(999)
        t_df = t_df.sort_values(by=["Entry_Time", "_Screener_Rank", "Ticker"]).reset_index(drop=True)
        t_df["Slot"] = np.arange(1, len(t_df) + 1)
        t_df["Net_PnL_Max1_50k"] = np.where(t_df["Slot"] <= MAX_DAILY_TRADES_CAP, t_df["Net_PnL_50k_1x"], 0.0).round(2)
        t_df = t_df.drop(columns=["_Screener_Rank"])
        ledger_parts.append(t_df)

    ledger_df = pd.concat(ledger_parts, ignore_index=True) if ledger_parts else pd.DataFrame()
    log_df = pd.DataFrame(daily_logs)
    return ledger_df, log_df


def run_gbm_trvol_canary(seed: int = 42) -> dict:
    """Zero-drift GBM canary verifying T-RVOL selector + TOD ORVWB has zero lookahead."""
    rng = np.random.default_rng(seed)
    bdays = pd.bdate_range("2025-06-01", periods=100)
    times = [f"{(9*60 + 15 + 5*i)//60:02d}:{(9*60 + 15 + 5*i)%60:02d}" for i in range(70)]
    idx = pd.DatetimeIndex([pd.Timestamp(f"{d.strftime('%Y-%m-%d')} {t}") for d in bdays for t in times])

    pass_parts, trades_map = [], {}
    for i in range(15):
        sym = f"NOISE{i:02d}"
        r = rng.normal(0.0, 0.0042, len(idx))
        c = 1000.0 * np.exp(np.cumsum(r))
        o = np.roll(c, 1); o[0] = 1000.0
        h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.002, len(idx))))
        l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.002, len(idx))))
        v = rng.lognormal(12.2, 0.65, len(idx))
        df5 = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=idx)
        pf = extract_daily_trvol_features(df5, sym)
        if not pf.empty:
            pass_parts.append(pf)
        tr = simulate_orvwb_v6_tod(df5, sym, "NSE", fill_mode="bar_close")
        if tr:
            trades_map[sym] = pd.DataFrame(tr)

    eval_dates = [d.strftime("%Y-%m-%d") for d in bdays[30:]]
    pass_df = pd.concat(pass_parts, ignore_index=True) if pass_parts else pd.DataFrame()
    wf_df, _ = run_trvol_portfolio_backtest(eval_dates, pass_df, trades_map)
    slot1 = wf_df[wf_df["Slot"] <= MAX_DAILY_TRADES_CAP] if not wf_df.empty else pd.DataFrame()
    if slot1.empty:
        return {"Trades": 0, "GrPF": 0.0, "NetPF": 0.0}
    return {
        "Trades": len(slot1),
        "GrPF": pf_of(slot1["Gross_50k"]),
        "NetPF": pf_of(slot1["Net_PnL_50k_1x"]),
        "AvgR": round(float(slot1["Result_R"].mean()), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Causal 5m T-RVOL + ORVWB Parity Backtest")
    parser.add_argument("--eval-days", type=int, default=365, help="Evaluation window in calendar days (180 or 365)")
    parser.add_argument("--cache-dir", type=str, default=CACHE_DIR, help="Directory for epoch-bucket 5m cache")
    args = parser.parse_args()

    now_ist = datetime.now(IST)
    end_dt = now_ist - timedelta(days=1) if (now_ist.weekday() < 5 and now_ist.strftime("%H:%M") < "15:35") else now_ist
    eval_start_dt = end_dt - timedelta(days=args.eval_days)
    fetch_start_dt = eval_start_dt - timedelta(days=WARMUP_CAL_DAYS)
    eval_start_str = eval_start_dt.strftime("%Y-%m-%d")
    expected_buckets = _iter_90d_buckets(fetch_start_dt.date(), end_dt.date())

    print(f"=== ORVWB T-RVOL CAUSAL 5m PARITY BACKTEST ({args.eval_days}d EVAL) ===")
    print("Rules: 09:30 IST T-RVOL >= 1.50x | Flow >= ₹5Cr | 20d Med Turnover >= ₹50Cr & ADR >= 2.0% | ADR Used <= 75%")
    print(f"Eval Window: {eval_start_str} to {end_dt.strftime('%Y-%m-%d')} | 5m Warmup From: {fetch_start_dt.strftime('%Y-%m-%d')}\n")

    session_box = [get_angel_session()]
    limiter = SmartAPIRateLimiter(max_per_min=36, min_spacing=1.65)
    try:
        tokens = load_nse_token_map(INSTITUTIONAL_UNIVERSE)
        unmapped_syms = [s for s in INSTITUTIONAL_UNIVERSE if s not in tokens]
        print(f"Mapped {len(tokens)}/{len(INSTITUTIONAL_UNIVERSE)} NSE-EQ tokens.")

        pass_parts = []
        trades_close_by_sym = {}
        trades_nextopen_by_sym = {}
        date_counts = Counter()
        sym_eval_dates = {}
        empty_syms = []
        failed_bucket_syms = {}
        total_expected_buckets = 0
        total_failed_buckets = 0
        loaded_syms = 0

        for idx, sym in enumerate(INSTITUTIONAL_UNIVERSE, 1):
            tok = tokens.get(sym)
            if not tok:
                continue

            total_expected_buckets += len(expected_buckets)
            df_5m = load_or_fetch_5m(session_box, limiter, sym, tok, fetch_start_dt, end_dt, args.cache_dir)
            missed_b = count_missing_buckets(sym, expected_buckets, args.cache_dir)
            if missed_b > 0:
                total_failed_buckets += missed_b
                failed_bucket_syms[sym] = missed_b

            if df_5m.empty:
                empty_syms.append(sym)
                continue
            loaded_syms += 1

            eval_d_set = {d for d in df_5m.index.strftime("%Y-%m-%d").unique() if d >= eval_start_str}
            sym_eval_dates[sym] = eval_d_set
            for d_str in eval_d_set:
                date_counts[d_str] += 1

            pf_sym = extract_daily_trvol_features(df_5m, sym)
            if not pf_sym.empty:
                pass_parts.append(pf_sym)

            tr_c = simulate_orvwb_v6_tod(df_5m, sym, "NSE", fill_mode="bar_close")
            if tr_c:
                trades_close_by_sym[sym] = pd.DataFrame(tr_c)
            tr_o = simulate_orvwb_v6_tod(df_5m, sym, "NSE", fill_mode="next_open")
            if tr_o:
                trades_nextopen_by_sym[sym] = pd.DataFrame(tr_o)

            if idx % 20 == 0 or idx == len(INSTITUTIONAL_UNIVERSE):
                print(
                    f"  5m progress: {idx}/{len(INSTITUTIONAL_UNIVERSE)} "
                    f"(loaded={loaded_syms} | failed_buckets={total_failed_buckets} | api_calls={limiter.total_calls})"
                )

        min_quorum = max(1, int(loaded_syms * 0.50))
        eval_dates = sorted(d for d, cnt in date_counts.items() if cnt >= min_quorum)
        if len(eval_dates) < 20:
            raise RuntimeError(f"Insufficient quorum trading days ({len(eval_dates)}).")
        eval_date_set = set(eval_dates)

        # Data Coverage Audit
        full_cov_syms = 0
        partial_cov = []
        for sym, d_set in sym_eval_dates.items():
            cov_ratio = len(d_set & eval_date_set) / len(eval_dates)
            if cov_ratio >= MIN_HEALTHY_COVERAGE:
                full_cov_syms += 1
            else:
                partial_cov.append((sym, cov_ratio))
        partial_cov.sort(key=lambda x: x[1])

        print("\n================ 0. DATA COVERAGE & CACHE INTEGRITY AUDIT ================")
        bucket_ok_pct = (
            (total_expected_buckets - total_failed_buckets) / total_expected_buckets * 100.0
            if total_expected_buckets > 0
            else 0.0
        )
        print(
            f"Universe: {len(INSTITUTIONAL_UNIVERSE)} | Mapped: {len(tokens)} | Loaded: {loaded_syms} | "
            f"Empty: {len(empty_syms)} | Unmapped: {len(unmapped_syms)}"
        )
        print(
            f"90d Bucket Integrity: {total_expected_buckets - total_failed_buckets}/{total_expected_buckets} "
            f"({bucket_ok_pct:.1f}%) | Failed/Stale Buckets: {total_failed_buckets} across {len(failed_bucket_syms)} stocks"
        )
        print(
            f"Eval-Day Coverage (>=90% of {len(eval_dates)}d): {full_cov_syms}/{loaded_syms} stocks | "
            f"Partial (<90%): {len(partial_cov)} stocks"
        )
        if partial_cov:
            sample_low = ", ".join(f"{s}({r*100:.0f}%)" for s, r in partial_cov[:12])
            print(f"Lowest Coverage Sample: {sample_low}")
        if total_failed_buckets > 0:
            print("⚠️ WARN: One or more 90d buckets failed SmartAPI fetch. Re-run workflow once to top up cache before trusting PF.")

        pass_df = pd.concat(pass_parts, ignore_index=True) if pass_parts else pd.DataFrame()
        wf_df, daily_log = run_trvol_portfolio_backtest(eval_dates, pass_df, trades_close_by_sym)
        wf_no_df, _ = run_trvol_portfolio_backtest(eval_dates, pass_df, trades_nextopen_by_sym)

        wf_slot1 = wf_df[wf_df["Slot"] <= MAX_DAILY_TRADES_CAP].copy() if not wf_df.empty else pd.DataFrame()
        wf_no_slot1 = wf_no_df[wf_no_df["Slot"] <= MAX_DAILY_TRADES_CAP].copy() if not wf_no_df.empty else pd.DataFrame()

        if not wf_df.empty:
            wf_df.to_csv("ORVWB_TRVOL_Parity_Ledger.csv", index=False)
        if not wf_no_df.empty:
            wf_no_df.to_csv("ORVWB_TRVOL_NextOpen_Ledger.csv", index=False)
        if not daily_log.empty:
            daily_log.to_csv("ORVWB_TRVOL_Daily_Watchlists.csv", index=False)

        stand_down_days = int((daily_log["Pass_Count"] == 0).sum()) if not daily_log.empty else 0
        avg_pass = float(daily_log["Pass_Count"].mean()) if not daily_log.empty else 0.0
        print(f"\n================ 1. DAILY T-RVOL SCREENER DIAGNOSTICS ({len(eval_dates)} DAYS) ================")
        print(f"Eval Window: {eval_dates[0]} to {eval_dates[-1]} | Loaded Universe: {loaded_syms} | API Calls: {limiter.total_calls}")
        print(f"Avg Selected Stocks/Day (Cap {MAX_WATCHLIST_STOCKS}): {avg_pass:.2f} | Stand-Down Days (0 PASS): {stand_down_days}/{len(eval_dates)}")

        score_rows = [
            {"Tracker": "T-RVOL: Max 1/d @ ₹50k (Bot Parity)", **calc_tracker_stats(wf_slot1, "Net_PnL_Max1_50k", "Gross_50k", "Fees_50k", "Slip_50k")},
            {"Tracker": "T-RVOL: Max 1/d @ ₹50k (NextOpen)",   **calc_tracker_stats(wf_no_slot1, "Net_PnL_Max1_50k", "Gross_50k", "Fees_50k", "Slip_50k")},
            {"Tracker": "T-RVOL: All Signals @ ₹50k",          **calc_tracker_stats(wf_df, "Net_PnL_50k_1x", "Gross_50k", "Fees_50k", "Slip_50k")},
            {"Tracker": "T-RVOL: All Signals @ ₹1L Flat",      **calc_tracker_stats(wf_df, "Net_PnL_INR", "Gross_1L", "Fees_1L", "Slip_1L")},
        ]
        cols = ["Tracker", "Trades", "WR%", "AvgR", "GrPF", "Gross₹", "Fees₹", "Slip₹", "Net₹", "NetPF", "MaxDD₹"]
        print("\n================ 2. T-RVOL PARITY SCORECARD ================")
        print(pd.DataFrame(score_rows)[cols].to_string(index=False))

        split_date = eval_dates[len(eval_dates) // 2]
        split_rows = []
        for lbl, sub_df, pcol in [
            ("T-RVOL Max1 @ 50k (Parity)", wf_slot1, "Net_PnL_Max1_50k"),
            ("T-RVOL Max1 @ 50k (NextOpen)", wf_no_slot1, "Net_PnL_Max1_50k"),
            ("T-RVOL All @ 50k", wf_df, "Net_PnL_50k_1x"),
        ]:
            if sub_df.empty:
                continue
            p1 = sub_df[sub_df["Date"] < split_date]
            p2 = sub_df[sub_df["Date"] >= split_date]
            ex3 = sub_df.sort_values(pcol, ascending=False).iloc[3:] if len(sub_df) > 3 else pd.DataFrame()
            split_rows.append({
                "Tracker": lbl,
                "H1_N": len(p1), "H1_NetPF": pf_of(p1[pcol]), "H1_Net₹": round(float(p1[pcol].sum()), 0),
                "H2_N": len(p2), "H2_NetPF": pf_of(p2[pcol]), "H2_Net₹": round(float(p2[pcol].sum()), 0),
                "ex3_NetPF": pf_of(ex3[pcol]) if not ex3.empty else 0.0,
                "ex3_Net₹": round(float(ex3[pcol].sum()), 0) if not ex3.empty else 0.0,
            })
        if split_rows:
            print(f"\n================ 3. HALF-SAMPLE STABILITY (SPLIT: {split_date}) & EX-TOP 3 CHECK ================")
            print(pd.DataFrame(split_rows).to_string(index=False))

        if not wf_slot1.empty:
            print("\n================ 4. MONTHLY NET P&L (MAX 1/DAY @ ₹50k PARITY) ================")
            m_df = wf_slot1.copy()
            m_df["Month"] = m_df["Date"].str.slice(0, 7)
            m_rows = []
            for mo, grp in m_df.groupby("Month"):
                m_rows.append({
                    "Month": mo, "Trades": len(grp),
                    "WR%": round((grp["Net_PnL_Max1_50k"] > 0).mean() * 100.0, 1),
                    "Gross₹": round(float(grp["Gross_50k"].sum()), 0),
                    "Cost₹": round(float((grp["Fees_50k"] + grp["Slip_50k"]).sum()), 0),
                    "Net₹": round(float(grp["Net_PnL_Max1_50k"].sum()), 0),
                })
            print(pd.DataFrame(m_rows).to_string(index=False))

        print("\n================ 5. GBM 5m T-RVOL NOISE CANARY (EXPECT NetPF <= 1.05) ================")
        canary = run_gbm_trvol_canary()
        print(pd.DataFrame([{"Strategy": "ORVWB_TRVOL_Canary", **canary}]).to_string(index=False))
    finally:
        _emit_github_output("api_calls", str(limiter.total_calls))


if __name__ == "__main__":
    main()
