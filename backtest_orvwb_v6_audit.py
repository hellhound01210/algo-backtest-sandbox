import time
import json
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import yfinance as yf

# ==============================================================================
# 1. CONFIGURATION (ORVWB v6 FULL-UNIVERSE 5M AUDIT & IMPROVEMENT ABLATION)
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
DAYS_5M = 57                # Safely under yfinance's 60-day 5m cap
RVOL_WINDOW = 10            # 10-day prior baseline -> ~30-35 OOS trading days
MIN_SHARE_PRICE = 100.0
YF_BATCH_SIZE = 45

CAPITAL_50K = 50000.0
SLIPPAGE_PER_SIDE = 0.0005  # 0.05% per side = 0.10% round-trip slippage


# ==============================================================================
# 2. EXACT ANGEL ONE INTRADAY CHARGES & SLIPPAGE (FIXED 3-ORDER ACCOUNTING)
# ==============================================================================
def calculate_angel_one_charges(buy_val: float, sell_val: float, orders: int = 2) -> float:
    turnover = buy_val + sell_val
    if turnover <= 0:
        return 0.0
    if orders == 3:
        b1 = max(5.0, min(20.0, buy_val * 0.001))
        b2 = max(5.0, min(20.0, (sell_val * 0.35) * 0.001))
        b3 = max(5.0, min(20.0, (sell_val * 0.65) * 0.001))
        brokerage = b1 + b2 + b3
    else:
        b1 = max(5.0, min(20.0, buy_val * 0.001))
        b2 = max(5.0, min(20.0, sell_val * 0.001))
        brokerage = b1 + b2

    stt = sell_val * 0.00025
    exch_txn = turnover * 0.0000307
    sebi = turnover * 0.000001
    stamp = buy_val * 0.00003
    gst = 0.18 * (brokerage + exch_txn + sebi)
    return brokerage + stt + exch_txn + sebi + stamp + gst


def compute_net_pnl_50k(entry_price: float, per_share_gross: float, side: str, tp1_hit: bool) -> float:
    qty = int(CAPITAL_50K // entry_price)
    if qty < 1:
        return 0.0
    entry_val = qty * entry_price
    gross_pnl = per_share_gross * qty
    exit_val = (entry_val + gross_pnl) if side == "LONG" else (entry_val - gross_pnl)
    buy_val = entry_val if side == "LONG" else exit_val
    sell_val = exit_val if side == "LONG" else entry_val

    orders = 3 if tp1_hit else 2
    charges = calculate_angel_one_charges(buy_val, sell_val, orders=orders)
    slippage = (buy_val + sell_val) * SLIPPAGE_PER_SIDE
    return round(gross_pnl - charges - slippage, 2)


# ==============================================================================
# 3. DATA LOADERS (NSE F&O UNIVERSE + NIFTY 5M + STOCK 5M & DAILY SMA20)
# ==============================================================================
def load_nse_fno_symbols() -> list:
    urls = [
        "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
        "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
    ]
    scrip_df = None
    for url in urls:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as response:
                    scrip_df = pd.DataFrame(json.loads(response.read().decode()))
                break
            except Exception as e:
                print(f"ScripMaster fetch failed ({url}, try {attempt + 1}): {e}")
                time.sleep(2)
        if scrip_df is not None:
            break
    if scrip_df is None:
        raise RuntimeError("Failed to download OpenAPIScripMaster.json")

    nfo_futs = scrip_df[
        (scrip_df["exch_seg"] == "NFO") & (scrip_df["instrumenttype"] == "FUTSTK")
    ]
    fno_names = sorted(set(nfo_futs["name"].dropna().astype(str).str.strip()))

    nse_eq = scrip_df[
        (scrip_df["exch_seg"] == "NSE") & (scrip_df["symbol"].astype(str).str.endswith("-EQ"))
    ]
    valid_eq = set(nse_eq["symbol"].astype(str))
    symbols = [s for s in fno_names if s != "IDEA" and f"{s}-EQ" in valid_eq]
    print(f"Auto-discovered {len(symbols)} active NSE F&O cash equities (Full A-Z).")
    return symbols


def to_ist_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
    else:
        df.index = df.index.tz_convert("Asia/Kolkata")
    return df


def fetch_nifty_5m() -> pd.DataFrame:
    start_dt = (datetime.now(IST) - timedelta(days=DAYS_5M)).strftime("%Y-%m-%d")
    raw = yf.download("^NSEI", start=start_dt, interval="5m", auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("Failed to fetch Nifty 50 (^NSEI) 5m data.")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = to_ist_index(raw[["Open", "High", "Low", "Close"]].dropna())
    raw["EMA20"] = raw["Close"].ewm(span=20, adjust=False).mean()
    raw["Date_str"] = raw.index.strftime("%Y-%m-%d")
    day_open = raw.groupby("Date_str")["Open"].transform("first")
    raw["Day_Open"] = day_open
    raw["Nifty_Bull"] = (raw["Close"] > raw["EMA20"]) & (raw["Close"] > raw["Day_Open"])
    raw["Nifty_Bear"] = (raw["Close"] < raw["EMA20"]) & (raw["Close"] < raw["Day_Open"])
    return raw


def add_5m_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["AVG_VOL"] = df["Volume"].rolling(20).mean()

    df["Date_str"] = df.index.strftime("%Y-%m-%d")
    hlc3 = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["PV"] = hlc3 * df["Volume"]
    df["Cum_PV"] = df.groupby("Date_str")["PV"].cumsum()
    df["Cum_Vol"] = df.groupby("Date_str")["Volume"].cumsum()
    df["VWAP"] = np.where(df["Cum_Vol"] > 0, df["Cum_PV"] / df["Cum_Vol"], hlc3)
    return df


def fetch_stock_5m_and_daily_trend(symbols: list) -> tuple:
    start_5m = (datetime.now(IST) - timedelta(days=DAYS_5M)).strftime("%Y-%m-%d")
    start_1d = (datetime.now(IST) - timedelta(days=120)).strftime("%Y-%m-%d")

    stock_5m = {}
    rvol_table = {}       # date_str -> list of (symbol, rvol, open_px)
    daily_bull_map = {}   # symbol -> dict(date_str -> bool prior Close > prior SMA20)

    for i in range(0, len(symbols), YF_BATCH_SIZE):
        batch = symbols[i : i + YF_BATCH_SIZE]
        yf_tickers = [f"{s}.NS" for s in batch]

        try:
            raw_5m = yf.download(
                yf_tickers, start=start_5m, interval="5m",
                group_by="ticker", auto_adjust=False, threads=True, progress=False
            )
            raw_1d = yf.download(
                yf_tickers, start=start_1d, interval="1d",
                group_by="ticker", auto_adjust=True, threads=True, progress=False
            )
        except Exception as e:
            print(f"[Warn] Batch {i} failed: {e}")
            continue

        if raw_5m is None or raw_5m.empty:
            continue

        for sym, y_t in zip(batch, yf_tickers):
            try:
                if isinstance(raw_5m.columns, pd.MultiIndex):
                    if y_t not in raw_5m.columns.get_level_values(0):
                        continue
                    sub = raw_5m[y_t].copy()
                else:
                    sub = raw_5m.copy()
                sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(sub) < 400:
                    continue

                sub = to_ist_index(sub)
                sub = add_5m_indicators(sub)
                stock_5m[sym] = sub

                # Precompute strict non-lookahead 09:15-09:25 RVOL per day
                or_slice = sub.between_time("09:15", "09:25")
                or_vol = or_slice.groupby("Date_str")["Volume"].sum()
                or_cnt = or_slice.groupby("Date_str")["Volume"].count()
                or_px = or_slice.groupby("Date_str")["Close"].last()

                avg_prior = or_vol.shift(1).rolling(RVOL_WINDOW, min_periods=5).mean()
                rvol_ser = (or_vol / avg_prior).replace([np.inf, -np.inf], np.nan)

                for d_str, rv in rvol_ser.items():
                    if pd.notna(rv) and or_cnt.get(d_str, 0) >= 3:
                        px = float(or_px.get(d_str, 0.0))
                        rvol_table.setdefault(d_str, []).append((sym, round(float(rv), 2), px))

                # Strictly prior-day Daily Close > SMA20 (shifted by 1 day, zero lookahead)
                if raw_1d is not None and not raw_1d.empty:
                    if isinstance(raw_1d.columns, pd.MultiIndex) and y_t in raw_1d.columns.get_level_values(0):
                        d_sub = raw_1d[y_t][["Close"]].dropna().copy()
                    elif not isinstance(raw_1d.columns, pd.MultiIndex):
                        d_sub = raw_1d[["Close"]].dropna().copy()
                    else:
                        d_sub = pd.DataFrame()
                    if len(d_sub) >= 25:
                        d_sub["SMA20"] = d_sub["Close"].rolling(20).mean()
                        d_sub["Prior_Bull"] = (d_sub["Close"] > d_sub["SMA20"]).shift(1)
                        d_sub.index = pd.to_datetime(d_sub.index).strftime("%Y-%m-%d")
                        daily_bull_map[sym] = d_sub["Prior_Bull"].to_dict()
            except Exception:
                continue

        print(f"  Batch {min(i + YF_BATCH_SIZE, len(symbols))}/{len(symbols)} loaded | Valid 5m: {len(stock_5m)}")
        time.sleep(0.4)

    return stock_5m, rvol_table, daily_bull_map


# ==============================================================================
# 4. PARAMETRIZED ORVWB v6 SIMULATOR
# ==============================================================================
def simulate_stock_day(
    day_df: pd.DataFrame,
    nifty_day: pd.DataFrame,
    symbol: str,
    date_str: str,
    rvol_val: float,
    prior_daily_bull: bool,
    cutoff_time: str = "11:10",
    use_nifty_regime: bool = False,
    long_only: bool = False,
    require_daily_bull: bool = False,
    ema20_runner: bool = False,
) -> dict | None:
    or_bars = day_df.between_time("09:15", "09:25")
    if len(or_bars) < 3:
        return None

    or_high = float(or_bars["High"].max())
    or_low = float(or_bars["Low"].min())
    or_mid = (or_high + or_low) * 0.5
    or_width = or_high - or_low

    active_bars = day_df.between_time("09:30", "15:15")
    if active_bars.empty:
        return None

    pos = 0
    entry_price = active_stop = tp1_price = tp2_price = init_risk = 0.0
    tp1_hit = False
    entry_time = None
    realized_r = 0.0
    rem_weight = 1.0
    exit_reason = ""
    exit_price = 0.0

    for ts, row in active_bars.iterrows():
        t_str = ts.strftime("%H:%M")
        c, h, l, o, v = (
            float(row["Close"]), float(row["High"]), float(row["Low"]),
            float(row["Open"]), float(row["Volume"]),
        )
        atr, vwap, ema20, avg_vol = (
            float(row["ATR"]), float(row["VWAP"]), float(row["EMA20"]), float(row["AVG_VOL"])
        )
        if np.isnan(atr) or np.isnan(avg_vol) or atr <= 0:
            continue

        if pos != 0:
            if pos == 1:
                if l <= active_stop:
                    realized_r += rem_weight * ((active_stop - entry_price) / init_risk)
                    exit_price = active_stop
                    exit_reason = "TP1 + BE Shield" if tp1_hit else "Stop Loss"
                    pos = 0
                    break
                if not tp1_hit and h >= tp1_price:
                    realized_r += 0.35 * 1.0
                    rem_weight = 0.65
                    active_stop = entry_price + (0.15 * init_risk)
                    tp1_hit = True
                if ema20_runner:
                    if tp1_hit and c < ema20:
                        realized_r += rem_weight * ((c - entry_price) / init_risk)
                        exit_price = c
                        exit_reason = "TP1 + EMA20 Trail"
                        pos = 0
                        break
                else:
                    if h >= tp2_price:
                        realized_r += rem_weight * 2.5
                        exit_price = tp2_price
                        exit_reason = "Full TP2 (+2.5R)"
                        pos = 0
                        break
            elif pos == -1:
                if h >= active_stop:
                    realized_r += rem_weight * ((entry_price - active_stop) / init_risk)
                    exit_price = active_stop
                    exit_reason = "TP1 + BE Shield" if tp1_hit else "Stop Loss"
                    pos = 0
                    break
                if not tp1_hit and l <= tp1_price:
                    realized_r += 0.35 * 1.0
                    rem_weight = 0.65
                    active_stop = entry_price - (0.15 * init_risk)
                    tp1_hit = True
                if ema20_runner:
                    if tp1_hit and c > ema20:
                        realized_r += rem_weight * ((entry_price - c) / init_risk)
                        exit_price = c
                        exit_reason = "TP1 + EMA20 Trail"
                        pos = 0
                        break
                else:
                    if l <= tp2_price:
                        realized_r += rem_weight * 2.5
                        exit_price = tp2_price
                        exit_reason = "Full TP2 (-2.5R)"
                        pos = 0
                        break

            if t_str >= "15:10":
                move = (c - entry_price) if pos == 1 else (entry_price - c)
                realized_r += rem_weight * (move / init_risk)
                exit_price = c
                exit_reason = "15:15 EOD Square-Off"
                pos = 0
                break

        if pos == 0 and entry_time is None and t_str <= cutoff_time:
            if c < MIN_SHARE_PRICE:
                continue

            bar_range = max(h - l, 0.05)
            body_pct = abs(c - o) / bar_range
            or_valid = 0 < or_width <= (3.4 * atr)
            has_vol = v >= (1.10 * avg_vol)
            strong_body = body_pct >= 0.45
            bull_top = ((h - c) / bar_range) <= 0.35
            bear_bot = ((c - l) / bar_range) <= 0.35

            n_bull = True
            n_bear = True
            if use_nifty_regime and not nifty_day.empty:
                n_prior = nifty_day.loc[:ts]
                if not n_prior.empty:
                    n_bull = bool(n_prior["Nifty_Bull"].iloc[-1])
                    n_bear = bool(n_prior["Nifty_Bear"].iloc[-1])

            long_sig = (
                or_valid and has_vol and strong_body and bull_top
                and (c > or_high) and (c > vwap) and (c > ema20)
                and n_bull and (prior_daily_bull if require_daily_bull else True)
            )
            short_sig = (
                (not long_only) and or_valid and has_vol and strong_body and bear_bot
                and (c < or_low) and (c < vwap) and (c < ema20)
                and n_bear
            )

            if long_sig:
                pos = 1
                entry_time = t_str
                entry_price = c
                raw_sl = min(or_mid - 0.75 * atr, l - 0.30 * atr)
                active_stop = min(raw_sl, entry_price - 0.75 * atr)
                init_risk = max(entry_price - active_stop, 0.05)
                tp1_price = entry_price + 1.0 * init_risk
                tp2_price = entry_price + 2.5 * init_risk
            elif short_sig:
                pos = -1
                entry_time = t_str
                entry_price = c
                raw_sl = max(or_mid + 0.75 * atr, h + 0.30 * atr)
                active_stop = max(raw_sl, entry_price + 0.75 * atr)
                init_risk = max(active_stop - entry_price, 0.05)
                tp1_price = entry_price - 1.0 * init_risk
                tp2_price = entry_price - 2.5 * init_risk

    if entry_time is None or exit_reason == "":
        return None

    side_str = "LONG" if (tp2_price > entry_price) else "SHORT"
    per_share_gross = realized_r * init_risk
    pnl_50k = compute_net_pnl_50k(entry_price, per_share_gross, side_str, tp1_hit)

    return {
        "Date": date_str,
        "Ticker": symbol,
        "Side": side_str,
        "Entry_Time": entry_time,
        "RVOL_0930": rvol_val,
        "Entry_Price": round(entry_price, 2),
        "Exit_Price": round(exit_price, 2),
        "Result_R": round(realized_r, 2),
        "Net_PnL_50k": pnl_50k,
        "Status": exit_reason,
    }


def run_variant(
    name: str,
    stock_5m: dict,
    rvol_table: dict,
    daily_bull_map: dict,
    nifty_5m: pd.DataFrame,
    eval_dates: list,
    top_n: int = 9,
    min_rvol: float = 1.25,
    **sim_kwargs,
) -> pd.DataFrame:
    rows = []
    for d_str in eval_dates:
        cands = [x for x in rvol_table.get(d_str, []) if x[2] >= MIN_SHARE_PRICE and x[1] >= min_rvol]
        cands.sort(key=lambda x: x[1], reverse=True)
        top_list = cands[:top_n]
        nifty_day = nifty_5m[nifty_5m["Date_str"] == d_str]

        for sym, rv, _ in top_list:
            s_df = stock_5m[sym]
            day_df = s_df[s_df["Date_str"] == d_str]
            if day_df.empty:
                continue
            p_bull = bool(daily_bull_map.get(sym, {}).get(d_str, False))
            res = simulate_stock_day(
                day_df, nifty_day, sym, d_str, rv, p_bull, **sim_kwargs
            )
            if res:
                res["Variant"] = name
                rows.append(res)

    return pd.DataFrame(rows)


# ==============================================================================
# 5. METRICS & DIAGNOSTIC REPORTING
# ==============================================================================
def calc_stats(df: pd.DataFrame, pnl_col: str) -> dict:
    if df.empty:
        return {"Trades": 0, "Days": 0, "WR": 0.0, "PF": 0.0, "Net": 0.0, "MaxDD": 0.0, "AvgR": 0.0}
    n = len(df)
    days = df["Date"].nunique()
    wr = (df[pnl_col] > 0).mean() * 100.0
    gw = df[df[pnl_col] > 0][pnl_col].sum()
    gl = abs(df[df[pnl_col] <= 0][pnl_col].sum())
    pf = (gw / gl) if gl > 0 else 99.0
    net = float(df[pnl_col].sum())
    eq = df.groupby("Date")[pnl_col].sum().cumsum()
    dd = float((eq - eq.cummax()).min())
    avg_r = float(df["Result_R"].mean())
    return {
        "Trades": n, "Days": days, "WR": round(wr, 1), "PF": round(pf, 2),
        "Net": round(net, 2), "MaxDD": round(dd, 2), "AvgR": round(avg_r, 2)
    }


def main():
    nifty_5m = fetch_nifty_5m()
    symbols = load_nse_fno_symbols()
    stock_5m, rvol_table, daily_bull_map = fetch_stock_5m_and_daily_trend(symbols)

    eval_dates = sorted(d for d in rvol_table.keys() if len(rvol_table[d]) >= 50)
    print(f"\nEvaluation Window: {eval_dates[0]} to {eval_dates[-1]} ({len(eval_dates)} trading days, {len(stock_5m)} stocks)")

    variants = [
        ("V0_Base_v6",             dict(top_n=9, min_rvol=1.25, cutoff_time="11:10", use_nifty_regime=False, long_only=False, require_daily_bull=False, ema20_runner=False)),
        ("V1_Nifty_Regime",        dict(top_n=9, min_rvol=1.25, cutoff_time="11:10", use_nifty_regime=True,  long_only=False, require_daily_bull=False, ema20_runner=False)),
        ("V2_Prime_1015",          dict(top_n=9, min_rvol=1.25, cutoff_time="10:15", use_nifty_regime=False, long_only=False, require_daily_bull=False, ema20_runner=False)),
        ("V3_Top5_RVOL175",        dict(top_n=5, min_rvol=1.75, cutoff_time="11:10", use_nifty_regime=False, long_only=False, require_daily_bull=False, ema20_runner=False)),
        ("V4_LongOnly_DailyTrend", dict(top_n=9, min_rvol=1.25, cutoff_time="11:10", use_nifty_regime=False, long_only=True,  require_daily_bull=True,  ema20_runner=False)),
        ("V5_EMA20_Runner",        dict(top_n=9, min_rvol=1.25, cutoff_time="11:10", use_nifty_regime=False, long_only=False, require_daily_bull=False, ema20_runner=True)),
        ("V6_Combo",               dict(top_n=5, min_rvol=1.50, cutoff_time="10:15", use_nifty_regime=True,  long_only=False, require_daily_bull=False, ema20_runner=False)),
    ]

    summary_all = []
    summary_max1 = []
    base_df = pd.DataFrame()

    for name, params in variants:
        tdf = run_variant(name, stock_5m, rvol_table, daily_bull_map, nifty_5m, eval_dates, **params)
        if not tdf.empty:
            tdf.to_csv(f"Audit_ORVWB_{name}.csv", index=False)
            if name == "V0_Base_v6":
                base_df = tdf.copy()

            s_all = calc_stats(tdf, "Net_PnL_50k")
            s_all["Variant"] = name
            summary_all.append(s_all)

            # Max 1/day @ ₹50k 1x (earliest entry, tie-break highest RVOL)
            tdf_sorted = tdf.sort_values(by=["Date", "Entry_Time", "RVOL_0930", "Ticker"], ascending=[True, True, False, True])
            max1_df = tdf_sorted.groupby("Date", as_index=False).first()
            s_m1 = calc_stats(max1_df, "Net_PnL_50k")
            s_m1["Variant"] = name
            summary_max1.append(s_m1)
        else:
            summary_all.append({"Variant": name, "Trades": 0, "Days": 0, "WR": 0.0, "PF": 0.0, "Net": 0.0, "MaxDD": 0.0, "AvgR": 0.0})
            summary_max1.append({"Variant": name, "Trades": 0, "Days": 0, "WR": 0.0, "PF": 0.0, "Net": 0.0, "MaxDD": 0.0, "AvgR": 0.0})

    cols = ["Variant", "Trades", "Days", "WR", "PF", "Net", "MaxDD", "AvgR"]
    print("\n================ ORVWB v6 AUDIT — ALL SIGNALS (@ ₹50k 1x) ================")
    print(pd.DataFrame(summary_all)[cols].to_string(index=False))

    print("\n================ ORVWB v6 AUDIT — MAX 1/DAY (@ ₹50k 1x) ================")
    print(pd.DataFrame(summary_max1)[cols].to_string(index=False))

    if not base_df.empty:
        print("\n================ V0_Base_v6 DIAGNOSTICS (WHERE EDGE LIVES) ================")
        print("\n--- By Side ---")
        print(base_df.groupby("Side").agg(
            Trades=("Net_PnL_50k", "count"),
            WR=("Net_PnL_50k", lambda s: round((s > 0).mean() * 100, 1)),
            Net_50k=("Net_PnL_50k", "sum"),
            Avg_R=("Result_R", "mean"),
        ).round(2).to_string())

        base_df["Window"] = np.where(base_df["Entry_Time"] <= "10:15", "09:30-10:15 (Prime)", "10:20-11:10 (Late)")
        print("\n--- By Entry Time Window ---")
        print(base_df.groupby("Window").agg(
            Trades=("Net_PnL_50k", "count"),
            WR=("Net_PnL_50k", lambda s: round((s > 0).mean() * 100, 1)),
            Net_50k=("Net_PnL_50k", "sum"),
            Avg_R=("Result_R", "mean"),
        ).round(2).to_string())

        base_df["RVOL_Bucket"] = pd.cut(
            base_df["RVOL_0930"], bins=[0, 1.75, 2.5, 4.0, 999],
            labels=["1.25-1.75x", "1.75-2.50x", "2.50-4.00x", "4.00x+"]
        )
        print("\n--- By 09:30 RVOL Bucket ---")
        print(base_df.groupby("RVOL_Bucket", observed=False).agg(
            Trades=("Net_PnL_50k", "count"),
            WR=("Net_PnL_50k", lambda s: round((s > 0).mean() * 100, 1)),
            Net_50k=("Net_PnL_50k", "sum"),
            Avg_R=("Result_R", "mean"),
        ).round(2).to_string())


if __name__ == "__main__":
    main()
