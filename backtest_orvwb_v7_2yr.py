import os
import time
import json
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import pyotp
from SmartApi import SmartConnect

# ==============================================================================
# 1. CONFIGURATION (2-YEAR SMARTAPI 5M STRESS TEST: ORVWB v6 vs v7)
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))

TOTAL_DAYS = 730            # ~2 calendar years (~480-500 NSE trading days)
CHUNK_DAYS = 90             # Safely under SmartAPI's 100-day FIVE_MINUTE limit
SLEEP_SEC = 1.1             # Polite pacing to avoid SmartAPI rate-limit 403/AB1004
RVOL_WINDOW = 20            # 20-day prior baseline (matches live orvwb_bot.py)
TOP_N_BASKET = 6            # Top 6 of 30 stocks daily by 09:30 RVOL (20% cut)
MIN_RVOL_0930 = 1.25
MIN_SHARE_PRICE = 100.0
SPLIT_GAP_GUARD = 0.25      # Skip a stock-day if overnight gap > 25% (split/bonus guard)

CAPITAL_50K = 50000.0
SLIPPAGE_PER_SIDE = 0.0005  # 0.05% per side = 0.10% round-trip slippage

# Diversified 30-stock liquid NSE F&O universe (zero hindsight / sector-balanced)
BASKET_30 = [
    # Financials (8)
    "HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK",
    "KOTAKBANK", "BAJFINANCE", "BAJAJFINSV", "SHRIRAMFIN",
    # IT (4)
    "INFY", "TCS", "HCLTECH", "TECHM",
    # Energy / Metals / Infra (8)
    "RELIANCE", "NTPC", "ONGC", "TATASTEEL",
    "HINDALCO", "JSWSTEEL", "LT", "ADANIENT",
    # Auto (4)
    "M&M", "MARUTI", "BAJAJ-AUTO", "EICHERMOT",
    # Pharma / Consumer / Telecom (6)
    "SUNPHARMA", "CIPLA", "ITC", "BHARTIARTL", "TITAN", "TRENT",
]

NIFTY_TOKEN = "99926000"    # Angel One SmartAPI NSE Nifty 50 Index token


# ==============================================================================
# 2. EXACT ANGEL ONE INTRADAY CHARGES & SLIPPAGE (v7 3-ORDER ACCOUNTING)
# ==============================================================================
def calculate_angel_one_charges(
    buy_val: float, sell_val: float, orders: int = 2, side: str = "LONG"
) -> float:
    turnover = buy_val + sell_val
    if turnover <= 0:
        return 0.0

    if orders == 3:
        entry_val = buy_val if side == "LONG" else sell_val
        exit_val = sell_val if side == "LONG" else buy_val
        b1 = max(5.0, min(20.0, entry_val * 0.001))
        b2 = max(5.0, min(20.0, (exit_val * 0.35) * 0.001))
        b3 = max(5.0, min(20.0, (exit_val * 0.65) * 0.001))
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


def compute_net_pnl_50k(
    entry_price: float, per_share_gross: float, side: str, tp1_hit: bool
) -> float:
    qty = int(CAPITAL_50K // entry_price)
    if qty < 1:
        return 0.0
    entry_val = qty * entry_price
    gross_pnl = per_share_gross * qty
    exit_val = (entry_val + gross_pnl) if side == "LONG" else (entry_val - gross_pnl)
    buy_val = entry_val if side == "LONG" else exit_val
    sell_val = exit_val if side == "LONG" else entry_val

    orders = 3 if tp1_hit else 2
    charges = calculate_angel_one_charges(buy_val, sell_val, orders=orders, side=side)
    slippage = (buy_val + sell_val) * SLIPPAGE_PER_SIDE
    return round(gross_pnl - charges - slippage, 2)


# ==============================================================================
# 3. SMARTAPI AUTH, TOKEN LOOKUP & PAGINATED 2-YEAR 5M FETCHER
# ==============================================================================
def load_token_map() -> dict:
    urls = [
        "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
        "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
    ]
    for url in urls:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as response:
                    scrip_df = pd.DataFrame(json.loads(response.read().decode()))
                nse_eq = scrip_df[
                    (scrip_df["exch_seg"] == "NSE")
                    & (scrip_df["symbol"].astype(str).str.endswith("-EQ"))
                ]
                return dict(zip(nse_eq["symbol"].astype(str), nse_eq["token"].astype(str)))
            except Exception as e:
                print(f"ScripMaster fetch failed ({attempt + 1}): {e}")
                time.sleep(3)
    raise RuntimeError("Failed to download OpenAPIScripMaster.json")


def get_angel_session() -> SmartConnect:
    api_key = (os.environ.get("ANGEL_HIST_API_KEY") or os.environ.get("ANGEL_API_KEY") or "").strip()
    client_code = os.environ["ANGEL_CLIENT_CODE"].strip()
    pin = os.environ["ANGEL_PIN"].strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].strip().replace(" ", "")

    if not api_key:
        raise RuntimeError("Missing ANGEL_HIST_API_KEY / ANGEL_API_KEY secret.")

    for attempt in range(4):
        try:
            smart_api = SmartConnect(api_key=api_key)
            totp = pyotp.TOTP(totp_secret).now()
            data = smart_api.generateSession(client_code, pin, totp)
            if data and data.get("status"):
                print(f"SmartAPI login successful for {client_code}.")
                return smart_api
            print(f"Login attempt {attempt + 1} failed: {data}. Retrying in 5s...")
        except Exception as e:
            print(f"Login exception ({attempt + 1}): {e}")
        time.sleep(5)
    raise RuntimeError("Angel One Login Failed after 4 attempts.")


def fetch_5m_paginated(
    smart_api: SmartConnect,
    exchange: str,
    token: str,
    label: str,
    total_days: int = TOTAL_DAYS,
    chunk_days: int = CHUNK_DAYS,
) -> pd.DataFrame:
    end_dt = datetime.now(IST)
    start_dt = end_dt - timedelta(days=total_days)

    frames = []
    cur_start = start_dt
    chunk_idx = 0

    while cur_start < end_dt:
        cur_end = min(cur_start + timedelta(days=chunk_days), end_dt)
        chunk_idx += 1
        params = {
            "exchange": exchange,
            "symboltoken": str(token),
            "interval": "FIVE_MINUTE",
            "fromdate": cur_start.strftime("%Y-%m-%d 09:15"),
            "todate": cur_end.strftime("%Y-%m-%d 15:30"),
        }

        got_chunk = False
        for attempt in range(4):
            try:
                time.sleep(SLEEP_SEC + attempt * 2.5)
                res = smart_api.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    cdf = pd.DataFrame(
                        res["data"], columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"]
                    )
                    frames.append(cdf)
                    got_chunk = True
                    break
                elif res and res.get("errorCode") in ("AB1004", "AB2001", "AB1021"):
                    time.sleep(5.0 + attempt * 3.0)
                else:
                    time.sleep(2.0)
            except Exception as e:
                print(f"  [Warn] {label} chunk {chunk_idx} try {attempt + 1}: {e}")
                time.sleep(5.0 + attempt * 2.5)

        if not got_chunk:
            print(f"  [Skip] {label} chunk {chunk_idx} ({cur_start.strftime('%Y-%m-%d')}..{cur_end.strftime('%Y-%m-%d')}) empty.")

        cur_start = cur_end + timedelta(days=1)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df.drop_duplicates(subset=["Timestamp"], keep="last")
    df = df.sort_values("Timestamp").set_index("Timestamp")
    return df


# ==============================================================================
# 4. INDICATORS, NIFTY REGIME & RVOL PRECOMPUTATION
# ==============================================================================
def prepare_nifty_5m(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["Date_str"] = df.index.strftime("%Y-%m-%d")
    df["Time_str"] = df.index.strftime("%H:%M")
    df["Day_Open"] = df.groupby("Date_str")["Open"].transform("first")
    df["Nifty_Bull"] = (df["Close"] > df["EMA20"]) & (df["Close"] > df["Day_Open"])
    df["Nifty_Bear"] = (df["Close"] < df["EMA20"]) & (df["Close"] < df["Day_Open"])
    return df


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
    df["Time_str"] = df.index.strftime("%H:%M")
    hlc3 = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["PV"] = hlc3 * df["Volume"]
    df["Cum_PV"] = df.groupby("Date_str")["PV"].cumsum()
    df["Cum_Vol"] = df.groupby("Date_str")["Volume"].cumsum()
    df["VWAP"] = np.where(df["Cum_Vol"] > 0, df["Cum_PV"] / df["Cum_Vol"], hlc3)
    return df


def build_rvol_and_gap_maps(stock_5m: dict) -> tuple:
    """
    Returns:
      rvol_table: date_str -> list of (symbol, rvol, open_px)
      split_days: set of (symbol, date_str) where overnight gap > 25% (corporate action guard)
    """
    rvol_table = {}
    split_days = set()

    for sym, df in stock_5m.items():
        # Detect corporate action / unadjusted split days via overnight gap > 25%
        daily_o = df.groupby("Date_str")["Open"].first()
        daily_c = df.groupby("Date_str")["Close"].last()
        prev_c = daily_c.shift(1)
        gap_pct = (daily_o / prev_c - 1.0).abs()
        for d_str, gp in gap_pct.items():
            if pd.notna(gp) and gp > SPLIT_GAP_GUARD:
                split_days.add((sym, d_str))

        # Strictly non-lookahead 20-day 09:15-09:25 RVOL
        or_slice = df.between_time("09:15", "09:25")
        or_vol = or_slice.groupby("Date_str")["Volume"].sum()
        or_cnt = or_slice.groupby("Date_str")["Volume"].count()
        or_px = or_slice.groupby("Date_str")["Close"].last()

        avg_prior = or_vol.shift(1).rolling(RVOL_WINDOW, min_periods=5).mean()
        rvol_ser = (or_vol / avg_prior).replace([np.inf, -np.inf], np.nan)

        for d_str, rv in rvol_ser.items():
            if (sym, d_str) in split_days:
                continue
            if pd.notna(rv) and or_cnt.get(d_str, 0) >= 3:
                px = float(or_px.get(d_str, 0.0))
                rvol_table.setdefault(d_str, []).append((sym, round(float(rv), 2), px))

    return rvol_table, split_days


# ==============================================================================
# 5. ORVWB v6 vs v7 SIMULATOR
# ==============================================================================
def simulate_stock_day(
    day_df: pd.DataFrame,
    nifty_day: pd.DataFrame,
    symbol: str,
    date_str: str,
    rvol_val: float,
    cutoff_time: str,
    use_nifty_regime: bool,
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
        t_str = row["Time_str"]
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
                exit_reason = "TP1 + 15:15 EOD" if tp1_hit else "15:15 EOD Square-Off"
                pos = 0
                break

        if pos == 0 and entry_time is None and t_str <= cutoff_time:
            if c < MIN_SHARE_PRICE:
                continue

            n_bull = True
            n_bear = True
            if use_nifty_regime and nifty_day is not None and not nifty_day.empty:
                n_prior = nifty_day[nifty_day["Time_str"] <= t_str]
                if not n_prior.empty:
                    n_bull = bool(n_prior["Nifty_Bull"].iloc[-1])
                    n_bear = bool(n_prior["Nifty_Bear"].iloc[-1])

            bar_range = max(h - l, 0.05)
            body_pct = abs(c - o) / bar_range
            or_valid = 0 < or_width <= (3.4 * atr)
            has_vol = v >= (1.10 * avg_vol)
            strong_body = body_pct >= 0.45
            bull_top = ((h - c) / bar_range) <= 0.35
            bear_bot = ((c - l) / bar_range) <= 0.35

            long_sig = (
                or_valid and has_vol and strong_body and bull_top
                and (c > or_high) and (c > vwap) and (c > ema20)
                and n_bull
            )
            short_sig = (
                or_valid and has_vol and strong_body and bear_bot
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
    stock_by_day: dict,
    nifty_by_day: dict,
    rvol_table: dict,
    eval_dates: list,
    cutoff_time: str,
    use_nifty_regime: bool,
) -> pd.DataFrame:
    rows = []
    for d_str in eval_dates:
        cands = [x for x in rvol_table.get(d_str, []) if x[2] >= MIN_SHARE_PRICE and x[1] >= MIN_RVOL_0930]
        cands.sort(key=lambda x: x[1], reverse=True)
        top_list = cands[:TOP_N_BASKET]
        nifty_day = nifty_by_day.get(d_str, pd.DataFrame())

        for sym, rv, _ in top_list:
            day_df = stock_by_day.get(sym, {}).get(d_str)
            if day_df is None or day_df.empty:
                continue
            res = simulate_stock_day(
                day_df, nifty_day, sym, d_str, rv,
                cutoff_time=cutoff_time,
                use_nifty_regime=use_nifty_regime,
            )
            if res:
                res["Variant"] = name
                rows.append(res)
    return pd.DataFrame(rows)


# ==============================================================================
# 6. METRICS, IS/OOS SPLIT & OUTLIER REMOVAL AUDIT
# ==============================================================================
def calc_stats(df: pd.DataFrame, pnl_col: str = "Net_PnL_50k") -> dict:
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


def pick_max1(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    s = df.sort_values(by=["Date", "Entry_Time", "RVOL_0930", "Ticker"], ascending=[True, True, False, True])
    return s.groupby("Date", as_index=False).first()


def main():
    print("=== 2-Year SmartAPI 5m Stress Test: ORVWB v6 vs v7 (30 Liquid F&O + Nifty 50) ===")
    eq_token_map = load_token_map()
    smart_api = get_angel_session()

    print("\nFetching Nifty 50 (token 99926000) 2-year 5m history...")
    nifty_raw = fetch_5m_paginated(smart_api, "NSE", NIFTY_TOKEN, "NIFTY50")
    if nifty_raw.empty:
        raise RuntimeError("Failed to fetch Nifty 50 5m history from SmartAPI.")
    nifty_5m = prepare_nifty_5m(nifty_raw)
    nifty_by_day = {d: g for d, g in nifty_5m.groupby("Date_str")}
    print(f"Nifty 50 loaded: {len(nifty_5m)} bars across {len(nifty_by_day)} trading days.")

    stock_5m = {}
    stock_by_day = {}
    for idx, sym in enumerate(BASKET_30, start=1):
        tok = eq_token_map.get(f"{sym}-EQ")
        if not tok:
            print(f"  [{idx:02d}/{len(BASKET_30)}] {sym}-EQ token not found; skipping.")
            continue
        raw = fetch_5m_paginated(smart_api, "NSE", tok, sym)
        if raw.empty or len(raw) < 1000:
            print(f"  [{idx:02d}/{len(BASKET_30)}] {sym}: insufficient bars ({len(raw)}); skipping.")
            continue
        ind_df = add_5m_indicators(raw)
        stock_5m[sym] = ind_df
        stock_by_day[sym] = {d: g for d, g in ind_df.groupby("Date_str")}
        print(f"  [{idx:02d}/{len(BASKET_30)}] {sym}: {len(ind_df)} bars ({len(stock_by_day[sym])} days)")

    rvol_table, split_days = build_rvol_and_gap_maps(stock_5m)
    eval_dates = sorted(d for d in rvol_table.keys() if len(rvol_table[d]) >= 15)
    if len(eval_dates) < 40:
        raise RuntimeError(f"Too few valid evaluation days ({len(eval_dates)}).")

    mid_idx = len(eval_dates) // 2
    split_date = eval_dates[mid_idx]
    print(f"\nLoaded {len(stock_5m)}/{len(BASKET_30)} stocks | Split-guard skips: {len(split_days)} stock-days")
    print(f"Evaluation Window: {eval_dates[0]} to {eval_dates[-1]} ({len(eval_dates)} trading days)")
    print(f"IS (Year 1): {eval_dates[0]}..{eval_dates[mid_idx - 1]} | OOS (Year 2): {split_date}..{eval_dates[-1]}")

    variants = [
        ("v6_Base_1110",      dict(cutoff_time="11:10", use_nifty_regime=False)),
        ("v6_NiftyRegime",    dict(cutoff_time="11:10", use_nifty_regime=True)),
        ("v6_Prime_1015",     dict(cutoff_time="10:15", use_nifty_regime=False)),
        ("v7_Full_1015Nifty", dict(cutoff_time="10:15", use_nifty_regime=True)),
    ]

    all_rows, m1_rows, is_oos_rows, outlier_rows = [], [], [], []
    trade_dfs = {}

    for name, params in variants:
        tdf = run_variant(name, stock_by_day, nifty_by_day, rvol_table, eval_dates, **params)
        trade_dfs[name] = tdf
        if not tdf.empty:
            tdf.to_csv(f"Audit_2Yr_ORVWB_{name}.csv", index=False)

        s_all = calc_stats(tdf)
        s_all["Variant"] = name
        all_rows.append(s_all)

        m1 = pick_max1(tdf)
        s_m1 = calc_stats(m1)
        s_m1["Variant"] = name
        m1_rows.append(s_m1)

        m1_is = calc_stats(m1[m1["Date"] < split_date]) if not m1.empty else calc_stats(pd.DataFrame())
        m1_oos = calc_stats(m1[m1["Date"] >= split_date]) if not m1.empty else calc_stats(pd.DataFrame())
        all_is = calc_stats(tdf[tdf["Date"] < split_date]) if not tdf.empty else calc_stats(pd.DataFrame())
        all_oos = calc_stats(tdf[tdf["Date"] >= split_date]) if not tdf.empty else calc_stats(pd.DataFrame())

        is_oos_rows.append({
            "Variant": name,
            "All_IS_PF": all_is["PF"], "All_IS_Net": all_is["Net"],
            "All_OOS_PF": all_oos["PF"], "All_OOS_Net": all_oos["Net"],
            "M1_IS_PF": m1_is["PF"], "M1_IS_Net": m1_is["Net"],
            "M1_OOS_PF": m1_oos["PF"], "M1_OOS_Net": m1_oos["Net"],
        })

        if len(tdf) > 3:
            no_top3_all = tdf.sort_values("Net_PnL_50k", ascending=False).iloc[3:]
            no_top3_m1 = m1.sort_values("Net_PnL_50k", ascending=False).iloc[3:] if len(m1) > 3 else pd.DataFrame()
            st_a = calc_stats(no_top3_all)
            st_m = calc_stats(no_top3_m1)
            outlier_rows.append({
                "Variant": name,
                "All_exTop3_PF": st_a["PF"], "All_exTop3_Net": st_a["Net"],
                "M1_exTop3_PF": st_m["PF"], "M1_exTop3_Net": st_m["Net"],
            })

    cols = ["Variant", "Trades", "Days", "WR", "PF", "Net", "MaxDD", "AvgR"]
    print("\n================ 2-YEAR AUDIT: ALL SIGNALS (@ ₹50k 1x) ================")
    print(pd.DataFrame(all_rows)[cols].to_string(index=False))

    print("\n================ 2-YEAR AUDIT: MAX 1/DAY (@ ₹50k 1x) ================")
    print(pd.DataFrame(m1_rows)[cols].to_string(index=False))

    print("\n================ YEAR 1 (IS) vs YEAR 2 (OOS) STABILITY ================")
    print(pd.DataFrame(is_oos_rows).to_string(index=False))

    print("\n================ OUTLIER CHECK (TOP 3 WINNERS REMOVED) ================")
    print(pd.DataFrame(outlier_rows).to_string(index=False))

    v6_df = trade_dfs.get("v6_Base_1110", pd.DataFrame())
    v7_df = trade_dfs.get("v7_Full_1015Nifty", pd.DataFrame())

    if not v6_df.empty:
        v6_df = v6_df.copy()
        v6_df["Window"] = np.where(v6_df["Entry_Time"] <= "10:15", "09:30-10:15 (Prime)", "10:20-11:10 (Late)")
        print("\n================ v6_Base_1110: PRIME vs LATE (2-YEAR PROOF) ================")
        print(v6_df.groupby("Window").agg(
            Trades=("Net_PnL_50k", "count"),
            WR=("Net_PnL_50k", lambda s: round((s > 0).mean() * 100, 1)),
            Net_50k=("Net_PnL_50k", "sum"),
            Avg_R=("Result_R", "mean"),
        ).round(2).to_string())

        print("\n================ v6_Base_1110 vs v7_Full BY SIDE ================")
        print("--- v6_Base_1110 ---")
        print(v6_df.groupby("Side").agg(
            Trades=("Net_PnL_50k", "count"),
            WR=("Net_PnL_50k", lambda s: round((s > 0).mean() * 100, 1)),
            Net_50k=("Net_PnL_50k", "sum"),
            Avg_R=("Result_R", "mean"),
        ).round(2).to_string())

    if not v7_df.empty:
        print("--- v7_Full_1015Nifty ---")
        print(v7_df.groupby("Side").agg(
            Trades=("Net_PnL_50k", "count"),
            WR=("Net_PnL_50k", lambda s: round((s > 0).mean() * 100, 1)),
            Net_50k=("Net_PnL_50k", "sum"),
            Avg_R=("Result_R", "mean"),
        ).round(2).to_string())


if __name__ == "__main__":
    main()
