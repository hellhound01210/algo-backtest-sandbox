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
# 1. CONFIGURATION & UNIVERSES (1-TO-1 PARITY WITH orvwb_bot.py)
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "365"))
UNIVERSE_MODE = os.getenv("UNIVERSE_MODE", "all")  # all | watchlist_only | oos_only
CHUNK_DAYS = 90  # Safely under Angel One's 100-day FIVE_MINUTE cap

MIN_SHARE_PRICE = 100.0
CAPITAL_PER_TRADE = 100000.0
LIVE_START_CAPITAL_1X = 50000.0
MAX_DAILY_TRADES_CAP = 1
SLIPPAGE_PER_SIDE = 0.0005  # 0.05% per side = 0.10% round-trip slippage

# Group A: Your Current 9 Active Watchlist Leaders (exact exchange & rank order)
GROUP_A_WATCHLIST = [
    {"symbol": "POLICYBZR", "exchange": "NSE", "token": None},
    {"symbol": "MCX", "exchange": "NSE", "token": None},
    {"symbol": "JINDALSTEL", "exchange": "NSE", "token": None},
    {"symbol": "VEDL", "exchange": "BSE", "token": None},
    {"symbol": "LAURUSLABS", "exchange": "NSE", "token": None},
    {"symbol": "SHRIRAMFIN", "exchange": "NSE", "token": None},
    {"symbol": "HDFCAMC", "exchange": "BSE", "token": None},
    {"symbol": "CDSL", "exchange": "NSE", "token": None},
    {"symbol": "BAJFINANCE", "exchange": "NSE", "token": None},
]

# Group B: 6 Out-of-Sample Stress-Test Stocks (zero selection bias; SBIN tests Engine B)
GROUP_B_OOS = [
    {"symbol": "TRENT", "exchange": "NSE", "token": None},
    {"symbol": "BEL", "exchange": "NSE", "token": None},
    {"symbol": "HAL", "exchange": "NSE", "token": None},
    {"symbol": "SBIN", "exchange": "NSE", "token": None},
    {"symbol": "ICICIBANK", "exchange": "NSE", "token": None},
    {"symbol": "RELIANCE", "exchange": "NSE", "token": None},
]

PSU_GRINDERS = ["SBIN", "BANKBARODA", "PNB", "CANBK", "NTPC", "POWERGRID", "COALINDIA"]

CONVICTION_CAP_MAP = {0: 70000.0, 1: 85000.0, 2: 115000.0, 3: 135000.0}
CONVICTION_LABEL_MAP = {
    0: "Tier C (0.70x)",
    1: "Tier B (0.85x)",
    2: "Tier A (1.15x)",
    3: "Tier A+ (1.35x)",
}
TIER_PRIORITY_MAP = {
    "Tier A+ (1.35x)": 1,
    "Tier A (1.15x)": 2,
    "Tier B (0.85x)": 3,
    "Tier C (0.70x)": 4,
}


# ==============================================================================
# 2. SMARTAPI AUTH, SCRIP MASTER & 365-DAY PAGINATED FETCHER
# ==============================================================================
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
            print(f"Login exception on attempt {attempt + 1}: {e}")
        time.sleep(5)
    raise RuntimeError("Angel One Login Failed after 4 attempts.")


def load_token_map() -> pd.DataFrame:
    urls = [
        "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
        "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
    ]
    for url in urls:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as response:
                    return pd.DataFrame(json.loads(response.read().decode()))
            except Exception as e:
                print(f"ScripMaster fetch failed ({url}, try {attempt + 1}): {e}")
                time.sleep(3)
    raise RuntimeError("Failed to download OpenAPIScripMaster.json")


def resolve_token(scrip_df: pd.DataFrame, item: dict) -> str:
    if item.get("token"):
        return str(item["token"])
    sym = item["symbol"]
    exch = item["exchange"]
    if exch == "NSE":
        sub = scrip_df[(scrip_df["exch_seg"] == "NSE") & (scrip_df["symbol"] == f"{sym}-EQ")]
    else:
        sub = scrip_df[
            (scrip_df["exch_seg"] == "BSE")
            & ((scrip_df["name"] == sym) | (scrip_df["symbol"] == sym))
        ]
    return "" if sub.empty else str(sub.iloc[0]["token"])


def fetch_5m_candles_paginated(
    smart_api: SmartConnect, exchange: str, token: str, ticker_label: str, days_back: int = LOOKBACK_DAYS
) -> pd.DataFrame:
    now_ist = datetime.now(IST)
    frames = []

    # Build consecutive 90-day chunks from oldest -> newest
    chunks = []
    cur = days_back
    while cur > 0:
        nxt = max(cur - CHUNK_DAYS, 0)
        chunks.append((cur, nxt))
        cur = nxt

    for start_d, end_d in chunks:
        from_dt = now_ist - timedelta(days=start_d)
        to_dt = now_ist - timedelta(days=end_d)
        params = {
            "exchange": exchange,
            "symboltoken": token,
            "interval": "FIVE_MINUTE",
            "fromdate": from_dt.strftime("%Y-%m-%d 09:15"),
            "todate": to_dt.strftime("%Y-%m-%d 15:30"),
        }
        for attempt in range(4):
            try:
                time.sleep(1.5 + attempt * 1.2)
                res = smart_api.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    chunk_df = pd.DataFrame(
                        res["data"], columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"]
                    )
                    frames.append(chunk_df)
                    break
                elif res and res.get("errorCode") in ("AB1004", "AB2001"):
                    time.sleep(3.5 + attempt * 2.0)
                else:
                    time.sleep(1.5)
            except Exception as e:
                print(f"[Warn] {ticker_label} chunk ({start_d}d->{end_d}d) try {attempt + 1}: {e}")
                time.sleep(2.5)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.drop_duplicates(subset=["Timestamp"], keep="last").sort_values("Timestamp")
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.set_index("Timestamp")

    # Corporate-action sanity check (>20% overnight unadjusted gap)
    day_open = df.groupby(df.index.date)["Open"].first()
    prev_close = df.groupby(df.index.date)["Close"].last().shift(1)
    gaps = ((day_open - prev_close).abs() / prev_close).dropna()
    flagged = gaps[gaps > 0.20]
    if not flagged.empty:
        dates_str = ", ".join(str(d) for d in flagged.index)
        print(f"  [Corporate Action Flag] {ticker_label}: >20% overnight gap on {dates_str}")

    return df


# ==============================================================================
# 3. EXACT ANGEL ONE CHARGES & COST MODEL (FROM orvwb_bot.py)
# ==============================================================================
def calculate_angel_one_charges(buy_val: float, sell_val: float, exchange: str = "NSE", orders: int = 2) -> float:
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
    exch_rate = 0.0000307 if exchange == "NSE" else 0.0000375
    exch_txn = turnover * exch_rate
    sebi = turnover * 0.000001
    stamp = buy_val * 0.00003
    gst = 0.18 * (brokerage + exch_txn + sebi)

    return brokerage + stt + exch_txn + sebi + stamp + gst


def compute_real_trade_pnl(
    entry_price: float,
    per_share_gross: float,
    side: str,
    exchange: str,
    status: str,
    capital: float,
) -> float:
    qty = int(capital // entry_price)
    if qty < 1:
        return 0.0

    entry_val = qty * entry_price
    gross_pnl = per_share_gross * qty
    exit_val = (entry_val + gross_pnl) if side == "LONG" else (entry_val - gross_pnl)
    buy_val = entry_val if side == "LONG" else exit_val
    sell_val = exit_val if side == "LONG" else entry_val

    orders = 3 if ("TP1" in str(status) or "TP2" in str(status)) else 2
    charges = calculate_angel_one_charges(buy_val, sell_val, exchange, orders)
    slippage = (buy_val + sell_val) * SLIPPAGE_PER_SIDE
    return round(gross_pnl - charges - slippage, 2)


# ==============================================================================
# 4. EXACT ORVWB v6 INDICATORS & SIGNAL ENGINE (FROM orvwb_bot.py)
# ==============================================================================
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["AVG_VOL"] = df["Volume"].rolling(20).mean()

    df["Date"] = df.index.date
    hlc3 = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["PV"] = hlc3 * df["Volume"]
    df["Cum_PV"] = df.groupby("Date")["PV"].cumsum()
    df["Cum_Vol"] = df.groupby("Date")["Volume"].cumsum()
    df["VWAP"] = np.where(df["Cum_Vol"] > 0, df["Cum_PV"] / df["Cum_Vol"], hlc3)
    return df


def simulate_orvwb_v6(df: pd.DataFrame, symbol: str, exchange: str, group_label: str) -> list:
    if df.empty:
        return []
    df = compute_indicators(df)
    use_eng_a = not any(psu in symbol.upper() for psu in PSU_GRINDERS)
    engine_name = "Engine A (35/65)" if use_eng_a else "Engine B (2.5R Run)"
    trades = []

    for trade_date, day_df in df.groupby("Date"):
        or_bars = day_df.between_time("09:15", "09:25")
        if len(or_bars) < 3:
            continue

        or_high = float(or_bars["High"].max())
        or_low = float(or_bars["Low"].min())
        or_mid = (or_high + or_low) * 0.5
        or_width = or_high - or_low

        entry_end = "11:10" if use_eng_a else "11:25"
        active_bars = day_df.between_time("09:30", "15:15")
        if len(active_bars) < 1:
            continue

        pos = 0
        entry_price = active_stop = tp1_price = tp2_price = init_risk = 0.0
        tp1_hit = False
        entry_time = None
        realized_r = 0.0
        rem_weight = 1.0
        exit_reason = ""
        exit_price = 0.0
        last_close = 0.0

        for ts, row in active_bars.iterrows():
            t_str = ts.strftime("%H:%M")
            c, h, l, o, v = (
                float(row["Close"]), float(row["High"]), float(row["Low"]),
                float(row["Open"]), float(row["Volume"]),
            )
            atr, vwap, ema20, avg_vol = (
                float(row["ATR"]), float(row["VWAP"]), float(row["EMA20"]), float(row["AVG_VOL"])
            )
            last_close = c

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
                    if use_eng_a and not tp1_hit and h >= tp1_price:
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
                    if use_eng_a and not tp1_hit and l <= tp1_price:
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
                    exit_reason = "15:15 EOD Square-Off"
                    pos = 0
                    break

            if pos == 0 and entry_time is None and t_str <= entry_end:
                if c < MIN_SHARE_PRICE:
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

                if long_sig:
                    pos = 1
                    entry_time = t_str
                    entry_price = c
                    raw_sl = min(or_mid - 0.75 * atr, l - 0.30 * atr)
                    active_stop = min(raw_sl, entry_price - 0.75 * atr) if use_eng_a else (or_low - 1.0 * atr)
                    init_risk = max(entry_price - active_stop, 0.05)
                    tp1_price = entry_price + 1.0 * init_risk
                    tp2_price = entry_price + 2.5 * init_risk
                elif short_sig:
                    pos = -1
                    entry_time = t_str
                    entry_price = c
                    raw_sl = max(or_mid + 0.75 * atr, h + 0.30 * atr)
                    active_stop = max(raw_sl, entry_price + 0.75 * atr) if use_eng_a else (or_high + 1.0 * atr)
                    init_risk = max(active_stop - entry_price, 0.05)
                    tp1_price = entry_price - 1.0 * init_risk
                    tp2_price = entry_price - 2.5 * init_risk

        if entry_time is not None and pos != 0 and exit_reason == "":
            move = (last_close - entry_price) if pos == 1 else (entry_price - last_close)
            realized_r += rem_weight * (move / init_risk)
            exit_price = last_close
            exit_reason = "15:15 EOD Square-Off"

        if entry_time is not None and exit_reason != "":
            side_str = "LONG" if (tp2_price > entry_price) else "SHORT"
            per_share_gross = realized_r * init_risk
            base_pnl = compute_real_trade_pnl(
                entry_price, per_share_gross, side_str, exchange, exit_reason, CAPITAL_PER_TRADE
            )
            pnl_50k = compute_real_trade_pnl(
                entry_price, per_share_gross, side_str, exchange, exit_reason, LIVE_START_CAPITAL_1X
            )
            trades.append({
                "Date": str(trade_date),
                "Month": str(trade_date)[:7],
                "Group": group_label,
                "Ticker": f"{symbol}.{exchange}",
                "Engine": engine_name,
                "Side": side_str,
                "Entry_Time": entry_time,
                "Entry_Price": round(entry_price, 2),
                "Stop_Loss": round(active_stop, 2),
                "Target_2.5R": round(tp2_price, 2),
                "Exit_Price": round(exit_price, 2),
                "Result_R": round(realized_r, 2),
                "Base_1L_PnL": base_pnl,
                "Net_PnL_INR": base_pnl,
                "Net_PnL_50k_1x": pnl_50k,
                "Net_PnL_Max1_50k": pnl_50k,
                "Status": exit_reason,
            })
    return trades


# ==============================================================================
# 5. EXACT ADAPTIVE CONVICTION SIZING & SLOT #1 TIE-BREAKER (FROM orvwb_bot.py)
# ==============================================================================
def apply_adaptive_conviction_sizing(df: pd.DataFrame, rank_map: dict) -> pd.DataFrame:
    if df.empty:
        return df

    df = df.copy().sort_values(by=["Date", "Entry_Time", "Ticker"]).reset_index(drop=True)

    init_risk = (df["Target_2.5R"] - df["Entry_Price"]).abs() / 2.5
    per_share_gross = df["Result_R"] * init_risk

    base_1l_list = []
    for idx, r in df.iterrows():
        exch = "BSE" if ".BSE" in str(r["Ticker"]) else "NSE"
        base_1l_list.append(
            compute_real_trade_pnl(
                float(r["Entry_Price"]),
                float(per_share_gross.loc[idx]),
                str(r["Side"]),
                exch,
                str(r["Status"]),
                CAPITAL_PER_TRADE,
            )
        )
    df["Base_1L_PnL"] = base_1l_list

    prior_3_sum = (
        df.groupby("Ticker")["Base_1L_PnL"]
        .transform(lambda x: x.shift(1).rolling(3, min_periods=1).sum())
        .fillna(0.0)
    )
    expanding_mean_r = (
        df.groupby("Ticker")["Result_R"]
        .transform(lambda x: x.shift(1).expanding(min_periods=3).mean())
        .fillna(0.35)
    )
    is_prime_time = df["Entry_Time"] <= "10:15"

    same_side_cnt = []
    opp_side_cnt = []
    for idx, row in df.iterrows():
        sub = df[(df["Date"] == row["Date"]) & (df["Entry_Time"] <= row["Entry_Time"]) & (df.index != idx)]
        same_side_cnt.append(int((sub["Side"] == row["Side"]).sum()))
        opp_side_cnt.append(int((sub["Side"] != row["Side"]).sum()))

    same_s = pd.Series(same_side_cnt, index=df.index)
    opp_s = pd.Series(opp_side_cnt, index=df.index)
    breadth_adj = np.where((same_s >= 1) & (opp_s == 0), 1, np.where(opp_s >= 1, -1, 0))

    base_scores = (
        is_prime_time.astype(int)
        + (expanding_mean_r >= 0.30).astype(int)
        + (prior_3_sum <= 0.0).astype(int)
    )
    scores = (base_scores + breadth_adj).clip(0, 3)

    df["Conviction"] = scores.map(CONVICTION_LABEL_MAP)
    trade_cap = scores.map(CONVICTION_CAP_MAP)

    net_adap_list = []
    net_50k_list = []
    for idx, r in df.iterrows():
        exch = "BSE" if ".BSE" in str(r["Ticker"]) else "NSE"
        net_adap_list.append(
            compute_real_trade_pnl(
                float(r["Entry_Price"]),
                float(per_share_gross.loc[idx]),
                str(r["Side"]),
                exch,
                str(r["Status"]),
                float(trade_cap.loc[idx]),
            )
        )
        net_50k_list.append(
            compute_real_trade_pnl(
                float(r["Entry_Price"]),
                float(per_share_gross.loc[idx]),
                str(r["Side"]),
                exch,
                str(r["Status"]),
                LIVE_START_CAPITAL_1X,
            )
        )

    df["Net_PnL_INR"] = net_adap_list
    df["Net_PnL_50k_1x"] = net_50k_list

    df["_Tier_Priority"] = df["Conviction"].map(TIER_PRIORITY_MAP).fillna(9)
    df["_Screener_Rank"] = df["Ticker"].map(rank_map).fillna(999)
    df = df.sort_values(
        by=["Date", "Entry_Time", "_Tier_Priority", "_Screener_Rank", "Ticker"]
    ).reset_index(drop=True)

    day_seq = df.groupby("Date").cumcount() + 1
    df["Net_PnL_Max1_50k"] = np.where(day_seq <= MAX_DAILY_TRADES_CAP, df["Net_PnL_50k_1x"], 0.0).round(2)
    return df.drop(columns=["_Tier_Priority", "_Screener_Rank"])


# ==============================================================================
# 6. REPORTING & MAIN RUNNER
# ==============================================================================
def calc_metrics(sub_df: pd.DataFrame, pnl_col: str) -> tuple:
    if sub_df.empty:
        return 0, 0.0, 0.0, 0.0, 0.0
    n = len(sub_df)
    wr = (sub_df[pnl_col] > 0).mean() * 100
    gw = sub_df[sub_df[pnl_col] > 0][pnl_col].sum()
    gl = abs(sub_df[sub_df[pnl_col] <= 0][pnl_col].sum())
    pf = (gw / gl) if gl > 0 else 99.0
    tot = float(sub_df[pnl_col].sum())
    daily_eq = sub_df.groupby("Date")[pnl_col].sum().cumsum()
    max_dd = float((daily_eq - daily_eq.cummax()).min())
    return n, wr, pf, tot, max_dd


def print_block(title: str, df_sized: pd.DataFrame):
    print(f"\n==================== {title} ====================")
    if df_sized.empty:
        print("  No trades generated.")
        return

    n1, wr1, pf1, tot1, dd1 = calc_metrics(df_sized, "Net_PnL_INR")
    n50, wr50, pf50, tot50, dd50 = calc_metrics(df_sized, "Net_PnL_50k_1x")

    seq = df_sized.groupby("Date").cumcount() + 1
    cap_df = df_sized[seq <= MAX_DAILY_TRADES_CAP]
    nc, wrc, pfc, totc, ddc = calc_metrics(cap_df, "Net_PnL_Max1_50k")

    print(f"  All Signals (₹1L Adap) | Trades: {n1:3d} | WR: {wr1:5.1f}% | PF: {pf1:4.2f} | Net: ₹{tot1:+10,.2f} | MaxDD: ₹{dd1:9,.2f}")
    print(f"  All Signals (₹50k 1x)  | Trades: {n50:3d} | WR: {wr50:5.1f}% | PF: {pf50:4.2f} | Net: ₹{tot50:+10,.2f} | MaxDD: ₹{dd50:9,.2f}")
    print(f"  Max 1/d @ ₹50k 1x      | Trades: {nc:3d} | WR: {wrc:5.1f}% | PF: {pfc:4.2f} | Net: ₹{totc:+10,.2f} | MaxDD: ₹{ddc:9,.2f}")

    print("\n  [Per-Stock Breakdown - ₹50k 1x]")
    per_stock = df_sized.groupby(["Ticker", "Engine"]).agg(
        Trades=("Net_PnL_50k_1x", "count"),
        WinRate=("Net_PnL_50k_1x", lambda s: round((s > 0).mean() * 100, 1)),
        Net_50k=("Net_PnL_50k_1x", "sum"),
        Avg_R=("Result_R", "mean"),
    ).sort_values("Net_50k", ascending=False)
    per_stock["Avg_R"] = per_stock["Avg_R"].round(2)
    per_stock["Net_50k"] = per_stock["Net_50k"].round(2)
    print(per_stock.to_string())

    print("\n  [Monthly Breakdown - Max 1/d @ ₹50k 1x vs All ₹50k]")
    monthly_all = df_sized.groupby("Month").agg(
        All_Trades=("Net_PnL_50k_1x", "count"),
        All_WR=("Net_PnL_50k_1x", lambda s: round((s > 0).mean() * 100, 1)),
        All_50k=("Net_PnL_50k_1x", "sum"),
        Max1_50k=("Net_PnL_Max1_50k", "sum"),
    )
    monthly_all["All_50k"] = monthly_all["All_50k"].round(2)
    monthly_all["Max1_50k"] = monthly_all["Max1_50k"].round(2)
    print(monthly_all.to_string())


def main():
    smart_api = get_angel_session()
    scrip_df = load_token_map()

    run_items = []
    if UNIVERSE_MODE in ("all", "watchlist_only"):
        run_items += [(item, "Group_A_Watchlist") for item in GROUP_A_WATCHLIST]
    if UNIVERSE_MODE in ("all", "oos_only"):
        run_items += [(item, "Group_B_OutOfSample") for item in GROUP_B_OOS]

    rank_map = {
        f"{item['symbol']}.{item['exchange']}": idx for idx, (item, _) in enumerate(run_items)
    }

    raw_trades = []
    for item, grp in run_items:
        sym, exch = item["symbol"], item["exchange"]
        t_label = f"{sym}.{exch}"
        token = resolve_token(scrip_df, item)
        if not token:
            print(f"[Skip] Token not found for {t_label}")
            continue

        print(f"Fetching {LOOKBACK_DAYS}d 5m data for {t_label} (token {token})...")
        candles = fetch_5m_candles_paginated(smart_api, exch, token, t_label, days_back=LOOKBACK_DAYS)
        if candles.empty:
            print(f"  -> No candles returned for {t_label}")
            continue

        sim_t = simulate_orvwb_v6(candles, sym, exch, grp)
        print(f"  -> {len(candles)} bars ({candles.index.min().date()} to {candles.index.max().date()}) | {len(sim_t)} setups")
        raw_trades.extend(sim_t)

    if not raw_trades:
        print("No trades generated across selected universe.")
        return

    raw_df = pd.DataFrame(raw_trades)

    # Score Group A and Group B independently so breadth/Slot #1 stay isolated
    if (raw_df["Group"] == "Group_A_Watchlist").any():
        grp_a_df = apply_adaptive_conviction_sizing(
            raw_df[raw_df["Group"] == "Group_A_Watchlist"], rank_map
        )
        print_block("GROUP A: 9 ACTIVE WATCHLIST (ISOLATED 1-YR)", grp_a_df)
        grp_a_df.to_csv("ORVWB_v6_1Yr_GroupA_Watchlist.csv", index=False)

    if (raw_df["Group"] == "Group_B_OutOfSample").any():
        grp_b_df = apply_adaptive_conviction_sizing(
            raw_df[raw_df["Group"] == "Group_B_OutOfSample"], rank_map
        )
        print_block("GROUP B: 6 OUT-OF-SAMPLE STRESS TEST (ISOLATED 1-YR)", grp_b_df)
        grp_b_df.to_csv("ORVWB_v6_1Yr_GroupB_OOS.csv", index=False)

    combined_df = apply_adaptive_conviction_sizing(raw_df, rank_map)
    print_block("COMBINED 15-STOCK UNIVERSE (1-YR)", combined_df)
    combined_df.to_csv("ORVWB_v6_1Yr_Backtest_Ledger.csv", index=False)
    print("\nSaved CSVs: ORVWB_v6_1Yr_Backtest_Ledger.csv (plus isolated Group A/B ledgers).")


if __name__ == "__main__":
    main()
