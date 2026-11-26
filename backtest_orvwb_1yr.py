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
# 1. CONFIGURATION & 30-STOCK UNIVERSE (ORVWB v6.3 — RELAXED STRESS TEST)
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "365"))
UNIVERSE_MODE = os.getenv("UNIVERSE_MODE", "all")  # all | watchlist_only | oos_only
CHUNK_DAYS = 90
SLEEP_SEC = 1.6  # Keeps 121 calls safely under SmartAPI's 40 req/min cap

MIN_SHARE_PRICE = 100.0
CAPITAL_PER_TRADE = 100000.0
LIVE_START_CAPITAL_1X = 50000.0
MAX_DAILY_TRADES_CAP = 1
SLIPPAGE_PER_SIDE = 0.0005  # 0.05% per side = 0.10% round-trip slippage

# v6.3 Relaxed Filters (Keep Nifty EMA20 + RVOL >= 1.25; Drop Stock EMA20 & OR floor)
USE_NIFTY_REGIME_GATE = True
USE_STOCK_EMA20_GATE = False
MIN_RVOL_0930 = 1.25
MIN_ADR14_PCT = 1.50
MIN_OR_ATR_MULT = 0.00
MAX_OR_ATR_MULT = 3.40

# Group A: 9 Active Watchlist Stocks (NSE -EQ for clean 5m volume/RVOL)
GROUP_A_WATCHLIST = [
    {"symbol": "POLICYBZR", "exchange": "NSE", "token": None},
    {"symbol": "MCX", "exchange": "NSE", "token": None},
    {"symbol": "JINDALSTEL", "exchange": "NSE", "token": None},
    {"symbol": "VEDL", "exchange": "NSE", "token": None},
    {"symbol": "LAURUSLABS", "exchange": "NSE", "token": None},
    {"symbol": "SHRIRAMFIN", "exchange": "NSE", "token": None},
    {"symbol": "HDFCAMC", "exchange": "NSE", "token": None},
    {"symbol": "CDSL", "exchange": "NSE", "token": None},
    {"symbol": "BAJFINANCE", "exchange": "NSE", "token": None},
]

# Group B: 21 Out-of-Sample Liquid NSE F&O Stocks (Zero Selection Bias)
GROUP_B_OOS = [
    {"symbol": "TRENT", "exchange": "NSE", "token": None},
    {"symbol": "BEL", "exchange": "NSE", "token": None},
    {"symbol": "HAL", "exchange": "NSE", "token": None},
    {"symbol": "SBIN", "exchange": "NSE", "token": None},
    {"symbol": "ICICIBANK", "exchange": "NSE", "token": None},
    {"symbol": "RELIANCE", "exchange": "NSE", "token": None},
    {"symbol": "MARUTI", "exchange": "NSE", "token": None},
    {"symbol": "M&M", "exchange": "NSE", "token": None},
    {"symbol": "AXISBANK", "exchange": "NSE", "token": None},
    {"symbol": "KOTAKBANK", "exchange": "NSE", "token": None},
    {"symbol": "TATASTEEL", "exchange": "NSE", "token": None},
    {"symbol": "HINDALCO", "exchange": "NSE", "token": None},
    {"symbol": "INFY", "exchange": "NSE", "token": None},
    {"symbol": "TCS", "exchange": "NSE", "token": None},
    {"symbol": "SUNPHARMA", "exchange": "NSE", "token": None},
    {"symbol": "CIPLA", "exchange": "NSE", "token": None},
    {"symbol": "LT", "exchange": "NSE", "token": None},
    {"symbol": "BHARTIARTL", "exchange": "NSE", "token": None},
    {"symbol": "DLF", "exchange": "NSE", "token": None},
    {"symbol": "INDIGO", "exchange": "NSE", "token": None},
    {"symbol": "BHEL", "exchange": "NSE", "token": None},
]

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
# 2. SMARTAPI AUTH, SCRIP MASTER, NIFTY REGIME & 365-DAY PAGINATED FETCHER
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


def fetch_nifty_daily_regime(smart_api: SmartConnect, scrip_df: pd.DataFrame, days_back: int) -> dict:
    now_ist = datetime.now(IST)
    from_dt = now_ist - timedelta(days=days_back + 60)
    candidates = [("Nifty 50", "NSE", "99926000")]

    bees = scrip_df[(scrip_df["exch_seg"] == "NSE") & (scrip_df["symbol"] == "NIFTYBEES-EQ")]
    if not bees.empty:
        candidates.append(("NIFTYBEES-EQ", "NSE", str(bees.iloc[0]["token"])))

    raw_rows = None
    used_label = ""
    for label, exch, tok in candidates:
        params = {
            "exchange": exch,
            "symboltoken": tok,
            "interval": "ONE_DAY",
            "fromdate": from_dt.strftime("%Y-%m-%d 09:15"),
            "todate": now_ist.strftime("%Y-%m-%d 15:30"),
        }
        for attempt in range(3):
            try:
                time.sleep(1.2 + attempt)
                res = smart_api.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    raw_rows = res["data"]
                    used_label = label
                    break
            except Exception as e:
                print(f"[Warn] Nifty regime fetch ({label}) try {attempt + 1}: {e}")
        if raw_rows:
            break

    if not raw_rows:
        print("[Warn] Could not fetch Nifty 50 daily regime. Continuing without Nifty gate.")
        return {}

    ndf = pd.DataFrame(raw_rows, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
    ndf["Date"] = pd.to_datetime(ndf["Timestamp"]).dt.strftime("%Y-%m-%d")
    ndf["Close"] = pd.to_numeric(ndf["Close"], errors="coerce")
    ndf = ndf.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)
    ndf["EMA20"] = ndf["Close"].ewm(span=20, adjust=False).mean()
    ndf["Prev_Close"] = ndf["Close"].shift(1)
    ndf["Prev_EMA20"] = ndf["EMA20"].shift(1)

    regime_map = {}
    for _, r in ndf.dropna(subset=["Prev_Close", "Prev_EMA20"]).iterrows():
        regime_map[r["Date"]] = "BULL" if r["Prev_Close"] > r["Prev_EMA20"] else "BEAR"

    bull_days = sum(1 for v in regime_map.values() if v == "BULL")
    bear_days = sum(1 for v in regime_map.values() if v == "BEAR")
    print(f"Nifty 50 Daily Regime loaded via {used_label}: {bull_days} BULL / {bear_days} BEAR days.")
    return regime_map


def fetch_5m_candles_paginated(
    smart_api: SmartConnect, exchange: str, token: str, ticker_label: str, days_back: int = LOOKBACK_DAYS
) -> pd.DataFrame:
    now_ist = datetime.now(IST)
    frames = []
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
                time.sleep(SLEEP_SEC + attempt * 1.2)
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
    return df.set_index("Timestamp")


# ==============================================================================
# 3. EXACT ANGEL ONE CHARGES & COST MODEL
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
    entry_price: float, per_share_gross: float, side: str, exchange: str, status: str, capital: float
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
# 4. ORVWB v6.3 INDICATORS & SIGNAL ENGINE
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

    daily_agg = df.groupby("Date").agg(
        Day_High=("High", "max"),
        Day_Low=("Low", "min"),
        Day_Close=("Close", "last"),
    )
    daily_agg["Daily_EMA20"] = daily_agg["Day_Close"].ewm(span=20, adjust=False).mean()
    daily_agg["Prev_Day_Close"] = daily_agg["Day_Close"].shift(1)
    daily_agg["Prev_Day_EMA20"] = daily_agg["Daily_EMA20"].shift(1)

    day_range_pct = ((daily_agg["Day_High"] - daily_agg["Day_Low"]) / daily_agg["Day_Close"]) * 100.0
    daily_agg["Prev_ADR14_Pct"] = day_range_pct.shift(1).rolling(14, min_periods=5).mean()

    or_slice = df.between_time("09:15", "09:25")
    or_vol_daily = or_slice.groupby("Date")["Volume"].sum()
    or_vol_avg20 = or_vol_daily.shift(1).rolling(20, min_periods=5).mean()
    rvol_0930 = or_vol_daily / or_vol_avg20.replace(0, np.nan)

    df["Prev_Day_Close"] = df["Date"].map(daily_agg["Prev_Day_Close"])
    df["Prev_Day_EMA20"] = df["Date"].map(daily_agg["Prev_Day_EMA20"])
    df["Prev_ADR14_Pct"] = df["Date"].map(daily_agg["Prev_ADR14_Pct"])
    df["RVOL_0930"] = df["Date"].map(rvol_0930)
    return df


def simulate_orvwb_v63(
    df: pd.DataFrame, symbol: str, exchange: str, group_label: str, nifty_regime: dict
) -> list:
    if df.empty:
        return []
    df = compute_indicators(df)
    engine_name = "Engine A v6.3 (Relaxed)"
    trades = []

    for trade_date, day_df in df.groupby("Date"):
        or_bars = day_df.between_time("09:15", "09:25")
        if len(or_bars) < 3:
            continue

        date_str = str(trade_date)
        adr14 = float(day_df["Prev_ADR14_Pct"].iloc[0])
        rvol = float(day_df["RVOL_0930"].iloc[0])

        if np.isnan(adr14) or adr14 < MIN_ADR14_PCT:
            continue
        if np.isnan(rvol) or rvol < MIN_RVOL_0930:
            continue

        if USE_STOCK_EMA20_GATE:
            prev_c = float(day_df["Prev_Day_Close"].iloc[0])
            prev_ema = float(day_df["Prev_Day_EMA20"].iloc[0])
            if np.isnan(prev_c) or np.isnan(prev_ema):
                continue
            stock_long_ok = prev_c > prev_ema
            stock_short_ok = prev_c < prev_ema
        else:
            stock_long_ok = stock_short_ok = True

        if USE_NIFTY_REGIME_GATE and nifty_regime:
            n_reg = nifty_regime.get(date_str)
            nifty_long_ok = (n_reg != "BEAR")
            nifty_short_ok = (n_reg != "BULL")
        else:
            nifty_long_ok = nifty_short_ok = True

        allow_long = stock_long_ok and nifty_long_ok
        allow_short = stock_short_ok and nifty_short_ok
        if not (allow_long or allow_short):
            continue

        or_high = float(or_bars["High"].max())
        or_low = float(or_bars["Low"].min())
        or_mid = (or_high + or_low) * 0.5
        or_width = or_high - or_low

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
                    exit_reason = "15:15 EOD Square-Off"
                    pos = 0
                    break

            if pos == 0 and entry_time is None and t_str <= "11:10":
                if c < MIN_SHARE_PRICE:
                    continue

                bar_range = max(h - l, 0.05)
                body_pct = abs(c - o) / bar_range
                or_valid = (or_width > MIN_OR_ATR_MULT * atr) and (or_width <= MAX_OR_ATR_MULT * atr)
                has_vol = v >= (1.10 * avg_vol)
                strong_body = body_pct >= 0.45
                bull_top = ((h - c) / bar_range) <= 0.35
                bear_bot = ((c - l) / bar_range) <= 0.35

                long_sig = (
                    allow_long and or_valid and has_vol and strong_body and bull_top
                    and (c > or_high) and (c > vwap) and (c > ema20)
                )
                short_sig = (
                    allow_short and or_valid and has_vol and strong_body and bear_bot
                    and (c < or_low) and (c < vwap) and (c < ema20)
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
                "Date": date_str,
                "Month": date_str[:7],
                "Group": group_label,
                "Ticker": f"{symbol}.{exchange}",
                "Engine": engine_name,
                "Side": side_str,
                "Entry_Time": entry_time,
                "RVOL_0930": round(rvol, 2),
                "ADR14_Pct": round(adr14, 2),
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
# 5. ADAPTIVE CONVICTION SIZING & LIVE RVOL SLOT #1 TIE-BREAKER
# ==============================================================================
def apply_adaptive_conviction_sizing(df: pd.DataFrame) -> pd.DataFrame:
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
                float(r["Entry_Price"]), float(per_share_gross.loc[idx]),
                str(r["Side"]), exch, str(r["Status"]), CAPITAL_PER_TRADE,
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

    same_side_cnt, opp_side_cnt = [], []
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

    net_adap_list, net_50k_list = [], []
    for idx, r in df.iterrows():
        exch = "BSE" if ".BSE" in str(r["Ticker"]) else "NSE"
        net_adap_list.append(
            compute_real_trade_pnl(
                float(r["Entry_Price"]), float(per_share_gross.loc[idx]),
                str(r["Side"]), exch, str(r["Status"]), float(trade_cap.loc[idx]),
            )
        )
        net_50k_list.append(
            compute_real_trade_pnl(
                float(r["Entry_Price"]), float(per_share_gross.loc[idx]),
                str(r["Side"]), exch, str(r["Status"]), LIVE_START_CAPITAL_1X,
            )
        )

    df["Net_PnL_INR"] = net_adap_list
    df["Net_PnL_50k_1x"] = net_50k_list

    df["_Tier_Priority"] = df["Conviction"].map(TIER_PRIORITY_MAP).fillna(9)
    df["_RVOL_Desc"] = -df["RVOL_0930"].fillna(0.0)
    df = df.sort_values(
        by=["Date", "Entry_Time", "_Tier_Priority", "_RVOL_Desc", "Ticker"]
    ).reset_index(drop=True)

    day_seq = df.groupby("Date").cumcount() + 1
    df["Net_PnL_Max1_50k"] = np.where(day_seq <= MAX_DAILY_TRADES_CAP, df["Net_PnL_50k_1x"], 0.0).round(2)
    return df.drop(columns=["_Tier_Priority", "_RVOL_Desc"])


# ==============================================================================
# 6. REPORTING, GO/NO-GO VERDICT & MAIN RUNNER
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


def print_block(title: str, df_sized: pd.DataFrame) -> dict:
    print(f"\n==================== {title} ====================")
    if df_sized.empty:
        print("  No trades generated.")
        return {"max1_n": 0, "max1_pf": 0.0, "max1_net": 0.0, "all50_pf": 0.0, "all50_net": 0.0}

    n1, wr1, pf1, tot1, dd1 = calc_metrics(df_sized, "Net_PnL_INR")
    n50, wr50, pf50, tot50, dd50 = calc_metrics(df_sized, "Net_PnL_50k_1x")

    seq = df_sized.groupby("Date").cumcount() + 1
    cap_df = df_sized[seq <= MAX_DAILY_TRADES_CAP]
    nc, wrc, pfc, totc, ddc = calc_metrics(cap_df, "Net_PnL_Max1_50k")

    print(f"  All Signals (₹1L Adap) | Trades: {n1:3d} | WR: {wr1:5.1f}% | PF: {pf1:4.2f} | Net: ₹{tot1:+10,.2f} | MaxDD: ₹{dd1:9,.2f}")
    print(f"  All Signals (₹50k 1x)  | Trades: {n50:3d} | WR: {wr50:5.1f}% | PF: {pf50:4.2f} | Net: ₹{tot50:+10,.2f} | MaxDD: ₹{dd50:9,.2f}")
    print(f"  Max 1/d @ ₹50k 1x      | Trades: {nc:3d} | WR: {wrc:5.1f}% | PF: {pfc:4.2f} | Net: ₹{totc:+10,.2f} | MaxDD: ₹{ddc:9,.2f}")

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

    return {"max1_n": nc, "max1_pf": pfc, "max1_net": totc, "all50_pf": pf50, "all50_net": tot50}


def main():
    smart_api = get_angel_session()
    scrip_df = load_token_map()
    nifty_regime = fetch_nifty_daily_regime(smart_api, scrip_df, LOOKBACK_DAYS)

    run_items = []
    if UNIVERSE_MODE in ("all", "watchlist_only"):
        run_items += [(item, "Group_A_Watchlist") for item in GROUP_A_WATCHLIST]
    if UNIVERSE_MODE in ("all", "oos_only"):
        run_items += [(item, "Group_B_OutOfSample") for item in GROUP_B_OOS]

    raw_trades = []
    for idx, (item, grp) in enumerate(run_items, start=1):
        sym, exch = item["symbol"], item["exchange"]
        t_label = f"{sym}.{exch}"
        token = resolve_token(scrip_df, item)
        if not token:
            print(f"[{idx}/{len(run_items)}] Skip {t_label}: token not found")
            continue

        print(f"[{idx}/{len(run_items)}] Fetching {LOOKBACK_DAYS}d 5m data for {t_label} (token {token})...")
        candles = fetch_5m_candles_paginated(smart_api, exch, token, t_label, days_back=LOOKBACK_DAYS)
        if candles.empty:
            continue

        sim_t = simulate_orvwb_v63(candles, sym, exch, grp, nifty_regime)
        print(f"  -> {len(candles)} bars | {len(sim_t)} v6.3 setups")
        raw_trades.extend(sim_t)

    if not raw_trades:
        print("No trades generated.")
        return

    raw_df = pd.DataFrame(raw_trades)
    oos_stats = {"max1_pf": 0.0, "max1_net": 0.0, "all50_pf": 0.0}

    if (raw_df["Group"] == "Group_A_Watchlist").any():
        grp_a = apply_adaptive_conviction_sizing(raw_df[raw_df["Group"] == "Group_A_Watchlist"])
        print_block("v6.3 GROUP A: 9 WATCHLIST (NIFTY + RVOL>=1.25)", grp_a)
        grp_a.to_csv("ORVWB_v6_1Yr_GroupA_Watchlist.csv", index=False)

    if (raw_df["Group"] == "Group_B_OutOfSample").any():
        grp_b = apply_adaptive_conviction_sizing(raw_df[raw_df["Group"] == "Group_B_OutOfSample"])
        oos_stats = print_block("v6.3 GROUP B: 21 OUT-OF-SAMPLE (ZERO SELECTION BIAS)", grp_b)
        grp_b.to_csv("ORVWB_v6_1Yr_GroupB_OOS.csv", index=False)

    combined = apply_adaptive_conviction_sizing(raw_df)
    comb_stats = print_block("v6.3 COMBINED 30-STOCK UNIVERSE (1-YR)", combined)
    combined.to_csv("ORVWB_v6_1Yr_Backtest_Ledger.csv", index=False)

    # Final Go / No-Go Verdict
    pass_freq = comb_stats["max1_n"] >= 80
    pass_comb = comb_stats["max1_pf"] >= 1.35 and comb_stats["max1_net"] > 0
    pass_oos = oos_stats["max1_pf"] >= 1.20 and oos_stats["max1_net"] > 0

    print("\n================ FINAL GO / NO-GO VERDICT ================")
    print(f"  1. Trade Frequency (>=80/yr Max 1/d):  {'PASS' if pass_freq else 'FAIL'} ({comb_stats['max1_n']} trades)")
    print(f"  2. Combined Edge (PF >=1.35 @ 50k):    {'PASS' if pass_comb else 'FAIL'} (PF {comb_stats['max1_pf']:.2f}, Net ₹{comb_stats['max1_net']:+,.2f})")
    print(f"  3. True OOS Edge (21 Stocks PF >=1.20):{'PASS' if pass_oos else 'FAIL'} (PF {oos_stats['max1_pf']:.2f}, Net ₹{oos_stats['max1_net']:+,.2f})")
    verdict = "GO — Worth Paper Testing" if (pass_freq and pass_comb and pass_oos) else "NO-GO — Retire 5m ORVWB & Pivot to Daily/Swing"
    print(f"  >>> VERDICT: {verdict} <<<")
    print("==========================================================")


if __name__ == "__main__":
    main()
