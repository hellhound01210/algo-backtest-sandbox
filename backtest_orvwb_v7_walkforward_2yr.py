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
# 1. CONFIGURATION (2-YR WALK-FORWARD SCREENER + RVOL + CACHE-RESUMABLE FETCHER)
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
CACHE_DIR = "data_cache_5m"

TOTAL_DAYS = 730            # ~2 calendar years (~490 NSE trading days)
CHUNK_DAYS = 95             # 8 chunks per symbol (safely under 100d FIVE_MINUTE cap)
SLEEP_SEC = 4.0             # Cuts request rate in half (15 req/min) to avoid 403 bursts
MAX_FETCH_MINUTES = 18.0    # Graceful stop well before 25m GitHub Actions timeout
MAX_CONSEC_THROTTLES = 6    # Gives SmartAPI more room to recover before checkpointing
MIN_COMPLETE_BARS = 28000   # ~370+ trading days required to accept & cache a 2yr file

RVOL_WINDOW = 20            # 20-day prior baseline (matches live orvwb_bot.py)
MIN_RVOL_0930 = 1.25
MIN_SHARE_PRICE = 100.0
SPLIT_GAP_GUARD = 0.25      # Skip stock-day if overnight gap > 25%

# Walk-Forward Screener Settings (zero lookahead: strictly prior 90 calendar days)
SCREENER_LOOKBACK_DAYS = 90
SCREENER_TOP_K = 10         # Top 10 stocks by Composite_Score each month
DAILY_TOP_RVOL = 6          # Daily Top 6 by 09:30 RVOL from the active basket

CAPITAL_50K = 50000.0
SLIPPAGE_PER_SIDE = 0.0005  # 0.05% per side = 0.10% round-trip slippage

# 25 High-Beta Liquid NSE F&O Stocks (matches Screener PASS leaders + sector balance)
UNIVERSE_25 = [
    # Screener Leaders & Capital Markets / NBFCs (9)
    "MCX", "CDSL", "BSE", "POLICYBZR", "LAURUSLABS",
    "JINDALSTEL", "VEDL", "BAJFINANCE", "SHRIRAMFIN",
    # High-Beta Metals, Defence & Infra (6)
    "TATASTEEL", "HINDALCO", "HAL", "BEL", "BHEL", "ADANIENT",
    # Midcap IT, EMS & Realty (5)
    "PERSISTENT", "COFORGE", "DIXON", "DLF", "INDHOTEL",
    # Consumer, Pharma & Auto (5)
    "TRENT", "POLYCAB", "LUPIN", "M&M", "HDFCAMC",
]

NIFTY_TOKEN = "99926000"    # Angel One SmartAPI NSE Nifty 50 Index token


class ThrottleAbort(Exception):
    """Raised when SmartAPI enters sustained AB1021 / HTTP 403 throttling."""


# ==============================================================================
# 2. EXACT ANGEL ONE INTRADAY CHARGES & SLIPPAGE (2-ORDER vs 3-ORDER)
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
    entry_price: float, per_share_gross: float, side: str, orders: int
) -> float:
    qty = int(CAPITAL_50K // entry_price)
    if qty < 1:
        return 0.0
    entry_val = qty * entry_price
    gross_pnl = per_share_gross * qty
    exit_val = (entry_val + gross_pnl) if side == "LONG" else (entry_val - gross_pnl)
    buy_val = entry_val if side == "LONG" else exit_val
    sell_val = exit_val if side == "LONG" else entry_val

    charges = calculate_angel_one_charges(buy_val, sell_val, orders=orders, side=side)
    slippage = (buy_val + sell_val) * SLIPPAGE_PER_SIDE
    return round(gross_pnl - charges - slippage, 2)


# ==============================================================================
# 3. CACHE HELPERS, SMARTAPI AUTH & RESUMABLE PAGINATED FETCHER
# ==============================================================================
def cache_path(label: str) -> str:
    return os.path.join(CACHE_DIR, f"{label}_5m.csv.gz")


def load_cached_df(label: str) -> pd.DataFrame:
    path = cache_path(label)
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, compression="gzip", parse_dates=["Timestamp"])
        df = df.set_index("Timestamp").sort_index()
        if len(df) >= MIN_COMPLETE_BARS:
            return df
    except Exception as e:
        print(f"  [Cache Warn] Could not read {path}: {e}")
    return pd.DataFrame()


def save_cached_df(label: str, df: pd.DataFrame):
    os.makedirs(CACHE_DIR, exist_ok=True)
    out = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    out.index.name = "Timestamp"
    out.to_csv(cache_path(label), compression="gzip")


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
    start_wall: float,
    throttle_state: dict,
    total_days: int = TOTAL_DAYS,
    chunk_days: int = CHUNK_DAYS,
) -> pd.DataFrame:
    end_dt = datetime.now(IST)
    start_dt = end_dt - timedelta(days=total_days)

    frames = []
    cur_start = start_dt
    chunk_idx = 0
    backoff_schedule = [12.0, 25.0]

    while cur_start < end_dt:
        if (time.time() - start_wall) / 60.0 >= MAX_FETCH_MINUTES:
            raise ThrottleAbort(f"Reached {MAX_FETCH_MINUTES:.0f}m safety budget before {label} chunk {chunk_idx + 1}.")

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
        for attempt in range(3):
            if (time.time() - start_wall) / 60.0 >= MAX_FETCH_MINUTES:
                raise ThrottleAbort(f"Reached {MAX_FETCH_MINUTES:.0f}m safety budget.")
            try:
                time.sleep(SLEEP_SEC)
                res = smart_api.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    cdf = pd.DataFrame(
                        res["data"], columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"]
                    )
                    frames.append(cdf)
                    throttle_state["consec"] = 0
                    got_chunk = True
                    break

                err_code = str((res or {}).get("errorcode") or (res or {}).get("errorCode") or "")
                err_msg = str((res or {}).get("message") or "")
                is_throttle = (
                    err_code in ("AB1021", "AB1004", "AB2001")
                    or "too many" in err_msg.lower()
                    or "exceeding access rate" in err_msg.lower()
                )
                if is_throttle:
                    throttle_state["consec"] += 1
                    if throttle_state["consec"] >= MAX_CONSEC_THROTTLES:
                        raise ThrottleAbort(f"Sustained SmartAPI throttle ({err_code or err_msg}) on {label} chunk {chunk_idx}.")
                    if attempt < 2:
                        wait_s = backoff_schedule[attempt]
                        print(f"  [Throttle {err_code}] {label} chunk {chunk_idx} -> wait {wait_s:.0f}s...")
                        time.sleep(wait_s)
                else:
                    time.sleep(2.5)
            except ThrottleAbort:
                raise
            except Exception as e:
                e_str = str(e).lower()
                if "exceeding access rate" in e_str or "too many" in e_str or "403" in e_str:
                    throttle_state["consec"] += 1
                    if throttle_state["consec"] >= MAX_CONSEC_THROTTLES:
                        raise ThrottleAbort(f"Sustained SmartAPI 403/rate-limit on {label} chunk {chunk_idx}.")
                if attempt < 2:
                    wait_s = backoff_schedule[attempt]
                    print(f"  [Warn] {label} chunk {chunk_idx} try {attempt + 1}: {e} -> wait {wait_s:.0f}s")
                    time.sleep(wait_s)

        if not got_chunk:
            print(f"  [Incomplete] {label} chunk {chunk_idx} missed; skipping cache save for this symbol.")
            return pd.DataFrame()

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
    rvol_table = {}
    split_days = set()

    for sym, df in stock_5m.items():
        daily_o = df.groupby("Date_str")["Open"].first()
        daily_c = df.groupby("Date_str")["Close"].last()
        prev_c = daily_c.shift(1)
        gap_pct = (daily_o / prev_c - 1.0).abs()
        for d_str, gp in gap_pct.items():
            if pd.notna(gp) and gp > SPLIT_GAP_GUARD:
                split_days.add((sym, d_str))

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
# 5. CORE ORVWB SIMULATOR & MONTHLY WALK-FORWARD SCREENER ENGINE
# ==============================================================================
def simulate_stock_day(
    day_df: pd.DataFrame,
    nifty_day: pd.DataFrame,
    symbol: str,
    date_str: str,
    rvol_val: float,
    cutoff_time: str = "10:15",
    use_nifty_regime: bool = True,
    min_risk_pct: float = 0.0,
    no_tp1_partial: bool = False,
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
    be_armed = False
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
                    exit_reason = "BE Shield" if (tp1_hit or be_armed) else "Stop Loss"
                    pos = 0
                    break
                if not be_armed and h >= tp1_price:
                    be_armed = True
                    active_stop = entry_price + (0.15 * init_risk)
                    if not no_tp1_partial:
                        realized_r += 0.35 * 1.0
                        rem_weight = 0.65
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
                    exit_reason = "BE Shield" if (tp1_hit or be_armed) else "Stop Loss"
                    pos = 0
                    break
                if not be_armed and l <= tp1_price:
                    be_armed = True
                    active_stop = entry_price - (0.15 * init_risk)
                    if not no_tp1_partial:
                        realized_r += 0.35 * 1.0
                        rem_weight = 0.65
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
                and (c > or_high) and (c > vwap) and (c > ema20) and n_bull
            )
            short_sig = (
                or_valid and has_vol and strong_body and bear_bot
                and (c < or_low) and (c < vwap) and (c < ema20) and n_bear
            )

            if long_sig:
                raw_sl = min(or_mid - 0.75 * atr, l - 0.30 * atr)
                cand_stop = min(raw_sl, c - 0.75 * atr)
                cand_risk = max(c - cand_stop, 0.05)
                if (cand_risk / c) < min_risk_pct:
                    continue
                pos = 1
                entry_time = t_str
                entry_price = c
                active_stop = cand_stop
                init_risk = cand_risk
                tp1_price = entry_price + 1.0 * init_risk
                tp2_price = entry_price + 2.5 * init_risk
            elif short_sig:
                raw_sl = max(or_mid + 0.75 * atr, h + 0.30 * atr)
                cand_stop = max(raw_sl, c + 0.75 * atr)
                cand_risk = max(cand_stop - c, 0.05)
                if (cand_risk / c) < min_risk_pct:
                    continue
                pos = -1
                entry_time = t_str
                entry_price = c
                active_stop = cand_stop
                init_risk = cand_risk
                tp1_price = entry_price - 1.0 * init_risk
                tp2_price = entry_price - 2.5 * init_risk

    if entry_time is None or exit_reason == "":
        return None

    side_str = "LONG" if (tp2_price > entry_price) else "SHORT"
    per_share_gross = realized_r * init_risk
    orders = 3 if tp1_hit else 2
    pnl_50k = compute_net_pnl_50k(entry_price, per_share_gross, side_str, orders=orders)

    return {
        "Date": date_str,
        "Ticker": symbol,
        "Side": side_str,
        "Entry_Time": entry_time,
        "RVOL_0930": rvol_val,
        "Init_Risk_Pct": round((init_risk / entry_price) * 100.0, 2),
        "Entry_Price": round(entry_price, 2),
        "Exit_Price": round(exit_price, 2),
        "Result_R": round(realized_r, 2),
        "Net_PnL_50k": pnl_50k,
        "Orders": orders,
        "Status": exit_reason,
    }


def precompute_universe_trades(
    stock_by_day: dict,
    nifty_by_day: dict,
    rvol_table: dict,
    all_dates: list,
    **sim_kwargs,
) -> pd.DataFrame:
    rows = []
    for d_str in all_dates:
        rvol_map = {sym: (rv, px) for sym, rv, px in rvol_table.get(d_str, [])}
        nifty_day = nifty_by_day.get(d_str, pd.DataFrame())
        for sym, day_dict in stock_by_day.items():
            if sym not in rvol_map:
                continue
            rv, px = rvol_map[sym]
            if px < MIN_SHARE_PRICE:
                continue
            day_df = day_dict.get(d_str)
            if day_df is None or day_df.empty:
                continue
            res = simulate_stock_day(day_df, nifty_day, sym, d_str, rv, **sim_kwargs)
            if res:
                rows.append(res)
    return pd.DataFrame(rows)


def build_monthly_walkforward_baskets(
    raw_trades: pd.DataFrame,
    eval_dates: list,
    top_k: int = SCREENER_TOP_K,
    require_quality_gate: bool = True,
) -> dict:
    if raw_trades.empty:
        return {}

    rt = raw_trades.copy()
    rt["Date_dt"] = pd.to_datetime(rt["Date"])
    months = sorted({d[:7] for d in eval_dates})
    baskets = {}

    for ym in months:
        m_start = pd.Timestamp(f"{ym}-01")
        w90 = m_start - pd.Timedelta(days=SCREENER_LOOKBACK_DAYS)
        w45 = m_start - pd.Timedelta(days=45)
        w30 = m_start - pd.Timedelta(days=30)

        hist = rt[(rt["Date_dt"] >= w90) & (rt["Date_dt"] < m_start)]
        if hist.empty:
            baskets[ym] = set()
            continue

        scored = []
        for sym, grp in hist.groupby("Ticker"):
            n_tr = len(grp)
            pnl_90 = float(grp["Net_PnL_50k"].sum())
            pnl_45 = float(grp[grp["Date_dt"] >= w45]["Net_PnL_50k"].sum())
            pnl_30 = float(grp[grp["Date_dt"] >= w30]["Net_PnL_50k"].sum())

            gw = grp[grp["Net_PnL_50k"] > 0]["Net_PnL_50k"].sum()
            gl = abs(grp[grp["Net_PnL_50k"] <= 0]["Net_PnL_50k"].sum())
            pf = (gw / gl) if gl > 0 else (9.9 if gw > 0 else 0.0)

            comp_score = 0.44 * pnl_30 + 0.48 * pnl_45 + 0.50 * pnl_90
            gate_pass = (n_tr >= 3) and (pf >= 1.35) and (pnl_90 > 0) and (pnl_45 > 0)

            if (not require_quality_gate) or gate_pass:
                scored.append((sym, comp_score, pf, pnl_90))

        scored.sort(key=lambda x: x[1], reverse=True)
        baskets[ym] = {x[0] for x in scored[:top_k]}

    return baskets


def filter_trades_by_strategy(
    raw_trades: pd.DataFrame,
    rvol_table: dict,
    eval_dates: list,
    monthly_baskets: dict | None,
    daily_top_rvol: int = DAILY_TOP_RVOL,
) -> pd.DataFrame:
    if raw_trades.empty:
        return pd.DataFrame()

    eval_set = set(eval_dates)
    allowed_pairs = set()

    for d_str in eval_dates:
        ym = d_str[:7]
        active_syms = monthly_baskets.get(ym, set()) if monthly_baskets is not None else None
        if active_syms is not None and len(active_syms) == 0:
            continue

        cands = [
            x for x in rvol_table.get(d_str, [])
            if x[2] >= MIN_SHARE_PRICE
            and x[1] >= MIN_RVOL_0930
            and (active_syms is None or x[0] in active_syms)
        ]
        cands.sort(key=lambda x: x[1], reverse=True)
        for sym, _, _ in cands[:daily_top_rvol]:
            allowed_pairs.add((d_str, sym))

    mask = raw_trades.apply(
        lambda r: (r["Date"] in eval_set) and ((r["Date"], r["Ticker"]) in allowed_pairs),
        axis=1,
    )
    return raw_trades[mask].copy().reset_index(drop=True)


# ==============================================================================
# 6. METRICS, STABILITY & MAIN RUNNER WITH CACHE CHECKPOINTING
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
        "Net": round(net, 2), "MaxDD": round(dd, 2), "AvgR": round(avg_r, 2),
    }


def pick_max_n(df: pd.DataFrame, max_n: int = 1) -> pd.DataFrame:
    if df.empty:
        return df
    s = df.sort_values(
        by=["Date", "Entry_Time", "RVOL_0930", "Ticker"],
        ascending=[True, True, False, True],
    )
    return s.groupby("Date", as_index=False).head(max_n).reset_index(drop=True)


def main():
    print("=== 2-Year SmartAPI Walk-Forward Audit (Cache-Resumable): Screener + RVOL + ORVWB v7 ===")
    os.makedirs(CACHE_DIR, exist_ok=True)
    start_wall = time.time()
    throttle_state = {"consec": 0}

    nifty_raw = load_cached_df("NIFTY50")
    cached_stocks = {sym: load_cached_df(sym) for sym in UNIVERSE_25}
    missing_stocks = [sym for sym, df in cached_stocks.items() if df.empty]

    print(
        f"Cache check: NIFTY50={'HIT' if not nifty_raw.empty else 'MISS'} | "
        f"Stocks cached={len(UNIVERSE_25) - len(missing_stocks)}/{len(UNIVERSE_25)}"
    )

    if nifty_raw.empty or missing_stocks:
        eq_token_map = load_token_map()
        smart_api = get_angel_session()

        try:
            if nifty_raw.empty:
                print("\nFetching Nifty 50 (token 99926000) 2-year 5m history...")
                nifty_raw = fetch_5m_paginated(
                    smart_api, "NSE", NIFTY_TOKEN, "NIFTY50", start_wall, throttle_state
                )
                if len(nifty_raw) >= MIN_COMPLETE_BARS:
                    save_cached_df("NIFTY50", nifty_raw)
                    print(f"  [Saved Cache] NIFTY50: {len(nifty_raw)} bars")
                else:
                    print(f"  [Warn] NIFTY50 incomplete ({len(nifty_raw)} bars).")

            for idx, sym in enumerate(missing_stocks, start=1):
                tok = eq_token_map.get(f"{sym}-EQ")
                if not tok:
                    print(f"  [{idx:02d}/{len(missing_stocks)}] {sym}-EQ token not found; skipping.")
                    continue
                raw = fetch_5m_paginated(
                    smart_api, "NSE", tok, sym, start_wall, throttle_state
                )
                if len(raw) >= MIN_COMPLETE_BARS:
                    save_cached_df(sym, raw)
                    cached_stocks[sym] = raw
                    print(f"  [Saved Cache {idx:02d}/{len(missing_stocks)}] {sym}: {len(raw)} bars")
                else:
                    print(f"  [Warn {idx:02d}/{len(missing_stocks)}] {sym}: incomplete ({len(raw)} bars); will retry next run.")

        except ThrottleAbort as ta:
            done_cnt = sum(1 for df in cached_stocks.values() if not df.empty)
            print("\n" + "=" * 74)
            print(f"[GRACEFUL CHECKPOINT] {ta}")
            print(f"Progress saved to cache: NIFTY50={'OK' if not nifty_raw.empty else 'PENDING'} | Stocks={done_cnt}/{len(UNIVERSE_25)}")
            print("Wait 10-15 minutes for SmartAPI's rate-limit window to clear, then click 'Run workflow' again.")
            print("The next run will resume from cache and ONLY fetch the remaining stocks!")
            print("=" * 74)
            return

    ready_stocks = {sym: df for sym, df in cached_stocks.items() if not df.empty}
    if nifty_raw.empty or len(ready_stocks) < 20:
        print(f"\n[CHECKPOINT] Only {len(ready_stocks)}/{len(UNIVERSE_25)} stocks cached (NIFTY={'OK' if not nifty_raw.empty else 'MISSING'}).")
        print("Re-run workflow in 10-15 minutes to download the remaining missing symbols from cache.")
        return

    print(f"\nAll data ready from cache! Running 2-Year Walk-Forward Simulation on {len(ready_stocks)} stocks...")
    nifty_5m = prepare_nifty_5m(nifty_raw)
    nifty_by_day = {d: g for d, g in nifty_5m.groupby("Date_str")}

    stock_5m = {}
    stock_by_day = {}
    for sym, raw in ready_stocks.items():
        ind_df = add_5m_indicators(raw)
        stock_5m[sym] = ind_df
        stock_by_day[sym] = {d: g for d, g in ind_df.groupby("Date_str")}

    rvol_table, split_days = build_rvol_and_gap_maps(stock_5m)
    all_dates = sorted(d for d in rvol_table.keys() if len(rvol_table[d]) >= 12)
    if len(all_dates) < 120:
        raise RuntimeError(f"Too few valid trading days ({len(all_dates)}).")

    first_dt = pd.Timestamp(all_dates[0])
    wf_start_str = (first_dt + pd.Timedelta(days=SCREENER_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    eval_dates = [d for d in all_dates if d >= wf_start_str]
    mid_idx = len(eval_dates) // 2
    split_date = eval_dates[mid_idx]

    print(f"Loaded {len(stock_5m)}/{len(UNIVERSE_25)} stocks | Split-guard skips: {len(split_days)}")
    print(f"Screener Warmup: {all_dates[0]} to {wf_start_str} | Walk-Forward OOS Window: {eval_dates[0]} to {eval_dates[-1]} ({len(eval_dates)} trading days)")

    print("\nPrecomputing rule engines across all stocks...")
    raw_v6_1110      = precompute_universe_trades(stock_by_day, nifty_by_day, rvol_table, all_dates, cutoff_time="11:10", use_nifty_regime=False, min_risk_pct=0.000, no_tp1_partial=False)
    raw_v7_1015_n    = precompute_universe_trades(stock_by_day, nifty_by_day, rvol_table, all_dates, cutoff_time="10:15", use_nifty_regime=True,  min_risk_pct=0.000, no_tp1_partial=False)
    raw_v7_1015_raw  = precompute_universe_trades(stock_by_day, nifty_by_day, rvol_table, all_dates, cutoff_time="10:15", use_nifty_regime=False, min_risk_pct=0.000, no_tp1_partial=False)
    raw_v7_fric_fix  = precompute_universe_trades(stock_by_day, nifty_by_day, rvol_table, all_dates, cutoff_time="10:15", use_nifty_regime=True,  min_risk_pct=0.008, no_tp1_partial=True)

    wf_baskets_gate = build_monthly_walkforward_baskets(raw_v7_1015_raw, eval_dates, top_k=SCREENER_TOP_K, require_quality_gate=True)
    wf_baskets_top10 = build_monthly_walkforward_baskets(raw_v7_1015_raw, eval_dates, top_k=SCREENER_TOP_K, require_quality_gate=False)

    avg_pass_sz = np.mean([len(v) for v in wf_baskets_gate.values()]) if wf_baskets_gate else 0.0
    print(f"Walk-Forward Monthly Screener: {len(wf_baskets_gate)} months | Avg PASS basket size: {avg_pass_sz:.1f} stocks")

    configs = [
        ("1_Blind_RVOL_v6_1110",       raw_v6_1110,     None,             6),
        ("2_Blind_RVOL_v7_1015Nifty",  raw_v7_1015_n,   None,             6),
        ("3_WF_Top10_v7_NoNifty",      raw_v7_1015_raw, wf_baskets_top10, 6),
        ("4_WF_Top10_v7_Nifty",        raw_v7_1015_n,   wf_baskets_top10, 6),
        ("5_WF_GatePASS_v7_Nifty",     raw_v7_1015_n,   wf_baskets_gate,  6),
        ("6_WF_Top10_v7_Risk08_NoTP1", raw_v7_fric_fix, wf_baskets_top10, 6),
        ("7_Blind_v7_Risk08_NoTP1",    raw_v7_fric_fix, None,             6),
    ]

    all_rows, m1_rows, m2_rows, stability_rows = [], [], [], []

    for name, raw_df, baskets, top_rv in configs:
        tdf = filter_trades_by_strategy(raw_df, rvol_table, eval_dates, baskets, daily_top_rvol=top_rv)
        if not tdf.empty:
            tdf.to_csv(f"Audit_WF2Yr_{name}.csv", index=False)

        s_all = calc_stats(tdf)
        s_all["Strategy"] = name
        all_rows.append(s_all)

        m1 = pick_max_n(tdf, 1)
        s_m1 = calc_stats(m1)
        s_m1["Strategy"] = name
        m1_rows.append(s_m1)

        m2 = pick_max_n(tdf, 2)
        s_m2 = calc_stats(m2)
        s_m2["Strategy"] = name
        m2_rows.append(s_m2)

        m1_h1 = calc_stats(m1[m1["Date"] < split_date]) if not m1.empty else calc_stats(pd.DataFrame())
        m1_h2 = calc_stats(m1[m1["Date"] >= split_date]) if not m1.empty else calc_stats(pd.DataFrame())
        no3 = m1.sort_values("Net_PnL_50k", ascending=False).iloc[3:] if len(m1) > 3 else pd.DataFrame()
        s_no3 = calc_stats(no3)

        stability_rows.append({
            "Strategy": name,
            "H1_PF": m1_h1["PF"], "H1_Net": m1_h1["Net"],
            "H2_PF": m1_h2["PF"], "H2_Net": m1_h2["Net"],
            "exTop3_PF": s_no3["PF"], "exTop3_Net": s_no3["Net"],
        })

    cols = ["Strategy", "Trades", "Days", "WR", "PF", "Net", "MaxDD", "AvgR"]
    print("\n================ WALK-FORWARD 2-YR: ALL SIGNALS (@ ₹50k 1x) ================")
    print(pd.DataFrame(all_rows)[cols].to_string(index=False))

    print("\n================ WALK-FORWARD 2-YR: MAX 1/DAY (@ ₹50k 1x) ================")
    print(pd.DataFrame(m1_rows)[cols].to_string(index=False))

    print("\n================ WALK-FORWARD 2-YR: MAX 2/DAY (@ ₹50k 1x) ================")
    print(pd.DataFrame(m2_rows)[cols].to_string(index=False))

    print("\n================ MAX 1/DAY STABILITY: HALF 1 vs HALF 2 & EX-TOP3 ================")
    print(pd.DataFrame(stability_rows).to_string(index=False))


if __name__ == "__main__":
    main()
