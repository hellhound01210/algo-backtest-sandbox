import os
import time
import math
import argparse
import requests
import pyotp
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, time as dtime
from SmartApi import SmartConnect

# ==============================================================================
# CONFIGURATION & 20-STOCK LIQUID NSE CASH UNIVERSE
# ==============================================================================
UNIVERSE_SYMBOLS = [
    "SHRIRAMFIN-EQ",
    "POLICYBZR-EQ",
    "JINDALSTEL-EQ",
    "CDSL-EQ",
    "BAJFINANCE-EQ",
    "TRENT-EQ",
    "TATASTEEL-EQ",
    "SBIN-EQ",
    "RELIANCE-EQ",
    "ICICIBANK-EQ",
    "AXISBANK-EQ",
    "VEDL-EQ",
    "M&M-EQ",
    "INFY-EQ",
    "DLF-EQ",
    "ADANIENT-EQ",
    "INDUSINDBK-EQ",
    "HINDALCO-EQ",
    "HAL-EQ",
    "BEL-EQ",
]

NIFTY_TOKEN = "99926000"
SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)

# Execution & Friction Constants (Strict & Honest)
ROUND_TRIP_FRICTION = 0.0015  # 0.15% total (statutory + brokerage + slippage)
SIDE_FRICTION = ROUND_TRIP_FRICTION / 2.0
MAX_CONCURRENT_POS = 2
MAX_LEVERAGE = 2.0
DAILY_LOSS_LIMIT_PCT = 2.0


# ==============================================================================
# ANGEL ONE SMARTAPI DATA PIPELINE (RATE-LIMIT SAFE)
# ==============================================================================
def get_env_any(*keys):
    for k in keys:
        val = os.getenv(k)
        if val:
            return val.strip()
    raise RuntimeError(f"Missing required environment variable. Checked: {keys}")


def connect_angel():
    api_key = get_env_any("ANGEL_HIST_API_KEY", "ANGEL_API_KEY")
    client_id = get_env_any("ANGEL_CLIENT_CODE", "ANGEL_CLIENT_ID")
    password = get_env_any("ANGEL_PASSWORD", "ANGEL_PIN")
    totp_secret = get_env_any("ANGEL_TOTP_SECRET")

    smart = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret).now()
    data = smart.generateSession(client_id, password, totp)
    if not data or not data.get("status"):
        raise RuntimeError(f"Angel One login failed: {data}")
    print(f"[AUTH] Logged in successfully as {client_id}")
    return smart


def fetch_token_map(symbols):
    print("[SCRIP] Fetching Angel One Scrip Master...")
    resp = requests.get(SCRIP_MASTER_URL, timeout=30)
    resp.raise_for_status()
    scrips = resp.json()
    target_set = set(symbols)
    token_map = {}
    for row in scrips:
        if row.get("exch_seg") == "NSE" and row.get("symbol") in target_set:
            token_map[row["symbol"]] = row["token"]
    return token_map


def fetch_historical_15m(smart, symbol, token, total_days):
    """Paginates Angel One 15-minute data in 180-day chunks with strict rate-limit protection."""
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=total_days)
    chunk_days = 180

    all_rows = []
    cur_start = start_dt

    while cur_start < end_dt:
        cur_end = min(cur_start + timedelta(days=chunk_days), end_dt)
        params = {
            "exchange": "NSE",
            "symboltoken": str(token),
            "interval": "FIFTEEN_MINUTE",
            "fromdate": cur_start.strftime("%Y-%m-%d 09:15"),
            "todate": cur_end.strftime("%Y-%m-%d 15:30"),
        }

        success = False
        last_err = ""
        for attempt in range(6):
            time.sleep(1.1)  # Stay well below Angel One rate limits
            try:
                res = smart.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    all_rows.extend(res["data"])
                    success = True
                    break
                elif res and res.get("status") and not res.get("data"):
                    success = True
                    break
                else:
                    last_err = str(res)
                    time.sleep(5.0 * (attempt + 1))
            except Exception as e:
                last_err = str(e)
                time.sleep(5.0 * (attempt + 1))

        if not success:
            print(f"[WARN] Failed chunk {cur_start.date()} -> {cur_end.date()} for {symbol}: {last_err[:90]}")

        cur_start = cur_end + timedelta(days=1)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])

    t = df["timestamp"].dt.time
    df = df[(t >= dtime(9, 15)) & (t <= dtime(15, 15))].reset_index(drop=True)
    return df


# ==============================================================================
# ZERO-LOOKAHEAD MULTI-TIMEFRAME FEATURE ENGINEERING
# ==============================================================================
def compute_features(df):
    df = df.copy()
    df["date"] = df["timestamp"].dt.date
    df["time"] = df["timestamp"].dt.time

    # 15-minute ATR(14)
    prev_c = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_c).abs(),
            (df["low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr15"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["vol_ma20"] = df["volume"].shift(1).rolling(20, min_periods=10).mean()

    # Daily resetting VWAP
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    df["_pv"] = typical * df["volume"]
    grp = df.groupby("date", sort=False)
    cum_v = grp["volume"].cumsum()
    cum_pv = grp["_pv"].cumsum()
    df["vwap"] = np.where(cum_v > 0, cum_pv / cum_v, typical)

    # First 15m bar (Opening Range 09:15-09:30)
    orb = (
        df[df["time"] == dtime(9, 15)]
        .groupby("date")
        .agg(
            orb_open=("open", "first"),
            orb_high=("high", "max"),
            orb_low=("low", "min"),
            orb_close=("close", "last"),
            orb_vol=("volume", "sum"),
        )
    )
    orb["orb_range"] = orb["orb_high"] - orb["orb_low"]
    orb["orb_body_ratio"] = np.where(
        orb["orb_range"] > 0, (orb["orb_close"] - orb["orb_open"]).abs() / orb["orb_range"], 0.0
    )
    orb["orb_dir"] = np.where(
        orb["orb_close"] > orb["orb_open"], 1, np.where(orb["orb_close"] < orb["orb_open"], -1, 0)
    )

    # Strictly lagged Daily OHLC, Daily 20-EMA, Daily ATR(14), PDH, PDL, Open RVOL
    daily = df.groupby("date").agg(
        d_open=("open", "first"),
        d_high=("high", "max"),
        d_low=("low", "min"),
        d_close=("close", "last"),
    )
    daily = daily.join(orb[["orb_vol"]])
    daily["prev_close"] = daily["d_close"].shift(1)
    daily["pdh"] = daily["d_high"].shift(1)
    daily["pdl"] = daily["d_low"].shift(1)

    d_tr = pd.concat(
        [
            daily["d_high"] - daily["d_low"],
            (daily["d_high"] - daily["prev_close"]).abs(),
            (daily["d_low"] - daily["prev_close"]).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # Shift Daily ATR and Daily EMA by 1 day so intraday bars ONLY see completed prior days
    daily["d_atr"] = d_tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1)
    daily["d_atr_pct"] = (daily["d_atr"] / daily["prev_close"]) * 100.0
    daily["d_ema20"] = daily["d_close"].ewm(span=20, adjust=False).mean().shift(1)
    daily["d_trend"] = np.where(daily["prev_close"] > daily["d_ema20"], 1, -1)

    daily["avg_orb_vol20"] = daily["orb_vol"].shift(1).rolling(20, min_periods=5).mean()
    daily["open_rvol"] = np.where(
        daily["avg_orb_vol20"] > 0, daily["orb_vol"] / daily["avg_orb_vol20"], np.nan
    )
    daily["gap_pct"] = ((daily["d_open"] - daily["prev_close"]) / daily["prev_close"]) * 100.0

    merge_cols = [
        "pdh", "pdl", "prev_close", "d_open", "d_atr", "d_atr_pct", "d_trend", "open_rvol", "gap_pct"
    ]
    df = df.merge(orb[["orb_high", "orb_low", "orb_range", "orb_body_ratio", "orb_dir"]], on="date", how="left")
    df = df.merge(daily[merge_cols], on="date", how="left")
    df = df.drop(columns=["_pv"])
    return df, daily


# ==============================================================================
# SHARED PORTFOLIO SIMULATOR FOR ANY ARCHETYPE
# ==============================================================================
class Position:
    def __init__(self, symbol, side, entry_time, entry_price, stop_price, target_price, qty, trail_after_r=None, trail_atr=None):
        self.symbol = symbol
        self.side = side
        self.entry_time = entry_time
        self.entry_price = entry_price
        self.stop_price = stop_price
        self.target_price = target_price
        self.qty = qty
        self.risk_per_share = abs(entry_price - stop_price)
        self.trail_after_r = trail_after_r
        self.trail_atr = trail_atr
        self.best_price = entry_price


def simulate_archetype(arch_name, stock_dfs, index_df, initial_capital, risk_pct):
    idx_lookup = index_df.set_index("timestamp").to_dict("index")
    sym_lookups = {sym: df.set_index("timestamp").to_dict("index") for sym, df in stock_dfs.items()}
    sym_prev_lookup = {}
    for sym, df in stock_dfs.items():
        sh = df.shift(1)
        sh["timestamp"] = df["timestamp"]
        sym_prev_lookup[sym] = sh.set_index("timestamp").to_dict("index")

    all_dates = sorted(index_df["date"].unique())
    date_timestamps = index_df.groupby("date")["timestamp"].apply(list).to_dict()
    symbols = list(stock_dfs.keys())

    equity = float(initial_capital)
    trades = []
    daily_records = []

    for cur_date in all_dates:
        day_start_equity = equity
        day_halted = False
        open_positions = {}
        traded_today = set()
        day_trades = 0

        timestamps = date_timestamps.get(cur_date, [])
        for ts in timestamps:
            bar_time = ts.time()
            idx_bar = idx_lookup.get(ts)
            if idx_bar is None:
                continue
            idx_dir = 1 if idx_bar["close"] > idx_bar["vwap"] else -1

            # --- A. MANAGE OPEN POSITIONS ---
            for sym in list(open_positions.keys()):
                pos = open_positions[sym]
                bar = sym_lookups[sym].get(ts)
                if bar is None:
                    continue

                if pos.side == 1:
                    pos.best_price = max(pos.best_price, bar["high"])
                else:
                    pos.best_price = min(pos.best_price, bar["low"])

                exit_reason = None
                exit_price = None

                # 1. Hard EOD Flatten (15:00 bar close = 15:15 IST)
                if bar_time >= dtime(15, 0):
                    exit_reason = "EOD_FLATTEN"
                    exit_price = bar["close"]

                # 2. Stop-Loss (evaluated before target)
                elif pos.side == 1 and bar["low"] <= pos.stop_price:
                    exit_reason = "STOP_LOSS"
                    exit_price = min(bar["open"], pos.stop_price)
                elif pos.side == -1 and bar["high"] >= pos.stop_price:
                    exit_reason = "STOP_LOSS"
                    exit_price = max(bar["open"], pos.stop_price)

                # 3. Fixed Target (if set)
                elif pos.target_price is not None:
                    if pos.side == 1 and bar["high"] >= pos.target_price:
                        exit_reason = "TARGET"
                        exit_price = pos.target_price
                    elif pos.side == -1 and bar["low"] <= pos.target_price:
                        exit_reason = "TARGET"
                        exit_price = pos.target_price

                # 4. Optional Trailing Stop only after strong favorable excursion
                if exit_reason is None and pos.trail_after_r is not None:
                    fav_r = ((pos.best_price - pos.entry_price) * pos.side) / pos.risk_per_share
                    if fav_r >= pos.trail_after_r:
                        be_stop = pos.entry_price * (1.0 + pos.side * 0.002)
                        atr_trail = pos.best_price - pos.side * (pos.trail_atr * bar["atr15"])
                        if pos.side == 1:
                            pos.stop_price = max(pos.stop_price, be_stop, atr_trail)
                        else:
                            pos.stop_price = min(pos.stop_price, be_stop, atr_trail)

                if exit_reason is not None:
                    gross = (exit_price - pos.entry_price) * pos.side * pos.qty
                    fee = (pos.entry_price + exit_price) * pos.qty * SIDE_FRICTION
                    net_pnl = gross - fee
                    equity += net_pnl
                    day_trades += 1

                    r_mult = net_pnl / (pos.risk_per_share * pos.qty) if pos.risk_per_share * pos.qty > 0 else 0.0
                    trades.append(
                        {
                            "date": cur_date,
                            "year": cur_date.year,
                            "symbol": sym,
                            "side": "LONG" if pos.side == 1 else "SHORT",
                            "pnl": round(net_pnl, 2),
                            "r_mult": round(r_mult, 3),
                            "reason": exit_reason,
                        }
                    )
                    del open_positions[sym]

                    if (day_start_equity - equity) / day_start_equity * 100.0 >= DAILY_LOSS_LIMIT_PCT:
                        day_halted = True

            # --- B. ARCHETYPE ENTRY SIGNALS ---
            if day_halted or len(open_positions) >= MAX_CONCURRENT_POS:
                continue

            # ------------------------------------------------------------------
            # ARCHETYPE 3: 09:45 CROSS-SECTIONAL RELATIVE STRENGTH (LEADER/LAGGARD)
            # ------------------------------------------------------------------
            if arch_name == "A3_RS_LEADER":
                if bar_time != dtime(9, 45):
                    continue
                scores = []
                for sym in symbols:
                    bar = sym_lookups[sym].get(ts)
                    if bar is None or pd.isna(bar["d_atr"]) or bar["d_atr"] <= 0 or pd.isna(bar["pdh"]):
                        continue
                    ret_atr = (bar["close"] - bar["d_open"]) / bar["d_atr"]
                    scores.append((sym, ret_atr, bar))
                if len(scores) < 5:
                    continue
                scores.sort(key=lambda x: x[1], reverse=True)

                # Long #1 Leader
                top_sym, top_score, top_bar = scores[0]
                if (
                    len(open_positions) < MAX_CONCURRENT_POS
                    and top_score >= 0.35
                    and top_bar["close"] > top_bar["vwap"]
                    and top_bar["close"] > top_bar["pdh"]
                    and top_bar["d_trend"] == 1
                    and idx_dir == 1
                ):
                    entry_px = top_bar["close"]
                    stop_px = entry_px - max(2.0 * top_bar["atr15"], 0.012 * entry_px)
                    stop_dist = entry_px - stop_px
                    qty = min(int((equity * (risk_pct / 100.0)) / stop_dist), int((equity * MAX_LEVERAGE) / entry_px))
                    if qty >= 1:
                        open_positions[top_sym] = Position(top_sym, 1, ts, entry_px, stop_px, None, qty, trail_after_r=2.0, trail_atr=1.8)
                        traded_today.add(top_sym)

                # Short #1 Laggard
                bot_sym, bot_score, bot_bar = scores[-1]
                if (
                    len(open_positions) < MAX_CONCURRENT_POS
                    and bot_score <= -0.35
                    and bot_bar["close"] < bot_bar["vwap"]
                    and bot_bar["close"] < bot_bar["pdl"]
                    and bot_bar["d_trend"] == -1
                    and idx_dir == -1
                ):
                    entry_px = bot_bar["close"]
                    stop_px = entry_px + max(2.0 * bot_bar["atr15"], 0.012 * entry_px)
                    stop_dist = stop_px - entry_px
                    qty = min(int((equity * (risk_pct / 100.0)) / stop_dist), int((equity * MAX_LEVERAGE) / entry_px))
                    if qty >= 1:
                        open_positions[bot_sym] = Position(bot_sym, -1, ts, entry_px, stop_px, None, qty, trail_after_r=2.0, trail_atr=1.8)
                        traded_today.add(bot_sym)
                continue

            # Loop over symbols for Archetypes 1, 2, 4
            for sym in symbols:
                if len(open_positions) >= MAX_CONCURRENT_POS or sym in open_positions or sym in traded_today:
                    continue

                bar = sym_lookups[sym].get(ts)
                prev = sym_prev_lookup[sym].get(ts)
                if (
                    bar is None
                    or prev is None
                    or pd.isna(bar["atr15"])
                    or pd.isna(bar["pdh"])
                    or pd.isna(bar["open_rvol"])
                    or bar["atr15"] <= 0
                ):
                    continue

                # --------------------------------------------------------------
                # ARCHETYPE 1: ZARATTINI-STYLE PURE ORB-TO-EOD
                # --------------------------------------------------------------
                if arch_name == "A1_ORB_EOD":
                    if not (dtime(9, 30) <= bar_time <= dtime(10, 30)):
                        continue
                    if bar["open_rvol"] < 1.4 or bar["orb_body_ratio"] < 0.50 or bar["d_atr_pct"] < 1.8:
                        continue
                    stop_dist = bar["orb_range"]
                    stop_pct = stop_dist / bar["close"]
                    if not (0.008 <= stop_pct <= 0.025):
                        continue

                    # Long ORB Break (aligned with green 09:15 bar, Daily 20-EMA, Nifty VWAP)
                    if (
                        bar["orb_dir"] == 1
                        and bar["d_trend"] == 1
                        and idx_dir == 1
                        and bar["high"] > bar["orb_high"]
                        and bar["close"] > bar["orb_high"]
                    ):
                        entry_px = bar["close"]
                        stop_px = bar["orb_low"]
                        qty = min(int((equity * (risk_pct / 100.0)) / (entry_px - stop_px)), int((equity * MAX_LEVERAGE) / entry_px))
                        if qty >= 1:
                            open_positions[sym] = Position(sym, 1, ts, entry_px, stop_px, None, qty, trail_after_r=2.5, trail_atr=2.0)
                            traded_today.add(sym)

                    # Short ORB Break
                    elif (
                        bar["orb_dir"] == -1
                        and bar["d_trend"] == -1
                        and idx_dir == -1
                        and bar["low"] < bar["orb_low"]
                        and bar["close"] < bar["orb_low"]
                    ):
                        entry_px = bar["close"]
                        stop_px = bar["orb_high"]
                        qty = min(int((equity * (risk_pct / 100.0)) / (stop_px - entry_px)), int((equity * MAX_LEVERAGE) / entry_px))
                        if qty >= 1:
                            open_positions[sym] = Position(sym, -1, ts, entry_px, stop_px, None, qty, trail_after_r=2.5, trail_atr=2.0)
                            traded_today.add(sym)

                # --------------------------------------------------------------
                # ARCHETYPE 2: PREVIOUS DAY HIGH/LOW (PDH/PDL) BREAKOUT
                # --------------------------------------------------------------
                elif arch_name == "A2_PDH_PDL_BO":
                    if not (dtime(9, 30) <= bar_time <= dtime(12, 30)):
                        continue
                    if pd.isna(bar["vol_ma20"]) or bar["volume"] < 1.3 * bar["vol_ma20"]:
                        continue

                    if (
                        bar["d_trend"] == 1
                        and idx_dir == 1
                        and bar["close"] > bar["pdh"]
                        and prev["close"] <= bar["pdh"]
                        and bar["close"] > bar["vwap"]
                    ):
                        entry_px = bar["close"]
                        stop_px = entry_px - max(2.0 * bar["atr15"], 0.012 * entry_px)
                        stop_dist = entry_px - stop_px
                        qty = min(int((equity * (risk_pct / 100.0)) / stop_dist), int((equity * MAX_LEVERAGE) / entry_px))
                        if qty >= 1:
                            open_positions[sym] = Position(sym, 1, ts, entry_px, stop_px, entry_px + 3.0 * stop_dist, qty)
                            traded_today.add(sym)

                    elif (
                        bar["d_trend"] == -1
                        and idx_dir == -1
                        and bar["close"] < bar["pdl"]
                        and prev["close"] >= bar["pdl"]
                        and bar["close"] < bar["vwap"]
                    ):
                        entry_px = bar["close"]
                        stop_px = entry_px + max(2.0 * bar["atr15"], 0.012 * entry_px)
                        stop_dist = stop_px - entry_px
                        qty = min(int((equity * (risk_pct / 100.0)) / stop_dist), int((equity * MAX_LEVERAGE) / entry_px))
                        if qty >= 1:
                            open_positions[sym] = Position(sym, -1, ts, entry_px, stop_px, entry_px - 3.0 * stop_dist, qty)
                            traded_today.add(sym)

                # --------------------------------------------------------------
                # ARCHETYPE 4: FAILED BREAKOUT / LIQUIDITY SWEEP REVERSAL
                # --------------------------------------------------------------
                elif arch_name == "A4_LIQ_SWEEP":
                    if not (dtime(9, 45) <= bar_time <= dtime(13, 0)):
                        continue

                    # Bearish Sweep of PDH (bull trap -> short)
                    if (
                        (prev["high"] > bar["pdh"] or bar["high"] > bar["pdh"])
                        and bar["close"] < bar["pdh"]
                        and bar["close"] < bar["open"]
                        and bar["close"] < prev["low"]
                    ):
                        entry_px = bar["close"]
                        stop_px = max(prev["high"], bar["high"]) + 0.5 * bar["atr15"]
                        stop_dist = stop_px - entry_px
                        if stop_dist / entry_px >= 0.008:
                            qty = min(int((equity * (risk_pct / 100.0)) / stop_dist), int((equity * MAX_LEVERAGE) / entry_px))
                            if qty >= 1:
                                open_positions[sym] = Position(sym, -1, ts, entry_px, stop_px, entry_px - 2.5 * stop_dist, qty)
                                traded_today.add(sym)

                    # Bullish Sweep of PDL (bear trap -> long)
                    elif (
                        (prev["low"] < bar["pdl"] or bar["low"] < bar["pdl"])
                        and bar["close"] > bar["pdl"]
                        and bar["close"] > bar["open"]
                        and bar["close"] > prev["high"]
                    ):
                        entry_px = bar["close"]
                        stop_px = min(prev["low"], bar["low"]) - 0.5 * bar["atr15"]
                        stop_dist = entry_px - stop_px
                        if stop_dist / entry_px >= 0.008:
                            qty = min(int((equity * (risk_pct / 100.0)) / stop_dist), int((equity * MAX_LEVERAGE) / entry_px))
                            if qty >= 1:
                                open_positions[sym] = Position(sym, 1, ts, entry_px, stop_px, entry_px + 2.5 * stop_dist, qty)
                                traded_today.add(sym)

        daily_records.append({"date": cur_date, "equity": round(equity, 2), "trades": day_trades})

    return pd.DataFrame(trades), pd.DataFrame(daily_records)


# ==============================================================================
# DIAGNOSTIC METRICS & LEADERBOARD
# ==============================================================================
def calc_metrics(tdf, initial_cap):
    if tdf.empty:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "avg_r": 0.0, "net_pct": 0.0, "max_dd": 0.0}
    n = len(tdf)
    wins = tdf[tdf["pnl"] > 0]
    losses = tdf[tdf["pnl"] <= 0]
    gp = wins["pnl"].sum()
    gl = abs(losses["pnl"].sum())
    pf = gp / gl if gl > 0 else 9.99
    eq = initial_cap + tdf["pnl"].cumsum()
    dd = ((eq - eq.cummax()) / eq.cummax() * 100.0).min()
    return {
        "n": n,
        "wr": (len(wins) / n) * 100.0,
        "pf": pf,
        "avg_r": tdf["r_mult"].mean(),
        "net_pct": (tdf["pnl"].sum() / initial_cap) * 100.0,
        "max_dd": dd,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--capital", type=float, default=100000.0)
    parser.add_argument("--risk", type=float, default=0.75)
    args = parser.parse_args()

    smart = connect_angel()
    token_map = fetch_token_map(UNIVERSE_SYMBOLS)

    print(f"[DATA] Fetching {args.days} days of 15m data for NIFTY 50 & {len(token_map)} stocks...")
    raw_nifty = fetch_historical_15m(smart, "NIFTY50", NIFTY_TOKEN, args.days)

    stock_dfs = {}
    for sym, tok in token_map.items():
        raw = fetch_historical_15m(smart, sym, tok, args.days)
        if len(raw) < 500:
            print(f"[SKIP] {sym}: insufficient bars ({len(raw)})")
            continue
        feat_df, _ = compute_features(raw)
        stock_dfs[sym] = feat_df
        print(f"  -> {sym}: {len(feat_df)} bars")

    if len(stock_dfs) < 5 or len(raw_nifty) < 500:
        raise RuntimeError("Insufficient market data loaded.")

    index_df, _ = compute_features(raw_nifty)
    all_dates = sorted(index_df["date"].unique())
    split_date = all_dates[int(len(all_dates) * 0.60)]
    print(f"\n[TOURNAMENT] {len(all_dates)} Trading Days | IS < {split_date} | OOS >= {split_date}")

    archetypes = ["A1_ORB_EOD", "A2_PDH_PDL_BO", "A3_RS_LEADER", "A4_LIQ_SWEEP"]
    all_trade_logs = []

    print("\n" + "=" * 92)
    print(f"{'ARCHETYPE':<15} | {'TRADES':>6} | {'WR%':>5} | {'PF':>5} | {'AVG R':>7} | {'NET%':>8} | {'MAXDD':>7} | {'IS PF':>5} | {'OOS PF':>6}")
    print("-" * 92)

    results_store = {}
    for arch in archetypes:
        tdf, ddf = simulate_archetype(arch, stock_dfs, index_df, args.capital, args.risk)
        full = calc_metrics(tdf, args.capital)
        is_m = calc_metrics(tdf[tdf["date"] < split_date], args.capital) if not tdf.empty else calc_metrics(tdf, args.capital)
        oos_m = calc_metrics(tdf[tdf["date"] >= split_date], args.capital) if not tdf.empty else calc_metrics(tdf, args.capital)
        results_store[arch] = (tdf, ddf, full, is_m, oos_m)

        print(
            f"{arch:<15} | {full['n']:>6d} | {full['wr']:>5.1f} | {full['pf']:>5.2f} | "
            f"{full['avg_r']:>+6.3f}R | {full['net_pct']:>+7.2f}% | {full['max_dd']:>6.2f}% | "
            f"{is_m['pf']:>5.2f} | {oos_m['pf']:>6.2f}"
        )

        if not tdf.empty:
            tdf["archetype"] = arch
            all_trade_logs.append(tdf)

    print("=" * 92)

    # Detailed Breakdown per Archetype (Year-by-Year & Outlier Check)
    for arch, (tdf, ddf, full, is_m, oos_m) in results_store.items():
        if tdf.empty:
            continue
        print(f"\n>>> DETAIL: {arch} (IS Net: {is_m['net_pct']:+.2f}% | OOS Net: {oos_m['net_pct']:+.2f}%)")
        for yr, grp in tdf.groupby("year"):
            ym = calc_metrics(grp, args.capital)
            print(f"    {yr}: N={ym['n']:3d} | WR={ym['wr']:5.1f}% | PF={ym['pf']:4.2f} | AvgR={ym['avg_r']:+.3f}R | Net={ym['net_pct']:+.2f}%")

        n_strip = max(1, math.ceil(len(tdf) * 0.05))
        no_top5 = tdf.sort_values("pnl", ascending=False).iloc[n_strip:]
        om = calc_metrics(no_top5, args.capital)
        print(f"    Outlier-Stripped (-Top {n_strip}): PF={om['pf']:.2f} | AvgR={om['avg_r']:+.3f}R | Net={om['net_pct']:+.2f}%")

        ex = tdf.groupby("reason").agg(count=("pnl", "count"), avg_r=("r_mult", "mean"), net=("pnl", "sum"))
        print(ex.to_string())

    if all_trade_logs:
        pd.concat(all_trade_logs, ignore_index=True).to_csv("rgdae_trades.csv", index=False)
        print("\n[SAVED] rgdae_trades.csv (all 4 archetypes)")


if __name__ == "__main__":
    main()
