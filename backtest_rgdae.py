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
# CONFIGURATION & 35-STOCK LIQUID NSE CASH UNIVERSE
# ==============================================================================
UNIVERSE_SYMBOLS = [
    "SHRIRAMFIN-EQ", "POLICYBZR-EQ", "JINDALSTEL-EQ", "CDSL-EQ", "BAJFINANCE-EQ",
    "TRENT-EQ", "TATASTEEL-EQ", "SBIN-EQ", "RELIANCE-EQ", "ICICIBANK-EQ",
    "AXISBANK-EQ", "VEDL-EQ", "M&M-EQ", "INFY-EQ", "DLF-EQ",
    "ADANIENT-EQ", "INDUSINDBK-EQ", "HINDALCO-EQ", "HAL-EQ", "BEL-EQ",
    "BHARTIARTL-EQ", "LT-EQ", "TATAMOTORS-EQ", "SUNPHARMA-EQ", "TCS-EQ",
    "KOTAKBANK-EQ", "HDFCBANK-EQ", "BAJAJFINSV-EQ", "ADANIPORTS-EQ", "POWERGRID-EQ",
    "NTPC-EQ", "COALINDIA-EQ", "ONGC-EQ", "BPCL-EQ", "TVSMOTOR-EQ",
]

NIFTY_TOKEN = "99926000"
SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)

# Execution & Friction Constants (Strict & Honest)
ROUND_TRIP_FRICTION = 0.0015  # 0.15% total (statutory + brokerage + slippage)
SIDE_FRICTION = ROUND_TRIP_FRICTION / 2.0
MAX_CONCURRENT_POS = 3
MAX_LEVERAGE = 3.0            # Conservative MIS cap (NSE MIS allows ~4-5x)
DAILY_LOSS_LIMIT_PCT = 2.0


# ==============================================================================
# ANGEL ONE SMARTAPI DATA PIPELINE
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
            time.sleep(1.25)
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
                    time.sleep(6.0 * (attempt + 1))
            except Exception as e:
                last_err = str(e)
                time.sleep(6.0 * (attempt + 1))

        if not success:
            print(f"[WARN] Failed chunk {cur_start.date()} -> {cur_end.date()} for {symbol}: {last_err[:70]}")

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

    # 15m ATR(14)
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
    orb["orb_mid"] = (orb["orb_high"] + orb["orb_low"]) / 2.0
    orb["orb_body_ratio"] = np.where(
        orb["orb_range"] > 0, (orb["orb_close"] - orb["orb_open"]).abs() / orb["orb_range"], 0.0
    )
    orb["orb_dir"] = np.where(orb["orb_close"] > orb["orb_open"], 1, -1)

    # Strictly lagged Daily OHLC, Daily 20-EMA, Daily ATR(14), Open RVOL, Gap%
    daily = df.groupby("date").agg(
        d_open=("open", "first"),
        d_high=("high", "max"),
        d_low=("low", "min"),
        d_close=("close", "last"),
    )
    daily = daily.join(orb[["orb_vol"]])
    daily["prev_close"] = daily["d_close"].shift(1)

    d_tr = pd.concat(
        [
            daily["d_high"] - daily["d_low"],
            (daily["d_high"] - daily["prev_close"]).abs(),
            (daily["d_low"] - daily["prev_close"]).abs(),
        ],
        axis=1,
    ).max(axis=1)
    daily["d_atr"] = d_tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1)
    daily["d_atr_pct"] = (daily["d_atr"] / daily["prev_close"]) * 100.0
    daily["d_ema20"] = daily["d_close"].ewm(span=20, adjust=False).mean().shift(1)
    daily["d_trend"] = np.where(daily["prev_close"] > daily["d_ema20"], 1, -1)

    daily["avg_orb_vol20"] = daily["orb_vol"].shift(1).rolling(20, min_periods=5).mean()
    daily["open_rvol"] = np.where(
        daily["avg_orb_vol20"] > 0, daily["orb_vol"] / daily["avg_orb_vol20"], np.nan
    )
    daily["gap_pct"] = ((daily["d_open"] - daily["prev_close"]) / daily["prev_close"]) * 100.0

    merge_cols = ["prev_close", "d_open", "d_atr_pct", "d_trend", "open_rvol", "gap_pct"]
    df = df.merge(
        orb[["orb_high", "orb_low", "orb_mid", "orb_range", "orb_body_ratio", "orb_dir"]],
        on="date",
        how="left",
    )
    df = df.merge(daily[merge_cols], on="date", how="left")
    df = df.drop(columns=["_pv"])
    return df


# ==============================================================================
# LONG-ONLY ORB PORTFOLIO SIMULATOR
# ==============================================================================
class LongPosition:
    def __init__(self, symbol, entry_time, entry_price, stop_price, qty, midday_cut, be_at_r, trail_after_r, trail_atr):
        self.symbol = symbol
        self.entry_time = entry_time
        self.entry_price = entry_price
        self.initial_stop = stop_price
        self.stop_price = stop_price
        self.qty = qty
        self.risk_per_share = entry_price - stop_price
        self.midday_cut = midday_cut
        self.be_at_r = be_at_r
        self.trail_after_r = trail_after_r
        self.trail_atr = trail_atr
        self.best_price = entry_price
        self.trailing_active = False


def simulate_variant(variant, stock_dfs, index_df, initial_capital, risk_pct):
    idx_lookup = index_df.set_index("timestamp").to_dict("index")
    sym_lookups = {sym: df.set_index("timestamp").to_dict("index") for sym, df in stock_dfs.items()}

    all_dates = sorted(index_df["date"].unique())
    date_timestamps = index_df.groupby("date")["timestamp"].apply(list).to_dict()
    symbols = list(stock_dfs.keys())

    # Variant settings
    cfg = {
        "C1_BASE_LONG": {
            "min_rvol": 1.35, "gap_filter": False, "half_stop": False,
            "midday_cut": True, "be_at_r": None, "trail_after_r": 2.0, "trail_atr": 1.8,
        },
        "C2_GAP_FLOW": {
            "min_rvol": 1.60, "gap_filter": True, "half_stop": False,
            "midday_cut": True, "be_at_r": None, "trail_after_r": 2.0, "trail_atr": 1.8,
        },
        "C3_MID_ORB_STOP": {
            "min_rvol": 1.60, "gap_filter": True, "half_stop": True,
            "midday_cut": True, "be_at_r": None, "trail_after_r": 2.0, "trail_atr": 1.8,
        },
        "C4_BE_TRAIL_NO_CUT": {
            "min_rvol": 1.60, "gap_filter": True, "half_stop": False,
            "midday_cut": False, "be_at_r": 1.0, "trail_after_r": 1.5, "trail_atr": 1.6,
        },
    }[variant]

    equity = float(initial_capital)
    trades = []

    for cur_date in all_dates:
        day_start_equity = equity
        day_halted = False
        open_positions = {}
        traded_today = set()

        timestamps = date_timestamps.get(cur_date, [])
        for ts in timestamps:
            bar_time = ts.time()
            idx_bar = idx_lookup.get(ts)
            if idx_bar is None or pd.isna(idx_bar["d_trend"]):
                continue

            idx_intraday_bull = idx_bar["close"] > idx_bar["vwap"]
            idx_daily_bull = int(idx_bar["d_trend"]) == 1

            # --- A. MANAGE OPEN POSITIONS ---
            for sym in list(open_positions.keys()):
                pos = open_positions[sym]
                bar = sym_lookups[sym].get(ts)
                if bar is None:
                    continue

                pos.best_price = max(pos.best_price, bar["high"])
                exit_reason = None
                exit_price = None

                # 1. Hard EOD Flatten (15:00 bar close = 15:15 IST)
                if bar_time >= dtime(15, 0):
                    exit_reason = "EOD_FLATTEN"
                    exit_price = bar["close"]

                # 2. Stop-Loss / Trail-Stop
                elif bar["low"] <= pos.stop_price:
                    exit_reason = "TRAIL_STOP" if pos.trailing_active else "STOP_LOSS"
                    exit_price = min(bar["open"], pos.stop_price)

                # 3. 12:30 IST Midday Dead-Trade Cut
                elif pos.midday_cut and bar_time == dtime(12, 30):
                    if bar["close"] < pos.entry_price:
                        exit_reason = "MIDDAY_CUT"
                        exit_price = bar["close"]

                # 4. Breakeven / Trailing Stop updates
                if exit_reason is None:
                    fav_r = (pos.best_price - pos.entry_price) / pos.risk_per_share
                    if pos.be_at_r is not None and fav_r >= pos.be_at_r:
                        be_px = pos.entry_price * 1.002
                        if be_px > pos.stop_price:
                            pos.stop_price = be_px
                            pos.trailing_active = True
                    if pos.trail_after_r is not None and fav_r >= pos.trail_after_r:
                        be_px = pos.entry_price * 1.002
                        atr_trail = pos.best_price - (pos.trail_atr * bar["atr15"])
                        new_stop = max(pos.stop_price, be_px, atr_trail)
                        if new_stop > pos.stop_price:
                            pos.stop_price = new_stop
                            pos.trailing_active = True

                if exit_reason is not None:
                    gross = (exit_price - pos.entry_price) * pos.qty
                    fee = (pos.entry_price + exit_price) * pos.qty * SIDE_FRICTION
                    net_pnl = gross - fee
                    equity += net_pnl

                    r_mult = net_pnl / (pos.risk_per_share * pos.qty) if pos.risk_per_share * pos.qty > 0 else 0.0
                    trades.append(
                        {
                            "date": cur_date,
                            "year": cur_date.year,
                            "symbol": sym,
                            "pnl": round(net_pnl, 2),
                            "r_mult": round(r_mult, 3),
                            "reason": exit_reason,
                        }
                    )
                    del open_positions[sym]

                    if (day_start_equity - equity) / day_start_equity * 100.0 >= DAILY_LOSS_LIMIT_PCT:
                        day_halted = True

            # --- B. LONG-ONLY ORB STOP ENTRIES (RANKED BY HIGHEST RVOL) ---
            if (
                day_halted
                or not (dtime(9, 30) <= bar_time <= dtime(10, 30))
                or not (idx_daily_bull and idx_intraday_bull)
                or len(open_positions) >= MAX_CONCURRENT_POS
            ):
                continue

            # Rank all triggered candidates by open_rvol descending
            candidates = []
            for sym in symbols:
                if sym in open_positions or sym in traded_today:
                    continue
                bar = sym_lookups[sym].get(ts)
                if (
                    bar is None
                    or pd.isna(bar["open_rvol"])
                    or pd.isna(bar["d_atr_pct"])
                    or pd.isna(bar["gap_pct"])
                ):
                    continue
                if (
                    bar["orb_dir"] != 1
                    or bar["d_trend"] != 1
                    or bar["open_rvol"] < cfg["min_rvol"]
                    or bar["orb_body_ratio"] < 0.45
                    or bar["d_atr_pct"] < 1.8
                ):
                    continue
                if cfg["gap_filter"] and not (0.2 <= bar["gap_pct"] <= 3.0):
                    continue
                if bar["high"] >= bar["orb_high"]:
                    candidates.append((bar["open_rvol"], sym, bar))

            candidates.sort(key=lambda x: x[0], reverse=True)

            for rvol_val, sym, bar in candidates:
                if len(open_positions) >= MAX_CONCURRENT_POS:
                    break
                fill_px = max(bar["open"], bar["orb_high"])
                stop_px = bar["orb_mid"] if cfg["half_stop"] else bar["orb_low"]
                stop_dist = fill_px - stop_px
                stop_pct = stop_dist / fill_px
                min_stop = 0.004 if cfg["half_stop"] else 0.007
                if not (min_stop <= stop_pct <= 0.025):
                    continue

                qty = min(
                    int((equity * (risk_pct / 100.0)) / stop_dist),
                    int((equity * MAX_LEVERAGE) / fill_px),
                )
                if qty < 1:
                    continue

                # Conservative: if entry bar also breaches stop, record immediate stop-out
                if bar["low"] <= stop_px:
                    gross = (stop_px - fill_px) * qty
                    fee = (fill_px + stop_px) * qty * SIDE_FRICTION
                    net_pnl = gross - fee
                    equity += net_pnl
                    trades.append(
                        {
                            "date": cur_date,
                            "year": cur_date.year,
                            "symbol": sym,
                            "pnl": round(net_pnl, 2),
                            "r_mult": round(net_pnl / (stop_dist * qty), 3),
                            "reason": "STOP_LOSS",
                        }
                    )
                else:
                    open_positions[sym] = LongPosition(
                        sym,
                        ts,
                        fill_px,
                        stop_px,
                        qty,
                        midday_cut=cfg["midday_cut"],
                        be_at_r=cfg["be_at_r"],
                        trail_after_r=cfg["trail_after_r"],
                        trail_atr=cfg["trail_atr"],
                    )
                traded_today.add(sym)

    return pd.DataFrame(trades)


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
        stock_dfs[sym] = compute_features(raw)
        print(f"  -> {sym}: {len(stock_dfs[sym])} bars")

    if len(stock_dfs) < 10 or len(raw_nifty) < 500:
        raise RuntimeError("Insufficient market data loaded.")

    index_df = compute_features(raw_nifty)
    all_dates = sorted(index_df["date"].unique())
    split_date = all_dates[int(len(all_dates) * 0.60)]
    print(f"\n[v5 ORB LONG LAB] {len(all_dates)} Trading Days | {len(stock_dfs)} Stocks | IS < {split_date} | OOS >= {split_date}")

    variants = ["C1_BASE_LONG", "C2_GAP_FLOW", "C3_MID_ORB_STOP", "C4_BE_TRAIL_NO_CUT"]
    all_logs = []

    print("\n" + "=" * 96)
    print(f"{'VARIANT':<19} | {'TRADES':>6} | {'WR%':>5} | {'PF':>5} | {'AVG R':>7} | {'NET%':>8} | {'MAXDD':>7} | {'IS PF':>5} | {'OOS PF':>6}")
    print("-" * 96)

    store = {}
    for var in variants:
        tdf = simulate_variant(var, stock_dfs, index_df, args.capital, args.risk)
        full = calc_metrics(tdf, args.capital)
        is_m = calc_metrics(tdf[tdf["date"] < split_date], args.capital) if not tdf.empty else calc_metrics(tdf, args.capital)
        oos_m = calc_metrics(tdf[tdf["date"] >= split_date], args.capital) if not tdf.empty else calc_metrics(tdf, args.capital)
        store[var] = (tdf, full, is_m, oos_m)

        print(
            f"{var:<19} | {full['n']:>6d} | {full['wr']:>5.1f} | {full['pf']:>5.2f} | "
            f"{full['avg_r']:>+6.3f}R | {full['net_pct']:>+7.2f}% | {full['max_dd']:>6.2f}% | "
            f"{is_m['pf']:>5.2f} | {oos_m['pf']:>6.2f}"
        )

        if not tdf.empty:
            tdf["variant"] = var
            all_logs.append(tdf)

    print("=" * 96)

    for var, (tdf, full, is_m, oos_m) in store.items():
        if tdf.empty:
            continue
        print(f"\n>>> DETAIL: {var} (IS Net: {is_m['net_pct']:+.2f}% | OOS Net: {oos_m['net_pct']:+.2f}%)")
        for yr, grp in tdf.groupby("year"):
            ym = calc_metrics(grp, args.capital)
            print(f"    {yr} : N={ym['n']:3d} | WR={ym['wr']:5.1f}% | PF={ym['pf']:4.2f} | AvgR={ym['avg_r']:+.3f}R | Net={ym['net_pct']:+.2f}%")

        n_strip = max(1, math.ceil(len(tdf) * 0.05))
        no_top5 = tdf.sort_values("pnl", ascending=False).iloc[n_strip:]
        om = calc_metrics(no_top5, args.capital)
        print(f"    Outlier-Stripped (-Top {n_strip}): PF={om['pf']:.2f} | AvgR={om['avg_r']:+.3f}R | Net={om['net_pct']:+.2f}%")

        ex = tdf.groupby("reason").agg(count=("pnl", "count"), avg_r=("r_mult", "mean"), net=("pnl", "sum"))
        print(ex.to_string())

    if all_logs:
        pd.concat(all_logs, ignore_index=True).to_csv("rgdae_trades.csv", index=False)
        print("\n[SAVED] rgdae_trades.csv (v5 lab)")


if __name__ == "__main__":
    main()
