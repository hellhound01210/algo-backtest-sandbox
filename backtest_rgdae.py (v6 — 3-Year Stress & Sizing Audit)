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

MAX_CONCURRENT_POS = 3
MAX_LEVERAGE = 3.0


# ==============================================================================
# ANGEL ONE SMARTAPI DATA PIPELINE (195-DAY CHUNKS, RATE-LIMIT SAFE)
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
    chunk_days = 195  # Safely under Angel One's 200-day limit for 15m candles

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
            time.sleep(1.0)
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

    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    df["_pv"] = typical * df["volume"]
    grp = df.groupby("date", sort=False)
    cum_v = grp["volume"].cumsum()
    cum_pv = grp["_pv"].cumsum()
    df["vwap"] = np.where(cum_v > 0, cum_pv / cum_v, typical)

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
    orb["orb_dir"] = np.where(orb["orb_close"] > orb["orb_open"], 1, -1)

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

    merge_cols = ["prev_close", "d_atr_pct", "d_trend", "open_rvol"]
    df = df.merge(
        orb[["orb_high", "orb_low", "orb_range", "orb_body_ratio", "orb_dir"]],
        on="date",
        how="left",
    )
    df = df.merge(daily[merge_cols], on="date", how="left")
    df = df.drop(columns=["_pv"])
    return df


# ==============================================================================
# LOCKED C1_BASE_LONG SIMULATOR
# ==============================================================================
class LongPosition:
    def __init__(self, symbol, entry_time, entry_price, stop_price, qty):
        self.symbol = symbol
        self.entry_time = entry_time
        self.entry_price = entry_price
        self.stop_price = stop_price
        self.qty = qty
        self.risk_per_share = entry_price - stop_price
        self.best_price = entry_price
        self.trailing_active = False


def simulate_c1(
    idx_lookup,
    sym_lookups,
    all_dates,
    date_timestamps,
    symbols,
    initial_capital=100000.0,
    risk_pct=0.75,
    friction_rt=0.0015,
    daily_loss_limit_pct=2.0,
    min_rvol=1.35,
    midday_cut_time=dtime(12, 30),
):
    side_friction = friction_rt / 2.0
    equity = float(initial_capital)
    trades = []
    daily_rows = []

    for cur_date in all_dates:
        day_start_equity = equity
        day_halted = False
        open_positions = {}
        traded_today = set()
        day_trades = 0

        for ts in date_timestamps.get(cur_date, []):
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

                if bar_time >= dtime(15, 0):
                    exit_reason = "EOD_FLATTEN"
                    exit_price = bar["close"]
                elif bar["low"] <= pos.stop_price:
                    exit_reason = "TRAIL_STOP" if pos.trailing_active else "STOP_LOSS"
                    exit_price = min(bar["open"], pos.stop_price)
                elif midday_cut_time is not None and bar_time == midday_cut_time:
                    if bar["close"] < pos.entry_price:
                        exit_reason = "MIDDAY_CUT"
                        exit_price = bar["close"]

                if exit_reason is None:
                    fav_r = (pos.best_price - pos.entry_price) / pos.risk_per_share
                    if fav_r >= 2.0:
                        be_px = pos.entry_price * 1.002
                        atr_trail = pos.best_price - (1.8 * bar["atr15"])
                        new_stop = max(pos.stop_price, be_px, atr_trail)
                        if new_stop > pos.stop_price:
                            pos.stop_price = new_stop
                            pos.trailing_active = True

                if exit_reason is not None:
                    gross = (exit_price - pos.entry_price) * pos.qty
                    fee = (pos.entry_price + exit_price) * pos.qty * side_friction
                    net_pnl = gross - fee
                    equity += net_pnl
                    day_trades += 1

                    r_mult = net_pnl / (pos.risk_per_share * pos.qty) if pos.risk_per_share * pos.qty > 0 else 0.0
                    trades.append(
                        {
                            "date": cur_date,
                            "year": cur_date.year,
                            "symbol": sym,
                            "entry_time": pos.entry_time,
                            "exit_time": ts,
                            "entry_price": round(pos.entry_price, 2),
                            "exit_price": round(exit_price, 2),
                            "qty": pos.qty,
                            "pnl": round(net_pnl, 2),
                            "r_mult": round(r_mult, 3),
                            "reason": exit_reason,
                            "equity_after": round(equity, 2),
                        }
                    )
                    del open_positions[sym]

                    if (day_start_equity - equity) / day_start_equity * 100.0 >= daily_loss_limit_pct:
                        day_halted = True

            # --- B. LONG-ONLY ORB STOP ENTRIES (RANKED BY HIGHEST RVOL) ---
            if (
                day_halted
                or not (dtime(9, 30) <= bar_time <= dtime(10, 30))
                or not (idx_daily_bull and idx_intraday_bull)
                or len(open_positions) >= MAX_CONCURRENT_POS
            ):
                continue

            candidates = []
            for sym in symbols:
                if sym in open_positions or sym in traded_today:
                    continue
                bar = sym_lookups[sym].get(ts)
                if (
                    bar is None
                    or pd.isna(bar["open_rvol"])
                    or pd.isna(bar["d_atr_pct"])
                ):
                    continue
                if (
                    bar["orb_dir"] != 1
                    or bar["d_trend"] != 1
                    or bar["open_rvol"] < min_rvol
                    or bar["orb_body_ratio"] < 0.45
                    or bar["d_atr_pct"] < 1.8
                ):
                    continue
                if bar["high"] >= bar["orb_high"]:
                    candidates.append((bar["open_rvol"], sym, bar))

            candidates.sort(key=lambda x: x[0], reverse=True)

            for _, sym, bar in candidates:
                if len(open_positions) >= MAX_CONCURRENT_POS:
                    break
                fill_px = max(bar["open"], bar["orb_high"])
                stop_px = bar["orb_low"]
                stop_dist = fill_px - stop_px
                stop_pct = stop_dist / fill_px
                if not (0.007 <= stop_pct <= 0.025):
                    continue

                qty = min(
                    int((equity * (risk_pct / 100.0)) / stop_dist),
                    int((equity * MAX_LEVERAGE) / fill_px),
                )
                if qty < 1:
                    continue

                if bar["low"] <= stop_px:
                    gross = (stop_px - fill_px) * qty
                    fee = (fill_px + stop_px) * qty * side_friction
                    net_pnl = gross - fee
                    equity += net_pnl
                    day_trades += 1
                    trades.append(
                        {
                            "date": cur_date,
                            "year": cur_date.year,
                            "symbol": sym,
                            "entry_time": ts,
                            "exit_time": ts,
                            "entry_price": round(fill_px, 2),
                            "exit_price": round(stop_px, 2),
                            "qty": qty,
                            "pnl": round(net_pnl, 2),
                            "r_mult": round(net_pnl / (stop_dist * qty), 3),
                            "reason": "STOP_LOSS",
                            "equity_after": round(equity, 2),
                        }
                    )
                else:
                    open_positions[sym] = LongPosition(sym, ts, fill_px, stop_px, qty)
                traded_today.add(sym)

        day_ret_pct = ((equity - day_start_equity) / day_start_equity) * 100.0 if day_start_equity > 0 else 0.0
        daily_rows.append(
            {
                "date": cur_date,
                "equity": round(equity, 2),
                "day_pnl": round(equity - day_start_equity, 2),
                "day_ret_pct": round(day_ret_pct, 3),
                "trades": day_trades,
            }
        )

    return pd.DataFrame(trades), pd.DataFrame(daily_rows)


# ==============================================================================
# METRICS & AUDIT REPORTING
# ==============================================================================
def calc_metrics(tdf, ddf, initial_cap):
    if tdf.empty:
        return {
            "n": 0, "wr": 0.0, "pf": 0.0, "avg_r": 0.0, "net_pct": 0.0,
            "cagr": 0.0, "max_dd": 0.0, "calmar": 0.0, "worst_day": 0.0,
        }
    n = len(tdf)
    wins = tdf[tdf["pnl"] > 0]
    losses = tdf[tdf["pnl"] <= 0]
    gp = wins["pnl"].sum()
    gl = abs(losses["pnl"].sum())
    pf = gp / gl if gl > 0 else 9.99

    end_eq = initial_cap + tdf["pnl"].sum()
    net_pct = ((end_eq / initial_cap) - 1.0) * 100.0

    eq_curve = initial_cap + tdf["pnl"].cumsum()
    max_dd = ((eq_curve - eq_curve.cummax()) / eq_curve.cummax() * 100.0).min()

    years = max(len(ddf) / 252.0, 0.25) if ddf is not None and not ddf.empty else 1.0
    cagr = (((max(end_eq, 1.0) / initial_cap) ** (1.0 / years)) - 1.0) * 100.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0
    worst_day = ddf["day_ret_pct"].min() if ddf is not None and not ddf.empty else 0.0

    return {
        "n": n,
        "wr": (len(wins) / n) * 100.0,
        "pf": pf,
        "avg_r": tdf["r_mult"].mean(),
        "net_pct": net_pct,
        "cagr": cagr,
        "max_dd": max_dd,
        "calmar": calmar,
        "worst_day": worst_day,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=1095)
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
    idx_lookup = index_df.set_index("timestamp").to_dict("index")
    sym_lookups = {sym: df.set_index("timestamp").to_dict("index") for sym, df in stock_dfs.items()}
    all_dates = sorted(index_df["date"].unique())
    date_timestamps = index_df.groupby("date")["timestamp"].apply(list).to_dict()
    symbols = list(stock_dfs.keys())
    split_date = all_dates[int(len(all_dates) * 0.60)]

    # ==========================================================================
    # AUDIT 1: 3-YEAR BASELINE (0.15% FRICTION, 0.75% RISK)
    # ==========================================================================
    base_tdf, base_ddf = simulate_c1(
        idx_lookup, sym_lookups, all_dates, date_timestamps, symbols,
        initial_capital=args.capital, risk_pct=args.risk, friction_rt=0.0015,
    )
    bm = calc_metrics(base_tdf, base_ddf, args.capital)
    is_m = calc_metrics(base_tdf[base_tdf["date"] < split_date], base_ddf[base_ddf["date"] < split_date], args.capital)
    oos_m = calc_metrics(base_tdf[base_tdf["date"] >= split_date], base_ddf[base_ddf["date"] >= split_date], args.capital)

    print("\n" + "=" * 86)
    print(f"V6 FINAL 3-YEAR AUDIT: C1_BASE_LONG | {len(all_dates)} Days | {len(symbols)} Stocks")
    print(f"Date Range: {all_dates[0]} -> {all_dates[-1]} | IS < {split_date} | OOS >= {split_date}")
    print("=" * 86)

    print("\n[1] CORE 3-YEAR BASELINE (0.15% Friction | 0.75% Risk)")
    print(f"Full : N={bm['n']:3d} | WR={bm['wr']:5.1f}% | PF={bm['pf']:.2f} | AvgR={bm['avg_r']:+.3f}R | Net={bm['net_pct']:+.2f}% | CAGR={bm['cagr']:+.2f}% | MaxDD={bm['max_dd']:.2f}%")
    print(f"IS   : N={is_m['n']:3d} | WR={is_m['wr']:5.1f}% | PF={is_m['pf']:.2f} | AvgR={is_m['avg_r']:+.3f}R | Net={is_m['net_pct']:+.2f}% | MaxDD={is_m['max_dd']:.2f}%")
    print(f"OOS  : N={oos_m['n']:3d} | WR={oos_m['wr']:5.1f}% | PF={oos_m['pf']:.2f} | AvgR={oos_m['avg_r']:+.3f}R | Net={oos_m['net_pct']:+.2f}% | MaxDD={oos_m['max_dd']:.2f}%")

    print("\n--- YEAR-BY-YEAR ---")
    for yr, grp in base_tdf.groupby("year"):
        ym = calc_metrics(grp, None, args.capital)
        print(f"  {yr}: N={ym['n']:3d} | WR={ym['wr']:5.1f}% | PF={ym['pf']:4.2f} | AvgR={ym['avg_r']:+.3f}R | Net={ym['net_pct']:+6.2f}%")

    n_strip = max(1, math.ceil(len(base_tdf) * 0.05))
    no_top5 = base_tdf.sort_values("pnl", ascending=False).iloc[n_strip:]
    best_day = base_tdf.groupby("date")["pnl"].sum().idxmax()
    no_outliers = no_top5[no_top5["date"] != best_day]
    om = calc_metrics(no_outliers, None, args.capital)
    print(f"\n--- OUTLIER STRESS TEST (Stripped Top {n_strip} Trades & Best Day {best_day}) ---")
    print(f"  N={om['n']:3d} | WR={om['wr']:5.1f}% | PF={om['pf']:.2f} | AvgR={om['avg_r']:+.3f}R | Net={om['net_pct']:+.2f}%")

    print("\n--- EXIT REASONS ---")
    ex = base_tdf.groupby("reason").agg(count=("pnl", "count"), avg_r=("r_mult", "mean"), net=("pnl", "sum"))
    print(ex.to_string())

    print("\n--- SYMBOL CONCENTRATION (TOP 5 & BOTTOM 5) ---")
    sym_grp = base_tdf.groupby("symbol").agg(trades=("pnl", "count"), net_pnl=("pnl", "sum"), avg_r=("r_mult", "mean")).sort_values("net_pnl", ascending=False)
    print("Top 5:\n" + sym_grp.head(5).to_string())
    print("Bottom 5:\n" + sym_grp.tail(5).to_string())

    # ==========================================================================
    # AUDIT 2: FRICTION / SLIPPAGE STRESS MATRIX (AT 0.75% RISK)
    # ==========================================================================
    print("\n" + "=" * 86)
    print("[2] FRICTION / SLIPPAGE STRESS MATRIX (0.75% Risk)")
    print(f"{'FRICTION':<10} | {'TRADES':>6} | {'WR%':>5} | {'PF':>5} | {'AVG R':>7} | {'NET%':>8} | {'CAGR%':>7} | {'MAXDD':>7}")
    print("-" * 86)
    for fric in [0.0015, 0.0020, 0.0025, 0.0030]:
        tdf, ddf = simulate_c1(
            idx_lookup, sym_lookups, all_dates, date_timestamps, symbols,
            initial_capital=args.capital, risk_pct=0.75, friction_rt=fric,
        )
        m = calc_metrics(tdf, ddf, args.capital)
        print(
            f"{fric*100:>6.2f}%   | {m['n']:>6d} | {m['wr']:>5.1f} | {m['pf']:>5.2f} | "
            f"{m['avg_r']:>+6.3f}R | {m['net_pct']:>+7.2f}% | {m['cagr']:>+6.2f}% | {m['max_dd']:>6.2f}%"
        )

    # ==========================================================================
    # AUDIT 3: POSITION-SIZING FRONTIER (0.15% & 0.20% FRICTION)
    # ==========================================================================
    print("\n" + "=" * 86)
    print("[3] POSITION-SIZING FRONTIER (3x MIS Cap, Proportional Daily Loss Halt)")
    print(f"{'RISK/FRIC':<14} | {'PF':>5} | {'NET%':>8} | {'CAGR%':>7} | {'MAXDD':>7} | {'CALMAR':>6} | {'WORST DAY':>9}")
    print("-" * 86)
    for fric in [0.0015, 0.0020]:
        for r_pct in [0.75, 1.00, 1.25, 1.50, 2.00]:
            dl_limit = round(max(2.0, r_pct * 2.5), 2)
            tdf, ddf = simulate_c1(
                idx_lookup, sym_lookups, all_dates, date_timestamps, symbols,
                initial_capital=args.capital, risk_pct=r_pct, friction_rt=fric,
                daily_loss_limit_pct=dl_limit,
            )
            m = calc_metrics(tdf, ddf, args.capital)
            label = f"{r_pct:.2f}% / {fric*100:.2f}%"
            print(
                f"{label:<14} | {m['pf']:>5.2f} | {m['net_pct']:>+7.2f}% | {m['cagr']:>+6.2f}% | "
                f"{m['max_dd']:>6.2f}% | {m['calmar']:>6.2f} | {m['worst_day']:>+8.2f}%"
            )

    # ==========================================================================
    # AUDIT 4: PARAMETER PLATEAU / ANTI-OVERFITTING CHECK (0.15% FRICTION, 0.75% RISK)
    # ==========================================================================
    print("\n" + "=" * 86)
    print("[4] PARAMETER PLATEAU CHECK (Anti-Overfitting Verification)")
    print(f"{'SETTING':<22} | {'TRADES':>6} | {'WR%':>5} | {'PF':>5} | {'AVG R':>7} | {'NET%':>8} | {'MAXDD':>7}")
    print("-" * 86)
    plateau_tests = [
        ("RVOL>=1.20 / Cut 12:30", 1.20, dtime(12, 30)),
        ("RVOL>=1.35 / Cut 12:30*", 1.35, dtime(12, 30)),
        ("RVOL>=1.50 / Cut 12:30", 1.50, dtime(12, 30)),
        ("RVOL>=1.35 / Cut 12:00", 1.35, dtime(12, 0)),
        ("RVOL>=1.35 / Cut 13:00", 1.35, dtime(13, 0)),
        ("RVOL>=1.35 / No Cut",    1.35, None),
    ]
    for label, rv, ct in plateau_tests:
        tdf, ddf = simulate_c1(
            idx_lookup, sym_lookups, all_dates, date_timestamps, symbols,
            initial_capital=args.capital, risk_pct=0.75, friction_rt=0.0015,
            min_rvol=rv, midday_cut_time=ct,
        )
        m = calc_metrics(tdf, ddf, args.capital)
        print(
            f"{label:<22} | {m['n']:>6d} | {m['wr']:>5.1f} | {m['pf']:>5.2f} | "
            f"{m['avg_r']:>+6.3f}R | {m['net_pct']:>+7.2f}% | {m['max_dd']:>6.2f}%"
        )
    print("=" * 86)

    base_tdf.to_csv("rgdae_trades.csv", index=False)
    base_ddf.to_csv("rgdae_daily.csv", index=False)
    print("\n[SAVED] rgdae_trades.csv and rgdae_daily.csv (3-Year Baseline)")


if __name__ == "__main__":
    main()
