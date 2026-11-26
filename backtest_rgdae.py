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
# CONFIGURATION & UNIVERSE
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
]

NIFTY_TOKEN = "99926000"
SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)

# Execution & Friction Constants
ROUND_TRIP_FRICTION = 0.0015  # 0.15% total (STT + exchange + GST + brokerage + slippage)
SIDE_FRICTION = ROUND_TRIP_FRICTION / 2.0
COST_HURDLE_MULT = 6.0        # Target 1 must be >= 6x round-trip friction (0.90%)
MAX_CONCURRENT_POS = 2
MAX_LEVERAGE = 2.0            # Conservative MIS cap
DAILY_LOSS_LIMIT_PCT = 1.5    # Halt session at -1.5% daily equity drawdown
MAX_CONSEC_LOSSES_DAY = 3
MAX_SYMBOL_STOPS_DAY = 2

# Strategy Parameters
ER_WINDOW = 12
TREND_ER_MIN = 0.42           # Regime A: Trend
RANGE_ER_MAX = 0.32           # Regime B: Range
SHOCK_ATR_MULT = 2.5          # Regime C: Volatility shock lock
TOP_N_STOCKS_IN_PLAY = 5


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
    missing = target_set - set(token_map.keys())
    if missing:
        print(f"[WARN] Could not resolve tokens for: {missing}")
    return token_map


def fetch_historical_5m(smart, symbol, token, total_days):
    """Paginates Angel One 5-minute data safely in 85-day chunks with rate-limit backoff."""
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=total_days)
    chunk_days = 85

    all_rows = []
    cur_start = start_dt

    while cur_start < end_dt:
        cur_end = min(cur_start + timedelta(days=chunk_days), end_dt)
        params = {
            "exchange": "NSE",
            "symboltoken": str(token),
            "interval": "FIVE_MINUTE",
            "fromdate": cur_start.strftime("%Y-%m-%d 09:15"),
            "todate": cur_end.strftime("%Y-%m-%d 15:30"),
        }

        success = False
        for attempt in range(4):
            time.sleep(0.45)  # Stay safely under 3 req/sec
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
                    msg = res.get("message", "") if isinstance(res, dict) else str(res)
                    if "rate" in msg.lower() or "exceed" in msg.lower() or "AB1004" in str(res):
                        time.sleep(1.5 * (attempt + 1))
                    else:
                        time.sleep(1.0)
            except Exception:
                time.sleep(1.5 * (attempt + 1))

        if not success:
            print(f"[WARN] Failed chunk {cur_start.date()} -> {cur_end.date()} for {symbol}")

        cur_start = cur_end + timedelta(days=1)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])

    # Filter strictly to regular NSE market hours
    t = df["timestamp"].dt.time
    df = df[(t >= dtime(9, 15)) & (t <= dtime(15, 25))].reset_index(drop=True)
    return df


# ==============================================================================
# FEATURE ENGINEERING (ZERO LOOKAHEAD)
# ==============================================================================
def compute_indicators(df):
    df = df.copy()
    df["date"] = df["timestamp"].dt.date
    df["time"] = df["timestamp"].dt.time

    # True Range & 5m ATR(14) + Baseline ATR(100) for shock detection
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["atr_base"] = df["atr"].rolling(100, min_periods=20).mean()

    # 9-EMA for Engine 1 pullback anchor
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()

    # Volume 20-bar average (shifted by 1 to avoid self-inclusion)
    df["vol_ma20"] = df["volume"].shift(1).rolling(20, min_periods=10).mean()

    # Kaufman Efficiency Ratio (12-bar)
    direction = (df["close"] - df["close"].shift(ER_WINDOW)).abs()
    volatility = df["close"].diff().abs().rolling(ER_WINDOW).sum()
    df["er"] = np.where(volatility > 0, direction / volatility, 0.0)

    # RSI(7) for Engine 2 exhaustion confirmation
    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 7, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 7, adjust=False).mean()
    rs = np.where(loss > 0, gain / loss, 100.0)
    df["rsi7"] = 100.0 - (100.0 / (1.0 + rs))

    # Daily resetting VWAP & Volume-Weighted Standard Deviation
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    df["_pv"] = typical * df["volume"]
    df["_p2v"] = (typical ** 2) * df["volume"]

    grp = df.groupby("date", sort=False)
    cum_v = grp["volume"].cumsum()
    cum_pv = grp["_pv"].cumsum()
    cum_p2v = grp["_p2v"].cumsum()

    df["vwap"] = np.where(cum_v > 0, cum_pv / cum_v, typical)
    var = np.where(cum_v > 0, (cum_p2v / cum_v) - (df["vwap"] ** 2), 0.0)
    df["vwap_std"] = np.sqrt(np.maximum(var, 0.0))
    df["z_vwap"] = np.where(
        df["vwap_std"] > 1e-6, (df["close"] - df["vwap"]) / df["vwap_std"], 0.0
    )

    # Running intraday high/low (for index veto checks)
    df["day_high"] = grp["high"].cummax()
    df["day_low"] = grp["low"].cummin()

    # 15-minute Opening Range (09:15, 09:20, 09:25 bars -> ready at 09:30)
    orb_mask = df["time"].isin([dtime(9, 15), dtime(9, 20), dtime(9, 25)])
    orb_df = (
        df[orb_mask]
        .groupby("date")
        .agg(orb_high=("high", "max"), orb_low=("low", "min"))
    )
    df = df.merge(orb_df, on="date", how="left")

    # Daily summary table for 09:25 Morning Scanner (strictly lagged 20-day baseline)
    open_10m_mask = df["time"].isin([dtime(9, 15), dtime(9, 20)])
    daily_open = (
        df[open_10m_mask]
        .groupby("date")
        .agg(open_vol10=("volume", "sum"), day_open=("open", "first"))
    )
    daily_close = df.groupby("date").agg(day_close=("close", "last"))
    daily = daily_open.join(daily_close)
    daily["prev_close"] = daily["day_close"].shift(1)
    daily["gap_pct"] = (daily["day_open"] - daily["prev_close"]).abs() / daily["prev_close"] * 100.0
    daily["avg_open_vol20"] = daily["open_vol10"].shift(1).rolling(20, min_periods=5).mean()
    daily["open_rvol"] = np.where(
        daily["avg_open_vol20"] > 0, daily["open_vol10"] / daily["avg_open_vol20"], np.nan
    )

    df = df.drop(columns=["_pv", "_p2v"])
    return df, daily


def build_synthetic_index(stock_dfs):
    """Fallback equal-weighted index if Nifty 50 token returns insufficient data."""
    frames = []
    for sym, df in stock_dfs.items():
        s = df.set_index("timestamp")["close"].pct_change().rename(sym)
        frames.append(s)
    ret = pd.concat(frames, axis=1).mean(axis=1).fillna(0.0)
    idx_close = 10000.0 * (1.0 + ret).cumprod()
    syn = pd.DataFrame(
        {
            "timestamp": idx_close.index,
            "open": idx_close.shift(1).fillna(10000.0).values,
            "high": idx_close.values,
            "low": idx_close.values,
            "close": idx_close.values,
            "volume": 1.0,
        }
    )
    syn["high"] = np.maximum(syn["open"], syn["close"])
    syn["low"] = np.minimum(syn["open"], syn["close"])
    return syn


# ==============================================================================
# PORTFOLIO-LEVEL CHRONOLOGICAL BACKTEST ENGINE
# ==============================================================================
class Position:
    def __init__(
        self,
        symbol,
        engine,
        side,
        entry_time,
        entry_price,
        stop_price,
        target_price,
        qty,
        atr_at_entry,
    ):
        self.symbol = symbol
        self.engine = engine
        self.side = side  # +1 Long, -1 Short
        self.entry_time = entry_time
        self.entry_price = entry_price
        self.initial_stop = stop_price
        self.stop_price = stop_price
        self.target_price = target_price
        self.initial_qty = qty
        self.qty_open = qty
        self.atr = atr_at_entry
        self.risk_per_share = abs(entry_price - stop_price)
        self.bars_held = 0
        self.partial_done = False
        self.realized_pnl = 0.0
        self.best_price = entry_price


class PendingOrder:
    def __init__(self, symbol, engine, side, limit_price, stop_price, atr, expires_in=3):
        self.symbol = symbol
        self.engine = engine
        self.side = side
        self.limit_price = limit_price
        self.stop_price = stop_price
        self.atr = atr
        self.ttl = expires_in


def run_backtest(stock_dfs, daily_stats, index_df, initial_capital, risk_pct):
    idx_lookup = index_df.set_index("timestamp").to_dict("index")
    sym_lookups = {
        sym: df.set_index("timestamp").to_dict("index") for sym, df in stock_dfs.items()
    }
    sym_prev_lookup = {}
    for sym, df in stock_dfs.items():
        shifted = df.shift(1)
        shifted["timestamp"] = df["timestamp"]
        sym_prev_lookup[sym] = shifted.set_index("timestamp").to_dict("index")

    all_dates = sorted(index_df["date"].unique())
    date_timestamps = index_df.groupby("date")["timestamp"].apply(list).to_dict()

    equity = float(initial_capital)
    trades = []
    daily_records = []

    for cur_date in all_dates:
        # 1. Morning Scanner at 09:25 IST (strictly pre-09:25 data)
        candidates = []
        for sym, dstat in daily_stats.items():
            if cur_date not in dstat.index:
                continue
            row = dstat.loc[cur_date]
            rvol = row["open_rvol"]
            gap = row["gap_pct"]
            if pd.isna(rvol) or pd.isna(gap):
                continue
            if rvol >= 1.25 and gap <= 4.5:
                candidates.append((sym, rvol))

        candidates.sort(key=lambda x: x[1], reverse=True)
        active_symbols = [c[0] for c in candidates[:TOP_N_STOCKS_IN_PLAY]]

        day_start_equity = equity
        day_halted = False
        consec_losses = 0
        symbol_stops = {s: 0 for s in active_symbols}
        open_positions = {}
        pending_orders = {}
        day_trades = 0

        timestamps = date_timestamps.get(cur_date, [])
        if not timestamps or not active_symbols:
            daily_records.append(
                {"date": cur_date, "equity": equity, "day_pnl": 0.0, "trades": 0}
            )
            continue

        for ts in timestamps:
            bar_time = ts.time()
            idx_bar = idx_lookup.get(ts)
            if idx_bar is None:
                continue

            idx_er = idx_bar["er"]
            idx_shock = (
                pd.notna(idx_bar["atr_base"])
                and idx_bar["atr_base"] > 0
                and idx_bar["atr"] >= SHOCK_ATR_MULT * idx_bar["atr_base"]
            )
            idx_trend_dir = 1 if idx_bar["close"] > idx_bar["vwap"] else -1
            idx_at_low = idx_bar["low"] <= idx_bar["day_low"] * 1.0005
            idx_at_high = idx_bar["high"] >= idx_bar["day_high"] * 0.9995

            # ------------------------------------------------------------------
            # A. MANAGE OPEN POSITIONS (Exits, Partials, Trailing, EOD Flatten)
            # ------------------------------------------------------------------
            for sym in list(open_positions.keys()):
                pos = open_positions[sym]
                bar = sym_lookups[sym].get(ts)
                if bar is None:
                    continue

                pos.bars_held += 1
                exit_reason = None
                exit_price = None

                if pos.side == 1:
                    pos.best_price = max(pos.best_price, bar["high"])
                else:
                    pos.best_price = min(pos.best_price, bar["low"])

                # 1. Hard EOD Flatten at 15:05 IST
                if bar_time >= dtime(15, 5):
                    exit_reason = "EOD_FLATTEN"
                    exit_price = bar["close"]

                # 2. Check Stop-Loss (conservative: stop evaluated before target)
                elif pos.side == 1 and bar["low"] <= pos.stop_price:
                    exit_reason = "STOP_LOSS" if not pos.partial_done else "TRAIL_STOP"
                    exit_price = min(bar["open"], pos.stop_price)
                elif pos.side == -1 and bar["high"] >= pos.stop_price:
                    exit_reason = "STOP_LOSS" if not pos.partial_done else "TRAIL_STOP"
                    exit_price = max(bar["open"], pos.stop_price)

                # 3. Engine 1: Partial at +1.5R + Breakeven + ATR Trail
                elif pos.engine == "E1_ORB":
                    t1 = pos.entry_price + pos.side * (1.5 * pos.risk_per_share)
                    if not pos.partial_done:
                        hit_t1 = (pos.side == 1 and bar["high"] >= t1) or (
                            pos.side == -1 and bar["low"] <= t1
                        )
                        if hit_t1 and pos.qty_open >= 2:
                            part_qty = pos.qty_open // 2
                            gross = (t1 - pos.entry_price) * pos.side * part_qty
                            fee = (pos.entry_price + t1) * part_qty * SIDE_FRICTION
                            pos.realized_pnl += gross - fee
                            pos.qty_open -= part_qty
                            pos.partial_done = True
                            pos.stop_price = pos.entry_price * (1.0 + pos.side * 0.0015)
                    if pos.partial_done:
                        trail = pos.best_price - pos.side * (1.8 * bar["atr"])
                        if pos.side == 1:
                            pos.stop_price = max(pos.stop_price, trail)
                        else:
                            pos.stop_price = min(pos.stop_price, trail)

                # 4. Engine 2: Target near VWAP or 8-bar Time Stop
                elif pos.engine == "E2_VWAP":
                    dyn_target = bar["vwap"] - pos.side * (0.25 * bar["vwap_std"])
                    hit_target = (pos.side == 1 and bar["high"] >= dyn_target) or (
                        pos.side == -1 and bar["low"] <= dyn_target
                    )
                    if hit_target:
                        exit_reason = "TARGET_VWAP"
                        exit_price = dyn_target
                    elif pos.bars_held >= 8:
                        progress = (bar["close"] - pos.entry_price) * pos.side
                        if progress < 0.5 * pos.risk_per_share:
                            exit_reason = "TIME_STOP"
                            exit_price = bar["close"]

                if exit_reason is not None:
                    gross = (exit_price - pos.entry_price) * pos.side * pos.qty_open
                    fee = (pos.entry_price + exit_price) * pos.qty_open * SIDE_FRICTION
                    total_pnl = pos.realized_pnl + (gross - fee)
                    equity += total_pnl
                    day_trades += 1

                    r_mult = (
                        total_pnl / (pos.risk_per_share * pos.initial_qty)
                        if pos.risk_per_share * pos.initial_qty > 0
                        else 0.0
                    )

                    trades.append(
                        {
                            "date": cur_date,
                            "symbol": sym,
                            "engine": pos.engine,
                            "side": "LONG" if pos.side == 1 else "SHORT",
                            "entry_time": pos.entry_time,
                            "exit_time": ts,
                            "entry_price": round(pos.entry_price, 2),
                            "exit_price": round(exit_price, 2),
                            "qty": pos.initial_qty,
                            "pnl": round(total_pnl, 2),
                            "r_mult": round(r_mult, 3),
                            "reason": exit_reason,
                            "equity_after": round(equity, 2),
                        }
                    )

                    del open_positions[sym]

                    if total_pnl < 0:
                        consec_losses += 1
                        if exit_reason == "STOP_LOSS":
                            symbol_stops[sym] = symbol_stops.get(sym, 0) + 1
                    else:
                        consec_losses = 0

                    # Portfolio Circuit Breakers
                    day_dd_pct = (day_start_equity - equity) / day_start_equity * 100.0
                    if (
                        day_dd_pct >= DAILY_LOSS_LIMIT_PCT
                        or consec_losses >= MAX_CONSEC_LOSSES_DAY
                    ):
                        day_halted = True
                        pending_orders.clear()

            # ------------------------------------------------------------------
            # B. CHECK PENDING LIMIT ORDERS (Engine 1 Pullback Entries)
            # ------------------------------------------------------------------
            if day_halted or bar_time >= dtime(14, 30):
                pending_orders.clear()
            else:
                for sym in list(pending_orders.keys()):
                    po = pending_orders[sym]
                    bar = sym_lookups[sym].get(ts)
                    if (
                        bar is None
                        or sym in open_positions
                        or len(open_positions) >= MAX_CONCURRENT_POS
                    ):
                        del pending_orders[sym]
                        continue

                    fill_px = None
                    if po.side == 1 and bar["low"] <= po.limit_price:
                        fill_px = min(bar["open"], po.limit_price)
                    elif po.side == -1 and bar["high"] >= po.limit_price:
                        fill_px = max(bar["open"], po.limit_price)

                    if fill_px is not None:
                        stop_dist = (
                            (fill_px - po.stop_price)
                            if po.side == 1
                            else (po.stop_price - fill_px)
                        )
                        if stop_dist > 0:
                            risk_amt = equity * (risk_pct / 100.0)
                            qty = int(risk_amt / stop_dist)
                            max_qty = int((equity * MAX_LEVERAGE) / fill_px)
                            qty = min(qty, max_qty)
                            if qty >= 1:
                                open_positions[sym] = Position(
                                    symbol=sym,
                                    engine=po.engine,
                                    side=po.side,
                                    entry_time=ts,
                                    entry_price=fill_px,
                                    stop_price=po.stop_price,
                                    target_price=fill_px + po.side * 1.5 * stop_dist,
                                    qty=qty,
                                    atr_at_entry=po.atr,
                                )
                        del pending_orders[sym]
                    else:
                        po.ttl -= 1
                        if po.ttl <= 0:
                            del pending_orders[sym]

            # ------------------------------------------------------------------
            # C. REGIME ROUTER & NEW SIGNAL GENERATION
            # ------------------------------------------------------------------
            if (
                day_halted
                or idx_shock
                or bar_time < dtime(9, 35)
                or bar_time > dtime(14, 15)
                or len(open_positions) >= MAX_CONCURRENT_POS
            ):
                continue

            for sym in active_symbols:
                if (
                    sym in open_positions
                    or sym in pending_orders
                    or symbol_stops.get(sym, 0) >= MAX_SYMBOL_STOPS_DAY
                ):
                    continue

                bar = sym_lookups[sym].get(ts)
                prev = sym_prev_lookup[sym].get(ts)
                if (
                    bar is None
                    or prev is None
                    or pd.isna(bar["atr"])
                    or pd.isna(bar["vol_ma20"])
                    or pd.isna(bar["orb_high"])
                    or bar["atr"] <= 0
                ):
                    continue

                # Stock-level volatility shock filter (Regime C)
                if pd.notna(bar["atr_base"]) and bar["atr_base"] > 0:
                    if bar["atr"] >= SHOCK_ATR_MULT * bar["atr_base"]:
                        continue

                # --- REGIME A: TREND -> ENGINE 1 (ORB + MICRO-PULLBACK) ---
                if (
                    dtime(9, 35) <= bar_time <= dtime(13, 30)
                    and bar["er"] >= TREND_ER_MIN
                    and idx_er >= 0.35
                    and bar["volume"] >= 1.5 * bar["vol_ma20"]
                ):
                    # Long Breakout
                    if (
                        bar["close"] > bar["orb_high"]
                        and prev["close"] <= bar["orb_high"]
                        and bar["close"] > bar["vwap"]
                        and idx_trend_dir == 1
                    ):
                        limit_px = max(bar["orb_high"], bar["ema9"])
                        stop_px = limit_px - 1.2 * bar["atr"]
                        t1_dist_pct = (1.5 * (limit_px - stop_px)) / limit_px
                        if t1_dist_pct >= COST_HURDLE_MULT * ROUND_TRIP_FRICTION:
                            pending_orders[sym] = PendingOrder(
                                sym, "E1_ORB", 1, limit_px, stop_px, bar["atr"], expires_in=3
                            )
                            continue

                    # Short Breakout
                    if (
                        bar["close"] < bar["orb_low"]
                        and prev["close"] >= bar["orb_low"]
                        and bar["close"] < bar["vwap"]
                        and idx_trend_dir == -1
                    ):
                        limit_px = min(bar["orb_low"], bar["ema9"])
                        stop_px = limit_px + 1.2 * bar["atr"]
                        t1_dist_pct = (1.5 * (stop_px - limit_px)) / limit_px
                        if t1_dist_pct >= COST_HURDLE_MULT * ROUND_TRIP_FRICTION:
                            pending_orders[sym] = PendingOrder(
                                sym, "E1_ORB", -1, limit_px, stop_px, bar["atr"], expires_in=3
                            )
                            continue

                # --- REGIME B: RANGE -> ENGINE 2 (VWAP Z-SCORE EXHAUSTION) ---
                if (
                    dtime(10, 15) <= bar_time <= dtime(14, 15)
                    and bar["er"] <= RANGE_ER_MAX
                    and idx_er <= 0.38
                    and len(open_positions) < MAX_CONCURRENT_POS
                ):
                    prev_mid = (prev["high"] + prev["low"]) / 2.0
                    # Long Exhaustion Reversion
                    if (
                        prev["z_vwap"] <= -2.2
                        and prev["rsi7"] <= 25.0
                        and bar["close"] > prev_mid
                        and bar["volume"] <= prev["volume"]
                        and not idx_at_low
                    ):
                        entry_px = bar["close"]
                        stop_px = min(prev["low"], bar["low"]) - 0.8 * bar["atr"]
                        target_px = bar["vwap"] - 0.25 * bar["vwap_std"]
                        target_dist_pct = (target_px - entry_px) / entry_px
                        stop_dist = entry_px - stop_px
                        if (
                            stop_dist > 0
                            and target_dist_pct >= COST_HURDLE_MULT * ROUND_TRIP_FRICTION
                            and (target_px - entry_px) >= 1.0 * stop_dist
                        ):
                            qty = min(
                                int((equity * (risk_pct / 100.0)) / stop_dist),
                                int((equity * MAX_LEVERAGE) / entry_px),
                            )
                            if qty >= 1:
                                open_positions[sym] = Position(
                                    sym, "E2_VWAP", 1, ts, entry_px, stop_px, target_px, qty, bar["atr"]
                                )
                                continue

                    # Short Exhaustion Reversion
                    if (
                        prev["z_vwap"] >= 2.2
                        and prev["rsi7"] >= 75.0
                        and bar["close"] < prev_mid
                        and bar["volume"] <= prev["volume"]
                        and not idx_at_high
                    ):
                        entry_px = bar["close"]
                        stop_px = max(prev["high"], bar["high"]) + 0.8 * bar["atr"]
                        target_px = bar["vwap"] + 0.25 * bar["vwap_std"]
                        target_dist_pct = (entry_px - target_px) / entry_px
                        stop_dist = stop_px - entry_px
                        if (
                            stop_dist > 0
                            and target_dist_pct >= COST_HURDLE_MULT * ROUND_TRIP_FRICTION
                            and (entry_px - target_px) >= 1.0 * stop_dist
                        ):
                            qty = min(
                                int((equity * (risk_pct / 100.0)) / stop_dist),
                                int((equity * MAX_LEVERAGE) / entry_px),
                            )
                            if qty >= 1:
                                open_positions[sym] = Position(
                                    sym, "E2_VWAP", -1, ts, entry_px, stop_px, target_px, qty, bar["atr"]
                                )
                                continue

        daily_records.append(
            {
                "date": cur_date,
                "equity": round(equity, 2),
                "day_pnl": round(equity - day_start_equity, 2),
                "trades": day_trades,
            }
        )

    return pd.DataFrame(trades), pd.DataFrame(daily_records)


# ==============================================================================
# DIAGNOSTIC METRICS & VALIDATION GAUNTLET
# ==============================================================================
def summarize_slice(tdf, initial_cap, label):
    if tdf.empty:
        print(f"\n[{label}] No trades executed.")
        return

    n = len(tdf)
    wins = tdf[tdf["pnl"] > 0]
    losses = tdf[tdf["pnl"] <= 0]
    net_pnl = tdf["pnl"].sum()
    net_pct = (net_pnl / initial_cap) * 100.0
    win_rate = (len(wins) / n) * 100.0
    gross_profit = wins["pnl"].sum()
    gross_loss = abs(losses["pnl"].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    avg_r = tdf["r_mult"].mean()

    eq_curve = initial_cap + tdf["pnl"].cumsum()
    peak = eq_curve.cummax()
    dd = (eq_curve - peak) / peak * 100.0
    max_dd = dd.min()

    print(f"\n--- {label} ---")
    print(f"Trades: {n} | Win Rate: {win_rate:.1f}% | Profit Factor: {pf:.2f} | Avg R: {avg_r:+.3f}R")
    print(f"Net PnL: Rs {net_pnl:+,.2f} ({net_pct:+.2f}%) | Max Drawdown: {max_dd:.2f}%")


def print_full_report(trades_df, daily_df, initial_capital):
    print("\n" + "=" * 72)
    print("REGIME-GATED DUAL-ALPHA ENSEMBLE (RG-DAE) — BACKTEST REPORT")
    print("=" * 72)

    total_days = len(daily_df)
    zero_trade_days = int((daily_df["trades"] == 0).sum()) if not daily_df.empty else 0
    print(
        f"Trading Days: {total_days} | Zero-Trade Days: {zero_trade_days} "
        f"({(zero_trade_days / max(total_days, 1)) * 100:.1f}%)"
    )

    if trades_df.empty:
        print("No trades triggered across the entire period.")
        return

    # 1. Full Period
    summarize_slice(trades_df, initial_capital, "FULL PERIOD")

    # 2. In-Sample (First 60%) vs Out-of-Sample (Last 40%)
    split_idx = int(len(daily_df) * 0.60)
    if split_idx > 0 and split_idx < len(daily_df):
        split_date = daily_df.iloc[split_idx]["date"]
        is_trades = trades_df[trades_df["date"] < split_date]
        oos_trades = trades_df[trades_df["date"] >= split_date]
        summarize_slice(is_trades, initial_capital, f"IN-SAMPLE (< {split_date})")
        summarize_slice(oos_trades, initial_capital, f"OUT-OF-SAMPLE (>= {split_date})")

    # 3. Engine Attribution
    for eng in sorted(trades_df["engine"].unique()):
        summarize_slice(trades_df[trades_df["engine"] == eng], initial_capital, f"ENGINE: {eng}")

    # 4. Outlier Removal Stress Test (Strip Top 5% Winners + Best Day)
    n_strip = max(1, math.ceil(len(trades_df) * 0.05))
    no_top5 = trades_df.sort_values("pnl", ascending=False).iloc[n_strip:]
    best_day = trades_df.groupby("date")["pnl"].sum().idxmax()
    no_outliers = no_top5[no_top5["date"] != best_day]
    summarize_slice(
        no_outliers,
        initial_capital,
        f"OUTLIER STRESS TEST (Stripped Top {n_strip} Trades & Best Day {best_day})",
    )

    # 5. Exit Reason Breakdown
    print("\n--- EXIT REASON BREAKDOWN ---")
    summary = trades_df.groupby("reason").agg(
        count=("pnl", "count"),
        net_pnl=("pnl", "sum"),
        avg_r=("r_mult", "mean"),
    )
    print(summary.to_string())
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--capital", type=float, default=100000.0)
    parser.add_argument("--risk", type=float, default=0.75)
    args = parser.parse_args()

    smart = connect_angel()
    token_map = fetch_token_map(UNIVERSE_SYMBOLS)

    print(f"[DATA] Fetching {args.days} days of 5m data for NIFTY 50 & {len(token_map)} stocks...")
    raw_nifty = fetch_historical_5m(smart, "NIFTY50", NIFTY_TOKEN, args.days)

    stock_dfs = {}
    daily_stats = {}
    for sym, tok in token_map.items():
        raw = fetch_historical_5m(smart, sym, tok, args.days)
        if len(raw) < 500:
            print(f"[SKIP] {sym}: insufficient bars ({len(raw)})")
            continue
        feat_df, dstat = compute_indicators(raw)
        stock_dfs[sym] = feat_df
        daily_stats[sym] = dstat
        print(f"  -> {sym}: {len(feat_df)} bars loaded")

    if len(stock_dfs) < 3:
        raise RuntimeError("Too few symbols loaded to run portfolio backtest.")

    if len(raw_nifty) < 500:
        print("[WARN] NIFTY 50 index bars insufficient; building synthetic basket index.")
        raw_nifty = build_synthetic_index(stock_dfs)
    index_df, _ = compute_indicators(raw_nifty)
    print(f"  -> INDEX: {len(index_df)} bars ready")

    trades_df, daily_df = run_backtest(
        stock_dfs=stock_dfs,
        daily_stats=daily_stats,
        index_df=index_df,
        initial_capital=args.capital,
        risk_pct=args.risk,
    )

    print_full_report(trades_df, daily_df, args.capital)

    trades_df.to_csv("rgdae_trades.csv", index=False)
    daily_df.to_csv("rgdae_daily.csv", index=False)
    print("[SAVED] rgdae_trades.csv and rgdae_daily.csv")


if __name__ == "__main__":
    main()
