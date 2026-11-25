import os
import time
import json
import math
import argparse
import requests
import pyotp
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from SmartApi import SmartConnect

# ==========================================
# CONFIGURATION & STRATEGY PARAMETERS
# ==========================================
CONFIG = {
    "INITIAL_CAPITAL": 100000.0,
    "RISK_PER_TRADE_PCT": 0.01,        # 1% capital risk per trade
    "MAX_LEVERAGE": 1.0,               # 1.0 = cash only (set up to 5.0 for MIS margin)
    "DAILY_MAX_LOSS_PCT": 0.025,       # 2.5% daily kill-switch
    "DAILY_MAX_CONSEC_LOSSES": 3,
    "SLIPPAGE_PCT": 0.0005,            # 0.05% (5 bps) per side

    # Squeeze-Flow Indicators
    "BB_LEN": 20,
    "BB_MULT": 2.0,
    "KC_LEN": 20,
    "KC_MULT": 1.5,
    "ATR_LEN": 14,
    "MIN_SQUEEZE_BARS": 4,
    "VOL_SMA_LEN": 20,
    "VOL_MULT": 1.5,
    "HTF_EMA_LEN": 50,                 # 1-Hour 50 EMA directional gate

    # Risk & Scaling
    "INIT_SL_ATR": 1.5,
    "SCALE_OUT_R": 1.5,                # Take 50% off at 1.5R, move SL to BE
    "TRAIL_ATR_MULT": 2.0,             # 2.0x ATR Chandelier Stop on runner

    # Intraday Timings (IST)
    "ENTRY_START": "09:30",
    "ENTRY_END": "14:30",
    "SQUARE_OFF": "15:15",
}

CACHE_DIR = "data_cache"
RESULTS_DIR = "results"
SCRIP_MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"


# ==========================================
# ANGEL ONE CHARGES CALCULATOR (NSE INTRADAY)
# ==========================================
def calc_angel_intraday_charges(buy_val: float, sell_val: float, num_orders: int = 2) -> float:
    """
    Calculates exact Angel One NSE Equity Intraday charges.
    num_orders = 2 (entry + full exit) or 3 (entry + 50% scale-out + 50% runner exit).
    """
    turnover = buy_val + sell_val
    avg_order_val = turnover / max(num_orders, 1)

    # Brokerage: Lower of Rs 20 or 0.1% per executed order, minimum Rs 5
    brok_per_order = max(5.0, min(20.0, 0.001 * avg_order_val))
    brokerage = brok_per_order * num_orders

    stt = 0.00025 * sell_val                   # 0.025% on sell side only
    txn_charges = 0.0000307 * turnover         # NSE 0.0030699% + IPFT 0.0000001%
    sebi_charges = 0.000001 * turnover         # Rs 10 per crore
    stamp_duty = 0.00003 * buy_val             # 0.003% on buy side only
    gst = 0.18 * (brokerage + txn_charges + sebi_charges)

    return brokerage + stt + txn_charges + sebi_charges + stamp_duty + gst


# ==========================================
# SMARTAPI CLIENT & DATA FETCHER
# ==========================================
def init_smartapi() -> SmartConnect:
    api_key = os.environ["ANGEL_HIST_API_KEY"]
    client_code = os.environ["ANGEL_CLIENT_CODE"]
    pin = os.environ["ANGEL_PIN"]
    totp_secret = os.environ["ANGEL_TOTP_SECRET"]

    smart_api = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret).now()
    session = smart_api.generateSession(client_code, pin, totp)

    if not session.get("status"):
        raise RuntimeError(f"Angel One login failed: {session}")
    print("[AUTH] SmartAPI Historical session initialized.")
    return smart_api


def get_symbol_tokens(symbols: list[str]) -> dict[str, str]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    master_path = os.path.join(CACHE_DIR, "scrip_master.json")

    if not os.path.exists(master_path) or (time.time() - os.path.getmtime(master_path)) > 86400:
        print("[DATA] Downloading Angel One Scrip Master...")
        resp = requests.get(SCRIP_MASTER_URL, timeout=60)
        resp.raise_for_status()
        with open(master_path, "w") as f:
            f.write(resp.text)

    with open(master_path, "r") as f:
        scrips = json.load(f)

    token_map = {}
    target_set = set(s.upper() for s in symbols)
    for item in scrips:
        if item.get("exch_seg") == "NSE" and item.get("symbol") in target_set:
            token_map[item["symbol"]] = item["token"]

    missing = target_set - set(token_map.keys())
    if missing:
        print(f"[WARN] Could not find NSE tokens for: {missing}")
    return token_map


def fetch_historical_candles(
    smart_api: SmartConnect,
    symbol: str,
    token: str,
    interval: str,
    days: int,
) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"{symbol}_{interval}_{days}d.csv")

    if os.path.exists(cache_file):
        print(f"[CACHE] Loading {symbol} ({interval}) from cache.")
        df = pd.read_csv(cache_file, parse_dates=["timestamp"])
        return df.set_index("timestamp").sort_index()

    # Chunk size safely below SmartAPI limits (100d for 5m, 200d for 15m)
    chunk_days = 85 if interval == "FIVE_MINUTE" else 170
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=days)

    all_rows = []
    cur_start = start_dt

    print(f"[API] Fetching {days}d of {interval} data for {symbol} (token {token})...")
    while cur_start < end_dt:
        cur_end = min(cur_start + timedelta(days=chunk_days), end_dt)
        params = {
            "exchange": "NSE",
            "symboltoken": str(token),
            "interval": interval,
            "fromdate": cur_start.strftime("%Y-%m-%d 09:15"),
            "todate": cur_end.strftime("%Y-%m-%d 15:30"),
        }

        for attempt in range(5):
            time.sleep(0.5)  # Stay well under 3 req/sec limit
            try:
                res = smart_api.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    all_rows.extend(res["data"])
                    break
                elif res and "exceeding access rate" in str(res.get("message", "")).lower():
                    wait = 2 ** (attempt + 1)
                    print(f"[RATE LIMIT] Backing off {wait}s for {symbol}...")
                    time.sleep(wait)
                else:
                    # Empty chunk (e.g., holiday/weekend range)
                    break
            except Exception as e:
                wait = 2 ** (attempt + 1)
                print(f"[RETRY] {symbol} error ({e}); retrying in {wait}s...")
                time.sleep(wait)

        cur_start = cur_end + timedelta(days=1)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    # Convert to timezone-naive IST so time filters work identically on UTC runners
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    df.to_csv(cache_file, index=False)
    return df.set_index("timestamp")


# ==========================================
# INDICATOR COMPUTATION (NO LOOKAHEAD)
# ==========================================
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]

    # True Range & ATR
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / CONFIG["ATR_LEN"], adjust=False).mean()
    kc_atr = tr.ewm(alpha=1 / CONFIG["KC_LEN"], adjust=False).mean()

    # Bollinger Bands (20, 2.0)
    bb_mid = c.rolling(CONFIG["BB_LEN"]).mean()
    bb_std = c.rolling(CONFIG["BB_LEN"]).std(ddof=0)
    df["bb_upper"] = bb_mid + CONFIG["BB_MULT"] * bb_std
    df["bb_lower"] = bb_mid - CONFIG["BB_MULT"] * bb_std

    # Keltner Channels (20 EMA, 1.5 * ATR)
    kc_mid = c.ewm(span=CONFIG["KC_LEN"], adjust=False).mean()
    df["kc_upper"] = kc_mid + CONFIG["KC_MULT"] * kc_atr
    df["kc_lower"] = kc_mid - CONFIG["KC_MULT"] * kc_atr

    # Squeeze Detection & Consecutive Squeeze Counter
    df["squeeze_on"] = (df["bb_upper"] < df["kc_upper"]) & (df["bb_lower"] > df["kc_lower"])
    sqz_group = (~df["squeeze_on"]).cumsum()
    df["squeeze_bars"] = df["squeeze_on"].groupby(sqz_group).cumsum()
    df["prev_squeeze_bars"] = df["squeeze_bars"].shift(1).fillna(0)

    # Squeeze Fired: Was compressed >= N bars on prior bar, now expanded
    df["squeeze_fired"] = (~df["squeeze_on"]) & (df["prev_squeeze_bars"] >= CONFIG["MIN_SQUEEZE_BARS"])

    # Volume Expansion
    df["vol_sma"] = v.rolling(CONFIG["VOL_SMA_LEN"]).mean()
    df["vol_surge"] = v >= (CONFIG["VOL_MULT"] * df["vol_sma"])

    # Intraday Session VWAP (resets daily)
    tp = (h + l + c) / 3.0
    date_key = df.index.date
    df["vwap"] = (tp * v).groupby(date_key).cumsum() / v.groupby(date_key).cumsum().replace(0, np.nan)

    # Higher Timeframe (1H) 50-EMA shifted by 1 completed bar (strictly no lookahead)
    htf_close = c.resample("1h").last().dropna()
    htf_ema = htf_close.ewm(span=CONFIG["HTF_EMA_LEN"], adjust=False).mean().shift(1)
    df["htf_ema"] = htf_ema.reindex(df.index, method="ffill")

    return df.dropna()


# ==========================================
# BACKTEST ENGINE
# ==========================================
def run_backtest_for_symbol(symbol: str, df: pd.DataFrame) -> list[dict]:
    trades = []
    capital = CONFIG["INITIAL_CAPITAL"]
    slip = CONFIG["SLIPPAGE_PCT"]

    pos = None  # Active position dict
    cur_date = None
    daily_pnl = 0.0
    consec_losses = 0

    for ts, row in df.iterrows():
        bar_date = ts.date()
        bar_time = ts.strftime("%H:%M")

        # Reset daily kill-switch counters
        if bar_date != cur_date:
            cur_date = bar_date
            daily_pnl = 0.0
            consec_losses = 0

        # ----------------------------------
        # 1. MANAGE OPEN POSITION
        # ----------------------------------
        if pos is not None:
            side = pos["side"]
            atr = row["atr"]

            # Update extreme price for Chandelier Stop
            if side == "LONG":
                pos["extreme"] = max(pos["extreme"], row["high"])
                if pos["scaled_out"]:
                    trail = pos["extreme"] - CONFIG["TRAIL_ATR_MULT"] * atr
                    pos["sl"] = max(pos["sl"], trail)
            else:
                pos["extreme"] = min(pos["extreme"], row["low"])
                if pos["scaled_out"]:
                    trail = pos["extreme"] + CONFIG["TRAIL_ATR_MULT"] * atr
                    pos["sl"] = min(pos["sl"], trail)

            # Check Stop-Loss Hit First (Conservative Intra-Bar Ordering)
            sl_hit = (side == "LONG" and row["low"] <= pos["sl"]) or (
                side == "SHORT" and row["high"] >= pos["sl"]
            )
            eod_hit = bar_time >= CONFIG["SQUARE_OFF"]

            if sl_hit or eod_hit:
                raw_exit = pos["sl"] if sl_hit else row["close"]
                exit_px = raw_exit * (1 - slip) if side == "LONG" else raw_exit * (1 + slip)
                rem_qty = pos["rem_qty"]

                if side == "LONG":
                    gross_rem = (exit_px - pos["entry_px"]) * rem_qty
                    sell_val = pos["realized_sell_val"] + exit_px * rem_qty
                    buy_val = pos["entry_px"] * pos["init_qty"]
                else:
                    gross_rem = (pos["entry_px"] - exit_px) * rem_qty
                    buy_val = pos["realized_buy_val"] + exit_px * rem_qty
                    sell_val = pos["entry_px"] * pos["init_qty"]

                total_gross = pos["realized_gross"] + gross_rem
                num_orders = 3 if pos["scaled_out"] else 2
                charges = calc_angel_intraday_charges(buy_val, sell_val, num_orders=num_orders)
                net_pnl = total_gross - charges

                capital += net_pnl
                daily_pnl += net_pnl
                consec_losses = consec_losses + 1 if net_pnl < 0 else 0

                trades.append({
                    "symbol": symbol,
                    "side": side,
                    "entry_time": pos["entry_time"],
                    "exit_time": ts,
                    "entry_px": round(pos["entry_px"], 2),
                    "exit_px": round(exit_px, 2),
                    "qty": pos["init_qty"],
                    "scaled_out": pos["scaled_out"],
                    "exit_reason": "SL/TRAIL" if sl_hit else "EOD",
                    "gross_pnl": round(total_gross, 2),
                    "charges": round(charges, 2),
                    "net_pnl": round(net_pnl, 2),
                })
                pos = None
                continue

            # Check 1.5R Scale-Out (50% off, move SL to breakeven)
            if not pos["scaled_out"]:
                tp_hit = (side == "LONG" and row["high"] >= pos["tp1"]) or (
                    side == "SHORT" and row["low"] <= pos["tp1"]
                )
                if tp_hit:
                    half_qty = pos["init_qty"] // 2
                    if half_qty > 0:
                        tp_px = pos["tp1"] * (1 - slip) if side == "LONG" else pos["tp1"] * (1 + slip)
                        if side == "LONG":
                            pos["realized_gross"] += (tp_px - pos["entry_px"]) * half_qty
                            pos["realized_sell_val"] += tp_px * half_qty
                        else:
                            pos["realized_gross"] += (pos["entry_px"] - tp_px) * half_qty
                            pos["realized_buy_val"] += tp_px * half_qty
                        pos["rem_qty"] -= half_qty
                        pos["sl"] = pos["entry_px"]  # Move stop to breakeven
                        pos["scaled_out"] = True

        # ----------------------------------
        # 2. CHECK NEW ENTRY SIGNAL
        # ----------------------------------
        if pos is None and CONFIG["ENTRY_START"] <= bar_time <= CONFIG["ENTRY_END"]:
            # Daily Kill-Switch
            if daily_pnl <= -(capital * CONFIG["DAILY_MAX_LOSS_PCT"]):
                continue
            if consec_losses >= CONFIG["DAILY_MAX_CONSEC_LOSSES"]:
                continue

            if not (row["squeeze_fired"] and row["vol_surge"]):
                continue

            long_ok = (row["close"] > row["vwap"]) and (row["close"] > row["htf_ema"]) and (row["close"] > row["bb_upper"])
            short_ok = (row["close"] < row["vwap"]) and (row["close"] < row["htf_ema"]) and (row["close"] < row["bb_lower"])

            if not (long_ok or short_ok):
                continue

            side = "LONG" if long_ok else "SHORT"
            entry_px = row["close"] * (1 + slip) if side == "LONG" else row["close"] * (1 - slip)
            stop_dist = CONFIG["INIT_SL_ATR"] * row["atr"]
            if stop_dist <= 0:
                continue

            # Volatility-normalized position sizing capped by max leverage
            risk_amt = capital * CONFIG["RISK_PER_TRADE_PCT"]
            qty_by_risk = int(risk_amt / stop_dist)
            qty_by_margin = int((capital * CONFIG["MAX_LEVERAGE"]) / entry_px)
            qty = min(qty_by_risk, qty_by_margin)
            if qty < 2:  # Need at least 2 shares to allow 50% scale-out
                continue

            sl = entry_px - stop_dist if side == "LONG" else entry_px + stop_dist
            tp1 = entry_px + CONFIG["SCALE_OUT_R"] * stop_dist if side == "LONG" else entry_px - CONFIG["SCALE_OUT_R"] * stop_dist

            pos = {
                "side": side,
                "entry_time": ts,
                "entry_px": entry_px,
                "init_qty": qty,
                "rem_qty": qty,
                "sl": sl,
                "tp1": tp1,
                "extreme": row["high"] if side == "LONG" else row["low"],
                "scaled_out": False,
                "realized_gross": 0.0,
                "realized_buy_val": 0.0,
                "realized_sell_val": 0.0,
            }

    return trades


# ==========================================
# METRICS & REPORTING
# ==========================================
def compute_metrics(trades_df: pd.DataFrame, initial_capital: float, label: str) -> str:
    if trades_df.empty:
        return f"=== {label} ===\nNo trades executed.\n"

    df = trades_df.sort_values("exit_time").copy()
    total_trades = len(df)
    wins = df[df["net_pnl"] > 0]
    losses = df[df["net_pnl"] <= 0]

    win_rate = (len(wins) / total_trades) * 100
    gross_profit = wins["net_pnl"].sum()
    gross_loss = abs(losses["net_pnl"].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    net_pnl = df["net_pnl"].sum()
    total_charges = df["charges"].sum()
    roi_pct = (net_pnl / initial_capital) * 100

    # Equity curve & Max Drawdown
    df["equity"] = initial_capital + df["net_pnl"].cumsum()
    df["peak"] = df["equity"].cummax()
    df["dd_pct"] = ((df["equity"] - df["peak"]) / df["peak"]) * 100
    max_dd_pct = df["dd_pct"].min()

    # Daily Sharpe Ratio (annualized)
    daily_ret = df.set_index("exit_time")["net_pnl"].resample("D").sum() / initial_capital
    daily_ret = daily_ret[daily_ret != 0]
    sharpe = (daily_ret.mean() / daily_ret.std()) * math.sqrt(252) if len(daily_ret) > 1 and daily_ret.std() > 0 else 0.0

    return (
        f"=== {label} ===\n"
        f"Trades: {total_trades} | Win Rate: {win_rate:.1f}% | Profit Factor: {profit_factor:.2f}\n"
        f"Net P&L: ₹{net_pnl:,.2f} ({roi_pct:+.2f}%) | Total Charges: ₹{total_charges:,.2f}\n"
        f"Max Drawdown: {max_dd_pct:.2f}% | Annualized Sharpe: {sharpe:.2f}\n"
    )


def send_telegram(message: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        requests.post(url, json={"chat_id": chat_id, "text": f"[SQUEEZE-BACKTEST]\n{message}"}, timeout=15)
    except Exception as e:
        print(f"[WARN] Telegram send failed: {e}")


# ==========================================
# MAIN ENTRYPOINT
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Squeeze-Flow Engine Backtester")
    parser.add_argument("--symbols", type=str, default="RELIANCE-EQ,SBIN-EQ,HDFCBANK-EQ,ICICIBANK-EQ,INFY-EQ")
    parser.add_argument("--interval", type=str, default="FIVE_MINUTE", choices=["FIVE_MINUTE", "FIFTEEN_MINUTE"])
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--capital", type=float, default=100000.0)
    args = parser.parse_args()

    CONFIG["INITIAL_CAPITAL"] = args.capital
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    smart_api = init_smartapi()
    token_map = get_symbol_tokens(symbols)

    all_trades = []
    for sym, token in token_map.items():
        raw_df = fetch_historical_candles(smart_api, sym, token, args.interval, args.days)
        if raw_df.empty:
            print(f"[WARN] No data returned for {sym}")
            continue
        ind_df = compute_indicators(raw_df)
        sym_trades = run_backtest_for_symbol(sym, ind_df)
        all_trades.extend(sym_trades)
        print(f"[DONE] {sym}: {len(sym_trades)} trades")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    trades_df = pd.DataFrame(all_trades)

    if trades_df.empty:
        summary = "No trades triggered across the selected universe and timeframe."
        print(summary)
        send_telegram(summary)
        return

    trades_df = trades_df.sort_values("exit_time").reset_index(drop=True)
    trades_df.to_csv(os.path.join(RESULTS_DIR, "trades.csv"), index=False)

    # 70% In-Sample / 30% Out-of-Sample chronological split
    split_idx = int(len(trades_df) * 0.70)
    is_df = trades_df.iloc[:split_idx]
    oos_df = trades_df.iloc[split_idx:]

    report = "\n".join([
        f"Squeeze-Flow Engine ({args.interval}, {args.days}d, Capital ₹{args.capital:,.0f})",
        f"Universe: {', '.join(token_map.keys())}\n",
        compute_metrics(trades_df, args.capital, "FULL PERIOD"),
        compute_metrics(is_df, args.capital, "IN-SAMPLE (First 70%)"),
        compute_metrics(oos_df, args.capital, "OUT-OF-SAMPLE (Last 30%)"),
    ])

    print("\n" + report)
    with open(os.path.join(RESULTS_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    send_telegram(report)


if __name__ == "__main__":
    main()
