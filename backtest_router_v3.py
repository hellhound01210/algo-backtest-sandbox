import os
import time
import pyotp
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from SmartApi import SmartConnect

# ==========================================
# 1. CONFIGURATION & UNIVERSE
# ==========================================
INITIAL_CAPITAL = 100000.0
SLIPPAGE_TICKS = 1
TICK_SIZE = 0.05

UNIVERSE = [
    {"ticker": "HDFCBANK",  "exchange": "NSE", "token": "1333"},
    {"ticker": "RELIANCE",  "exchange": "NSE", "token": "2885"},
    {"ticker": "NIFTY",     "exchange": "NSE", "token": "99926000"},
    {"ticker": "BANKNIFTY", "exchange": "NSE", "token": "99926009"},
]

LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "365"))


# ==========================================
# 2. EXACT ANGEL ONE STATUTORY FEE MODEL
# ==========================================
def calc_angel_charges(buy_val: float, sell_val: float, mode: str) -> float:
    buy_brok = max(5.0, min(20.0, buy_val * 0.001))
    sell_brok = max(5.0, min(20.0, sell_val * 0.001))
    txn = (buy_val + sell_val) * 0.0000307
    sebi = (buy_val + sell_val) * 0.000001
    gst = 0.18 * (buy_brok + sell_brok + txn + sebi)

    if mode == "1H_SWING_CNC":
        stt = (buy_val + sell_val) * 0.001
        stamp = buy_val * 0.00015
        dp = 20.0 * 1.18  # INR 20 + 18% GST per delivery sell
    else:  # 15M_INTRADAY_MIS
        stt = sell_val * 0.00025
        stamp = buy_val * 0.00003
        dp = 0.0

    return buy_brok + sell_brok + txn + sebi + gst + stt + stamp + dp


# ==========================================
# 3. SMARTAPI CONNECTION & DATA FETCHER
# ==========================================
def connect_smartapi() -> SmartConnect:
    api_key = os.getenv("ANGEL_HIST_API_KEY") or os.environ["ANGEL_API_KEY"]
    client_code = os.environ["ANGEL_CLIENT_CODE"]
    pin = os.environ["ANGEL_PIN"]
    totp_secret = os.environ["ANGEL_TOTP_SECRET"]

    smart_api = SmartConnect(api_key=api_key.strip())
    totp = pyotp.TOTP(totp_secret.strip()).now()
    session = smart_api.generateSession(client_code.strip(), pin.strip(), totp)

    if not session.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {session}")
    return smart_api


def fetch_candles(smart_api: SmartConnect, exchange: str, token: str, interval: str, days: int) -> pd.DataFrame:
    # SmartAPI limits: FIFTEEN_MINUTE = 200d, ONE_HOUR = 400d
    chunk_days = 150 if interval == "FIFTEEN_MINUTE" else 350
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=days)

    chunks = []
    curr_start = start_dt
    while curr_start < end_dt:
        curr_end = min(curr_start + timedelta(days=chunk_days), end_dt)
        params = {
            "exchange": exchange,
            "symboltoken": token,
            "interval": interval,
            "fromdate": curr_start.strftime("%Y-%m-%d 09:15"),
            "todate": curr_end.strftime("%Y-%m-%d 15:30"),
        }
        resp = smart_api.getCandleData(params)
        if resp.get("status") and resp.get("data"):
            chunks.extend(resp["data"])
        time.sleep(0.8)
        curr_start = curr_end + timedelta(minutes=15)

    if not chunks:
        return pd.DataFrame()

    df = pd.DataFrame(chunks, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df


# ==========================================
# 4. WILDER INDICATORS
# ==========================================
def rma(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(alpha=1.0 / length, adjust=False).mean()


def calc_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return rma(tr, length)


def calc_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    rs = rma(gain, length) / rma(loss, length).replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def calc_dmi(df: pd.DataFrame, length: int = 14):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)

    atr = calc_atr(df, length).replace(0, np.nan)
    di_plus = 100.0 * rma(pd.Series(plus_dm, index=df.index), length) / atr
    di_minus = 100.0 * rma(pd.Series(minus_dm, index=df.index), length) / atr

    dx = 100.0 * (di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan)
    adx = rma(dx.fillna(0.0), length)
    return di_plus.fillna(0.0), di_minus.fillna(0.0), adx.fillna(0.0)


def calc_supertrend(df: pd.DataFrame, factor: float = 3.0, period: int = 10):
    atr = calc_atr(df, period)
    hl2 = (df["high"] + df["low"]) / 2.0
    upper_basic = (hl2 + factor * atr).values
    lower_basic = (hl2 - factor * atr).values
    close = df["close"].values

    n = len(df)
    upper_band = np.copy(upper_basic)
    lower_band = np.copy(lower_basic)
    direction = np.ones(n, dtype=int)
    supertrend = np.zeros(n, dtype=float)

    for i in range(1, n):
        if lower_basic[i] > lower_band[i - 1] or close[i - 1] < lower_band[i - 1]:
            lower_band[i] = lower_basic[i]
        else:
            lower_band[i] = lower_band[i - 1]

        if upper_basic[i] < upper_band[i - 1] or close[i - 1] > upper_band[i - 1]:
            upper_band[i] = upper_basic[i]
        else:
            upper_band[i] = upper_band[i - 1]

        prev_dir = direction[i - 1]
        if prev_dir == 1:
            direction[i] = -1 if close[i] > upper_band[i] else 1
        else:
            direction[i] = 1 if close[i] < lower_band[i] else -1

        supertrend[i] = lower_band[i] if direction[i] == -1 else upper_band[i]

    return pd.Series(supertrend, index=df.index), pd.Series(direction, index=df.index)


# ==========================================
# 5. ENGINE A: 15M HIGH-CONVICTION MIS INTRADAY
# ==========================================
def run_15m_mis(ticker: str, df_raw: pd.DataFrame):
    df = df_raw.copy()
    df["supertrend"], df["st_dir"] = calc_supertrend(df, 3.0, 10)
    df["ema_fast"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=50, adjust=False).mean()
    df["upper_box"] = df["high"].shift(1).rolling(12).max()
    df["atr"] = calc_atr(df, 14)
    df["rsi"] = calc_rsi(df["close"], 14)
    df["di_plus"], df["di_minus"], df["adx"] = calc_dmi(df, 14)
    df["vol_sma"] = df["volume"].rolling(20).mean()
    df["prev_high"] = df["high"].shift(1)
    has_volume = df["volume"].sum() > 0

    equity = INITIAL_CAPITAL
    peak_equity = INITIAL_CAPITAL
    max_dd_pct = 0.0
    total_fees = 0.0

    in_pos = False
    qty = 0.0
    entry_price = 0.0
    entry_atr = 0.0
    highest_run = 0.0
    entry_time = None
    pending_entry = False
    last_trade_date = None
    trades = []

    for i in range(60, len(df)):
        row = df.iloc[i]
        ts = row["timestamp"]
        cur_date = ts.date()
        bar_hm = ts.hour * 100 + ts.minute

        in_entry_window = 930 <= bar_hm <= 1330
        force_eod = bar_hm >= 1515

        if pending_entry and force_eod:
            pending_entry = False

        if pending_entry and not in_pos:
            fill_price = row["open"] + (SLIPPAGE_TICKS * TICK_SIZE)
            qty = equity / fill_price
            entry_price = fill_price
            entry_atr = row["atr"]
            highest_run = row["high"]
            entry_time = ts
            last_trade_date = cur_date
            in_pos = True
            pending_entry = False

        if in_pos:
            highest_run = max(highest_run, row["high"])
            base_stop = max(row["supertrend"], entry_price - (entry_atr * 1.8))
            be_armed = highest_run >= (entry_price + entry_atr * 1.6)
            active_stop = max(base_stop, entry_price + entry_atr * 0.20) if be_armed else base_stop
            target_price = entry_price + (entry_atr * 4.0)

            exit_price = None
            reason = None
            if row["low"] <= active_stop:
                exit_price = min(row["open"], active_stop) - (SLIPPAGE_TICKS * TICK_SIZE)
                reason = "Stop / Trail"
            elif row["high"] >= target_price:
                exit_price = max(row["open"], target_price)
                reason = "Target Hit"
            elif force_eod:
                exit_price = row["close"] - (SLIPPAGE_TICKS * TICK_SIZE)
                reason = "15:15 EOD Square-Off"
            elif row["st_dir"] > 0:
                exit_price = row["close"] - (SLIPPAGE_TICKS * TICK_SIZE)
                reason = "Trend Reversed"

            if exit_price is not None:
                buy_val = qty * entry_price
                sell_val = qty * exit_price
                fees = calc_angel_charges(buy_val, sell_val, "15M_INTRADAY_MIS")
                net_pnl = (sell_val - buy_val) - fees
                equity += net_pnl
                total_fees += fees

                peak_equity = max(peak_equity, equity)
                max_dd_pct = max(max_dd_pct, ((peak_equity - equity) / peak_equity) * 100.0)
                trades.append({
                    "ticker": ticker, "engine": "15M_INTRADAY_MIS",
                    "entry_time": entry_time, "exit_time": ts,
                    "entry_price": round(entry_price, 2), "exit_price": round(exit_price, 2),
                    "fees_inr": round(fees, 2), "net_pnl": round(net_pnl, 2), "reason": reason,
                })
                in_pos = False
                continue

        # Max 1 high-conviction trade per day
        if (not in_pos) and in_entry_window and (last_trade_date != cur_date):
            is_bull = (
                row["st_dir"] < 0
                and row["close"] > row["ema_slow"]
                and row["ema_fast"] > row["ema_slow"]
                and row["di_plus"] > row["di_minus"]
                and row["adx"] >= 22.0
            )
            vol_ok = (not has_volume) or (row["volume"] > row["vol_sma"] * 1.15)
            breakout = row["close"] > row["upper_box"] and row["close"] > row["open"] and row["rsi"] > 56.0
            pullback = (
                row["low"] <= (row["ema_fast"] + row["atr"] * 0.25)
                and row["close"] > row["ema_fast"]
                and row["close"] > row["prev_high"]
                and row["close"] > row["open"]
                and row["rsi"] > 52.0
            )
            if is_bull and vol_ok and (breakout or pullback):
                pending_entry = True

    return summarize(ticker, "15M_INTRADAY_MIS", equity, total_fees, max_dd_pct, trades), trades


# ==========================================
# 6. ENGINE B: 1H POSITIONAL CNC SWING
# ==========================================
def run_1h_cnc(ticker: str, df_raw: pd.DataFrame):
    df = df_raw.copy()
    df["supertrend"], df["st_dir"] = calc_supertrend(df, 3.0, 10)
    df["ema_macro"] = df["close"].ewm(span=50, adjust=False).mean()
    df["upper_box"] = df["high"].shift(1).rolling(20).max()
    df["atr"] = calc_atr(df, 14)
    df["rsi"] = calc_rsi(df["close"], 14)
    df["di_plus"], df["di_minus"], df["adx"] = calc_dmi(df, 14)

    equity = INITIAL_CAPITAL
    peak_equity = INITIAL_CAPITAL
    max_dd_pct = 0.0
    total_fees = 0.0

    in_pos = False
    qty = 0.0
    entry_price = 0.0
    entry_atr = 0.0
    highest_run = 0.0
    entry_time = None
    last_exit_bar = -999
    pending_entry = False
    trades = []

    for i in range(60, len(df)):
        row = df.iloc[i]
        ts = row["timestamp"]

        if pending_entry and not in_pos:
            fill_price = row["open"] + (SLIPPAGE_TICKS * TICK_SIZE)
            qty = equity / fill_price
            entry_price = fill_price
            entry_atr = row["atr"]
            highest_run = row["high"]
            entry_time = ts
            in_pos = True
            pending_entry = False

        if in_pos:
            highest_run = max(highest_run, row["high"])
            ratchet_armed = highest_run >= (entry_price + entry_atr * 3.5)
            locked_floor = entry_price + (entry_atr * 1.5)
            trail_stop = highest_run - (entry_atr * 2.5)
            active_stop = max(row["supertrend"], locked_floor, trail_stop) if ratchet_armed else row["supertrend"]

            exit_price = None
            reason = None
            if row["low"] <= active_stop:
                exit_price = min(row["open"], active_stop) - (SLIPPAGE_TICKS * TICK_SIZE)
                reason = "Supertrend / Ratchet"
            elif row["st_dir"] > 0:
                exit_price = row["close"] - (SLIPPAGE_TICKS * TICK_SIZE)
                reason = "Trend Reversed"

            if exit_price is not None:
                buy_val = qty * entry_price
                sell_val = qty * exit_price
                fees = calc_angel_charges(buy_val, sell_val, "1H_SWING_CNC")
                net_pnl = (sell_val - buy_val) - fees
                equity += net_pnl
                total_fees += fees

                peak_equity = max(peak_equity, equity)
                max_dd_pct = max(max_dd_pct, ((peak_equity - equity) / peak_equity) * 100.0)
                trades.append({
                    "ticker": ticker, "engine": "1H_SWING_CNC",
                    "entry_time": entry_time, "exit_time": ts,
                    "entry_price": round(entry_price, 2), "exit_price": round(exit_price, 2),
                    "fees_inr": round(fees, 2), "net_pnl": round(net_pnl, 2), "reason": reason,
                })
                in_pos = False
                last_exit_bar = i
                continue

        # Cooldown of 8 trading hours (~1.1 days)
        if (not in_pos) and ((i - last_exit_bar) >= 8):
            is_bull = (
                row["st_dir"] < 0
                and row["close"] > row["ema_macro"]
                and row["di_plus"] > row["di_minus"]
                and row["adx"] >= 20.0
            )
            breakout = row["close"] > row["upper_box"] and row["close"] > row["open"] and row["rsi"] > 55.0
            if is_bull and breakout:
                pending_entry = True

    return summarize(ticker, "1H_SWING_CNC", equity, total_fees, max_dd_pct, trades), trades


# ==========================================
# 7. SUMMARY & SHOOTOUT WINNER
# ==========================================
def summarize(ticker: str, engine: str, equity: float, total_fees: float, max_dd_pct: float, trades: list):
    total_trades = len(trades)
    wins = [t["net_pnl"] for t in trades if t["net_pnl"] > 0]
    losses = [t["net_pnl"] for t in trades if t["net_pnl"] <= 0]

    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 0 else (99.0 if gp > 0 else 0.0)
    net_profit = equity - INITIAL_CAPITAL
    net_pct = (net_profit / INITIAL_CAPITAL) * 100.0

    if total_trades < 6:
        verdict = "LOW SAMPLE"
    elif pf >= 1.30 and max_dd_pct < 15.0 and net_profit > 0:
        verdict = "DEPLOYABLE"
    elif pf >= 1.05 and net_profit > 0:
        verdict = "PROFITABLE"
    else:
        verdict = "SKIP"

    return {
        "Ticker": ticker,
        "Engine": engine,
        "Trades": total_trades,
        "Win %": round(win_rate, 1),
        "PF": round(pf, 2),
        "Fees": round(total_fees, 0),
        "Net (INR)": round(net_profit, 0),
        "Ret %": round(net_pct, 2),
        "Max DD %": round(max_dd_pct, 2),
        "Verdict": verdict,
    }


def main():
    smart_api = connect_smartapi()
    summaries = []
    all_trades = []

    for item in UNIVERSE:
        ticker = item["ticker"]
        print(f"Fetching {LOOKBACK_DAYS}d 15m & 1H data for {ticker}...")
        df_15m = fetch_candles(smart_api, item["exchange"], item["token"], "FIFTEEN_MINUTE", LOOKBACK_DAYS)
        df_1h = fetch_candles(smart_api, item["exchange"], item["token"], "ONE_HOUR", LOOKBACK_DAYS)

        if len(df_15m) >= 80:
            s_15, t_15 = run_15m_mis(ticker, df_15m)
            summaries.append(s_15)
            all_trades.extend(t_15)
        if len(df_1h) >= 80:
            s_1h, t_1h = run_1h_cnc(ticker, df_1h)
            summaries.append(s_1h)
            all_trades.extend(t_1h)

    summary_df = pd.DataFrame(summaries)
    ledger_df = pd.DataFrame(all_trades)

    summary_df.to_csv("v3_stress_summary.csv", index=False)
    ledger_df.to_csv("v3_stress_ledger.csv", index=False)

    # Aggregate shootout totals per engine
    agg = summary_df.groupby("Engine", as_index=False).agg({
        "Trades": "sum",
        "Fees": "sum",
        "Net (INR)": "sum",
        "Ret %": "mean",
        "PF": "mean",
        "Max DD %": "max",
    }).round(2)

    winner_row = agg.sort_values("Net (INR)", ascending=False).iloc[0]
    winner_banner = f"WINNER: {winner_row['Engine']} | Total Net: INR {winner_row['Net (INR)']} | Avg Return: {winner_row['Ret %']}% | Total Fees: INR {winner_row['Fees']}"

    md_main = summary_df.to_markdown(index=False)
    md_agg = agg.to_markdown(index=False)

    print(f"\n=== {LOOKBACK_DAYS}-DAY SHOOTOUT: 15m MIS vs 1H CNC ===")
    print(md_main)
    print("\n=== PORTFOLIO TOTALS ===")
    print(md_agg)
    print("\n" + winner_banner)

    gh_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as f:
            f.write(f"## {LOOKBACK_DAYS}-Day Shootout: 15m MIS Intraday vs 1H CNC Swing\n\n")
            f.write(md_main + "\n\n### Portfolio Totals\n\n" + md_agg + f"\n\n**{winner_banner}**\n")


if __name__ == "__main__":
    main()
