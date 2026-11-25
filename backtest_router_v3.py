import os
import time
import pyotp
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from SmartApi import SmartConnect

# ==========================================
# 1. CONFIGURATION & ACTIVE UNIVERSE
# ==========================================
INITIAL_CAPITAL = 100000.0
SLIPPAGE_TICKS = 1
TICK_SIZE = 0.05

# Four validated winners (SBIN removed after 60d SKIP verdict)
UNIVERSE = [
    {"ticker": "HDFCBANK",  "exchange": "NSE", "token": "1333"},
    {"ticker": "RELIANCE",  "exchange": "NSE", "token": "2885"},
    {"ticker": "NIFTY",     "exchange": "NSE", "token": "99926000"},
    {"ticker": "BANKNIFTY", "exchange": "NSE", "token": "99926009"},
]

LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "180"))
TEST_MODE = os.getenv("TEST_MODE", "BOTH").upper()  # BOTH, SWING_CNC, or INTRADAY_MIS


# ==========================================
# 2. REALISTIC ANGEL ONE FEE CALCULATOR
# ==========================================
def calc_angel_charges(buy_val: float, sell_val: float, mode: str) -> float:
    buy_brok = max(5.0, min(20.0, buy_val * 0.001))
    sell_brok = max(5.0, min(20.0, sell_val * 0.001))
    txn = (buy_val + sell_val) * 0.0000307
    sebi = (buy_val + sell_val) * 0.000001
    gst = 0.18 * (buy_brok + sell_brok + txn + sebi)

    if mode == "SWING_CNC":
        stt = (buy_val + sell_val) * 0.001
        stamp = buy_val * 0.00015
        dp = 20.0 * 1.18  # INR 20 + 18% GST per delivery sell
    else:  # INTRADAY_MIS
        stt = sell_val * 0.00025
        stamp = buy_val * 0.00003
        dp = 0.0

    return buy_brok + sell_brok + txn + sebi + gst + stt + stamp + dp


# ==========================================
# 3. ANGEL ONE SMARTAPI DATA FETCHER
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


def fetch_5m_candles(smart_api: SmartConnect, exchange: str, token: str, days: int) -> pd.DataFrame:
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=days)

    chunks = []
    curr_start = start_dt
    while curr_start < end_dt:
        curr_end = min(curr_start + timedelta(days=50), end_dt)
        params = {
            "exchange": exchange,
            "symboltoken": token,
            "interval": "FIVE_MINUTE",
            "fromdate": curr_start.strftime("%Y-%m-%d 09:15"),
            "todate": curr_end.strftime("%Y-%m-%d 15:30"),
        }
        resp = smart_api.getCandleData(params)
        if resp.get("status") and resp.get("data"):
            chunks.extend(resp["data"])
        time.sleep(0.8)  # Safe rate limit for 180d+ multi-chunk requests
        curr_start = curr_end + timedelta(minutes=5)

    if not chunks:
        return pd.DataFrame()

    df = pd.DataFrame(chunks, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df


# ==========================================
# 4. TRADINGVIEW-PARITY INDICATORS (WILDER)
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
    avg_gain = rma(gain, length)
    avg_loss = rma(loss, length)
    rs = avg_gain / avg_loss.replace(0, np.nan)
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
# 5. DUAL-MODE BACKTEST ENGINE
# ==========================================
def run_backtest(ticker: str, df_raw: pd.DataFrame, mode: str):
    t_upper = ticker.upper()
    is_reliance = "RELIANCE" in t_upper
    is_banknifty = "BANK" in t_upper
    is_nifty50 = ("NIFTY" in t_upper) and (not is_banknifty)

    donchian_len = 24 if is_reliance else 20
    adx_min = 20 if (is_reliance or is_nifty50) else 18
    cooldown = 4 if is_reliance else (14 if is_nifty50 else 10)
    use_pullback = not is_reliance

    profile = (
        "BREAKOUT (v3)" if is_reliance
        else "APEX NIFTY (v3)" if is_nifty50
        else "APEX HYBRID"
    )

    df = df_raw.copy()
    df["supertrend"], df["st_dir"] = calc_supertrend(df, 3.0, 10)
    df["upper_box"] = df["high"].shift(1).rolling(donchian_len).max()
    df["ema_fast"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_macro"] = df["close"].ewm(span=100, adjust=False).mean()
    df["atr"] = calc_atr(df, 14)
    df["rsi"] = calc_rsi(df["close"], 14)
    df["di_plus"], df["di_minus"], df["adx"] = calc_dmi(df, 14)
    df["prev_high"] = df["high"].shift(1)

    equity = INITIAL_CAPITAL
    peak_equity = INITIAL_CAPITAL
    max_dd_pct = 0.0
    total_fees = 0.0

    in_pos = False
    qty = 0.0
    entry_price = 0.0
    signal_close = 0.0
    highest_run = 0.0
    entry_time = None
    last_exit_bar = -999
    pending_entry = False

    trades = []

    for i in range(105, len(df)):
        row = df.iloc[i]
        ts = row["timestamp"]
        bar_hm = ts.hour * 100 + ts.minute

        if mode == "INTRADAY_MIS":
            in_entry_window = 925 <= bar_hm < 1445
            force_eod_exit = bar_hm >= 1515
        else:
            in_entry_window = not (915 <= bar_hm < 925)
            force_eod_exit = False

        # Cancel pending entry if intraday cutoff hit
        if pending_entry and force_eod_exit:
            pending_entry = False

        # 1. Execute pending market entry on current bar's Open
        if pending_entry and not in_pos:
            fill_price = row["open"] + (SLIPPAGE_TICKS * TICK_SIZE)
            qty = equity / fill_price
            entry_price = fill_price
            highest_run = row["high"]
            entry_time = ts
            in_pos = True
            pending_entry = False

        # 2. Manage open position
        if in_pos:
            highest_run = max(highest_run, row["high"])
            atr_val = row["atr"]
            st_val = row["supertrend"]
            is_bear_st = row["st_dir"] > 0

            if is_reliance:
                be_armed = highest_run >= (signal_close + atr_val * 1.5)
                active_stop = max(st_val, signal_close + atr_val * 0.15) if be_armed else st_val
                target_price = signal_close + (atr_val * 4.5)
            else:
                ratchet_armed = highest_run >= (signal_close + atr_val * 3.0)
                locked_floor = signal_close + (atr_val * 1.2)
                trail_tight = highest_run - (atr_val * 2.2)
                active_stop = max(st_val, locked_floor, trail_tight) if ratchet_armed else st_val
                target_price = signal_close + (atr_val * 6.0)

            exit_price = None
            exit_reason = None

            if row["low"] <= active_stop:
                exit_price = min(row["open"], active_stop) - (SLIPPAGE_TICKS * TICK_SIZE)
                exit_reason = "Stop / Trail"
            elif row["high"] >= target_price:
                exit_price = max(row["open"], target_price)
                exit_reason = "Target Hit"
            elif force_eod_exit:
                exit_price = row["close"] - (SLIPPAGE_TICKS * TICK_SIZE)
                exit_reason = "15:15 EOD Square-Off"
            elif is_bear_st:
                exit_price = row["close"] - (SLIPPAGE_TICKS * TICK_SIZE)
                exit_reason = "Trend Reversed"

            if exit_price is not None:
                buy_val = qty * entry_price
                sell_val = qty * exit_price
                fees = calc_angel_charges(buy_val, sell_val, mode)
                gross_pnl = sell_val - buy_val
                net_pnl = gross_pnl - fees

                equity += net_pnl
                total_fees += fees

                peak_equity = max(peak_equity, equity)
                dd_pct = ((peak_equity - equity) / peak_equity) * 100.0
                max_dd_pct = max(max_dd_pct, dd_pct)

                trades.append({
                    "ticker": ticker,
                    "mode": mode,
                    "profile": profile,
                    "entry_time": entry_time,
                    "exit_time": ts,
                    "entry_price": round(entry_price, 2),
                    "exit_price": round(exit_price, 2),
                    "fees_inr": round(fees, 2),
                    "net_pnl": round(net_pnl, 2),
                    "reason": exit_reason,
                })
                in_pos = False
                last_exit_bar = i
                continue

        # 3. Evaluate Entry Signal on Bar Close
        if (not in_pos) and in_entry_window and ((i - last_exit_bar) >= cooldown):
            is_bull_st = row["st_dir"] < 0
            if is_reliance:
                ema_align = row["close"] > row["ema_macro"]
                is_macro_bull = is_bull_st and ema_align and (row["di_plus"] > row["di_minus"]) and (row["adx"] >= adx_min)
                signal = is_macro_bull and (row["close"] > row["upper_box"])
            else:
                ema_align = (row["close"] > row["ema_macro"]) and (row["ema_fast"] > row["ema_macro"])
                is_macro_bull = is_bull_st and ema_align and (row["di_plus"] > row["di_minus"]) and (row["adx"] >= adx_min)
                breakout_long = (row["close"] > row["upper_box"]) and (row["close"] > row["open"]) and (row["rsi"] > 55.0)
                pullback_long = (
                    use_pullback
                    and (row["low"] <= row["ema_fast"] + row["atr"] * 0.25)
                    and (row["close"] > row["ema_fast"])
                    and (row["close"] > row["prev_high"])
                    and (row["close"] > row["open"])
                    and (row["rsi"] > 50.0)
                )
                signal = is_macro_bull and (breakout_long or pullback_long)

            if signal:
                pending_entry = True
                signal_close = row["close"]

    # Compute Performance Metrics
    total_trades = len(trades)
    wins = [t["net_pnl"] for t in trades if t["net_pnl"] > 0]
    losses = [t["net_pnl"] for t in trades if t["net_pnl"] <= 0]

    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    pf = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
    net_profit = equity - INITIAL_CAPITAL
    net_pct = (net_profit / INITIAL_CAPITAL) * 100.0

    if total_trades < 10:
        verdict = "NEEDS DATA"
    elif pf >= 1.30 and max_dd_pct < 15.0 and net_profit > 0:
        verdict = "DEPLOYABLE"
    elif pf >= 1.05 and net_profit > 0:
        verdict = "PROFITABLE"
    else:
        verdict = "SKIP"

    summary = {
        "Ticker": ticker,
        "Mode": mode,
        "Trades": total_trades,
        "Win %": round(win_rate, 2),
        "PF": round(pf, 2),
        "Fees (INR)": round(total_fees, 0),
        "Net (INR)": round(net_profit, 0),
        "Return %": round(net_pct, 2),
        "Max DD %": round(max_dd_pct, 2),
        "Verdict": verdict,
    }
    return summary, trades


# ==========================================
# 6. MAIN RUNNER
# ==========================================
def main():
    smart_api = connect_smartapi()
    modes_to_run = ["SWING_CNC", "INTRADAY_MIS"] if TEST_MODE == "BOTH" else [TEST_MODE]

    summaries = []
    all_trades = []

    for item in UNIVERSE:
        ticker = item["ticker"]
        print(f"Fetching {LOOKBACK_DAYS}d 5m data for {ticker}...")
        df = fetch_5m_candles(smart_api, item["exchange"], item["token"], LOOKBACK_DAYS)
        if df.empty or len(df) < 120:
            print(f"Skipping {ticker}: insufficient data ({len(df)} rows).")
            continue

        for mode in modes_to_run:
            summary, trades = run_backtest(ticker, df, mode)
            summaries.append(summary)
            all_trades.extend(trades)

    summary_df = pd.DataFrame(summaries)
    ledger_df = pd.DataFrame(all_trades)

    summary_df.to_csv("v3_stress_summary.csv", index=False)
    ledger_df.to_csv("v3_stress_ledger.csv", index=False)

    md_table = summary_df.to_markdown(index=False) if not summary_df.empty else "No results generated."
    print(f"\n=== {LOOKBACK_DAYS}-DAY STRESS TEST ({TEST_MODE}) ===")
    print(md_table)

    gh_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as f:
            f.write(f"## Master Auto-Router v3 — {LOOKBACK_DAYS}-Day Stress Test ({TEST_MODE})\n\n")
            f.write(md_table + "\n")


if __name__ == "__main__":
    main()
