import os
import time
import pyotp
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from SmartApi import SmartConnect

# ==========================================
# 1. CONFIGURATION & HIGH-BETA NSE UNIVERSE
# ==========================================
INITIAL_CAPITAL = 100000.0
SLIPPAGE_TICKS = 1
TICK_SIZE = 0.05

HIGH_BETA_SYMBOLS = [
    "BAJFINANCE",
    "JINDALSTEL",
    "TRENT",
    "SHRIRAMFIN",
    "DLF",
    "BEL",
]

LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "365"))
SCRIP_MASTER_URL = "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"


# ==========================================
# 2. EXACT ANGEL ONE MIS STATUTORY FEES
# ==========================================
def calc_mis_charges(buy_val: float, sell_val: float) -> float:
    buy_brok = max(5.0, min(20.0, buy_val * 0.001))
    sell_brok = max(5.0, min(20.0, sell_val * 0.001))
    txn = (buy_val + sell_val) * 0.0000307
    sebi = (buy_val + sell_val) * 0.000001
    gst = 0.18 * (buy_brok + sell_brok + txn + sebi)
    stt = sell_val * 0.00025       # 0.025% on sell leg only
    stamp = buy_val * 0.00003      # 0.003% on buy leg only
    return buy_brok + sell_brok + txn + sebi + gst + stt + stamp


# ==========================================
# 3. SMARTAPI LOGIN & DYNAMIC TOKEN RESOLVER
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


def resolve_nse_tokens(symbols: list) -> list:
    target_map = {f"{s}-EQ": s for s in symbols}
    data = None
    for attempt in range(3):
        try:
            resp = requests.get(SCRIP_MASTER_URL, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            break
        except Exception as e:
            print(f"Scrip master fetch attempt {attempt + 1} failed: {e}")
            time.sleep(2)

    if not data:
        raise RuntimeError("Could not download Angel One OpenAPIScripMaster.json")

    resolved = []
    found = set()
    for row in data:
        if row.get("exch_seg") == "NSE" and row.get("symbol") in target_map:
            ticker = target_map[row["symbol"]]
            if ticker not in found:
                resolved.append({
                    "ticker": ticker,
                    "exchange": "NSE",
                    "token": str(row["token"]),
                })
                found.add(ticker)

    missing = set(symbols) - found
    if missing:
        print(f"Warning: tokens not found for {missing}")
    return resolved


def fetch_15m_candles(smart_api: SmartConnect, exchange: str, token: str, days: int) -> pd.DataFrame:
    chunk_days = 150  # SmartAPI limit for FIFTEEN_MINUTE is 200 days/request
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=days)

    chunks = []
    curr_start = start_dt
    while curr_start < end_dt:
        curr_end = min(curr_start + timedelta(days=chunk_days), end_dt)
        params = {
            "exchange": exchange,
            "symboltoken": token,
            "interval": "FIFTEEN_MINUTE",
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
# 4. INDICATORS (WILDER + INTRADAY VWAP)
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


def add_intraday_vwap_and_orb(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["trade_date"] = df["timestamp"].dt.date
    df["tp"] = (df["high"] + df["low"] + df["close"]) / 3.0
    df["tp_vol"] = df["tp"] * df["volume"]

    cum_tp_vol = df.groupby("trade_date")["tp_vol"].cumsum()
    cum_vol = df.groupby("trade_date")["volume"].cumsum().replace(0, np.nan)
    df["vwap"] = (cum_tp_vol / cum_vol).fillna(df["tp"])

    # First 15-minute candle (09:15) defines the daily Opening Range
    first_bars = df.groupby("trade_date").first()[["high", "low"]].rename(
        columns={"high": "orb_high", "low": "orb_low"}
    )
    df = df.merge(first_bars, on="trade_date", how="left")
    return df


# ==========================================
# 5. TWO-WAY 15M HIGH-BETA MIS ENGINE
# ==========================================
def run_twoway_mis(ticker: str, df_raw: pd.DataFrame):
    df = add_intraday_vwap_and_orb(df_raw)
    df["ema_fast"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=50, adjust=False).mean()
    df["atr"] = calc_atr(df, 14)
    df["rsi"] = calc_rsi(df["close"], 14)
    df["di_plus"], df["di_minus"], df["adx"] = calc_dmi(df, 14)
    df["vol_sma"] = df["volume"].rolling(20).mean()
    df["box_high"] = df["high"].shift(1).rolling(10).max()
    df["box_low"] = df["low"].shift(1).rolling(10).min()

    equity = INITIAL_CAPITAL
    peak_equity = INITIAL_CAPITAL
    max_dd_pct = 0.0
    total_fees = 0.0

    pos_side = None       # "LONG", "SHORT", or None
    qty = 0.0
    entry_price = 0.0
    entry_atr = 0.0
    best_price = 0.0
    entry_time = None
    pending_side = None
    last_trade_date = None

    trades = []

    for i in range(60, len(df)):
        row = df.iloc[i]
        ts = row["timestamp"]
        cur_date = row["trade_date"]
        bar_hm = ts.hour * 100 + ts.minute

        in_entry_window = 930 <= bar_hm <= 1330
        force_eod = bar_hm >= 1515

        if pending_side and force_eod:
            pending_side = None

        # 1. Execute pending market entry on current bar's Open
        if pending_side and pos_side is None:
            if pending_side == "LONG":
                fill_price = row["open"] + (SLIPPAGE_TICKS * TICK_SIZE)
                best_price = row["high"]
            else:
                fill_price = row["open"] - (SLIPPAGE_TICKS * TICK_SIZE)
                best_price = row["low"]

            qty = equity / fill_price
            entry_price = fill_price
            entry_atr = row["atr"]
            entry_time = ts
            last_trade_date = cur_date
            pos_side = pending_side
            pending_side = None

        # 2. Manage Open Position
        if pos_side is not None:
            exit_price = None
            reason = None

            if pos_side == "LONG":
                best_price = max(best_price, row["high"])
                hard_stop = entry_price - (entry_atr * 1.8)
                be_armed = best_price >= (entry_price + entry_atr * 1.5)
                trail_armed = best_price >= (entry_price + entry_atr * 2.5)

                active_stop = hard_stop
                if be_armed:
                    active_stop = max(active_stop, entry_price + entry_atr * 0.25)
                if trail_armed:
                    active_stop = max(active_stop, best_price - entry_atr * 1.5)

                target_price = entry_price + (entry_atr * 4.5)

                if row["low"] <= active_stop:
                    exit_price = min(row["open"], active_stop) - (SLIPPAGE_TICKS * TICK_SIZE)
                    reason = "Stop / Trail"
                elif row["high"] >= target_price:
                    exit_price = max(row["open"], target_price)
                    reason = "Target Hit"
                elif force_eod:
                    exit_price = row["close"] - (SLIPPAGE_TICKS * TICK_SIZE)
                    reason = "15:15 EOD Square-Off"
                elif row["close"] < row["vwap"] and not be_armed:
                    exit_price = row["close"] - (SLIPPAGE_TICKS * TICK_SIZE)
                    reason = "VWAP Breakdown"

                if exit_price is not None:
                    buy_val = qty * entry_price
                    sell_val = qty * exit_price
                    gross_pnl = sell_val - buy_val

            else:  # SHORT
                best_price = min(best_price, row["low"])
                hard_stop = entry_price + (entry_atr * 1.8)
                be_armed = best_price <= (entry_price - entry_atr * 1.5)
                trail_armed = best_price <= (entry_price - entry_atr * 2.5)

                active_stop = hard_stop
                if be_armed:
                    active_stop = min(active_stop, entry_price - entry_atr * 0.25)
                if trail_armed:
                    active_stop = min(active_stop, best_price + entry_atr * 1.5)

                target_price = entry_price - (entry_atr * 4.5)

                if row["high"] >= active_stop:
                    exit_price = max(row["open"], active_stop) + (SLIPPAGE_TICKS * TICK_SIZE)
                    reason = "Stop / Trail"
                elif row["low"] <= target_price:
                    exit_price = min(row["open"], target_price)
                    reason = "Target Hit"
                elif force_eod:
                    exit_price = row["close"] + (SLIPPAGE_TICKS * TICK_SIZE)
                    reason = "15:15 EOD Square-Off"
                elif row["close"] > row["vwap"] and not be_armed:
                    exit_price = row["close"] + (SLIPPAGE_TICKS * TICK_SIZE)
                    reason = "VWAP Reclaim"

                if exit_price is not None:
                    sell_val = qty * entry_price
                    buy_val = qty * exit_price
                    gross_pnl = sell_val - buy_val

            if exit_price is not None:
                fees = calc_mis_charges(buy_val, sell_val)
                net_pnl = gross_pnl - fees
                equity += net_pnl
                total_fees += fees

                peak_equity = max(peak_equity, equity)
                max_dd_pct = max(max_dd_pct, ((peak_equity - equity) / peak_equity) * 100.0)

                trades.append({
                    "ticker": ticker,
                    "side": pos_side,
                    "entry_time": entry_time,
                    "exit_time": ts,
                    "entry_price": round(entry_price, 2),
                    "exit_price": round(exit_price, 2),
                    "fees_inr": round(fees, 2),
                    "net_pnl": round(net_pnl, 2),
                    "reason": reason,
                })
                pos_side = None
                continue

        # 3. Evaluate Entry Signals (Max 1 high-conviction trade per day)
        if pos_side is None and in_entry_window and (last_trade_date != cur_date):
            bar_range = row["high"] - row["low"]
            vol_ok = row["volume"] >= (row["vol_sma"] * 1.20)
            adx_ok = row["adx"] >= 22.0

            if bar_range > 0 and vol_ok and adx_ok:
                close_pos = (row["close"] - row["low"]) / bar_range

                long_setup = (
                    row["close"] > row["vwap"]
                    and row["ema_fast"] > row["ema_slow"]
                    and row["di_plus"] > row["di_minus"]
                    and row["rsi"] > 58.0
                    and row["close"] > row["open"]
                    and close_pos >= 0.65
                    and (row["close"] > row["orb_high"] or row["close"] > row["box_high"])
                )

                short_setup = (
                    row["close"] < row["vwap"]
                    and row["ema_fast"] < row["ema_slow"]
                    and row["di_minus"] > row["di_plus"]
                    and row["rsi"] < 42.0
                    and row["close"] < row["open"]
                    and close_pos <= 0.35
                    and (row["close"] < row["orb_low"] or row["close"] < row["box_low"])
                )

                if long_setup:
                    pending_side = "LONG"
                elif short_setup:
                    pending_side = "SHORT"

    # Summarize Performance
    total_trades = len(trades)
    long_trades = [t for t in trades if t["side"] == "LONG"]
    short_trades = [t for t in trades if t["side"] == "SHORT"]
    wins = [t["net_pnl"] for t in trades if t["net_pnl"] > 0]
    losses = [t["net_pnl"] for t in trades if t["net_pnl"] <= 0]

    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 0 else (99.0 if gp > 0 else 0.0)
    net_profit = equity - INITIAL_CAPITAL
    net_pct = (net_profit / INITIAL_CAPITAL) * 100.0

    if total_trades < 10:
        verdict = "LOW SAMPLE"
    elif pf >= 1.30 and max_dd_pct < 15.0 and net_profit > 0:
        verdict = "DEPLOYABLE"
    elif pf >= 1.05 and net_profit > 0:
        verdict = "PROFITABLE"
    else:
        verdict = "SKIP"

    summary = {
        "Ticker": ticker,
        "L/S": f"{len(long_trades)}/{len(short_trades)}",
        "Trades": total_trades,
        "Win %": round(win_rate, 1),
        "PF": round(pf, 2),
        "Fees": round(total_fees, 0),
        "Net (INR)": round(net_profit, 0),
        "Ret %": round(net_pct, 2),
        "Max DD %": round(max_dd_pct, 2),
        "Verdict": verdict,
    }
    return summary, trades


# ==========================================
# 6. MAIN RUNNER
# ==========================================
def main():
    smart_api = connect_smartapi()
    universe = resolve_nse_tokens(HIGH_BETA_SYMBOLS)

    summaries = []
    all_trades = []

    for item in universe:
        ticker = item["ticker"]
        print(f"Fetching {LOOKBACK_DAYS}d 15m data for {ticker} (token {item['token']})...")
        df = fetch_15m_candles(smart_api, item["exchange"], item["token"], LOOKBACK_DAYS)
        if df.empty or len(df) < 100:
            print(f"Skipping {ticker}: insufficient data ({len(df)} rows).")
            continue

        summary, trades = run_twoway_mis(ticker, df)
        summaries.append(summary)
        all_trades.extend(trades)

    summary_df = pd.DataFrame(summaries)
    ledger_df = pd.DataFrame(all_trades)

    summary_df.to_csv("v3_stress_summary.csv", index=False)
    ledger_df.to_csv("v3_stress_ledger.csv", index=False)

    total_net = summary_df["Net (INR)"].sum() if not summary_df.empty else 0.0
    total_fees = summary_df["Fees"].sum() if not summary_df.empty else 0.0
    avg_pf = summary_df["PF"].mean() if not summary_df.empty else 0.0
    long_pnl = sum(t["net_pnl"] for t in all_trades if t["side"] == "LONG")
    short_pnl = sum(t["net_pnl"] for t in all_trades if t["side"] == "SHORT")

    md_table = summary_df.to_markdown(index=False) if not summary_df.empty else "No results generated."
    footer = (
        f"PORTFOLIO TOTAL ({LOOKBACK_DAYS}d, 1x Cash) | "
        f"Net: INR {round(total_net, 0)} | Fees: INR {round(total_fees, 0)} | "
        f"Avg PF: {round(avg_pf, 2)} | Long Net: INR {round(long_pnl, 0)} | Short Net: INR {round(short_pnl, 0)}"
    )

    print(f"\n=== TWO-WAY 15M HIGH-BETA MIS BACKTEST ({LOOKBACK_DAYS} DAYS) ===")
    print(md_table)
    print("\n" + footer)

    gh_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as f:
            f.write(f"## Two-Way 15m High-Beta MIS Backtest ({LOOKBACK_DAYS} Days)\n\n")
            f.write(md_table + f"\n\n**{footer}**\n")


if __name__ == "__main__":
    main()
