import os
import time
import pyotp
import requests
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

SYMBOLS = [
    "BAJFINANCE",
    "JINDALSTEL",
    "TRENT",
    "SHRIRAMFIN",
    "DLF",
    "BEL",
]

MIS_LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "365"))
DAILY_FETCH_DAYS = 1450  # ~1 yr for 200-SMA warmup + ~3 yrs active trading
SCRIP_MASTER_URL = "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"


# ==========================================
# 2. EXACT ANGEL ONE STATUTORY FEES
# ==========================================
def calc_charges(buy_val: float, sell_val: float, is_cnc: bool) -> float:
    buy_brok = max(5.0, min(20.0, buy_val * 0.001))
    sell_brok = max(5.0, min(20.0, sell_val * 0.001))
    txn = (buy_val + sell_val) * 0.0000307
    sebi = (buy_val + sell_val) * 0.000001
    gst = 0.18 * (buy_brok + sell_brok + txn + sebi)

    if is_cnc:
        stt = (buy_val + sell_val) * 0.001
        stamp = buy_val * 0.00015
        dp = 20.0 * 1.18  # INR 20 + 18% GST per delivery sell
    else:
        stt = sell_val * 0.00025
        stamp = buy_val * 0.00003
        dp = 0.0

    return buy_brok + sell_brok + txn + sebi + gst + stt + stamp + dp


# ==========================================
# 3. SMARTAPI LOGIN & DATA FETCHERS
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
            print(f"Scrip master attempt {attempt + 1} failed: {e}")
            time.sleep(2)

    if not data:
        raise RuntimeError("Failed to fetch Angel One OpenAPIScripMaster.json")

    resolved, found = [], set()
    for row in data:
        if row.get("exch_seg") == "NSE" and row.get("symbol") in target_map:
            ticker = target_map[row["symbol"]]
            if ticker not in found:
                resolved.append({"ticker": ticker, "exchange": "NSE", "token": str(row["token"])})
                found.add(ticker)
    return resolved


def fetch_candles(smart_api: SmartConnect, exchange: str, token: str, interval: str, days: int) -> pd.DataFrame:
    chunk_days = 150 if interval == "FIFTEEN_MINUTE" else 1800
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
        curr_start = curr_end + timedelta(days=1 if interval == "ONE_DAY" else 0, minutes=0 if interval == "ONE_DAY" else 15)

    if not chunks:
        return pd.DataFrame()

    df = pd.DataFrame(chunks, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df


# ==========================================
# 4. INDICATORS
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


# ==========================================
# 5. ENGINE 1: DAILY POSITIONAL TREND (CNC)
# ==========================================
def run_daily_trend_cnc(ticker: str, df_raw: pd.DataFrame):
    df = df_raw.copy()
    df["sma_200"] = df["close"].rolling(200).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["high_20"] = df["high"].shift(1).rolling(20).max()
    df["atr"] = calc_atr(df, 14)
    df["rsi"] = calc_rsi(df["close"], 14)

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
    last_exit_bar = -999
    trades = []

    start_idx = 205
    if len(df) <= start_idx + 10:
        return None, []

    active_years = max(0.25, (df.iloc[-1]["timestamp"] - df.iloc[start_idx]["timestamp"]).days / 365.25)

    for i in range(start_idx, len(df)):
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
            init_stop = entry_price - (entry_atr * 2.5)
            chandelier_stop = highest_run - (row["atr"] * 3.0)
            active_stop = max(init_stop, chandelier_stop)

            exit_price = None
            reason = None
            if row["low"] <= active_stop:
                exit_price = min(row["open"], active_stop) - (SLIPPAGE_TICKS * TICK_SIZE)
                reason = "Chandelier / Stop"
            elif i == len(df) - 1:
                exit_price = row["close"] - (SLIPPAGE_TICKS * TICK_SIZE)
                reason = "End of Test Mark"

            if exit_price is not None:
                buy_val = qty * entry_price
                sell_val = qty * exit_price
                fees = calc_charges(buy_val, sell_val, is_cnc=True)
                net_pnl = (sell_val - buy_val) - fees
                equity += net_pnl
                total_fees += fees

                peak_equity = max(peak_equity, equity)
                max_dd_pct = max(max_dd_pct, ((peak_equity - equity) / peak_equity) * 100.0)
                trades.append({
                    "ticker": ticker, "engine": "DAILY_TREND_CNC", "side": "LONG",
                    "entry_time": entry_time, "exit_time": ts,
                    "entry_price": round(entry_price, 2), "exit_price": round(exit_price, 2),
                    "fees_inr": round(fees, 2), "net_pnl": round(net_pnl, 2), "reason": reason,
                })
                in_pos = False
                last_exit_bar = i
                continue

        if (not in_pos) and ((i - last_exit_bar) >= 5):
            if (
                row["close"] > row["sma_200"]
                and row["ema_50"] > row["sma_200"]
                and row["close"] > row["high_20"]
                and row["rsi"] > 55.0
            ):
                pending_entry = True

    return summarize(ticker, "DAILY_TREND_CNC", equity, total_fees, max_dd_pct, trades, active_years), trades


# ==========================================
# 6. ENGINE 2: 15M FAILED-BREAKOUT FADE (MIS)
# ==========================================
def run_15m_fade_mis(ticker: str, df_raw: pd.DataFrame):
    df = df_raw.copy()
    df["trade_date"] = df["timestamp"].dt.date
    df["tp"] = (df["high"] + df["low"] + df["close"]) / 3.0
    df["tp_vol"] = df["tp"] * df["volume"]
    cum_tp_vol = df.groupby("trade_date")["tp_vol"].cumsum()
    cum_vol = df.groupby("trade_date")["volume"].cumsum().replace(0, np.nan)
    df["vwap"] = (cum_tp_vol / cum_vol).fillna(df["tp"])

    first_bars = df.groupby("trade_date").first()[["high", "low"]].rename(
        columns={"high": "orb_high", "low": "orb_low"}
    )
    df = df.merge(first_bars, on="trade_date", how="left")
    df["atr"] = calc_atr(df, 14)
    df["rsi"] = calc_rsi(df["close"], 14)
    df["prev_high"] = df["high"].shift(1)
    df["prev_low"] = df["low"].shift(1)

    equity = INITIAL_CAPITAL
    peak_equity = INITIAL_CAPITAL
    max_dd_pct = 0.0
    total_fees = 0.0

    pos_side = None
    qty = 0.0
    entry_price = 0.0
    entry_atr = 0.0
    sweep_extreme = 0.0
    entry_time = None
    pending_side = None
    pending_extreme = 0.0
    last_trade_date = None
    trades = []

    start_idx = 40
    if len(df) <= start_idx + 10:
        return None, []

    active_years = max(0.25, (df.iloc[-1]["timestamp"] - df.iloc[start_idx]["timestamp"]).days / 365.25)

    for i in range(start_idx, len(df)):
        row = df.iloc[i]
        ts = row["timestamp"]
        cur_date = row["trade_date"]
        bar_hm = ts.hour * 100 + ts.minute

        in_entry_window = 945 <= bar_hm <= 1330
        force_eod = bar_hm >= 1515

        if pending_side and force_eod:
            pending_side = None

        if pending_side and pos_side is None:
            if pending_side == "LONG":
                fill_price = row["open"] + (SLIPPAGE_TICKS * TICK_SIZE)
            else:
                fill_price = row["open"] - (SLIPPAGE_TICKS * TICK_SIZE)
            qty = equity / fill_price
            entry_price = fill_price
            entry_atr = row["atr"]
            sweep_extreme = pending_extreme
            entry_time = ts
            last_trade_date = cur_date
            pos_side = pending_side
            pending_side = None

        if pos_side is not None:
            exit_price = None
            reason = None

            if pos_side == "SHORT":
                stop_price = min(sweep_extreme + (entry_atr * 0.35), entry_price + (entry_atr * 1.6))
                target_price = row["vwap"]
                if row["high"] >= stop_price:
                    exit_price = max(row["open"], stop_price) + (SLIPPAGE_TICKS * TICK_SIZE)
                    reason = "Stop Hit"
                elif row["low"] <= target_price:
                    exit_price = min(row["open"], target_price)
                    reason = "VWAP Reversion"
                elif force_eod:
                    exit_price = row["close"] + (SLIPPAGE_TICKS * TICK_SIZE)
                    reason = "15:15 EOD"

                if exit_price is not None:
                    sell_val = qty * entry_price
                    buy_val = qty * exit_price
                    gross_pnl = sell_val - buy_val

            else:  # LONG
                stop_price = max(sweep_extreme - (entry_atr * 0.35), entry_price - (entry_atr * 1.6))
                target_price = row["vwap"]
                if row["low"] <= stop_price:
                    exit_price = min(row["open"], stop_price) - (SLIPPAGE_TICKS * TICK_SIZE)
                    reason = "Stop Hit"
                elif row["high"] >= target_price:
                    exit_price = max(row["open"], target_price)
                    reason = "VWAP Reversion"
                elif force_eod:
                    exit_price = row["close"] - (SLIPPAGE_TICKS * TICK_SIZE)
                    reason = "15:15 EOD"

                if exit_price is not None:
                    buy_val = qty * entry_price
                    sell_val = qty * exit_price
                    gross_pnl = sell_val - buy_val

            if exit_price is not None:
                fees = calc_charges(buy_val, sell_val, is_cnc=False)
                net_pnl = gross_pnl - fees
                equity += net_pnl
                total_fees += fees

                peak_equity = max(peak_equity, equity)
                max_dd_pct = max(max_dd_pct, ((peak_equity - equity) / peak_equity) * 100.0)
                trades.append({
                    "ticker": ticker, "engine": "15M_FADE_MIS", "side": pos_side,
                    "entry_time": entry_time, "exit_time": ts,
                    "entry_price": round(entry_price, 2), "exit_price": round(exit_price, 2),
                    "fees_inr": round(fees, 2), "net_pnl": round(net_pnl, 2), "reason": reason,
                })
                pos_side = None
                continue

        # Entry: Failed ORB Breakout/Breakdown with >= 1.2x ATR room back to VWAP
        if pos_side is None and in_entry_window and (last_trade_date != cur_date):
            atr_val = row["atr"]
            swept_high = max(row["high"], row["prev_high"]) > row["orb_high"]
            swept_low = min(row["low"], row["prev_low"]) < row["orb_low"]

            short_fade = (
                swept_high
                and row["close"] < row["orb_high"]
                and row["close"] < row["open"]
                and (row["close"] - row["vwap"]) >= (atr_val * 1.2)
            )
            long_fade = (
                swept_low
                and row["close"] > row["orb_low"]
                and row["close"] > row["open"]
                and (row["vwap"] - row["close"]) >= (atr_val * 1.2)
            )

            if short_fade:
                pending_side = "SHORT"
                pending_extreme = max(row["high"], row["prev_high"])
            elif long_fade:
                pending_side = "LONG"
                pending_extreme = min(row["low"], row["prev_low"])

    return summarize(ticker, "15M_FADE_MIS", equity, total_fees, max_dd_pct, trades, active_years), trades


# ==========================================
# 7. SUMMARY & SIDE-BY-SIDE REPORT
# ==========================================
def summarize(ticker: str, engine: str, equity: float, total_fees: float, max_dd_pct: float, trades: list, years: float):
    total_trades = len(trades)
    wins = [t["net_pnl"] for t in trades if t["net_pnl"] > 0]
    losses = [t["net_pnl"] for t in trades if t["net_pnl"] <= 0]

    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 0 else (99.0 if gp > 0 else 0.0)
    net_profit = equity - INITIAL_CAPITAL
    tot_ret = (net_profit / INITIAL_CAPITAL) * 100.0
    ann_ret = (((equity / INITIAL_CAPITAL) ** (1.0 / years)) - 1.0) * 100.0 if equity > 0 else -100.0

    if total_trades < 5:
        verdict = "LOW SAMPLE"
    elif pf >= 1.30 and max_dd_pct < 20.0 and net_profit > 0:
        verdict = "DEPLOYABLE"
    elif pf >= 1.05 and net_profit > 0:
        verdict = "PROFITABLE"
    else:
        verdict = "SKIP"

    return {
        "Ticker": ticker,
        "Engine": engine,
        "Yrs": round(years, 1),
        "Trd": total_trades,
        "Win%": round(win_rate, 1),
        "PF": round(pf, 2),
        "Fees": round(total_fees, 0),
        "Net(INR)": round(net_profit, 0),
        "Ann%": round(ann_ret, 1),
        "DD%": round(max_dd_pct, 1),
        "Verdict": verdict,
    }


def main():
    smart_api = connect_smartapi()
    universe = resolve_nse_tokens(SYMBOLS)

    summaries = []
    all_trades = []

    for item in universe:
        ticker = item["ticker"]
        print(f"Fetching Daily & 15m data for {ticker}...")
        df_daily = fetch_candles(smart_api, item["exchange"], item["token"], "ONE_DAY", DAILY_FETCH_DAYS)
        df_15m = fetch_candles(smart_api, item["exchange"], item["token"], "FIFTEEN_MINUTE", MIS_LOOKBACK_DAYS)

        s_d, t_d = run_daily_trend_cnc(ticker, df_daily)
        if s_d:
            summaries.append(s_d)
            all_trades.extend(t_d)

        s_m, t_m = run_15m_fade_mis(ticker, df_15m)
        if s_m:
            summaries.append(s_m)
            all_trades.extend(t_m)

    summary_df = pd.DataFrame(summaries)
    ledger_df = pd.DataFrame(all_trades)

    summary_df.to_csv("v3_stress_summary.csv", index=False)
    ledger_df.to_csv("v3_stress_ledger.csv", index=False)

    agg = summary_df.groupby("Engine", as_index=False).agg({
        "Trd": "sum",
        "Fees": "sum",
        "Net(INR)": "sum",
        "Ann%": "mean",
        "PF": "mean",
        "DD%": "max",
    }).round(2)

    winner = agg.sort_values("Ann%", ascending=False).iloc[0]
    banner = (
        f"WINNER: {winner['Engine']} | Avg Annualized Return: {winner['Ann%']}% | "
        f"Total Net: INR {winner['Net(INR)']} | Avg PF: {winner['PF']} | Total Fees: INR {winner['Fees']}"
    )

    md_main = summary_df.to_markdown(index=False)
    md_agg = agg.to_markdown(index=False)

    print("\n=== SIDE-BY-SIDE: DAILY POSITIONAL CNC vs 15M FADE MIS ===")
    print(md_main)
    print("\n=== ENGINE TOTALS ===")
    print(md_agg)
    print("\n" + banner)

    gh_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as f:
            f.write("## Shootout: Daily Positional CNC vs 15m Failed-Breakout Fade MIS\n\n")
            f.write(md_main + "\n\n### Engine Totals\n\n" + md_agg + f"\n\n**{banner}**\n")


if __name__ == "__main__":
    main()
