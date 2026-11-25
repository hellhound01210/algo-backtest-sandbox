import os
import time
import math
import requests
import pyotp
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from SmartApi import SmartConnect

# ==============================================================================
# 1. CONFIGURATION & UNIVERSE
# ==============================================================================
GROUP_A_WATCHLIST = [
    "MCX-EQ", "JINDALSTEL-EQ", "POLICYBZR-EQ", "CDSL-EQ", "HDFCAMC-EQ",
    "LAURUSLABS-EQ", "VEDL-EQ", "SHRIRAMFIN-EQ", "BAJFINANCE-EQ",
]

GROUP_B_OOS = [
    "TRENT-EQ", "BEL-EQ", "HAL-EQ", "SBIN-EQ", "ICICIBANK-EQ", "RELIANCE-EQ",
]

LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "365"))
UNIVERSE_MODE = os.getenv("UNIVERSE_MODE", "all")  # all | watchlist_only | oos_only
CHUNK_DAYS = 92
SLEEP_BETWEEN_CALLS = 1.6  # Stays safely under 40 req/min SmartAPI candle cap

SCRIP_MASTER_URLS = [
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
]

# ==============================================================================
# 2. SMARTAPI AUTH & TOKEN LOOKUP
# ==============================================================================
def login_smartapi() -> SmartConnect:
    api_key = os.getenv("ANGEL_HIST_API_KEY") or os.getenv("ANGEL_API_KEY")
    client_code = os.getenv("ANGEL_CLIENT_CODE")
    pin = os.getenv("ANGEL_PIN")
    totp_secret = os.getenv("ANGEL_TOTP_SECRET")

    if not all([api_key, client_code, pin, totp_secret]):
        raise ValueError("Missing one or more Angel One secrets in environment.")

    obj = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret.strip()).now()
    resp = obj.generateSession(client_code.strip(), pin.strip(), totp)
    if not resp or not resp.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {resp}")
    print(f"SmartAPI authenticated for client {client_code}.")
    return obj


def load_nse_tokens(symbols: list[str]) -> dict[str, str]:
    data = None
    for url in SCRIP_MASTER_URLS:
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=45)
                r.raise_for_status()
                data = r.json()
                break
            except Exception as e:
                print(f"[Warn] Scrip master fetch failed ({url}, try {attempt+1}): {e}")
                time.sleep(2 * (attempt + 1))
        if data:
            break
    if not data:
        raise RuntimeError("Could not download OpenAPIScripMaster.json from Angel One.")

    df_master = pd.DataFrame(data)
    nse_eq = df_master[(df_master["exch_seg"] == "NSE") & (df_master["symbol"].isin(symbols))]
    token_map = dict(zip(nse_eq["symbol"], nse_eq["token"]))
    missing = [s for s in symbols if s not in token_map]
    if missing:
        print(f"[Warn] Missing NSE tokens for: {missing}")
    return token_map


# ==============================================================================
# 3. PAGINATED 1-YEAR 5-MINUTE DATA FETCHER
# ==============================================================================
def fetch_5m_history(obj: SmartConnect, symbol: str, token: str, total_days: int) -> pd.DataFrame:
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=total_days)

    chunks = []
    cur_start = start_dt
    while cur_start < end_dt:
        cur_end = min(cur_start + timedelta(days=CHUNK_DAYS), end_dt)
        params = {
            "exchange": "NSE",
            "symboltoken": str(token),
            "interval": "FIVE_MINUTE",
            "fromdate": cur_start.strftime("%Y-%m-%d 09:15"),
            "todate": cur_end.strftime("%Y-%m-%d 15:30"),
        }

        candles = None
        for attempt in range(4):
            try:
                res = obj.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    candles = res["data"]
                    break
                msg = res.get("message", "") if isinstance(res, dict) else str(res)
                if "Access denied" in msg or "rate" in msg.lower():
                    time.sleep(3 * (attempt + 1))
                else:
                    break
            except Exception as e:
                print(f"[Warn] {symbol} chunk error (try {attempt+1}): {e}")
                time.sleep(2 * (attempt + 1))

        if candles:
            chunks.append(pd.DataFrame(
                candles, columns=["timestamp", "open", "high", "low", "close", "volume"]
            ))

        time.sleep(SLEEP_BETWEEN_CALLS)
        cur_start = cur_end + timedelta(minutes=5)

    if not chunks:
        return pd.DataFrame()

    df = pd.concat(chunks, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    df["time_str"] = df["timestamp"].dt.strftime("%H:%M")

    # Sanity check for unadjusted splits/bonuses (>20% overnight gap)
    daily_first = df.groupby("date")["open"].first()
    daily_last = df.groupby("date")["close"].last().shift(1)
    gaps = ((daily_first - daily_last).abs() / daily_last).dropna()
    split_days = gaps[gaps > 0.20]
    if not split_days.empty:
        print(f"[Corporate Action Flag] {symbol}: >20% overnight gap on {list(split_days.index)}")

    return df


# ==============================================================================
# 4. ANGEL ONE INTRADAY COST MODEL + 0.10% RT SLIPPAGE
# ==============================================================================
def calculate_net_pnl(entry: float, exit_p: float, qty: int, side: str) -> float:
    if qty <= 0:
        return 0.0
    gross = (exit_p - entry) * qty if side == "LONG" else (entry - exit_p) * qty
    buy_val = entry * qty if side == "LONG" else exit_p * qty
    sell_val = exit_p * qty if side == "LONG" else entry * qty
    turnover = buy_val + sell_val

    brokerage = min(20.0, 0.0003 * buy_val) + min(20.0, 0.0003 * sell_val)
    stt = 0.00025 * sell_val
    exch_txn = 0.0000297 * turnover
    sebi = 0.000001 * turnover
    stamp = 0.00003 * buy_val
    gst = 0.18 * (brokerage + exch_txn + sebi)
    slippage = 0.0010 * (entry * qty)  # 0.10% round-trip slippage on notional

    return round(gross - (brokerage + stt + exch_txn + sebi + stamp + gst + slippage), 2)


# ==============================================================================
# 5. ORVWB v6 SIGNAL ENGINE (DROP-IN SLOT FOR EXACT orvwb_bot.py LOGIC)
# ==============================================================================
def generate_orvwb_signals(df: pd.DataFrame, ticker: str, group_label: str) -> list[dict]:
    """
    Baseline ORVWB v6 Engine A (35/65) logic.
    >>> REPLACE THIS FUNCTION WITH YOUR EXACT orvwb_bot.py SIGNAL LOGIC FOR 1-TO-1 PARITY <<<
    """
    trades = []
    if df.empty:
        return trades

    for trade_date, day_df in df.groupby("date"):
        day_df = day_df.reset_index(drop=True)
        if len(day_df) < 12:
            continue

        # Intraday VWAP
        tp = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
        cum_vol = day_df["volume"].cumsum().replace(0, np.nan)
        day_df["vwap"] = (tp * day_df["volume"]).cumsum() / cum_vol

        # Opening Range (first 3 five-minute bars: 09:15 - 09:25)
        or_bars = day_df[day_df["time_str"].isin(["09:15", "09:20", "09:25"])]
        if len(or_bars) < 3:
            continue
        or_high = or_bars["high"].max()
        or_low = or_bars["low"].min()

        taken_today = 0
        for i in range(3, len(day_df) - 1):
            row = day_df.iloc[i]
            t_str = row["time_str"]
            if t_str < "09:30" or t_str > "11:15" or taken_today >= 2:
                continue

            bar_range = row["high"] - row["low"]
            if bar_range <= 0 or pd.isna(row["vwap"]):
                continue

            close_pos = (row["close"] - row["low"]) / bar_range  # 35/65 strength filter
            side = None
            if row["close"] > or_high and row["close"] > row["vwap"] and close_pos >= 0.65:
                side = "LONG"
                entry = row["close"]
                sl = min(row["low"], row["vwap"])
                risk = entry - sl
            elif row["close"] < or_low and row["close"] < row["vwap"] and close_pos <= 0.35:
                side = "SHORT"
                entry = row["close"]
                sl = max(row["high"], row["vwap"])
                risk = sl - entry

            if not side or risk <= 0 or (risk / entry) < 0.0025 or (risk / entry) > 0.025:
                continue

            tp1 = entry + 1.25 * risk if side == "LONG" else entry - 1.25 * risk
            tp2 = entry + 2.50 * risk if side == "LONG" else entry - 2.50 * risk

            # Simulate trade forward until 15:15 EOD
            be_armed = False
            exit_price = entry
            status = "15:15 EOD Square-Off"
            for j in range(i + 1, len(day_df)):
                fut = day_df.iloc[j]
                if fut["time_str"] >= "15:15":
                    exit_price = fut["close"]
                    status = "15:15 EOD Square-Off"
                    break

                active_sl = entry if be_armed else sl
                if side == "LONG":
                    if fut["low"] <= active_sl:
                        exit_price = active_sl
                        status = "TP1 + BE Shield" if be_armed else "Stop Loss"
                        break
                    if fut["high"] >= tp2:
                        exit_price = tp2
                        status = "Full TP2 (+2.5R)"
                        break
                    if fut["high"] >= tp1:
                        be_armed = True
                else:
                    if fut["high"] >= active_sl:
                        exit_price = active_sl
                        status = "TP1 + BE Shield" if be_armed else "Stop Loss"
                        break
                    if fut["low"] <= tp2:
                        exit_price = tp2
                        status = "Full TP2 (+2.5R)"
                        break
                    if fut["low"] <= tp1:
                        be_armed = True

            result_r = (exit_price - entry) / risk if side == "LONG" else (entry - exit_price) / risk
            trades.append({
                "Date": trade_date,
                "Month": trade_date[:7],
                "Group": group_label,
                "Ticker": ticker,
                "Side": side,
                "Entry_Time": t_str,
                "Entry_Price": round(entry, 2),
                "Stop_Loss": round(sl, 2),
                "Target_2.5R": round(tp2, 2),
                "Exit_Price": round(exit_price, 2),
                "Result_R": round(result_r, 2),
                "Status": status,
            })
            taken_today += 1
            break  # 1 trade per stock per direction window unless extended

    return trades


# ==============================================================================
# 6. PORTFOLIO TRACKERS & SUMMARY
# ==============================================================================
def apply_trackers(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df.empty:
        return trades_df

    df = trades_df.sort_values(["Date", "Entry_Time", "Ticker"]).reset_index(drop=True)
    equity_1l = 100000.0
    pnl_1l_list, pnl_50k_list, pnl_max1_list = [], [], []
    seen_dates = set()

    for _, r in df.iterrows():
        entry, exit_p, side = r["Entry_Price"], r["Exit_Price"], r["Side"]
        qty_1l = max(1, int(equity_1l // entry))
        qty_50k = max(1, int(50000.0 // entry))

        p1l = calculate_net_pnl(entry, exit_p, qty_1l, side)
        p50 = calculate_net_pnl(entry, exit_p, qty_50k, side)

        equity_1l += p1l
        pnl_1l_list.append(p1l)
        pnl_50k_list.append(p50)

        if r["Date"] not in seen_dates:
            seen_dates.add(r["Date"])
            pnl_max1_list.append(p50)
        else:
            pnl_max1_list.append(0.0)

    df["Net_PnL_1L_Adap"] = pnl_1l_list
    df["Net_PnL_50k_1x"] = pnl_50k_list
    df["Net_PnL_Max1_50k"] = pnl_max1_list
    return df


def print_metrics(label: str, sub: pd.DataFrame, col: str):
    active = sub[sub[col] != 0] if col == "Net_PnL_Max1_50k" else sub
    if active.empty:
        print(f"  {label}: 0 trades")
        return
    wins = (active[col] > 0).sum()
    wr = wins / len(active) * 100
    gw = active[active[col] > 0][col].sum()
    gl = abs(active[active[col] <= 0][col].sum())
    pf = gw / gl if gl > 0 else float("inf")
    net = active[col].sum()
    cum = active[col].cumsum()
    dd = (cum - cum.cummax()).min()
    print(f"  {label:24s} | Trades: {len(active):3d} | WR: {wr:5.1f}% | PF: {pf:4.2f} | Net: ₹{net:+10,.2f} | MaxDD: ₹{dd:9,.2f}")


def main():
    obj = login_smartapi()

    symbols_with_group = []
    if UNIVERSE_MODE in ("all", "watchlist_only"):
        symbols_with_group += [(s, "Group_A_Watchlist") for s in GROUP_A_WATCHLIST]
    if UNIVERSE_MODE in ("all", "oos_only"):
        symbols_with_group += [(s, "Group_B_OutOfSample") for s in GROUP_B_OOS]

    token_map = load_nse_tokens([s for s, _ in symbols_with_group])
    all_trades = []

    for sym, grp in symbols_with_group:
        tok = token_map.get(sym)
        if not tok:
            continue
        print(f"Fetching {LOOKBACK_DAYS}d 5m history for {sym} (token {tok})...")
        hist = fetch_5m_history(obj, sym, tok, LOOKBACK_DAYS)
        if hist.empty:
            print(f"  -> No data returned for {sym}.")
            continue
        sym_trades = generate_orvwb_signals(hist, sym, grp)
        print(f"  -> {len(hist)} bars | {len(sym_trades)} trades")
        all_trades.extend(sym_trades)

    if not all_trades:
        print("No trades generated across universe.")
        return

    ledger = apply_trackers(pd.DataFrame(all_trades))
    out_file = "ORVWB_v6_1Yr_Backtest_Ledger.csv"
    ledger.to_csv(out_file, index=False)

    print("\n================ 1-YEAR ORVWB v6 BACKTEST SUMMARY ================")
    for grp_name, grp_df in ledger.groupby("Group"):
        print(f"\n[{grp_name}]")
        grp_recalc = apply_trackers(grp_df.drop(columns=["Net_PnL_1L_Adap", "Net_PnL_50k_1x", "Net_PnL_Max1_50k"]))
        print_metrics("All Signals (₹1L Adap)", grp_recalc, "Net_PnL_1L_Adap")
        print_metrics("All Signals (₹50k 1x)", grp_recalc, "Net_PnL_50k_1x")
        print_metrics("Max 1/d @ ₹50k 1x", grp_recalc, "Net_PnL_Max1_50k")

    print("\n[COMBINED UNIVERSE]")
    print_metrics("All Signals (₹1L Adap)", ledger, "Net_PnL_1L_Adap")
    print_metrics("All Signals (₹50k 1x)", ledger, "Net_PnL_50k_1x")
    print_metrics("Max 1/d @ ₹50k 1x", ledger, "Net_PnL_Max1_50k")

    print("\n[MONTHLY BREAKDOWN - ₹50k All]")
    monthly = ledger.groupby("Month").agg(
        Trades=("Net_PnL_50k_1x", "count"),
        WinRate=("Net_PnL_50k_1x", lambda s: round((s > 0).mean() * 100, 1)),
        Net_50k=("Net_PnL_50k_1x", "sum"),
    )
    print(monthly.to_string())
    print(f"\nSaved full trade ledger to {out_file}")


if __name__ == "__main__":
    main()
