import os
import time
import json
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import pyotp
from SmartApi import SmartConnect

# ==============================================================================
# 1. CONFIGURATION & 30-STOCK NSE UNIVERSE (3-YEAR DAILY SWING BENCHMARK)
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
EVAL_YEARS = 3
FETCH_DAYS = 1460  # ~4 calendar years (1 yr warmup for 200 DMA + 3 yrs eval)

START_CAPITAL = 50000.0
MAX_SLOTS = 2               # Max 2 concurrent CNC positions (~₹25k each, 1x cash)
SLIPPAGE_PER_SIDE = 0.0005  # 0.05% per side = 0.10% round-trip slippage
DP_CHARGE_PER_SELL = 23.60  # Angel One CDSL DP charge: ₹20 + 18% GST per sell
SPLIT_GAP_THRESHOLD = 0.30  # Flag/void trades crossing unadjusted >30% overnight split/bonus

UNIVERSE = [
    "POLICYBZR", "MCX", "JINDALSTEL", "VEDL", "LAURUSLABS",
    "SHRIRAMFIN", "HDFCAMC", "CDSL", "BAJFINANCE", "TRENT",
    "BEL", "HAL", "SBIN", "ICICIBANK", "RELIANCE",
    "MARUTI", "M&M", "AXISBANK", "KOTAKBANK", "TATASTEEL",
    "HINDALCO", "INFY", "TCS", "SUNPHARMA", "CIPLA",
    "LT", "BHARTIARTL", "DLF", "INDIGO", "BHEL",
]


# ==============================================================================
# 2. SMARTAPI AUTH, SCRIP MASTER & DAILY DATA FETCHER (1 CALL PER STOCK)
# ==============================================================================
def get_angel_session() -> SmartConnect:
    api_key = (os.environ.get("ANGEL_HIST_API_KEY") or os.environ.get("ANGEL_API_KEY") or "").strip()
    client_code = os.environ["ANGEL_CLIENT_CODE"].strip()
    pin = os.environ["ANGEL_PIN"].strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].strip().replace(" ", "")

    if not api_key:
        raise RuntimeError("Missing ANGEL_HIST_API_KEY / ANGEL_API_KEY secret.")

    for attempt in range(4):
        try:
            smart_api = SmartConnect(api_key=api_key)
            totp = pyotp.TOTP(totp_secret).now()
            data = smart_api.generateSession(client_code, pin, totp)
            if data and data.get("status"):
                print(f"SmartAPI login successful for {client_code}.")
                return smart_api
            print(f"Login attempt {attempt + 1} failed: {data}. Retrying in 5s...")
        except Exception as e:
            print(f"Login exception on attempt {attempt + 1}: {e}")
        time.sleep(5)
    raise RuntimeError("Angel One Login Failed after 4 attempts.")


def load_token_map() -> pd.DataFrame:
    urls = [
        "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
        "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
    ]
    for url in urls:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as response:
                    return pd.DataFrame(json.loads(response.read().decode()))
            except Exception as e:
                print(f"ScripMaster fetch failed ({url}, try {attempt + 1}): {e}")
                time.sleep(3)
    raise RuntimeError("Failed to download OpenAPIScripMaster.json")


def fetch_daily_candles(smart_api: SmartConnect, exchange: str, token: str, label: str) -> pd.DataFrame:
    now_ist = datetime.now(IST)
    from_dt = now_ist - timedelta(days=FETCH_DAYS)
    params = {
        "exchange": exchange,
        "symboltoken": str(token),
        "interval": "ONE_DAY",
        "fromdate": from_dt.strftime("%Y-%m-%d 09:15"),
        "todate": now_ist.strftime("%Y-%m-%d 15:30"),
    }
    for attempt in range(4):
        try:
            time.sleep(1.1 + attempt * 1.2)
            res = smart_api.getCandleData(params)
            if res and res.get("status") and res.get("data"):
                df = pd.DataFrame(
                    res["data"], columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"]
                )
                df["Date"] = pd.to_datetime(df["Timestamp"]).dt.strftime("%Y-%m-%d")
                for col in ("Open", "High", "Low", "Close", "Volume"):
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)
                return df
            elif res and res.get("errorCode") in ("AB1004", "AB2001"):
                time.sleep(3.5 + attempt * 1.5)
        except Exception as e:
            print(f"[Warn] {label} daily fetch try {attempt + 1}: {e}")
            time.sleep(2.0)
    return pd.DataFrame()


# ==============================================================================
# 3. EXACT ANGEL ONE EQUITY DELIVERY (CNC) CHARGES & SLIPPAGE
# ==============================================================================
def calc_cnc_net_pnl(entry_price: float, exit_price: float, qty: int) -> float:
    if qty < 1:
        return 0.0
    buy_val = entry_price * qty
    sell_val = exit_price * qty
    turnover = buy_val + sell_val
    gross = sell_val - buy_val

    brokerage = 0.0  # Angel One CNC Delivery = ₹0 brokerage
    stt = 0.001 * turnover                # 0.10% on both buy and sell
    exch_txn = 0.0000307 * turnover       # NSE equity txn
    sebi = 0.000001 * turnover            # ₹10/Cr
    stamp = 0.00015 * buy_val             # 0.015% delivery stamp duty on buy
    gst = 0.18 * (brokerage + exch_txn + sebi)
    dp_fee = DP_CHARGE_PER_SELL           # ₹20 + 18% GST = ₹23.60 on sell
    slippage = turnover * SLIPPAGE_PER_SIDE

    total_cost = brokerage + stt + exch_txn + sebi + stamp + gst + dp_fee + slippage
    return round(gross - total_cost, 2)


# ==============================================================================
# 4. INDICATORS & CORPORATE-ACTION SPLIT DETECTOR
# ==============================================================================
def add_daily_indicators(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    df = df.copy()
    prev_c = df["Close"].shift(1)

    # Detect unadjusted corporate action (>30% overnight gap)
    overnight_gap = (df["Open"] - prev_c).abs() / prev_c
    df["Split_Flag"] = overnight_gap > SPLIT_GAP_THRESHOLD
    if df["Split_Flag"].any():
        bad_dates = df.loc[df["Split_Flag"], "Date"].tolist()
        print(f"  [Corp Action Guard] {symbol}: >30% overnight gap on {bad_dates} (protected)")

    # Moving averages
    df["SMA5"] = df["Close"].rolling(5).mean()
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()

    # Wilder's ATR(14)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_c).abs(),
        (df["Low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    # Wilder's RSI(2)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 2, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 2, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI2"] = (100.0 - (100.0 / (1.0 + rs))).fillna(100.0)

    # Breakout & Volume features
    df["High20_Prev"] = df["High"].rolling(20).max().shift(1)
    df["AvgVol20"] = df["Volume"].rolling(20).mean()
    df["ROC20"] = (df["Close"] / df["Close"].shift(20) - 1.0) * 100.0

    # NR7 (Narrowest Range of last 7 days)
    df["Range"] = df["High"] - df["Low"]
    df["MinRange7"] = df["Range"].rolling(7).min()
    df["Is_NR7"] = (df["Range"] <= df["MinRange7"]) & (df["Range"] > 0)

    return df.set_index("Date")


# ==============================================================================
# 5. PORTFOLIO SIMULATOR (MAX 2 SLOTS ON ₹50,000 CNC CASH, ZERO LOOKAHEAD)
# ==============================================================================
def run_portfolio_strategy(
    strat_name: str,
    stock_dfs: dict,
    nifty_df: pd.DataFrame,
    eval_start: str,
) -> tuple:
    all_dates = sorted(d for d in nifty_df.index if d >= eval_start)
    if len(all_dates) < 20:
        return pd.DataFrame(), pd.Series(dtype=float)

    cash = START_CAPITAL
    open_positions = {}  # ticker -> dict
    pending_orders = []  # generated at Day t close, executed on Day t+1
    trades = []
    equity_curve = {}

    for date in all_dates:
        # 1. Execute Pending Orders from Yesterday's Close at Today's Open / Stop
        if pending_orders:
            for order in pending_orders:
                if len(open_positions) >= MAX_SLOTS:
                    break
                sym = order["Ticker"]
                if sym in open_positions or date not in stock_dfs[sym].index:
                    continue
                row = stock_dfs[sym].loc[date]
                if bool(row["Split_Flag"]) or np.isnan(row["ATR14"]) or row["ATR14"] <= 0:
                    continue

                o, h, l = float(row["Open"]), float(row["High"]), float(row["Low"])
                entry_price = None

                if order["Order_Type"] == "OPEN":
                    entry_price = o
                elif order["Order_Type"] == "BUY_STOP":
                    trig = order["Trigger"]
                    if h >= trig and o <= trig * 1.025:
                        entry_price = max(o, trig)

                if entry_price is None or entry_price <= 0:
                    continue

                # Allocate equal slot share of current portfolio equity (capped by available cash)
                mtm_open = sum(
                    p["Qty"] * float(stock_dfs[t].loc[date, "Open"])
                    for t, p in open_positions.items()
                    if date in stock_dfs[t].index
                )
                total_eq = cash + mtm_open
                slot_budget = min(cash, total_eq / MAX_SLOTS)
                qty = int(slot_budget // entry_price)
                if qty < 1:
                    continue

                atr = order["Signal_ATR"]
                if strat_name == "RSI2_Pullback":
                    sl = entry_price - 2.5 * atr
                    tp = None
                    trail_mult = None
                    max_hold = 10
                elif strat_name == "Breakout_20D":
                    sl = entry_price - 2.5 * atr
                    tp = None
                    trail_mult = 2.5
                    max_hold = 120
                else:  # NR7_Swing
                    sl = min(order["Signal_Low"], entry_price - 1.5 * atr)
                    risk = max(entry_price - sl, entry_price * 0.005)
                    tp = entry_price + 3.0 * risk
                    trail_mult = None
                    max_hold = 15

                cash -= qty * entry_price
                open_positions[sym] = {
                    "Ticker": sym,
                    "Entry_Date": date,
                    "Entry_Price": entry_price,
                    "Qty": qty,
                    "Stop_Loss": sl,
                    "Init_Risk": max(entry_price - sl, entry_price * 0.005),
                    "Target": tp,
                    "Trail_Mult": trail_mult,
                    "Highest_Close": entry_price,
                    "BE_Armed": False,
                    "Days_Held": 0,
                    "Max_Hold": max_hold,
                    "Exit_Next_Open": False,
                    "Exit_Reason_Next": "",
                }
            pending_orders = []

        # 2. Manage Open Positions (Exits & Trailing Stops)
        to_close = []
        for sym, pos in open_positions.items():
            if date not in stock_dfs[sym].index:
                continue
            row = stock_dfs[sym].loc[date]
            o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            atr = float(row["ATR14"])

            # Corporate-action safety: void trade cleanly at entry price if unadjusted split hits mid-trade
            if bool(row["Split_Flag"]):
                cash += pos["Qty"] * pos["Entry_Price"]
                to_close.append((sym, None, "VOID_SPLIT"))
                continue

            # Scheduled next-open exit (e.g., RSI-2 SMA5 bounce triggered yesterday)
            if pos["Exit_Next_Open"]:
                to_close.append((sym, o, pos["Exit_Reason_Next"]))
                continue

            pos["Days_Held"] += 1

            # Intraday Stop Loss check
            if l <= pos["Stop_Loss"]:
                fill = min(o, pos["Stop_Loss"])
                reason = "BE Shield Stop" if pos["BE_Armed"] else ("ATR Trail Stop" if pos["Trail_Mult"] else "Stop Loss")
                to_close.append((sym, fill, reason))
                continue

            # Intraday Target check (NR7)
            if pos["Target"] is not None and h >= pos["Target"]:
                fill = max(o, pos["Target"])
                to_close.append((sym, fill, "Target (+3R)"))
                continue

            # End-of-day updates for tomorrow
            if strat_name == "RSI2_Pullback":
                if (not np.isnan(row["SMA5"]) and c > float(row["SMA5"])) or pos["Days_Held"] >= pos["Max_Hold"]:
                    pos["Exit_Next_Open"] = True
                    pos["Exit_Reason_Next"] = "SMA5 Bounce" if c > float(row["SMA5"]) else "Time Stop (10d)"
            elif strat_name == "Breakout_20D":
                if c > pos["Highest_Close"]:
                    pos["Highest_Close"] = c
                if not np.isnan(atr) and atr > 0:
                    new_trail = pos["Highest_Close"] - pos["Trail_Mult"] * atr
                    if new_trail > pos["Stop_Loss"]:
                        pos["Stop_Loss"] = new_trail
            else:  # NR7_Swing
                if not pos["BE_Armed"] and h >= pos["Entry_Price"] + 1.5 * pos["Init_Risk"]:
                    pos["Stop_Loss"] = max(pos["Stop_Loss"], pos["Entry_Price"])
                    pos["BE_Armed"] = True
                if pos["Days_Held"] >= pos["Max_Hold"]:
                    pos["Exit_Next_Open"] = True
                    pos["Exit_Reason_Next"] = "Time Stop (15d)"

        for sym, exit_p, reason in to_close:
            pos = open_positions.pop(sym)
            if reason == "VOID_SPLIT":
                continue
            net_pnl = calc_cnc_net_pnl(pos["Entry_Price"], exit_p, pos["Qty"])
            cash += (pos["Qty"] * pos["Entry_Price"]) + net_pnl
            ret_pct = (exit_p / pos["Entry_Price"] - 1.0) * 100.0
            trades.append({
                "Strategy": strat_name,
                "Entry_Date": pos["Entry_Date"],
                "Exit_Date": date,
                "Year": date[:4],
                "Ticker": sym,
                "Qty": pos["Qty"],
                "Entry_Price": round(pos["Entry_Price"], 2),
                "Exit_Price": round(exit_p, 2),
                "Gross_Ret_Pct": round(ret_pct, 2),
                "Net_PnL_INR": net_pnl,
                "Days_Held": pos["Days_Held"],
                "Exit_Reason": reason,
            })

        # 3. Mark-to-Market Daily Equity Curve
        mtm_val = cash
        for sym, pos in open_positions.items():
            if date in stock_dfs[sym].index:
                mtm_val += pos["Qty"] * float(stock_dfs[sym].loc[date, "Close"])
            else:
                mtm_val += pos["Qty"] * pos["Entry_Price"]
        equity_curve[date] = round(mtm_val, 2)

        # 4. EOD Scan for Tomorrow's Entries (strictly using Day t Close data)
        if len(open_positions) >= MAX_SLOTS or date not in nifty_df.index:
            continue

        n_row = nifty_df.loc[date]
        nifty_above_50 = (not np.isnan(n_row["SMA50"])) and (float(n_row["Close"]) > float(n_row["SMA50"]))
        nifty_above_200 = (not np.isnan(n_row["SMA200"])) and (float(n_row["Close"]) > float(n_row["SMA200"]))

        candidates = []
        for sym, df in stock_dfs.items():
            if sym in open_positions or date not in df.index:
                continue
            r = df.loc[date]
            if any(np.isnan(r[k]) for k in ("SMA5", "SMA20", "SMA50", "SMA200", "ATR14", "RSI2")):
                continue
            c, h, l, v = float(r["Close"]), float(r["High"]), float(r["Low"]), float(r["Volume"])
            if c < 100.0 or float(r["ATR14"]) <= 0:
                continue

            if strat_name == "RSI2_Pullback":
                if nifty_above_200 and c > float(r["SMA200"]) and c < float(r["SMA5"]) and float(r["RSI2"]) < 15.0:
                    candidates.append({
                        "Ticker": sym,
                        "Order_Type": "OPEN",
                        "Trigger": None,
                        "Signal_ATR": float(r["ATR14"]),
                        "Signal_Low": l,
                        "Rank_Score": -float(r["RSI2"]),  # Most oversold first
                    })

            elif strat_name == "Breakout_20D":
                if (
                    nifty_above_50
                    and c > float(r["SMA200"])
                    and not np.isnan(r["High20_Prev"])
                    and c > float(r["High20_Prev"])
                    and not np.isnan(r["AvgVol20"])
                    and v >= 1.2 * float(r["AvgVol20"])
                ):
                    candidates.append({
                        "Ticker": sym,
                        "Order_Type": "OPEN",
                        "Trigger": None,
                        "Signal_ATR": float(r["ATR14"]),
                        "Signal_Low": l,
                        "Rank_Score": float(r["ROC20"]) if not np.isnan(r["ROC20"]) else 0.0,
                    })

            elif strat_name == "NR7_Swing":
                if (
                    nifty_above_50
                    and c > float(r["SMA50"])
                    and c > float(r["SMA200"])
                    and c > float(r["SMA20"])
                    and bool(r["Is_NR7"])
                ):
                    comp_ratio = float(r["Range"]) / float(r["ATR14"])
                    candidates.append({
                        "Ticker": sym,
                        "Order_Type": "BUY_STOP",
                        "Trigger": h,
                        "Signal_ATR": float(r["ATR14"]),
                        "Signal_Low": l,
                        "Rank_Score": -comp_ratio,  # Tightest compression first
                    })

        if candidates:
            candidates.sort(key=lambda x: x["Rank_Score"], reverse=True)
            pending_orders = candidates[:MAX_SLOTS * 2]

    return pd.DataFrame(trades), pd.Series(equity_curve)


# ==============================================================================
# 6. METRICS, COMPARISON TABLE & GO/NO-GO VERDICT
# ==============================================================================
def summarize_strategy(name: str, tdf: pd.DataFrame, eq: pd.Series) -> dict:
    if tdf.empty or eq.empty:
        return {
            "Strategy": name, "Trades": 0, "WinRate": 0.0, "PF": 0.0,
            "Net_PnL": 0.0, "Total_Ret": 0.0, "CAGR": 0.0, "MaxDD_Pct": 0.0, "Avg_Days": 0.0,
        }
    n = len(tdf)
    wr = (tdf["Net_PnL_INR"] > 0).mean() * 100.0
    gw = tdf[tdf["Net_PnL_INR"] > 0]["Net_PnL_INR"].sum()
    gl = abs(tdf[tdf["Net_PnL_INR"] <= 0]["Net_PnL_INR"].sum())
    pf = (gw / gl) if gl > 0 else 99.0
    end_eq = float(eq.iloc[-1])
    net_pnl = end_eq - START_CAPITAL
    tot_ret = (end_eq / START_CAPITAL - 1.0) * 100.0
    cagr = ((end_eq / START_CAPITAL) ** (1.0 / EVAL_YEARS) - 1.0) * 100.0
    dd_pct = float(((eq - eq.cummax()) / eq.cummax()).min() * 100.0)
    avg_days = float(tdf["Days_Held"].mean())
    return {
        "Strategy": name,
        "Trades": n,
        "WinRate": round(wr, 1),
        "PF": round(pf, 2),
        "Net_PnL": round(net_pnl, 2),
        "Total_Ret": round(tot_ret, 1),
        "CAGR": round(cagr, 1),
        "MaxDD_Pct": round(dd_pct, 1),
        "Avg_Days": round(avg_days, 1),
    }


def main():
    smart_api = get_angel_session()
    scrip_df = load_token_map()

    # 1. Fetch Nifty 50 Daily Data (Benchmark + Regime Gate)
    nifty_raw = fetch_daily_candles(smart_api, "NSE", "99926000", "Nifty 50")
    if nifty_raw.empty:
        bees = scrip_df[(scrip_df["exch_seg"] == "NSE") & (scrip_df["symbol"] == "NIFTYBEES-EQ")]
        if not bees.empty:
            nifty_raw = fetch_daily_candles(smart_api, "NSE", bees.iloc[0]["token"], "NIFTYBEES")
    if nifty_raw.empty:
        raise RuntimeError("Failed to fetch Nifty 50 daily data.")

    nifty_df = add_daily_indicators(nifty_raw, "NIFTY50")
    eval_start = (datetime.now(IST) - timedelta(days=365 * EVAL_YEARS)).strftime("%Y-%m-%d")

    nifty_eval = nifty_df[nifty_df.index >= eval_start]
    n_tot_ret = (float(nifty_eval["Close"].iloc[-1]) / float(nifty_eval["Close"].iloc[0]) - 1.0) * 100.0
    n_cagr = ((1.0 + n_tot_ret / 100.0) ** (1.0 / EVAL_YEARS) - 1.0) * 100.0
    n_dd = float(((nifty_eval["Close"] - nifty_eval["Close"].cummax()) / nifty_eval["Close"].cummax()).min() * 100.0)

    # 2. Fetch 30 Liquid NSE Stocks (1 single call each)
    nse_eq = scrip_df[scrip_df["exch_seg"] == "NSE"]
    tok_map = dict(zip(nse_eq["symbol"], nse_eq["token"]))

    stock_dfs = {}
    for idx, sym in enumerate(UNIVERSE, start=1):
        tok = tok_map.get(f"{sym}-EQ")
        if not tok:
            print(f"[{idx}/{len(UNIVERSE)}] Skip {sym}: NSE token missing")
            continue
        raw = fetch_daily_candles(smart_api, "NSE", tok, sym)
        if len(raw) < 250:
            print(f"[{idx}/{len(UNIVERSE)}] Skip {sym}: insufficient history ({len(raw)} bars)")
            continue
        stock_dfs[sym] = add_daily_indicators(raw, sym)
        print(f"[{idx}/{len(UNIVERSE)}] Loaded {sym}: {len(raw)} daily bars ({raw['Date'].iloc[0]} -> {raw['Date'].iloc[-1]})")

    # 3. Run All 3 Strategies on Identical Data & Capital
    strategies = ["RSI2_Pullback", "Breakout_20D", "NR7_Swing"]
    summary_rows = []

    for s_name in strategies:
        tdf, eq = run_portfolio_strategy(s_name, stock_dfs, nifty_df, eval_start)
        stats = summarize_strategy(s_name, tdf, eq)
        summary_rows.append(stats)

        out_csv = f"Swing_3Yr_{s_name}_Ledger.csv"
        if not tdf.empty:
            tdf.to_csv(out_csv, index=False)
            print(f"\n--- {s_name} Yearly Breakdown (₹50k CNC, Max {MAX_SLOTS} Slots) ---")
            yr = tdf.groupby("Year").agg(
                Trades=("Net_PnL_INR", "count"),
                WinRate=("Net_PnL_INR", lambda s: round((s > 0).mean() * 100, 1)),
                Net_PnL=("Net_PnL_INR", "sum"),
                Avg_Days=("Days_Held", "mean"),
            )
            yr["Net_PnL"] = yr["Net_PnL"].round(2)
            yr["Avg_Days"] = yr["Avg_Days"].round(1)
            print(yr.to_string())

    # 4. Side-by-Side Comparison & Go/No-Go Verdict
    print("\n================ 3-YEAR DAILY SWING BENCHMARK (₹50,000 CNC) ================")
    print(f"Window: {eval_start} to {nifty_eval.index[-1]} | Costs: Exact Angel One CNC + ₹23.60 DP + 0.10% Slippage")
    print(f"Benchmark — Nifty 50 Buy & Hold: Total {n_tot_ret:+.1f}% | CAGR {n_cagr:+.1f}% | MaxDD {n_dd:.1f}%\n")

    res_df = pd.DataFrame(summary_rows)
    print(res_df.to_string(index=False))

    print("\n================ GO / NO-GO SCORECARD ================")
    for r in summary_rows:
        passed = (r["Trades"] >= 45) and (r["PF"] >= 1.40) and (r["MaxDD_Pct"] >= -20.0) and (r["Net_PnL"] > 0)
        status = "PASS — Candidate for Live Paper Testing" if passed else "FAIL"
        print(f"  {r['Strategy']:15s}: {status} (Trades {r['Trades']}, PF {r['PF']}, CAGR {r['CAGR']}%, MaxDD {r['MaxDD_Pct']}%)")
    print("======================================================")


if __name__ == "__main__":
    main()
