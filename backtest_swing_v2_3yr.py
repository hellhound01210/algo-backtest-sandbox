import time
import json
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import yfinance as yf

# ==============================================================================
# 1. CONFIGURATION (FULL AUTO NSE F&O UNIVERSE — 3-YEAR CNC SWING BENCHMARK v2)
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
EVAL_YEARS = 3
FETCH_YEARS = 4             # 1 yr warmup for 200 DMA + 3 yrs eval

START_CAPITAL = 50000.0
MAX_SLOTS = 2               # Max 2 concurrent CNC positions (~₹25k each, 1x cash)
HOLD_RANK_BUFFER = 6        # Keep existing momentum holding if still inside Top 6
CATASTROPHE_SL_PCT = 0.12   # -12% hard stop on momentum rotation positions
SLIPPAGE_PER_SIDE = 0.0005  # 0.05% per side = 0.10% round-trip slippage
DP_CHARGE_PER_SELL = 23.60  # Angel One CDSL DP charge: ₹20 + 18% GST per sell


# ==============================================================================
# 2. AUTO NSE F&O UNIVERSE + BATCH YFINANCE DAILY FETCHER (ZERO RATE LIMITS)
# ==============================================================================
def load_nse_fno_symbols() -> list:
    urls = [
        "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
        "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
    ]
    scrip_df = None
    for url in urls:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as response:
                    scrip_df = pd.DataFrame(json.loads(response.read().decode()))
                break
            except Exception as e:
                print(f"ScripMaster fetch failed ({url}, try {attempt + 1}): {e}")
                time.sleep(2)
        if scrip_df is not None:
            break
    if scrip_df is None:
        raise RuntimeError("Failed to download OpenAPIScripMaster.json")

    nfo_futs = scrip_df[
        (scrip_df["exch_seg"] == "NFO") & (scrip_df["instrumenttype"] == "FUTSTK")
    ]
    fno_names = sorted(set(nfo_futs["name"].dropna().astype(str).str.strip()))

    nse_eq = scrip_df[
        (scrip_df["exch_seg"] == "NSE") & (scrip_df["symbol"].astype(str).str.endswith("-EQ"))
    ]
    valid_eq = set(nse_eq["symbol"].astype(str))

    symbols = [s for s in fno_names if s != "IDEA" and f"{s}-EQ" in valid_eq]
    print(f"Auto-discovered {len(symbols)} active NSE F&O cash equities (Full A-Z).")
    return symbols


def fetch_batch_daily_yfinance(symbols: list) -> dict:
    start_dt = (datetime.now(IST) - timedelta(days=365 * FETCH_YEARS + 30)).strftime("%Y-%m-%d")
    stock_dfs = {}
    batch_size = 45

    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        yf_tickers = [f"{s}.NS" for s in batch]
        try:
            raw = yf.download(
                yf_tickers,
                start=start_dt,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as e:
            print(f"[Warn] Batch {i}-{i+len(batch)} download error: {e}")
            continue

        if raw.empty:
            continue

        for sym, y_t in zip(batch, yf_tickers):
            try:
                sub = raw[y_t].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
                sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(sub) < 250:
                    continue
                sub = sub.reset_index()
                date_col = sub.columns[0]
                sub["Date"] = pd.to_datetime(sub[date_col]).dt.strftime("%Y-%m-%d")
                sub = sub[["Date", "Open", "High", "Low", "Close", "Volume"]]
                sub = sub.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)
                stock_dfs[sym] = add_daily_indicators(sub)
            except Exception:
                continue

        print(f"  Batch {min(i + batch_size, len(symbols))}/{len(symbols)} done | Valid loaded: {len(stock_dfs)}")
        time.sleep(0.5)

    return stock_dfs


def fetch_nifty_daily() -> pd.DataFrame:
    start_dt = (datetime.now(IST) - timedelta(days=365 * FETCH_YEARS + 30)).strftime("%Y-%m-%d")
    raw = yf.download("^NSEI", start=start_dt, interval="1d", auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("Failed to fetch Nifty 50 (^NSEI) daily data.")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna().reset_index()
    date_col = raw.columns[0]
    raw["Date"] = pd.to_datetime(raw[date_col]).dt.strftime("%Y-%m-%d")
    raw = raw[["Date", "Open", "High", "Low", "Close", "Volume"]]
    raw = raw.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)
    return add_daily_indicators(raw)


# ==============================================================================
# 3. EXACT 2026 ANGEL ONE EQUITY DELIVERY (CNC) CHARGES & SLIPPAGE
# ==============================================================================
def calc_cnc_net_pnl(entry_price: float, exit_price: float, qty: int) -> float:
    if qty < 1:
        return 0.0
    buy_val = entry_price * qty
    sell_val = exit_price * qty
    turnover = buy_val + sell_val
    gross = sell_val - buy_val

    b_buy = max(5.0, min(20.0, buy_val * 0.001))
    b_sell = max(5.0, min(20.0, sell_val * 0.001))
    brokerage = b_buy + b_sell

    stt = 0.001 * turnover
    exch_txn = 0.0000307 * turnover
    sebi = 0.000001 * turnover
    stamp = 0.00015 * buy_val
    gst = 0.18 * (brokerage + exch_txn + sebi)
    dp_fee = DP_CHARGE_PER_SELL
    slippage = turnover * SLIPPAGE_PER_SIDE

    total_cost = brokerage + stt + exch_txn + sebi + stamp + gst + dp_fee + slippage
    return round(gross - total_cost, 2)


# ==============================================================================
# 4. DAILY INDICATORS
# ==============================================================================
def add_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    prev_c = df["Close"].shift(1)

    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_c).abs(),
        (df["Low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    df["ROC60"] = (df["Close"] / df["Close"].shift(60) - 1.0) * 100.0
    df["ROC120"] = (df["Close"] / df["Close"].shift(120) - 1.0) * 100.0
    df["High60"] = df["High"].rolling(60).max()

    daily_ret = df["Close"].pct_change()
    df["Vol20_Ann"] = daily_ret.rolling(20).std() * np.sqrt(252) * 100.0
    df["Mom_Score"] = (0.5 * df["ROC60"] + 0.5 * df["ROC120"]) / df["Vol20_Ann"].clip(lower=10.0)

    df["Range"] = df["High"] - df["Low"]
    df["MinRange7"] = df["Range"].rolling(7).min()
    df["Is_NR7"] = (df["Range"] <= df["MinRange7"]) & (df["Range"] > 0)

    return df.set_index("Date")


# ==============================================================================
# 5. STRATEGY A: UPGRADED NR7 + RELATIVE STRENGTH + 2.5x ATR TRAILING STOP
# ==============================================================================
def run_nr7_rs_trail(stock_dfs: dict, nifty_df: pd.DataFrame, eval_start: str) -> tuple:
    all_dates = sorted(d for d in nifty_df.index if d >= eval_start)
    cash = START_CAPITAL
    open_positions = {}
    pending_orders = []
    trades = []
    equity_curve = {}

    for date in all_dates:
        if pending_orders:
            for order in pending_orders:
                if len(open_positions) >= MAX_SLOTS:
                    break
                sym = order["Ticker"]
                if sym in open_positions or date not in stock_dfs[sym].index:
                    continue
                row = stock_dfs[sym].loc[date]
                if np.isnan(row["ATR14"]) or row["ATR14"] <= 0:
                    continue

                o, h = float(row["Open"]), float(row["High"])
                trig = order["Trigger"]
                if h >= trig and o <= trig * 1.025:
                    entry_price = max(o, trig)
                else:
                    continue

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
                sl = min(order["Signal_Low"], entry_price - 1.5 * atr)
                init_risk = max(entry_price - sl, entry_price * 0.005)

                cash -= qty * entry_price
                open_positions[sym] = {
                    "Ticker": sym,
                    "Entry_Date": date,
                    "Entry_Price": entry_price,
                    "Qty": qty,
                    "Stop_Loss": sl,
                    "Init_Risk": init_risk,
                    "Highest_Close": entry_price,
                    "BE_Armed": False,
                    "Days_Held": 0,
                }
            pending_orders = []

        to_close = []
        for sym, pos in open_positions.items():
            if date not in stock_dfs[sym].index:
                continue
            row = stock_dfs[sym].loc[date]
            o, l, c = float(row["Open"]), float(row["Low"]), float(row["Close"])
            atr = float(row["ATR14"])

            pos["Days_Held"] += 1

            if l <= pos["Stop_Loss"]:
                fill = min(o, pos["Stop_Loss"])
                reason = "ATR Trail Stop" if pos["BE_Armed"] else "Initial Stop"
                to_close.append((sym, fill, reason))
                continue

            if c > pos["Highest_Close"]:
                pos["Highest_Close"] = c
            if not pos["BE_Armed"] and c >= pos["Entry_Price"] + 1.5 * pos["Init_Risk"]:
                pos["Stop_Loss"] = max(pos["Stop_Loss"], pos["Entry_Price"])
                pos["BE_Armed"] = True
            if pos["BE_Armed"] and not np.isnan(atr) and atr > 0:
                new_trail = pos["Highest_Close"] - 2.5 * atr
                if new_trail > pos["Stop_Loss"]:
                    pos["Stop_Loss"] = new_trail

        for sym, exit_p, reason in to_close:
            pos = open_positions.pop(sym)
            net_pnl = calc_cnc_net_pnl(pos["Entry_Price"], exit_p, pos["Qty"])
            cash += (pos["Qty"] * pos["Entry_Price"]) + net_pnl
            trades.append({
                "Strategy": "NR7_RS_Trail",
                "Entry_Date": pos["Entry_Date"],
                "Exit_Date": date,
                "Year": date[:4],
                "Ticker": sym,
                "Qty": pos["Qty"],
                "Entry_Price": round(pos["Entry_Price"], 2),
                "Exit_Price": round(exit_p, 2),
                "Gross_Ret_Pct": round((exit_p / pos["Entry_Price"] - 1.0) * 100.0, 2),
                "Net_PnL_INR": net_pnl,
                "Days_Held": pos["Days_Held"],
                "Exit_Reason": reason,
            })

        mtm_val = cash + sum(
            pos["Qty"] * (float(stock_dfs[sym].loc[date, "Close"]) if date in stock_dfs[sym].index else pos["Entry_Price"])
            for sym, pos in open_positions.items()
        )
        equity_curve[date] = round(mtm_val, 2)

        if len(open_positions) >= MAX_SLOTS or date not in nifty_df.index:
            continue
        n_row = nifty_df.loc[date]
        if np.isnan(n_row["SMA50"]) or float(n_row["Close"]) <= float(n_row["SMA50"]):
            continue

        candidates = []
        for sym, df in stock_dfs.items():
            if sym in open_positions or date not in df.index:
                continue
            r = df.loc[date]
            if any(np.isnan(r[k]) for k in ("SMA50", "SMA200", "ATR14", "ROC60", "High60")):
                continue
            c, h, l = float(r["Close"]), float(r["High"]), float(r["Low"])
            if (
                c >= 100.0
                and c > float(r["SMA50"])
                and c > float(r["SMA200"])
                and float(r["ROC60"]) > 0.0
                and c >= 0.90 * float(r["High60"])
                and bool(r["Is_NR7"])
                and float(r["ATR14"]) > 0
            ):
                candidates.append({
                    "Ticker": sym,
                    "Trigger": h,
                    "Signal_ATR": float(r["ATR14"]),
                    "Signal_Low": l,
                    "Rank_Score": float(r["ROC60"]),
                })

        if candidates:
            candidates.sort(key=lambda x: x["Rank_Score"], reverse=True)
            pending_orders = candidates[:MAX_SLOTS * 3]

    return pd.DataFrame(trades), pd.Series(equity_curve)


# ==============================================================================
# 6. STRATEGY B & C: LOW-TURNOVER WEEKLY / MONTHLY MOMENTUM ROTATION (CNC)
# ==============================================================================
def run_momentum_rotation(
    strat_name: str, cadence: str, stock_dfs: dict, nifty_df: pd.DataFrame, eval_start: str
) -> tuple:
    all_dates = sorted(d for d in nifty_df.index if d >= eval_start)
    cash = START_CAPITAL
    open_positions = {}
    pending_sells = []
    pending_buys = []
    trades = []
    equity_curve = {}

    def period_key(d_str: str) -> str:
        dt = datetime.strptime(d_str, "%Y-%m-%d")
        if cadence == "weekly":
            iso = dt.isocalendar()
            return f"{iso[0]}-W{iso[1]:02d}"
        return d_str[:7]

    for idx, date in enumerate(all_dates):
        if pending_sells:
            for sym, reason in pending_sells:
                if sym not in open_positions or date not in stock_dfs[sym].index:
                    continue
                row = stock_dfs[sym].loc[date]
                pos = open_positions.pop(sym)
                exit_p = float(row["Open"])
                net_pnl = calc_cnc_net_pnl(pos["Entry_Price"], exit_p, pos["Qty"])
                cash += (pos["Qty"] * pos["Entry_Price"]) + net_pnl
                trades.append({
                    "Strategy": strat_name,
                    "Entry_Date": pos["Entry_Date"],
                    "Exit_Date": date,
                    "Year": date[:4],
                    "Ticker": sym,
                    "Qty": pos["Qty"],
                    "Entry_Price": round(pos["Entry_Price"], 2),
                    "Exit_Price": round(exit_p, 2),
                    "Gross_Ret_Pct": round((exit_p / pos["Entry_Price"] - 1.0) * 100.0, 2),
                    "Net_PnL_INR": net_pnl,
                    "Days_Held": pos["Days_Held"],
                    "Exit_Reason": reason,
                })
            pending_sells = []

        if pending_buys:
            for sym in pending_buys:
                if len(open_positions) >= MAX_SLOTS:
                    break
                if sym in open_positions or date not in stock_dfs[sym].index:
                    continue
                entry_price = float(stock_dfs[sym].loc[date, "Open"])
                if entry_price <= 0:
                    continue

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

                cash -= qty * entry_price
                open_positions[sym] = {
                    "Ticker": sym,
                    "Entry_Date": date,
                    "Entry_Price": entry_price,
                    "Qty": qty,
                    "Stop_Loss": entry_price * (1.0 - CATASTROPHE_SL_PCT),
                    "Days_Held": 0,
                }
            pending_buys = []

        to_close = []
        for sym, pos in open_positions.items():
            if date not in stock_dfs[sym].index:
                continue
            row = stock_dfs[sym].loc[date]
            o, l = float(row["Open"]), float(row["Low"])
            pos["Days_Held"] += 1
            if l <= pos["Stop_Loss"]:
                to_close.append((sym, min(o, pos["Stop_Loss"]), f"Hard Stop (-{int(CATASTROPHE_SL_PCT*100)}%)"))

        for sym, exit_p, reason in to_close:
            pos = open_positions.pop(sym)
            net_pnl = calc_cnc_net_pnl(pos["Entry_Price"], exit_p, pos["Qty"])
            cash += (pos["Qty"] * pos["Entry_Price"]) + net_pnl
            trades.append({
                "Strategy": strat_name,
                "Entry_Date": pos["Entry_Date"],
                "Exit_Date": date,
                "Year": date[:4],
                "Ticker": sym,
                "Qty": pos["Qty"],
                "Entry_Price": round(pos["Entry_Price"], 2),
                "Exit_Price": round(exit_p, 2),
                "Gross_Ret_Pct": round((exit_p / pos["Entry_Price"] - 1.0) * 100.0, 2),
                "Net_PnL_INR": net_pnl,
                "Days_Held": pos["Days_Held"],
                "Exit_Reason": reason,
            })

        mtm_val = cash + sum(
            pos["Qty"] * (float(stock_dfs[sym].loc[date, "Close"]) if date in stock_dfs[sym].index else pos["Entry_Price"])
            for sym, pos in open_positions.items()
        )
        equity_curve[date] = round(mtm_val, 2)

        if idx + 1 >= len(all_dates):
            continue
        is_rebal_signal_day = period_key(all_dates[idx + 1]) != period_key(date)
        if not is_rebal_signal_day or date not in nifty_df.index:
            continue

        n_row = nifty_df.loc[date]
        nifty_bull = (not np.isnan(n_row["SMA200"])) and (float(n_row["Close"]) > float(n_row["SMA200"]))

        if not nifty_bull:
            for sym in list(open_positions.keys()):
                pending_sells.append((sym, "Nifty < 200DMA Cash Lock"))
            continue

        ranked = []
        for sym, df in stock_dfs.items():
            if date not in df.index:
                continue
            r = df.loc[date]
            if any(np.isnan(r[k]) for k in ("SMA50", "SMA200", "ROC60", "ROC120", "Mom_Score")):
                continue
            c = float(r["Close"])
            if c >= 100.0 and c > float(r["SMA200"]) and c > float(r["SMA50"]) and float(r["ROC60"]) > 0 and float(r["ROC120"]) > 0:
                ranked.append((sym, float(r["Mom_Score"])))

        ranked.sort(key=lambda x: x[1], reverse=True)
        top_buffer_syms = {sym for sym, _ in ranked[:HOLD_RANK_BUFFER]}

        for sym in list(open_positions.keys()):
            if sym not in top_buffer_syms:
                pending_sells.append((sym, f"Rank Drop (>Top {HOLD_RANK_BUFFER})"))

        kept_syms = [s for s in open_positions.keys() if s in top_buffer_syms]
        slots_needed = MAX_SLOTS - len(kept_syms)
        if slots_needed > 0:
            for sym, _ in ranked:
                if sym not in open_positions and sym not in pending_buys:
                    pending_buys.append(sym)
                    if len(pending_buys) >= slots_needed:
                        break

    return pd.DataFrame(trades), pd.Series(equity_curve)


# ==============================================================================
# 7. SUMMARY, COMPARISON TABLE & GO/NO-GO SCORECARD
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
    nifty_df = fetch_nifty_daily()
    eval_start = (datetime.now(IST) - timedelta(days=365 * EVAL_YEARS)).strftime("%Y-%m-%d")
    nifty_eval = nifty_df[nifty_df.index >= eval_start]
    n_tot_ret = (float(nifty_eval["Close"].iloc[-1]) / float(nifty_eval["Close"].iloc[0]) - 1.0) * 100.0
    n_cagr = ((1.0 + n_tot_ret / 100.0) ** (1.0 / EVAL_YEARS) - 1.0) * 100.0
    n_dd = float(((nifty_eval["Close"] - nifty_eval["Close"].cummax()) / nifty_eval["Close"].cummax()).min() * 100.0)

    symbols = load_nse_fno_symbols()
    stock_dfs = fetch_batch_daily_yfinance(symbols)

    runs = [
        ("NR7_RS_Trail", run_nr7_rs_trail(stock_dfs, nifty_df, eval_start)),
        ("Weekly_Mom_Rot", run_momentum_rotation("Weekly_Mom_Rot", "weekly", stock_dfs, nifty_df, eval_start)),
        ("Monthly_Mom_Rot", run_momentum_rotation("Monthly_Mom_Rot", "monthly", stock_dfs, nifty_df, eval_start)),
    ]

    summary_rows = []
    for s_name, (tdf, eq) in runs:
        stats = summarize_strategy(s_name, tdf, eq)
        summary_rows.append(stats)
        if not tdf.empty:
            tdf.to_csv(f"Swing_v2_3Yr_{s_name}_Ledger.csv", index=False)
            print(f"\n--- {s_name} Yearly Breakdown (₹50k CNC, Exact Angel One Delivery Costs) ---")
            yr = tdf.groupby("Year").agg(
                Trades=("Net_PnL_INR", "count"),
                WinRate=("Net_PnL_INR", lambda s: round((s > 0).mean() * 100, 1)),
                Net_PnL=("Net_PnL_INR", "sum"),
                Avg_Days=("Days_Held", "mean"),
            )
            yr["Net_PnL"] = yr["Net_PnL"].round(2)
            yr["Avg_Days"] = yr["Avg_Days"].round(1)
            print(yr.to_string())

    print("\n================ 3-YEAR SWING v2 BENCHMARK (FULL A-Z NSE F&O POOL) ================")
    print(f"Universe: {len(stock_dfs)} NSE F&O Stocks | Window: {eval_start} to {nifty_eval.index[-1]}")
    print("Costs: Angel One CNC Brokerage (min ₹5 / 0.1% / max ₹20) + 0.1% STT + ₹23.60 DP + 0.10% Slippage")
    print(f"Benchmark — Nifty 50 Buy & Hold: Total {n_tot_ret:+.1f}% | CAGR {n_cagr:+.1f}% | MaxDD {n_dd:.1f}%\n")

    print(pd.DataFrame(summary_rows).to_string(index=False))

    print("\n================ GO / NO-GO SCORECARD (BEATS NIFTY + CONTROLLED DD) ================")
    for r in summary_rows:
        passed = (r["CAGR"] > n_cagr) and (r["PF"] >= 1.40) and (r["MaxDD_Pct"] >= -20.0)
        status = "PASS — Candidate for Live Paper Bot" if passed else "FAIL"
        print(f"  {r['Strategy']:16s}: {status} (Trades {r['Trades']}, PF {r['PF']}, CAGR {r['CAGR']}%, MaxDD {r['MaxDD_Pct']}%)")
    print("====================================================================================")


if __name__ == "__main__":
    main()
