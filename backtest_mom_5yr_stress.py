import time
import json
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import yfinance as yf

# ==============================================================================
# 1. CONFIGURATION (5-YEAR STRESS TEST: 2021-2026, FULL A-Z NSE F&O UNIVERSE)
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
EVAL_YEARS = 5
FETCH_YEARS = 6             # 1 yr warmup for 200 DMA + 5 full yrs evaluation

START_CAPITAL = 50000.0
SLIPPAGE_PER_SIDE = 0.0005  # 0.05% per side = 0.10% round-trip slippage
DP_CHARGE_PER_SELL = 23.60  # Angel One CDSL DP charge: ₹20 + 18% GST per sell


# ==============================================================================
# 2. AUTO NSE F&O UNIVERSE + BATCH YFINANCE DAILY FETCHER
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


def add_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA100"] = df["Close"].rolling(100).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()

    df["ROC60"] = (df["Close"] / df["Close"].shift(60) - 1.0) * 100.0
    df["ROC120"] = (df["Close"] / df["Close"].shift(120) - 1.0) * 100.0

    daily_ret = df["Close"].pct_change()
    df["Vol20_Ann"] = daily_ret.rolling(20).std() * np.sqrt(252) * 100.0
    df["Mom_Score"] = (0.5 * df["ROC60"] + 0.5 * df["ROC120"]) / df["Vol20_Ann"].clip(lower=10.0)
    return df.set_index("Date")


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
                if isinstance(raw.columns, pd.MultiIndex):
                    if y_t not in raw.columns.get_level_values(0):
                        continue
                    sub = raw[y_t].copy()
                else:
                    sub = raw.copy()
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
# 4. MONTHLY MOMENTUM ROTATION ENGINE (PARAMETRIZED FOR STRESS TESTING)
# ==============================================================================
def run_monthly_momentum(
    strat_name: str,
    stock_dfs: dict,
    nifty_df: pd.DataFrame,
    eval_start: str,
    max_slots: int = 2,
    rank_buffer: int = 6,
    stop_loss_pct: float = 0.12,
    regime_col: str = "SMA200",
) -> tuple:
    all_dates = sorted(d for d in nifty_df.index if d >= eval_start)
    cash = START_CAPITAL
    open_positions = {}
    pending_sells = []
    pending_buys = []
    trades = []
    equity_curve = {}
    days_in_cash = 0

    for idx, date in enumerate(all_dates):
        # 1. Execute Scheduled Rebalance Sells at Today's Open
        if pending_sells:
            for sym, reason in pending_sells:
                if sym not in open_positions or date not in stock_dfs[sym].index:
                    continue
                pos = open_positions.pop(sym)
                exit_p = float(stock_dfs[sym].loc[date, "Open"])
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

        # 2. Execute Scheduled Rebalance Buys at Today's Open
        if pending_buys:
            for sym in pending_buys:
                if len(open_positions) >= max_slots:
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
                slot_budget = min(cash, total_eq / max_slots)
                qty = int(slot_budget // entry_price)
                if qty < 1:
                    continue

                cash -= qty * entry_price
                open_positions[sym] = {
                    "Ticker": sym,
                    "Entry_Date": date,
                    "Entry_Price": entry_price,
                    "Qty": qty,
                    "Stop_Loss": entry_price * (1.0 - stop_loss_pct),
                    "Days_Held": 0,
                }
            pending_buys = []

        # 3. Daily Catastrophe Stop-Loss
        to_close = []
        for sym, pos in open_positions.items():
            if date not in stock_dfs[sym].index:
                continue
            row = stock_dfs[sym].loc[date]
            o, l = float(row["Open"]), float(row["Low"])
            pos["Days_Held"] += 1
            if l <= pos["Stop_Loss"]:
                to_close.append((sym, min(o, pos["Stop_Loss"]), f"Hard Stop (-{int(stop_loss_pct*100)}%)"))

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

        if len(open_positions) == 0:
            days_in_cash += 1

        # 4. Mark-to-Market Equity
        mtm_val = cash + sum(
            pos["Qty"] * (float(stock_dfs[sym].loc[date, "Close"]) if date in stock_dfs[sym].index else pos["Entry_Price"])
            for sym, pos in open_positions.items()
        )
        equity_curve[date] = round(mtm_val, 2)

        # 5. Month-End Rebalance Signal (Today's Close -> Execute Tomorrow Open)
        if idx + 1 >= len(all_dates):
            continue
        is_month_end = all_dates[idx + 1][:7] != date[:7]
        if not is_month_end or date not in nifty_df.index:
            continue

        n_row = nifty_df.loc[date]
        nifty_bull = (not np.isnan(n_row[regime_col])) and (float(n_row["Close"]) > float(n_row[regime_col]))

        if not nifty_bull:
            for sym in list(open_positions.keys()):
                pending_sells.append((sym, f"Nifty < {regime_col} Cash Lock"))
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
        top_buffer_syms = {sym for sym, _ in ranked[:rank_buffer]}

        for sym in list(open_positions.keys()):
            if sym not in top_buffer_syms:
                pending_sells.append((sym, f"Rank Drop (>Top {rank_buffer})"))

        kept_syms = [s for s in open_positions.keys() if s in top_buffer_syms]
        slots_needed = max_slots - len(kept_syms)
        if slots_needed > 0:
            for sym, _ in ranked:
                if sym not in open_positions and sym not in pending_buys:
                    pending_buys.append(sym)
                    if len(pending_buys) >= slots_needed:
                        break

    cash_pct = round((days_in_cash / max(len(all_dates), 1)) * 100.0, 1)
    return pd.DataFrame(trades), pd.Series(equity_curve), cash_pct


# ==============================================================================
# 5. STRESS METRICS, YEARLY BREAKDOWN & GO/NO-GO SCORECARD
# ==============================================================================
def summarize_variant(name: str, tdf: pd.DataFrame, eq: pd.Series, cash_pct: float) -> dict:
    if tdf.empty or eq.empty:
        return {
            "Variant": name, "Trades": 0, "WinRate": 0.0, "PF": 0.0,
            "Net_PnL": 0.0, "Total_Ret": 0.0, "CAGR": 0.0, "MaxDD": 0.0,
            "Calmar": 0.0, "Cash_Pct": cash_pct, "Worst_Trd": 0.0,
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
    calmar = (cagr / abs(dd_pct)) if dd_pct < 0 else 99.0
    worst_trd = float(tdf["Net_PnL_INR"].min())
    return {
        "Variant": name,
        "Trades": n,
        "WinRate": round(wr, 1),
        "PF": round(pf, 2),
        "Net_PnL": round(net_pnl, 2),
        "Total_Ret": round(tot_ret, 1),
        "CAGR": round(cagr, 1),
        "MaxDD": round(dd_pct, 1),
        "Calmar": round(calmar, 2),
        "Cash_Pct": cash_pct,
        "Worst_Trd": round(worst_trd, 2),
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

    configs = [
        ("Mom_2Slot_12SL",   dict(max_slots=2, rank_buffer=6, stop_loss_pct=0.12, regime_col="SMA200")),
        ("Mom_3Slot_12SL",   dict(max_slots=3, rank_buffer=8, stop_loss_pct=0.12, regime_col="SMA200")),
        ("Mom_2Slot_15SL",   dict(max_slots=2, rank_buffer=6, stop_loss_pct=0.15, regime_col="SMA200")),
        ("Mom_2Slot_SMA100", dict(max_slots=2, rank_buffer=6, stop_loss_pct=0.12, regime_col="SMA100")),
    ]

    summary_rows = []
    for name, params in configs:
        tdf, eq, cash_pct = run_monthly_momentum(name, stock_dfs, nifty_df, eval_start, **params)
        stats = summarize_variant(name, tdf, eq, cash_pct)
        summary_rows.append(stats)

        if not tdf.empty:
            tdf.to_csv(f"Stress_5Yr_{name}_Ledger.csv", index=False)
            print(f"\n--- {name} Yearly Breakdown (5-Yr Stress, ₹50k CNC) ---")
            yr = tdf.groupby("Year").agg(
                Trades=("Net_PnL_INR", "count"),
                WinRate=("Net_PnL_INR", lambda s: round((s > 0).mean() * 100, 1)),
                Net_PnL=("Net_PnL_INR", "sum"),
                Avg_Days=("Days_Held", "mean"),
            )
            yr["Net_PnL"] = yr["Net_PnL"].round(2)
            yr["Avg_Days"] = yr["Avg_Days"].round(1)
            print(yr.to_string())

    print("\n================ 5-YEAR MONTHLY MOMENTUM STRESS TEST (2021-2026) ================")
    print(f"Universe: {len(stock_dfs)} NSE F&O Stocks | Window: {eval_start} to {nifty_eval.index[-1]}")
    print("Costs: Exact Angel One CNC Brokerage + 0.1% STT + ₹23.60 DP + 0.10% Slippage")
    print(f"Benchmark — Nifty 50 Buy & Hold: Total {n_tot_ret:+.1f}% | CAGR {n_cagr:+.1f}% | MaxDD {n_dd:.1f}%\n")

    print(pd.DataFrame(summary_rows).to_string(index=False))

    print("\n================ 5-YR STRESS GO / NO-GO SCORECARD ================")
    for r in summary_rows:
        passed = (r["CAGR"] > n_cagr) and (r["PF"] >= 1.50) and (r["MaxDD"] >= -25.0)
        status = "PASS — Cleared for Live Paper Bot" if passed else "FAIL"
        print(f"  {r['Variant']:18s}: {status} (CAGR {r['CAGR']}%, PF {r['PF']}, MaxDD {r['MaxDD']}%, Calmar {r['Calmar']})")
    print("==================================================================")


if __name__ == "__main__":
    main()
