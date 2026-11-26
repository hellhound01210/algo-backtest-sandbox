import argparse
import os
import random
import time
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# UNIVERSE: 24 Liquid High-Beta NSE Cash Equities (4 Sector Groups)
# ---------------------------------------------------------------------------
SECTORS = {
    "FIN_BANK": ["SBIN", "ICICIBANK", "AXISBANK", "INDUSINDBK", "BANKBARODA", "PNB", "BAJFINANCE", "SHRIRAMFIN"],
    "AUTO_CAP": ["TATAMOTORS", "M&M", "HAL", "BEL", "DLF", "TRENT"],
    "METALS_INFRA": ["TATASTEEL", "HINDALCO", "JINDALSTEL", "VEDL", "ADANIENT", "ADANIPORTS"],
    "IT_ENERGY": ["RELIANCE", "INFY", "HCLTECH", "TECHM"],
}
TICKER_TO_SECTOR = {t: sec for sec, tickers in SECTORS.items() for t in tickers}
UNIVERSE = list(TICKER_TO_SECTOR.keys())

SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)


# ---------------------------------------------------------------------------
# DATA LAYER: Angel One SmartAPI (Primary) & yfinance (Fast Smoke Test)
# ---------------------------------------------------------------------------
def fetch_scrip_tokens(tickers):
    print("[DATA] Downloading Angel One OpenAPIScripMaster...")
    resp = requests.get(SCRIP_MASTER_URL, timeout=30)
    resp.raise_for_status()
    master = resp.json()
    target_syms = {f"{t}-EQ": t for t in tickers}
    tokens = {}
    for row in master:
        if row.get("exch_seg") == "NSE":
            sym = row.get("symbol", "")
            if sym in target_syms:
                tokens[target_syms[sym]] = str(row["token"])
            elif sym == "Nifty 50":
                tokens["NIFTY50"] = str(row["token"])
    tokens.setdefault("NIFTY50", "99926000")
    return tokens


def smartapi_login():
    import pyotp
    from SmartApi import SmartConnect

    api_key = os.getenv("ANGEL_API_KEY") or os.getenv("ANGEL_HIST_API_KEY")
    client_code = os.getenv("ANGEL_CLIENT_CODE") or os.getenv("ANGEL_CLIENT_ID")
    pin = os.getenv("ANGEL_PIN") or os.getenv("ANGEL_PASSWORD")
    totp_secret = os.getenv("ANGEL_TOTP_SECRET")

    missing = [
        k
        for k, v in [
            ("ANGEL_API_KEY", api_key),
            ("ANGEL_CLIENT_CODE", client_code),
            ("ANGEL_PIN", pin),
            ("ANGEL_TOTP_SECRET", totp_secret),
        ]
        if not v
    ]
    if missing:
        raise RuntimeError(f"Missing SmartAPI secrets: {', '.join(missing)}")

    obj = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret).now()
    sess = obj.generateSession(client_code, pin, totp)
    if not sess or not sess.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {sess}")
    print("[DATA] SmartAPI session authenticated.")
    return obj


def fetch_smartapi_5m(obj, symbol, token, days, chunk_days=80):
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=days)
    frames = []
    cur = start_dt

    while cur < end_dt:
        nxt = min(cur + timedelta(days=chunk_days), end_dt)
        params = {
            "exchange": "NSE",
            "symboltoken": token,
            "interval": "FIVE_MINUTE",
            "fromdate": cur.strftime("%Y-%m-%d 09:15"),
            "todate": nxt.strftime("%Y-%m-%d 15:30"),
        }
        success = False
        for attempt in range(5):
            try:
                time.sleep(1.25 + random.uniform(0.1, 0.35))
                res = obj.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    df_c = pd.DataFrame(
                        res["data"],
                        columns=["Datetime", "Open", "High", "Low", "Close", "Volume"],
                    )
                    frames.append(df_c)
                    success = True
                    break
                msg = str(res.get("message", "")) if isinstance(res, dict) else str(res)
                if "Access" in msg or "rate" in msg.lower() or "AB1004" in str(res):
                    time.sleep(2.5 * (attempt + 1) + random.uniform(0.5, 1.5))
                else:
                    success = True
                    break
            except Exception:
                time.sleep(2.5 * (attempt + 1) + random.uniform(0.5, 1.5))
        if not success:
            print(f"[WARN] {symbol}: chunk {cur.date()}->{nxt.date()} skipped after retries.")
        cur = nxt + timedelta(days=1)

    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["Datetime"] = pd.to_datetime(df["Datetime"]).dt.tz_localize(None)
    df = df.drop_duplicates(subset=["Datetime"]).sort_values("Datetime").set_index("Datetime")
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna()


def fetch_yfinance_5m(tickers, days=55):
    import yfinance as yf

    days = min(days, 58)
    print(f"[DATA] Fetching {days}d 5m intraday bars from yfinance...")
    data = {}
    all_map = {t: f"{t}.NS" for t in tickers}
    all_map["NIFTY50"] = "^NSEI"

    for key, ysym in all_map.items():
        try:
            df = yf.download(
                ysym, period=f"{days}d", interval="5m", progress=False, auto_adjust=False
            )
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.index.tz is not None:
                df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            df = df.between_time("09:15", "15:25")
            if len(df) > 100:
                data[key] = df
        except Exception as e:
            print(f"[WARN] yfinance failed for {key}: {e}")
    return data


def load_market_data(source, days):
    if source == "yfinance":
        return fetch_yfinance_5m(UNIVERSE, days)
    obj = smartapi_login()
    tokens = fetch_scrip_tokens(UNIVERSE)
    data = {}
    for sym in ["NIFTY50"] + UNIVERSE:
        tok = tokens.get(sym)
        if not tok:
            print(f"[WARN] Token not found for {sym}, skipping.")
            continue
        df = fetch_smartapi_5m(obj, sym, tok, days)
        if not df.empty:
            df = df.between_time("09:15", "15:25")
            data[sym] = df
            print(f"[DATA] Loaded {sym}: {len(df)} bars ({df.index.min().date()} -> {df.index.max().date()})")
    return data


# ---------------------------------------------------------------------------
# NSE 2026 EXACT INTRADAY FRICTION MODEL
# ---------------------------------------------------------------------------
def calc_nse_intraday_cost(entry_px, exit_px, qty, side, slippage_bps=6.0, stress_mult=1.0):
    buy_val = (entry_px if side == 1 else exit_px) * qty
    sell_val = (exit_px if side == 1 else entry_px) * qty
    turnover = buy_val + sell_val
    brokerage = min(20.0, 0.0003 * buy_val) + min(20.0, 0.0003 * sell_val)
    stt = 0.00025 * sell_val
    exchange = 0.0000307 * turnover
    sebi = 0.000001 * turnover
    stamp = 0.00003 * buy_val
    gst = 0.18 * (brokerage + exchange + sebi)
    slippage = (slippage_bps / 10000.0) * turnover
    return (brokerage + stt + exchange + sebi + stamp + gst + slippage) * stress_mult


# ---------------------------------------------------------------------------
# PRE-COMPUTATION (STRICTLY SHIFTED - ZERO LOOKAHEAD)
# ---------------------------------------------------------------------------
def prepare_context(data):
    stats = {}
    by_day = {}
    vwap_by_day = {}

    for sym, df in data.items():
        daily = df.resample("1D").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        prev_close = daily["Close"].shift(1)
        tr = pd.concat(
            [
                daily["High"] - daily["Low"],
                (daily["High"] - prev_close).abs(),
                (daily["Low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        daily["ATR14"] = tr.rolling(14).mean().shift(1)
        daily["NATR14"] = daily["ATR14"] / prev_close
        daily["DailyRet"] = daily["Close"].pct_change()
        daily["EWMAVol"] = daily["DailyRet"].ewm(span=14).std().shift(1) * np.sqrt(252)

        first_15m = df[df.index.strftime("%H:%M").isin(["09:15", "09:20", "09:25"])]
        vol_15m = first_15m["Volume"].groupby(first_15m.index.normalize()).sum()
        daily["AvgVol15m_14"] = vol_15m.rolling(14).mean().shift(1)

        bar_rets = df["Close"].pct_change()
        intraday_vol = bar_rets.groupby(bar_rets.index.normalize()).std() * np.sqrt(75 * 252)
        daily["MedIntradayVol20"] = intraday_vol.rolling(20).median().shift(1)
        stats[sym] = daily

        day_dict = {}
        vw_dict = {}
        for d, grp in df.groupby(df.index.normalize()):
            day_dict[d] = grp
            if sym != "NIFTY50":
                tp = (grp["High"] + grp["Low"] + grp["Close"]) / 3.0
                vol = grp["Volume"].replace(0, np.nan).fillna(1.0)
                vw_dict[d] = (tp * vol).cumsum() / vol.cumsum()
        by_day[sym] = day_dict
        vwap_by_day[sym] = vw_dict

    return stats, by_day, vwap_by_day


def classify_regime(n_open_15, med_vol20):
    if len(n_open_15) < 3 or pd.isna(med_vol20) or med_vol20 <= 0:
        return "NORMAL", 1.0
    rets = n_open_15["Close"].pct_change().dropna()
    cur_vol = rets.std() * np.sqrt(75 * 252) if len(rets) > 1 else med_vol20
    vr = float(cur_vol / med_vol20)
    net_move = abs(n_open_15["Close"].iloc[-1] - n_open_15["Open"].iloc[0])
    cum_range = (n_open_15["High"] - n_open_15["Low"]).sum()
    et = float(net_move / cum_range) if cum_range > 0 else 0.0

    if vr > 1.85 and et < 0.30:
        return "CHOP_SHOCK", 0.0
    if vr <= 0.85 and et < 0.35:
        return "CALM", 0.75
    return "ACTIVE", 1.0


# ---------------------------------------------------------------------------
# STANDALONE SLEEVE A (15m SIP-ORB) ENGINE
# ---------------------------------------------------------------------------
def run_sip_orb(
    stats,
    by_day,
    vwap_by_day,
    initial_capital=500000.0,
    rvol_min=2.0,
    atr_stop_mult=0.50,
    max_slots=2,
    risk_per_trade=0.0075,
    max_gross_lev=1.5,
    slippage_bps=6.0,
    stress_mult=1.0,
):
    if "NIFTY50" not in by_day:
        raise RuntimeError("NIFTY50 benchmark data missing.")

    trading_days = sorted(by_day["NIFTY50"].keys())
    if len(trading_days) < 25:
        raise RuntimeError(f"Insufficient trading days: {len(trading_days)}")

    equity = initial_capital
    peak_equity = initial_capital
    trades = []
    daily_records = []

    for day in trading_days[21:]:
        n_day = by_day["NIFTY50"].get(day)
        if n_day is None or len(n_day) < 30:
            continue

        dd = (peak_equity - equity) / peak_equity
        if dd >= 0.15:
            daily_records.append({"Date": day, "Equity": equity, "TotalPnL": 0.0, "Regime": "HALT_DD"})
            continue
        dd_mult = 0.50 if dd >= 0.10 else (0.75 if dd >= 0.05 else 1.0)

        ewma_vol = stats["NIFTY50"].loc[day, "EWMAVol"] if day in stats["NIFTY50"].index else 0.14
        ewma_vol = 0.14 if pd.isna(ewma_vol) or ewma_vol <= 0.04 else float(ewma_vol)
        w_book = min(1.5, 0.14 / ewma_vol)

        med_vol20 = stats["NIFTY50"].loc[day, "MedIntradayVol20"] if day in stats["NIFTY50"].index else np.nan
        n_open_15 = n_day[n_day.index.strftime("%H:%M") <= "09:30"]
        regime, cap_mult = classify_regime(n_open_15, med_vol20)

        if regime == "CHOP_SHOCK":
            daily_records.append({"Date": day, "Equity": equity, "TotalPnL": 0.0, "Regime": regime})
            continue

        nifty_open = n_day["Open"].iloc[0]
        n_close_15 = n_open_15["Close"].iloc[-1]

        candidates = []
        for sym in UNIVERSE:
            s_day = by_day.get(sym, {}).get(day)
            if s_day is None or len(s_day) < 25 or day not in stats[sym].index:
                continue
            d_row = stats[sym].loc[day]
            atr14, natr14, avg_v15 = d_row["ATR14"], d_row["NATR14"], d_row["AvgVol15m_14"]
            if pd.isna(atr14) or pd.isna(avg_v15) or avg_v15 <= 0:
                continue
            if not (0.018 <= natr14 <= 0.070):
                continue

            or_bars = s_day[s_day.index.strftime("%H:%M").isin(["09:15", "09:20", "09:25"])]
            if len(or_bars) < 3:
                continue
            or_open = or_bars["Open"].iloc[0]
            or_close = or_bars["Close"].iloc[-1]
            or_high = or_bars["High"].max()
            or_low = or_bars["Low"].min()
            or_vol = or_bars["Volume"].sum()
            if or_close < 100.0:
                continue

            rvol = or_vol / avg_v15
            rng = or_high - or_low
            if rng <= 0 or abs(or_close - or_open) < 0.25 * rng:
                continue
            if rvol >= rvol_min:
                side = 1 if or_close > or_open else -1
                if (side == 1 and n_close_15 < nifty_open * 0.998) or (side == -1 and n_close_15 > nifty_open * 1.002):
                    continue
                candidates.append((rvol, sym, side, or_high, or_low, atr14))

        candidates.sort(key=lambda x: x[0], reverse=True)
        selected = []
        sec_counts = {}
        for item in candidates:
            sec = TICKER_TO_SECTOR[item[1]]
            if sec_counts.get(sec, 0) < 1 and len(selected) < max_slots:
                selected.append(item)
                sec_counts[sec] = sec_counts.get(sec, 0) + 1

        book_cap = equity * cap_mult * max_gross_lev
        per_trade_risk = equity * risk_per_trade * w_book * dd_mult
        day_pnl = 0.0
        daily_kill = -0.02 * equity

        for rvol, sym, side, or_high, or_low, atr14 in selected:
            if day_pnl <= daily_kill:
                break
            s_day = by_day[sym][day]
            vwap_s = vwap_by_day[sym][day]
            trigger = or_high * 1.0002 if side == 1 else or_low * 0.9998
            stop_dist = max(atr_stop_mult * atr14, 0.0075 * trigger)

            entry_window = s_day[(s_day.index.strftime("%H:%M") >= "09:30") & (s_day.index.strftime("%H:%M") <= "11:00")]
            entry_time = None
            entry_px = trigger
            for ts, row in entry_window.iterrows():
                if (side == 1 and row["High"] >= trigger) or (side == -1 and row["Low"] <= trigger):
                    entry_time = ts
                    entry_px = max(trigger, row["Open"]) if side == 1 else min(trigger, row["Open"])
                    break
            if entry_time is None:
                continue

            max_notional = book_cap / max(1, len(selected))
            qty = int(min(per_trade_risk / stop_dist, max_notional / entry_px))
            if qty < 1:
                continue

            stop_px = entry_px - side * stop_dist
            be_trigger = entry_px + side * (1.0 * stop_dist)
            trail_trigger = entry_px + side * (1.5 * stop_dist)
            be_armed = False
            trail_armed = False
            exit_px_final = entry_px
            exit_time = entry_time
            exit_reason = "EOD"

            after_bars = s_day[(s_day.index > entry_time) & (s_day.index.strftime("%H:%M") <= "15:10")]
            for ts, row in after_bars.iterrows():
                vw = vwap_s.loc[ts]
                hit_stop = (side == 1 and row["Low"] <= stop_px) or (side == -1 and row["High"] >= stop_px)
                if hit_stop:
                    exit_px_final = stop_px
                    exit_time = ts
                    exit_reason = "BE_STOP" if be_armed else "STOP"
                    break

                if not be_armed:
                    if (side == 1 and row["High"] >= be_trigger) or (side == -1 and row["Low"] <= be_trigger):
                        stop_px = entry_px + side * (0.002 * entry_px)
                        be_armed = True

                if not trail_armed:
                    if (side == 1 and row["High"] >= trail_trigger) or (side == -1 and row["Low"] <= trail_trigger):
                        trail_armed = True
                else:
                    if (side == 1 and row["Close"] < vw) or (side == -1 and row["Close"] > vw):
                        exit_px_final = row["Close"]
                        exit_time = ts
                        exit_reason = "VWAP_TRAIL"
                        break
            else:
                if not after_bars.empty:
                    exit_px_final = after_bars["Close"].iloc[-1]
                    exit_time = after_bars.index[-1]

            gross_pnl = side * (exit_px_final - entry_px) * qty
            cost = calc_nse_intraday_cost(entry_px, exit_px_final, qty, side, slippage_bps, stress_mult)
            net_pnl = gross_pnl - cost
            day_pnl += net_pnl
            trades.append(
                {
                    "Date": day.date(),
                    "Year": day.year,
                    "Symbol": sym,
                    "Side": "LONG" if side == 1 else "SHORT",
                    "RVOL": round(rvol, 2),
                    "Qty": qty,
                    "EntryTime": entry_time.strftime("%H:%M"),
                    "ExitTime": exit_time.strftime("%H:%M"),
                    "EntryPx": round(entry_px, 2),
                    "ExitPx": round(exit_px_final, 2),
                    "GrossPnL": round(gross_pnl, 2),
                    "Cost": round(cost, 2),
                    "NetPnL": round(net_pnl, 2),
                    "Reason": exit_reason,
                }
            )

        equity += day_pnl
        peak_equity = max(peak_equity, equity)
        daily_records.append({"Date": day, "Year": day.year, "Equity": equity, "TotalPnL": day_pnl, "Regime": regime})

    return pd.DataFrame(daily_records), pd.DataFrame(trades)


# ---------------------------------------------------------------------------
# METRICS & AUDIT REPORTING
# ---------------------------------------------------------------------------
def compute_metrics(daily_df, trades_df, initial_capital):
    rets = daily_df["TotalPnL"].fillna(0.0) / initial_capital
    gross = trades_df["GrossPnL"].sum() if not trades_df.empty else 0.0
    cost = trades_df["Cost"].sum() if not trades_df.empty else 0.0
    net = trades_df["NetPnL"].sum() if not trades_df.empty else 0.0
    cost_pct = (cost / gross * 100.0) if gross > 0 else 999.9

    if rets.empty or rets.std() == 0:
        return {
            "GrossPnL": round(gross, 1),
            "Cost": round(cost, 1),
            "NetPnL": round(net, 1),
            "Cost/Gr%": round(cost_pct, 1),
            "CAGR%": 0.0,
            "Sharpe": 0.0,
            "MaxDD%": 0.0,
            "Trades": len(trades_df),
            "WR%": 0.0,
            "PF": 0.0,
        }

    eq = initial_capital * (1.0 + rets).cumprod()
    total_ret = eq.iloc[-1] / initial_capital - 1.0
    years = max(len(rets) / 252.0, 1 / 252.0)
    cagr = ((1.0 + total_ret) ** (1.0 / years) - 1.0) * 100.0 if total_ret > -1 else -100.0
    sharpe = (rets.mean() / rets.std()) * np.sqrt(252)
    dd = ((eq / eq.cummax()) - 1.0).min() * 100.0
    wins = trades_df[trades_df["NetPnL"] > 0]["NetPnL"] if not trades_df.empty else pd.Series(dtype=float)
    losses = trades_df[trades_df["NetPnL"] <= 0]["NetPnL"] if not trades_df.empty else pd.Series(dtype=float)
    wr = (len(wins) / len(trades_df) * 100.0) if not trades_df.empty else 0.0
    pf = (wins.sum() / abs(losses.sum())) if len(losses) > 0 and losses.sum() != 0 else 99.9
    return {
        "GrossPnL": round(gross, 1),
        "Cost": round(cost, 1),
        "NetPnL": round(net, 1),
        "Cost/Gr%": round(cost_pct, 1),
        "CAGR%": round(cagr, 2),
        "Sharpe": round(sharpe, 2),
        "MaxDD%": round(dd, 2),
        "Trades": len(trades_df),
        "WR%": round(wr, 1),
        "PF": round(pf, 2),
    }


def block_bootstrap_p5_sharpe(daily_df, initial_capital, block_size=5, n_iter=1000):
    arr = (daily_df["TotalPnL"].fillna(0.0) / initial_capital).values
    n = len(arr)
    if n < block_size * 3:
        return np.nan
    rng = np.random.default_rng(42)
    sharpes = []
    n_blocks = int(np.ceil(n / block_size))
    for _ in range(n_iter):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        sample = np.concatenate([arr[s : s + block_size] for s in starts])[:n]
        std = sample.std()
        sharpes.append((sample.mean() / std) * np.sqrt(252) if std > 0 else 0.0)
    return round(float(np.percentile(sharpes, 5)), 2)


def main():
    parser = argparse.ArgumentParser(description="Standalone Multi-Year Audit for Sleeve A (15m SIP-ORB)")
    parser.add_argument("--source", choices=["smartapi", "yfinance"], default="smartapi")
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--capital", type=float, default=500000.0)
    parser.add_argument("--slippage-bps", type=float, default=6.0)
    args = parser.parse_args()

    data = load_market_data(args.source, args.days)
    stats, by_day, vwap_by_day = prepare_context(data)

    # 1. Baseline (VORTEX-2 Top-4 / RVOL 1.6) vs Concentrated (Top-2 / RVOL 2.0)
    d_base, t_base = run_sip_orb(
        stats, by_day, vwap_by_day, args.capital,
        rvol_min=1.6, atr_stop_mult=0.50, max_slots=4, risk_per_trade=0.0040,
        slippage_bps=args.slippage_bps, stress_mult=1.0
    )
    d_conc, t_conc = run_sip_orb(
        stats, by_day, vwap_by_day, args.capital,
        rvol_min=2.0, atr_stop_mult=0.50, max_slots=2, risk_per_trade=0.0075,
        slippage_bps=args.slippage_bps, stress_mult=1.0
    )
    d_s125, t_s125 = run_sip_orb(
        stats, by_day, vwap_by_day, args.capital,
        rvol_min=2.0, atr_stop_mult=0.50, max_slots=2, risk_per_trade=0.0075,
        slippage_bps=args.slippage_bps, stress_mult=1.25
    )
    d_s150, t_s150 = run_sip_orb(
        stats, by_day, vwap_by_day, args.capital,
        rvol_min=2.0, atr_stop_mult=0.50, max_slots=2, risk_per_trade=0.0075,
        slippage_bps=args.slippage_bps, stress_mult=1.50
    )

    # Walk-Forward 60/40 on Concentrated
    split_idx = int(len(d_conc) * 0.60)
    is_d = d_conc.iloc[:split_idx]
    oos_d = d_conc.iloc[split_idx:]
    oos_start = oos_d["Date"].iloc[0].date()
    is_t = t_conc[t_conc["Date"] < oos_start] if not t_conc.empty else t_conc
    oos_t = t_conc[t_conc["Date"] >= oos_start] if not t_conc.empty else t_conc

    rows = []
    for label, d_sub, t_sub in [
        ("VORTEX-2 Base (Top4/RV1.6)", d_base, t_base),
        ("CONCENTRATED (Top2/RV2.0)", d_conc, t_conc),
        ("  -> Walk-Forward IS (60%)", is_d, is_t),
        ("  -> Walk-Forward OOS(40%)", oos_d, oos_t),
        ("  -> Stress 1.25x Cost", d_s125, t_s125),
        ("  -> Stress 1.50x Cost", d_s150, t_s150),
    ]:
        m = compute_metrics(d_sub, t_sub, args.capital)
        m["Config"] = label
        rows.append(m)

    cols = ["Config", "GrossPnL", "Cost", "NetPnL", "Cost/Gr%", "CAGR%", "Sharpe", "MaxDD%", "Trades", "WR%", "PF"]
    summary_df = pd.DataFrame(rows)[cols]

    # 2. Year-by-Year Breakdown (Concentrated)
    yr_rows = []
    for yr, grp in d_conc.groupby("Year"):
        yt = t_conc[t_conc["Year"] == yr] if not t_conc.empty else t_conc
        m = compute_metrics(grp, yt, args.capital)
        m["Year"] = int(yr)
        yr_rows.append(m)
    yr_df = pd.DataFrame(yr_rows)[["Year", "GrossPnL", "Cost", "NetPnL", "CAGR%", "Sharpe", "MaxDD%", "Trades", "WR%", "PF"]]

    # 3. 3x3 Parameter Stability Plateau Grid (Top-2)
    grid_rows = []
    pos_cells = 0
    for rv in [1.6, 2.0, 2.4]:
        for atr_m in [0.40, 0.50, 0.60]:
            dg, tg = run_sip_orb(
                stats, by_day, vwap_by_day, args.capital,
                rvol_min=rv, atr_stop_mult=atr_m, max_slots=2, risk_per_trade=0.0075,
                slippage_bps=args.slippage_bps, stress_mult=1.0
            )
            mg = compute_metrics(dg, tg, args.capital)
            if mg["NetPnL"] > 0:
                pos_cells += 1
            grid_rows.append(
                {
                    "RVOL": rv,
                    "ATR_Stop": atr_m,
                    "NetPnL": mg["NetPnL"],
                    "CAGR%": mg["CAGR%"],
                    "Sharpe": mg["Sharpe"],
                    "MaxDD%": mg["MaxDD%"],
                    "Trades": mg["Trades"],
                    "PF": mg["PF"],
                }
            )
    grid_df = pd.DataFrame(grid_rows)

    # 4. Kill-Gate Scorecard
    m_oos = compute_metrics(oos_d, oos_t, args.capital)
    m_s150 = compute_metrics(d_s150, t_s150, args.capital)
    p5_oos = block_bootstrap_p5_sharpe(oos_d, args.capital)
    plateau_pct = round(pos_cells / 9.0 * 100.0, 1)

    gates = [
        f"1. OOS Sharpe >= 0.80           : {m_oos['Sharpe']} -> {'PASS' if m_oos['Sharpe'] >= 0.80 else 'FAIL'}",
        f"2. 1.5x Stress Sharpe >= 0.50   : {m_s150['Sharpe']} -> {'PASS' if m_s150['Sharpe'] >= 0.50 else 'FAIL'}",
        f"3. Stability Grid >= 70% Pos    : {pos_cells}/9 ({plateau_pct}%) -> {'PASS' if plateau_pct >= 70 else 'FAIL'}",
        f"4. Bootstrap 5th-Pct OOS > 0.0  : {p5_oos} -> {'PASS' if (not pd.isna(p5_oos) and p5_oos > 0.0) else 'FAIL'}",
    ]

    report_lines = [
        "=" * 96,
        f"SLEEVE A (15m SIP-ORB) MULTI-YEAR AUDIT | Source: {args.source} | Capital: INR {args.capital:,.0f}",
        f"Period: {d_conc['Date'].iloc[0].date()} to {d_conc['Date'].iloc[-1].date()} ({len(d_conc)} trading days)",
        "=" * 96,
        summary_df.to_string(index=False),
        "\n--- Year-by-Year Breakdown (Concentrated Top-2 / RVOL 2.0) ---",
        yr_df.to_string(index=False),
        "\n--- 3x3 Parameter Stability Plateau (Top-2, 1.0x Cost) ---",
        grid_df.to_string(index=False),
        "\n--- INSTITUTIONAL KILL-GATE SCORECARD ---",
        *gates,
        "=" * 96,
    ]
    report_text = "\n".join(report_lines)
    print("\n" + report_text)

    os.makedirs("results", exist_ok=True)
    d_conc.to_csv("results/sip_orb_daily.csv", index=False)
    t_conc.to_csv("results/sip_orb_trades.csv", index=False)
    with open("results/sip_orb_audit_summary.txt", "w") as f:
        f.write(report_text + "\n")
    print("[SAVED] Artifacts written to results/sip_orb_*")


if __name__ == "__main__":
    main()
