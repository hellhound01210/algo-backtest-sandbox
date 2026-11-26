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
# UNIVERSE: 20 Liquid NSE Cash Equities in 4 Tight Sector Clusters
# ---------------------------------------------------------------------------
SECTORS = {
    "PVT_BANK": ["HDFCBANK", "ICICIBANK", "AXISBANK", "KOTAKBANK", "INDUSINDBK"],
    "PSU_BANK": ["SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK"],
    "IT": ["TCS", "INFY", "HCLTECH", "TECHM", "WIPRO"],
    "AUTO_METAL": ["TATAMOTORS", "M&M", "MARUTI", "TATASTEEL", "HINDALCO"],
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

    api_key = os.getenv("ANGEL_HIST_API_KEY") or os.getenv("ANGEL_API_KEY")
    client_code = os.getenv("ANGEL_CLIENT_CODE") or os.getenv("ANGEL_CLIENT_ID")
    pin = os.getenv("ANGEL_PIN") or os.getenv("ANGEL_PASSWORD")
    totp_secret = os.getenv("ANGEL_TOTP_SECRET")

    missing = [
        k
        for k, v in [
            ("ANGEL_HIST_API_KEY", api_key),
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


def fetch_smartapi_5m(obj, symbol, token, days, chunk_days=60):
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
                time.sleep(1.4 + random.uniform(0.1, 0.4))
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
                    wait = 2.5 * (attempt + 1) + random.uniform(0.5, 1.5)
                    time.sleep(wait)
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
    stt = 0.00025 * sell_val  # 0.025% sell-side only
    exchange = 0.0000307 * turnover
    sebi = 0.000001 * turnover
    stamp = 0.00003 * buy_val  # 0.003% buy-side only
    gst = 0.18 * (brokerage + exchange + sebi)
    slippage = (slippage_bps / 10000.0) * turnover
    return (brokerage + stt + exchange + sebi + stamp + gst + slippage) * stress_mult


# ---------------------------------------------------------------------------
# PRE-COMPUTATION OF ROLLING FEATURES (STRICTLY SHIFTED - ZERO LOOKAHEAD)
# ---------------------------------------------------------------------------
def prepare_daily_stats(data):
    stats = {}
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
        daily["PrevClose"] = prev_close
        daily["DailyRet"] = daily["Close"].pct_change()
        daily["EWMAVol"] = daily["DailyRet"].ewm(span=14).std().shift(1) * np.sqrt(252)

        # First 5m volume average (14-day shifted) for Sleeve A RVOL
        first_5m = df[df.index.strftime("%H:%M") == "09:15"]["Volume"].copy()
        first_5m.index = first_5m.index.normalize()
        daily["AvgVol5m_14"] = first_5m.rolling(14).mean().shift(1)

        # Intraday session volatility (for Regime Router Vr)
        bar_rets = df["Close"].pct_change()
        intraday_vol = bar_rets.groupby(bar_rets.index.normalize()).std() * np.sqrt(75 * 252)
        daily["MedIntradayVol20"] = intraday_vol.rolling(20).median().shift(1)

        # 15m Noise Area bands (for NIFTY50 Sleeve B)
        if sym == "NIFTY50":
            df15 = (
                df.resample("15min", origin="start_day", offset="15min")
                .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
                .dropna()
            )
            df15["Date"] = df15.index.normalize()
            df15["TimeStr"] = df15.index.strftime("%H:%M")
            day_open = df15.groupby("Date")["Open"].transform("first")
            df15["AbsDisp"] = (df15["Close"] / day_open - 1.0).abs()
            # 14-day rolling mean abs displacement per timestamp, shifted 1 day
            pivot_disp = df15.pivot_table(index="Date", columns="TimeStr", values="AbsDisp")
            noise_sigma = pivot_disp.rolling(14, min_periods=10).mean().shift(1)
            stats["NIFTY50_NOISE"] = noise_sigma
            stats["NIFTY50_15M"] = df15

        stats[sym] = daily

    # Precompute 20-day intraday sector-residual volatility for Sleeve C
    close_panel = {}
    for sym in UNIVERSE:
        if sym in data:
            df = data[sym]
            day_open = df.groupby(df.index.normalize())["Open"].transform("first")
            close_panel[sym] = df["Close"] / day_open - 1.0
    if close_panel:
        ret_df = pd.DataFrame(close_panel)
        res_vol = {}
        for sec, members in SECTORS.items():
            avail = [m for m in members if m in ret_df.columns]
            if len(avail) < 2:
                continue
            sec_mean = ret_df[avail].mean(axis=1)
            for m in avail:
                resid = ret_df[m] - sec_mean
                daily_std = resid.groupby(resid.index.normalize()).std()
                res_vol[m] = daily_std.rolling(20, min_periods=10).median().shift(1)
        stats["RESID_VOL"] = pd.DataFrame(res_vol)

    return stats


def compute_session_vwap(day_df):
    tp = (day_df["High"] + day_df["Low"] + day_df["Close"]) / 3.0
    vol = day_df["Volume"].replace(0, np.nan).fillna(1.0)
    cum_pv = (tp * vol).cumsum()
    cum_v = vol.cumsum()
    vwap = cum_pv / cum_v
    var = (((tp - vwap) ** 2) * vol).cumsum() / cum_v
    std = np.sqrt(var.clip(lower=1e-12))
    return vwap, std


# ---------------------------------------------------------------------------
# REGIME ROUTER
# ---------------------------------------------------------------------------
def classify_regime(nifty_day_so_far, med_vol20):
    if len(nifty_day_so_far) < 3 or pd.isna(med_vol20) or med_vol20 <= 0:
        return "NORMAL", {"A": 0.40, "B": 0.25, "C": 0.35, "cap": 1.0, "vr": 1.0, "et": 0.4}
    rets = nifty_day_so_far["Close"].pct_change().dropna()
    cur_vol = rets.std() * np.sqrt(75 * 252) if len(rets) > 1 else med_vol20
    vr = float(cur_vol / med_vol20)
    net_move = abs(nifty_day_so_far["Close"].iloc[-1] - nifty_day_so_far["Open"].iloc[0])
    cum_range = (nifty_day_so_far["High"] - nifty_day_so_far["Low"]).sum()
    et = float(net_move / cum_range) if cum_range > 0 else 0.0

    if vr > 1.80 and et < 0.35:
        return "CHOP_SHOCK", {"A": 0.0, "B": 0.0, "C": 0.0, "cap": 0.0, "vr": vr, "et": et}
    if vr > 1.35 and et >= 0.45:
        return "HIGH_VOL_TREND", {"A": 0.35, "B": 0.50, "C": 0.15, "cap": 0.75, "vr": vr, "et": et}
    if vr <= 0.85 and et < 0.35:
        return "CALM", {"A": 0.25, "B": 0.10, "C": 0.65, "cap": 1.0, "vr": vr, "et": et}
    return "NORMAL", {"A": 0.40, "B": 0.25, "C": 0.35, "cap": 1.0, "vr": vr, "et": et}


# ---------------------------------------------------------------------------
# CORE VORTEX-3 SIMULATION ENGINE
# ---------------------------------------------------------------------------
def run_vortex3_backtest(data, stats, initial_capital=500000.0, slippage_bps=6.0, stress_mult=1.0):
    if "NIFTY50" not in data:
        raise RuntimeError("NIFTY50 benchmark data missing.")

    nifty_df = data["NIFTY50"]
    trading_days = sorted(nifty_df.index.normalize().unique())
    if len(trading_days) < 25:
        raise RuntimeError(f"Not enough trading days ({len(trading_days)}) for 14-20d warmup.")

    equity = initial_capital
    peak_equity = initial_capital
    trades = []
    daily_records = []

    # Pre-group intraday bars by date for speed
    by_day = {
        sym: {d: grp for d, grp in df.groupby(df.index.normalize())}
        for sym, df in data.items()
    }
    nifty15_by_day = {
        d: grp for d, grp in stats["NIFTY50_15M"].groupby("Date")
    }
    noise_sigma_df = stats["NIFTY50_NOISE"]
    resid_vol_df = stats.get("RESID_VOL", pd.DataFrame())

    for day in trading_days[21:]:
        n_day = by_day["NIFTY50"].get(day)
        if n_day is None or len(n_day) < 30:
            continue

        # Multi-day drawdown throttle
        dd = (peak_equity - equity) / peak_equity
        if dd >= 0.15:
            daily_records.append(
                {"Date": day, "Equity": equity, "PnL_A": 0.0, "PnL_B": 0.0, "PnL_C": 0.0, "Regime": "HALT_DD"}
            )
            continue
        dd_risk_mult = 0.50 if dd >= 0.10 else (0.75 if dd >= 0.05 else 1.0)
        rvol_min = 2.25 if dd >= 0.10 else 1.75
        z_min = 2.25 if dd >= 0.10 else 2.00

        # Volatility targeting book multiplier (target 12% ann vol)
        ewma_vol = stats["NIFTY50"].loc[day, "EWMAVol"] if day in stats["NIFTY50"].index else 0.14
        ewma_vol = 0.14 if pd.isna(ewma_vol) or ewma_vol <= 0.04 else float(ewma_vol)
        w_book = min(1.5, 0.12 / ewma_vol)

        med_vol20 = stats["NIFTY50"].loc[day, "MedIntradayVol20"] if day in stats["NIFTY50"].index else np.nan
        n_open_15 = n_day[n_day.index.strftime("%H:%M") <= "09:30"]
        regime, alloc = classify_regime(n_open_15, med_vol20)

        day_pnl = {"A": 0.0, "B": 0.0, "C": 0.0}
        daily_kill_limit = -0.015 * equity
        killed = False

        if regime == "CHOP_SHOCK":
            daily_records.append(
                {"Date": day, "Equity": equity, "PnL_A": 0.0, "PnL_B": 0.0, "PnL_C": 0.0, "Regime": regime}
            )
            continue

        # -------------------------------------------------------------------
        # SLEEVE A: Catalyst "Stocks-in-Play" 5m ORB (09:20 - 15:10)
        # -------------------------------------------------------------------
        sip_candidates = []
        catalyst_excluded = set()
        for sym in UNIVERSE:
            s_day = by_day.get(sym, {}).get(day)
            if s_day is None or len(s_day) < 20 or day not in stats[sym].index:
                continue
            d_row = stats[sym].loc[day]
            atr14, natr14, avg_v5 = d_row["ATR14"], d_row["NATR14"], d_row["AvgVol5m_14"]
            if pd.isna(atr14) or pd.isna(avg_v5) or avg_v5 <= 0:
                continue
            bar0 = s_day[s_day.index.strftime("%H:%M") == "09:15"]
            if bar0.empty:
                continue
            b0 = bar0.iloc[0]
            rvol = b0["Volume"] / avg_v5
            if rvol >= 1.50:
                catalyst_excluded.add(sym)
            if not (0.012 <= natr14 <= 0.060) or b0["Close"] < 100.0:
                continue
            rng = b0["High"] - b0["Low"]
            if rng <= 0 or abs(b0["Close"] - b0["Open"]) < 0.15 * rng:
                continue
            if rvol >= rvol_min:
                side = 1 if b0["Close"] > b0["Open"] else -1
                sip_candidates.append((rvol, sym, side, b0, atr14))

        sip_candidates.sort(key=lambda x: x[0], reverse=True)
        selected_a = []
        sec_counts = {}
        for item in sip_candidates:
            sec = TICKER_TO_SECTOR[item[1]]
            if sec_counts.get(sec, 0) < 2 and len(selected_a) < 6:
                selected_a.append(item)
                sec_counts[sec] = sec_counts.get(sec, 0) + 1

        sleeve_a_cap = equity * alloc["A"] * alloc["cap"]
        per_trade_risk_a = equity * 0.0035 * w_book * dd_risk_mult

        for rvol, sym, side, b0, atr14 in selected_a:
            if killed or sleeve_a_cap <= 0:
                break
            s_day = by_day[sym][day]
            vwap_s, _ = compute_session_vwap(s_day)
            trigger = b0["High"] * 1.0002 if side == 1 else b0["Low"] * 0.9998
            stop_dist = min(0.20 * atr14, max(b0["High"] - b0["Low"], 0.002 * trigger))
            if stop_dist <= 0:
                continue
            # Pre-trade friction hurdle: 1.5R target must exceed 3.5x est friction (~0.70%)
            if (1.5 * stop_dist) / trigger < 0.0070:
                continue

            entry_window = s_day[(s_day.index.strftime("%H:%M") >= "09:20") & (s_day.index.strftime("%H:%M") <= "10:00")]
            entry_time = None
            entry_px = trigger
            for ts, row in entry_window.iterrows():
                if (side == 1 and row["High"] >= trigger) or (side == -1 and row["Low"] <= trigger):
                    entry_time = ts
                    entry_px = max(trigger, row["Open"]) if side == 1 else min(trigger, row["Open"])
                    break
            if entry_time is None:
                continue

            max_notional = sleeve_a_cap / max(1, len(selected_a))
            qty = int(min(per_trade_risk_a / stop_dist, max_notional / entry_px))
            if qty < 2:
                continue

            stop_px = entry_px - side * stop_dist
            target_15r = entry_px + side * (1.5 * stop_dist)
            half_qty = qty // 2
            rem_qty = qty - half_qty
            partial_done = False
            gross_pnl = 0.0
            exit_px_final = entry_px
            exit_time = entry_time
            exit_reason = "EOD"

            after_bars = s_day[(s_day.index > entry_time) & (s_day.index.strftime("%H:%M") <= "15:10")]
            for ts, row in after_bars.iterrows():
                vw = vwap_s.loc[ts]
                # Check stop first (conservative)
                hit_stop = (side == 1 and row["Low"] <= stop_px) or (side == -1 and row["High"] >= stop_px)
                if hit_stop:
                    rem = rem_qty if partial_done else qty
                    gross_pnl += side * (stop_px - entry_px) * rem
                    exit_px_final = stop_px
                    exit_time = ts
                    exit_reason = "BE_STOP" if partial_done else "STOP"
                    rem_qty = 0
                    break

                # Check +1.5R partial
                if not partial_done:
                    hit_t1 = (side == 1 and row["High"] >= target_15r) or (side == -1 and row["Low"] <= target_15r)
                    if hit_t1:
                        gross_pnl += side * (target_15r - entry_px) * half_qty
                        stop_px = entry_px  # Move runner to breakeven
                        partial_done = True
                else:
                    # Trail runner with session VWAP
                    vwap_break = (side == 1 and row["Close"] < vw) or (side == -1 and row["Close"] > vw)
                    if vwap_break:
                        gross_pnl += side * (row["Close"] - entry_px) * rem_qty
                        exit_px_final = row["Close"]
                        exit_time = ts
                        exit_reason = "VWAP_TRAIL"
                        rem_qty = 0
                        break

            if rem_qty > 0 and not after_bars.empty:
                eod_px = after_bars["Close"].iloc[-1]
                rem = rem_qty if partial_done else qty
                gross_pnl += side * (eod_px - entry_px) * rem
                exit_px_final = eod_px
                exit_time = after_bars.index[-1]

            cost = calc_nse_intraday_cost(entry_px, exit_px_final, qty, side, slippage_bps, stress_mult)
            net_pnl = gross_pnl - cost
            day_pnl["A"] += net_pnl
            trades.append(
                {
                    "Date": day.date(),
                    "Sleeve": "A_SIP_ORB",
                    "Symbol": sym,
                    "Side": "LONG" if side == 1 else "SHORT",
                    "Qty": qty,
                    "EntryTime": entry_time.strftime("%H:%M"),
                    "ExitTime": exit_time.strftime("%H:%M"),
                    "EntryPx": round(entry_px, 2),
                    "ExitPx": round(exit_px_final, 2),
                    "GrossPnL": round(gross_pnl, 2),
                    "Cost": round(cost, 2),
                    "NetPnL": round(net_pnl, 2),
                    "Reason": exit_reason,
                    "Regime": regime,
                }
            )
            if sum(day_pnl.values()) <= daily_kill_limit:
                killed = True

        # -------------------------------------------------------------------
        # SLEEVE B: Dynamic "Noise Area" Intraday Momentum on NIFTY50 Proxy
        # -------------------------------------------------------------------
        n15 = nifty15_by_day.get(day)
        if (
            not killed
            and n15 is not None
            and len(n15) >= 8
            and day in noise_sigma_df.index
            and day in stats["NIFTY50"].index
            and alloc["B"] > 0
        ):
            prev_c = stats["NIFTY50"].loc[day, "PrevClose"]
            day_o = n15["Open"].iloc[0]
            if not pd.isna(prev_c):
                upper_anchor = max(day_o, prev_c)
                lower_anchor = min(day_o, prev_c)
                vwap15, _ = compute_session_vwap(n15)
                sleeve_b_cap = equity * alloc["B"] * alloc["cap"] * w_book * dd_risk_mult

                pos = 0
                entry_px = 0.0
                entry_time = None
                entries_today = 0

                for ts, row in n15.iterrows():
                    t_str = ts.strftime("%H:%M")
                    if t_str < "09:30" or t_str > "15:10":
                        continue
                    sig = noise_sigma_df.loc[day, t_str] if t_str in noise_sigma_df.columns else np.nan
                    if pd.isna(sig):
                        continue

                    up_band = upper_anchor * (1.0 + sig)
                    lo_band = lower_anchor * (1.0 - sig)
                    vw = vwap15.loc[ts]

                    # Update live regime for short gating
                    cur_reg, cur_alloc = classify_regime(n_day[n_day.index <= ts], med_vol20)
                    allow_short = cur_reg == "HIGH_VOL_TREND"

                    if pos == 0 and entries_today < 2 and t_str <= "14:30":
                        if row["Close"] > up_band:
                            pos = 1
                            entry_px = row["Close"]
                            entry_time = ts
                            entries_today += 1
                        elif allow_short and row["Close"] < lo_band:
                            pos = -1
                            entry_px = row["Close"]
                            entry_time = ts
                            entries_today += 1
                    elif pos != 0:
                        exit_cond = False
                        reason = "BAND_TRAIL"
                        if pos == 1 and row["Close"] < max(up_band, vw):
                            exit_cond = True
                        elif pos == -1 and row["Close"] > min(lo_band, vw):
                            exit_cond = True
                        if t_str >= "15:00":
                            exit_cond = True
                            reason = "EOD"

                        if exit_cond:
                            qty = max(1, int(sleeve_b_cap / entry_px))
                            gross_pnl = pos * (row["Close"] - entry_px) * qty
                            cost = calc_nse_intraday_cost(
                                entry_px, row["Close"], qty, pos, slippage_bps, stress_mult
                            )
                            net_pnl = gross_pnl - cost
                            day_pnl["B"] += net_pnl
                            trades.append(
                                {
                                    "Date": day.date(),
                                    "Sleeve": "B_NOISE_MOM",
                                    "Symbol": "NIFTY50_PROXY",
                                    "Side": "LONG" if pos == 1 else "SHORT",
                                    "Qty": qty,
                                    "EntryTime": entry_time.strftime("%H:%M"),
                                    "ExitTime": t_str,
                                    "EntryPx": round(entry_px, 2),
                                    "ExitPx": round(row["Close"], 2),
                                    "GrossPnL": round(gross_pnl, 2),
                                    "Cost": round(cost, 2),
                                    "NetPnL": round(net_pnl, 2),
                                    "Reason": reason,
                                    "Regime": cur_reg,
                                }
                            )
                            pos = 0
                            if sum(day_pnl.values()) <= daily_kill_limit:
                                killed = True
                                break

        # -------------------------------------------------------------------
        # SLEEVE C: Sector-Neutral Intraday Residual StatArb (10:30 - 14:45)
        # -------------------------------------------------------------------
        if not killed and alloc["C"] > 0 and day in resid_vol_df.index:
            sleeve_c_cap = equity * alloc["C"] * alloc["cap"] * w_book * dd_risk_mult
            # Build 5m open-to-bar return matrix for eligible non-catalyst stocks
            eligible = [s for s in UNIVERSE if s not in catalyst_excluded and day in by_day.get(s, {})]
            vwap_map = {}
            ret_map = {}
            for sym in eligible:
                sdf = by_day[sym][day]
                if len(sdf) < 40:
                    continue
                vw, vstd = compute_session_vwap(sdf)
                vwap_map[sym] = (sdf, vw, vstd)
                ret_map[sym] = sdf["Close"] / sdf["Open"].iloc[0] - 1.0

            active_pairs = 0
            for sec, members in SECTORS.items():
                if killed or active_pairs >= 2:
                    break
                avail = [m for m in members if m in ret_map and not pd.isna(resid_vol_df.loc[day].get(m, np.nan))]
                if len(avail) < 3:
                    continue
                sec_df = pd.DataFrame({m: ret_map[m] for m in avail}).dropna()
                if sec_df.empty:
                    continue
                sec_mean = sec_df.mean(axis=1)
                z_df = pd.DataFrame(
                    {m: (sec_df[m] - sec_mean) / max(resid_vol_df.loc[day, m], 1e-4) for m in avail}
                )

                # Scan every 15m from 10:30 to 13:15 for a clean pair entry
                scan_times = [t for t in z_df.index if "10:30" <= t.strftime("%H:%M") <= "13:15" and t.minute % 15 == 0]
                entered_sec = False
                for ts in scan_times:
                    if entered_sec or killed:
                        break
                    z_row = z_df.loc[ts]
                    long_sym = z_row.idxmin()
                    short_sym = z_row.idxmax()
                    if z_row[long_sym] <= -z_min and z_row[short_sym] >= z_min:
                        # Confirm 5m VWAP stretch on both legs
                        l_df, l_vw, l_std = vwap_map[long_sym]
                        s_df, s_vw, s_std = vwap_map[short_sym]
                        if ts not in l_df.index or ts not in s_df.index:
                            continue
                        l_stretch = (l_df.loc[ts, "Close"] - l_vw.loc[ts]) <= -1.5 * l_std.loc[ts]
                        s_stretch = (s_df.loc[ts, "Close"] - s_vw.loc[ts]) >= 1.5 * s_std.loc[ts]
                        if not (l_stretch and s_stretch):
                            continue

                        # Enter dollar-neutral pair on next 5m bar open (no lookahead)
                        future_idx = z_df.index[z_df.index > ts]
                        if len(future_idx) < 2:
                            continue
                        ent_ts = future_idx[0]
                        if ent_ts not in l_df.index or ent_ts not in s_df.index:
                            continue

                        l_ent = l_df.loc[ent_ts, "Open"]
                        s_ent = s_df.loc[ent_ts, "Open"]
                        leg_notional = (sleeve_c_cap / 2.0) * 0.5  # 50% per leg of 1 pair slot
                        l_qty = max(1, int(leg_notional / l_ent))
                        s_qty = max(1, int(leg_notional / s_ent))

                        # Manage pair exit up to 90m or 14:45
                        max_hold_ts = ent_ts + timedelta(minutes=90)
                        exit_ts = ent_ts
                        reason = "TIME_STOP"
                        for fts in future_idx[1:]:
                            if fts.strftime("%H:%M") >= "14:45" or fts >= max_hold_ts:
                                exit_ts = fts
                                break
                            zl = z_df.loc[fts, long_sym]
                            zs = z_df.loc[fts, short_sym]
                            if abs(zl - zs) <= 0.5:
                                exit_ts = fts
                                reason = "MEAN_REVERT"
                                break
                            if abs(zl) >= 3.5 or abs(zs) >= 3.5:
                                exit_ts = fts
                                reason = "Z_STOP"
                                break

                        l_ex = l_df.loc[exit_ts, "Close"]
                        s_ex = s_df.loc[exit_ts, "Close"]
                        gross_l = (l_ex - l_ent) * l_qty
                        gross_s = (s_ent - s_ex) * s_qty
                        cost_l = calc_nse_intraday_cost(l_ent, l_ex, l_qty, 1, slippage_bps * 0.6, stress_mult)
                        cost_s = calc_nse_intraday_cost(s_ent, s_ex, s_qty, -1, slippage_bps * 0.6, stress_mult)
                        net_pair = (gross_l + gross_s) - (cost_l + cost_s)

                        day_pnl["C"] += net_pair
                        active_pairs += 1
                        entered_sec = True
                        trades.append(
                            {
                                "Date": day.date(),
                                "Sleeve": "C_STATARB",
                                "Symbol": f"{long_sym}/{short_sym}",
                                "Side": "PAIR_LS",
                                "Qty": l_qty + s_qty,
                                "EntryTime": ent_ts.strftime("%H:%M"),
                                "ExitTime": exit_ts.strftime("%H:%M"),
                                "EntryPx": round(l_ent, 2),
                                "ExitPx": round(l_ex, 2),
                                "GrossPnL": round(gross_l + gross_s, 2),
                                "Cost": round(cost_l + cost_s, 2),
                                "NetPnL": round(net_pair, 2),
                                "Reason": reason,
                                "Regime": regime,
                            }
                        )
                        if sum(day_pnl.values()) <= daily_kill_limit:
                            killed = True

        # End-of-day equity update
        total_day = day_pnl["A"] + day_pnl["B"] + day_pnl["C"]
        equity += total_day
        peak_equity = max(peak_equity, equity)
        daily_records.append(
            {
                "Date": day,
                "Equity": equity,
                "PnL_A": day_pnl["A"],
                "PnL_B": day_pnl["B"],
                "PnL_C": day_pnl["C"],
                "TotalPnL": total_day,
                "Regime": regime,
            }
        )

    return pd.DataFrame(daily_records), pd.DataFrame(trades)


# ---------------------------------------------------------------------------
# INSTITUTIONAL VALIDATION & REPORTING
# ---------------------------------------------------------------------------
def compute_metrics(ret_series, trades_df, initial_capital):
    if ret_series.empty or ret_series.std() == 0:
        return {"NetPnL": 0.0, "CAGR%": 0.0, "Sharpe": 0.0, "MaxDD%": 0.0, "Trades": len(trades_df), "WinRate%": 0.0, "PF": 0.0}
    eq = initial_capital * (1.0 + ret_series).cumprod()
    total_ret = eq.iloc[-1] / initial_capital - 1.0
    years = max(len(ret_series) / 252.0, 1 / 252.0)
    cagr = ((1.0 + total_ret) ** (1.0 / years) - 1.0) * 100.0 if total_ret > -1 else -100.0
    sharpe = (ret_series.mean() / ret_series.std()) * np.sqrt(252)
    dd = ((eq / eq.cummax()) - 1.0).min() * 100.0
    wins = trades_df[trades_df["NetPnL"] > 0]["NetPnL"] if not trades_df.empty else pd.Series(dtype=float)
    losses = trades_df[trades_df["NetPnL"] <= 0]["NetPnL"] if not trades_df.empty else pd.Series(dtype=float)
    win_rate = (len(wins) / len(trades_df) * 100.0) if not trades_df.empty else 0.0
    pf = (wins.sum() / abs(losses.sum())) if len(losses) > 0 and losses.sum() != 0 else np.inf
    return {
        "NetPnL": round(eq.iloc[-1] - initial_capital, 2),
        "CAGR%": round(cagr, 2),
        "Sharpe": round(sharpe, 2),
        "MaxDD%": round(dd, 2),
        "Trades": len(trades_df),
        "WinRate%": round(win_rate, 1),
        "PF": round(pf, 2) if np.isfinite(pf) else 99.9,
    }


def block_bootstrap_p5_sharpe(ret_series, block_size=5, n_iter=1000):
    arr = ret_series.values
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
    parser = argparse.ArgumentParser(description="VORTEX-3 Multi-Sleeve NSE Day Trading Backtester")
    parser.add_argument("--source", choices=["smartapi", "yfinance"], default="smartapi")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--capital", type=float, default=500000.0)
    parser.add_argument("--slippage-bps", type=float, default=6.0)
    args = parser.parse_args()

    data = load_market_data(args.source, args.days)
    stats = prepare_daily_stats(data)

    print("\n[RUN] Executing VORTEX-3 Baseline (1.0x NSE Friction)...")
    daily_df, trades_df = run_vortex3_backtest(
        data, stats, initial_capital=args.capital, slippage_bps=args.slippage_bps, stress_mult=1.0
    )

    print("[RUN] Executing VORTEX-3 Stress Test (1.5x NSE Friction)...")
    daily_stress, trades_stress = run_vortex3_backtest(
        data, stats, initial_capital=args.capital, slippage_bps=args.slippage_bps, stress_mult=1.5
    )

    if daily_df.empty:
        print("[ERROR] No simulated trading days produced.")
        return

    daily_df["Ret_Total"] = daily_df["TotalPnL"] / args.capital
    daily_df["Ret_A"] = daily_df["PnL_A"] / args.capital
    daily_df["Ret_B"] = daily_df["PnL_B"] / args.capital
    daily_df["Ret_C"] = daily_df["PnL_C"] / args.capital
    daily_stress["Ret_Total"] = daily_stress["TotalPnL"] / args.capital

    split_idx = int(len(daily_df) * 0.60)
    is_df = daily_df.iloc[:split_idx]
    oos_df = daily_df.iloc[split_idx:]
    oos_start = oos_df["Date"].iloc[0].date() if not oos_df.empty else None

    is_trades = trades_df[trades_df["Date"] < oos_start] if (not trades_df.empty and oos_start) else pd.DataFrame()
    oos_trades = trades_df[trades_df["Date"] >= oos_start] if (not trades_df.empty and oos_start) else pd.DataFrame()

    rows = []
    for label, col, sl_name in [
        ("Sleeve A (SIP-ORB)", "Ret_A", "A_SIP_ORB"),
        ("Sleeve B (Noise-Area)", "Ret_B", "B_NOISE_MOM"),
        ("Sleeve C (StatArb)", "Ret_C", "C_STATARB"),
        ("COMBINED (1.0x Cost)", "Ret_Total", None),
    ]:
        t_sub = trades_df if sl_name is None else (trades_df[trades_df["Sleeve"] == sl_name] if not trades_df.empty else trades_df)
        m = compute_metrics(daily_df[col], t_sub, args.capital)
        m["Engine"] = label
        rows.append(m)

    m_is = compute_metrics(is_df["Ret_Total"], is_trades, args.capital)
    m_is["Engine"] = "Walk-Forward IS (60%)"
    rows.append(m_is)

    m_oos = compute_metrics(oos_df["Ret_Total"], oos_trades, args.capital)
    m_oos["Engine"] = "Walk-Forward OOS (40%)"
    rows.append(m_oos)

    m_st = compute_metrics(daily_stress["Ret_Total"], trades_stress, args.capital)
    m_st["Engine"] = "STRESS TEST (1.5x Cost)"
    rows.append(m_st)

    summary_df = pd.DataFrame(rows)[["Engine", "NetPnL", "CAGR%", "Sharpe", "MaxDD%", "Trades", "WinRate%", "PF"]]
    corr_df = daily_df[["Ret_A", "Ret_B", "Ret_C"]].corr().round(3)
    p5_sharpe = block_bootstrap_p5_sharpe(oos_df["Ret_Total"])
    regime_counts = daily_df["Regime"].value_counts().to_dict()

    report_lines = [
        "=" * 78,
        f"VORTEX-3 BACKTEST REPORT | Source: {args.source} | Capital: INR {args.capital:,.0f} | Slippage: {args.slippage_bps} bps",
        f"Period: {daily_df['Date'].iloc[0].date()} to {daily_df['Date'].iloc[-1].date()} ({len(daily_df)} trading days)",
        "=" * 78,
        summary_df.to_string(index=False),
        "\n--- Cross-Sleeve Daily Return Correlation ---",
        corr_df.to_string(),
        f"\n--- Bootstrap 5th-Percentile OOS Sharpe (1,000 paths): {p5_sharpe} ---",
        f"--- Regime Distribution: {regime_counts} ---",
        "=" * 78,
    ]
    report_text = "\n".join(report_lines)
    print("\n" + report_text)

    os.makedirs("results", exist_ok=True)
    daily_df.to_csv("results/vortex3_daily_equity.csv", index=False)
    trades_df.to_csv("results/vortex3_trades.csv", index=False)
    with open("results/vortex3_summary.txt", "w") as f:
        f.write(report_text + "\n")
    print("[SAVED] Artifacts written to results/vortex3_*.csv and results/vortex3_summary.txt")


if __name__ == "__main__":
    main()
