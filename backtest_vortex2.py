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

# High-beta liquid leaders for Sleeve B (Noise-Area Trend Rider)
SLEEVE_B_LEADERS = ["ADANIENT", "TATAMOTORS", "SBIN", "BAJFINANCE", "TATASTEEL", "HAL"]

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
    stats = {"NOISE_BANDS": {}, "BARS_15M": {}}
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

        # First 15-minute cumulative volume (09:15, 09:20, 09:25 bars) for Sleeve A RVOL
        first_15m = df[df.index.strftime("%H:%M").isin(["09:15", "09:20", "09:25"])]
        vol_15m = first_15m["Volume"].groupby(first_15m.index.normalize()).sum()
        daily["AvgVol15m_14"] = vol_15m.rolling(14).mean().shift(1)

        # Intraday session volatility (for Regime Router Vr)
        bar_rets = df["Close"].pct_change()
        intraday_vol = bar_rets.groupby(bar_rets.index.normalize()).std() * np.sqrt(75 * 252)
        daily["MedIntradayVol20"] = intraday_vol.rolling(20).median().shift(1)

        stats[sym] = daily

        # Precompute 15m bars and 14-day Noise Area displacement bands for Sleeve B leaders
        if sym in SLEEVE_B_LEADERS:
            df15 = (
                df.resample("15min", origin="start_day", offset="15min")
                .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
                .dropna()
            )
            df15["Date"] = df15.index.normalize()
            df15["TimeStr"] = df15.index.strftime("%H:%M")
            day_open = df15.groupby("Date")["Open"].transform("first")
            df15["AbsDisp"] = (df15["Close"] / day_open - 1.0).abs()
            pivot_disp = df15.pivot_table(index="Date", columns="TimeStr", values="AbsDisp")
            stats["NOISE_BANDS"][sym] = pivot_disp.rolling(14, min_periods=10).mean().shift(1)
            stats["BARS_15M"][sym] = {d: grp for d, grp in df15.groupby("Date")}

    return stats


def compute_session_vwap(day_df):
    tp = (day_df["High"] + day_df["Low"] + day_df["Close"]) / 3.0
    vol = day_df["Volume"].replace(0, np.nan).fillna(1.0)
    return (tp * vol).cumsum() / vol.cumsum()


# ---------------------------------------------------------------------------
# REGIME ROUTER
# ---------------------------------------------------------------------------
def classify_regime(nifty_day_so_far, med_vol20):
    if len(nifty_day_so_far) < 3 or pd.isna(med_vol20) or med_vol20 <= 0:
        return "NORMAL", {"A": 0.55, "B": 0.45, "cap": 1.0, "vr": 1.0, "et": 0.4}
    rets = nifty_day_so_far["Close"].pct_change().dropna()
    cur_vol = rets.std() * np.sqrt(75 * 252) if len(rets) > 1 else med_vol20
    vr = float(cur_vol / med_vol20)
    net_move = abs(nifty_day_so_far["Close"].iloc[-1] - nifty_day_so_far["Open"].iloc[0])
    cum_range = (nifty_day_so_far["High"] - nifty_day_so_far["Low"]).sum()
    et = float(net_move / cum_range) if cum_range > 0 else 0.0

    if vr > 1.85 and et < 0.30:
        return "CHOP_SHOCK", {"A": 0.0, "B": 0.0, "cap": 0.0, "vr": vr, "et": et}
    if vr > 1.30 and et >= 0.42:
        return "HIGH_VOL_TREND", {"A": 0.45, "B": 0.55, "cap": 0.85, "vr": vr, "et": et}
    if vr <= 0.85 and et < 0.35:
        return "CALM", {"A": 0.50, "B": 0.25, "cap": 0.75, "vr": vr, "et": et}
    return "NORMAL", {"A": 0.55, "B": 0.45, "cap": 1.0, "vr": vr, "et": et}


# ---------------------------------------------------------------------------
# CORE VORTEX-2 SIMULATION ENGINE
# ---------------------------------------------------------------------------
def run_vortex2_backtest(data, stats, initial_capital=500000.0, slippage_bps=6.0, stress_mult=1.0):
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

    by_day = {
        sym: {d: grp for d, grp in df.groupby(df.index.normalize())}
        for sym, df in data.items()
    }

    for day in trading_days[21:]:
        n_day = by_day["NIFTY50"].get(day)
        if n_day is None or len(n_day) < 30:
            continue

        # Multi-day drawdown throttle
        dd = (peak_equity - equity) / peak_equity
        if dd >= 0.15:
            daily_records.append(
                {"Date": day, "Equity": equity, "PnL_A": 0.0, "PnL_B": 0.0, "TotalPnL": 0.0, "Regime": "HALT_DD"}
            )
            continue
        dd_risk_mult = 0.50 if dd >= 0.10 else (0.75 if dd >= 0.05 else 1.0)
        rvol_min = 2.00 if dd >= 0.10 else 1.60

        # Volatility targeting book multiplier (target 14% ann vol)
        ewma_vol = stats["NIFTY50"].loc[day, "EWMAVol"] if day in stats["NIFTY50"].index else 0.14
        ewma_vol = 0.14 if pd.isna(ewma_vol) or ewma_vol <= 0.04 else float(ewma_vol)
        w_book = min(1.5, 0.14 / ewma_vol)

        med_vol20 = stats["NIFTY50"].loc[day, "MedIntradayVol20"] if day in stats["NIFTY50"].index else np.nan
        n_open_15 = n_day[n_day.index.strftime("%H:%M") <= "09:30"]
        regime, alloc = classify_regime(n_open_15, med_vol20)

        if regime == "CHOP_SHOCK":
            daily_records.append(
                {"Date": day, "Equity": equity, "PnL_A": 0.0, "PnL_B": 0.0, "TotalPnL": 0.0, "Regime": regime}
            )
            continue

        day_pnl = {"A": 0.0, "B": 0.0}
        daily_kill_limit = -0.015 * equity
        killed = False
        nifty_open = n_day["Open"].iloc[0]

        # -------------------------------------------------------------------
        # SLEEVE A: Wide-Payoff 15m Stocks-in-Play ORB (09:30 - 15:10)
        # -------------------------------------------------------------------
        sip_candidates = []
        for sym in UNIVERSE:
            s_day = by_day.get(sym, {}).get(day)
            if s_day is None or len(s_day) < 25 or day not in stats[sym].index:
                continue
            d_row = stats[sym].loc[day]
            atr14, natr14, avg_v15 = d_row["ATR14"], d_row["NATR14"], d_row["AvgVol15m_14"]
            if pd.isna(atr14) or pd.isna(avg_v15) or avg_v15 <= 0:
                continue
            # Require high enough daily range (>=1.8% NATR) to clear NSE cash friction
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
                # Require directional alignment with NIFTY50 opening 15m move
                n_close_15 = n_open_15["Close"].iloc[-1]
                if (side == 1 and n_close_15 < nifty_open * 0.998) or (side == -1 and n_close_15 > nifty_open * 1.002):
                    continue
                sip_candidates.append((rvol, sym, side, or_high, or_low, atr14))

        sip_candidates.sort(key=lambda x: x[0], reverse=True)
        selected_a = []
        sec_counts = {}
        for item in sip_candidates:
            sec = TICKER_TO_SECTOR[item[1]]
            if sec_counts.get(sec, 0) < 2 and len(selected_a) < 4:
                selected_a.append(item)
                sec_counts[sec] = sec_counts.get(sec, 0) + 1

        sleeve_a_cap = equity * alloc["A"] * alloc["cap"] * 1.5  # up to 1.5x intraday MIS margin
        per_trade_risk_a = equity * 0.0040 * w_book * dd_risk_mult

        for rvol, sym, side, or_high, or_low, atr14 in selected_a:
            if killed or sleeve_a_cap <= 0:
                break
            s_day = by_day[sym][day]
            vwap_s = compute_session_vwap(s_day)
            trigger = or_high * 1.0002 if side == 1 else or_low * 0.9998
            # Wider stop (0.50 * ATR14) to prevent intraday noise stop-outs
            stop_dist = max(0.50 * atr14, 0.0075 * trigger)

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

            max_notional = sleeve_a_cap / max(1, len(selected_a))
            qty = int(min(per_trade_risk_a / stop_dist, max_notional / entry_px))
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
                # Check stop first (conservative)
                hit_stop = (side == 1 and row["Low"] <= stop_px) or (side == -1 and row["High"] >= stop_px)
                if hit_stop:
                    exit_px_final = stop_px
                    exit_time = ts
                    exit_reason = "BE_STOP" if be_armed else "STOP"
                    break

                # Arm breakeven at +1.0R
                if not be_armed:
                    if (side == 1 and row["High"] >= be_trigger) or (side == -1 and row["Low"] <= be_trigger):
                        stop_px = entry_px + side * (0.002 * entry_px)  # breakeven + friction buffer
                        be_armed = True

                # Arm VWAP trail only after +1.5R to let trend-day runners breathe
                if not trail_armed:
                    if (side == 1 and row["High"] >= trail_trigger) or (side == -1 and row["Low"] <= trail_trigger):
                        trail_armed = True
                else:
                    vwap_break = (side == 1 and row["Close"] < vw) or (side == -1 and row["Close"] > vw)
                    if vwap_break:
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
            day_pnl["A"] += net_pnl
            trades.append(
                {
                    "Date": day.date(),
                    "Sleeve": "A_SIP_ORB15",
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
        # SLEEVE B: Fixed-Stop Noise-Area Trend Rider on High-Beta Leaders
        # -------------------------------------------------------------------
        if not killed and alloc["B"] > 0:
            sleeve_b_cap = equity * alloc["B"] * alloc["cap"] * 1.5
            per_trade_risk_b = equity * 0.0035 * w_book * dd_risk_mult
            active_b_symbols = [s for s in SLEEVE_B_LEADERS if s in stats["NOISE_BANDS"] and day in stats["BARS_15M"].get(s, {})]
            max_notional_b = sleeve_b_cap / max(1, min(3, len(active_b_symbols)))
            b_trades_today = 0

            for sym in active_b_symbols:
                if killed or b_trades_today >= 3:
                    break
                df15 = stats["BARS_15M"][sym][day]
                noise_df = stats["NOISE_BANDS"][sym]
                if len(df15) < 8 or day not in noise_df.index or day not in stats[sym].index:
                    continue
                d_row = stats[sym].loc[day]
                prev_c, atr14 = d_row["PrevClose"], d_row["ATR14"]
                if pd.isna(prev_c) or pd.isna(atr14) or atr14 <= 0:
                    continue

                day_o = df15["Open"].iloc[0]
                upper_anchor = max(day_o, prev_c)
                lower_anchor = min(day_o, prev_c)
                vwap15 = compute_session_vwap(df15)

                pos = 0
                entry_px = 0.0
                entry_time = None
                locked_stop = 0.0
                stop_dist = 0.60 * atr14
                trail_armed = False

                for ts, row in df15.iterrows():
                    t_str = ts.strftime("%H:%M")
                    if t_str < "09:45" or t_str > "15:10":
                        continue
                    sig = noise_df.loc[day, t_str] if t_str in noise_df.columns else np.nan
                    if pd.isna(sig):
                        continue

                    up_band = upper_anchor * (1.0 + sig)
                    lo_band = lower_anchor * (1.0 - sig)
                    vw = vwap15.loc[ts]

                    if pos == 0 and t_str <= "13:30":
                        # Check live NIFTY50 alignment and regime
                        n_so_far = n_day[n_day.index <= ts]
                        if n_so_far.empty:
                            continue
                        n_cur = n_so_far["Close"].iloc[-1]
                        cur_reg, _ = classify_regime(n_so_far, med_vol20)

                        if row["Close"] > up_band and row["Close"] > vw and n_cur > nifty_open:
                            pos = 1
                            entry_px = row["Close"]
                            entry_time = ts
                            locked_stop = entry_px - stop_dist
                        elif cur_reg == "HIGH_VOL_TREND" and row["Close"] < lo_band and row["Close"] < vw and n_cur < nifty_open:
                            pos = -1
                            entry_px = row["Close"]
                            entry_time = ts
                            locked_stop = entry_px + stop_dist
                    elif pos != 0:
                        exit_cond = False
                        exit_px = row["Close"]
                        reason = "VWAP_TRAIL"

                        # 1. Fixed / trailed hard stop check
                        if (pos == 1 and row["Low"] <= locked_stop) or (pos == -1 and row["High"] >= locked_stop):
                            exit_cond = True
                            exit_px = locked_stop
                            reason = "TRAIL_STOP" if trail_armed else "HARD_STOP"
                        else:
                            # 2. Arm VWAP trailing stop only after +0.75R profit
                            if not trail_armed:
                                if pos * (row["Close"] - entry_px) >= 0.75 * stop_dist:
                                    trail_armed = True
                                    locked_stop = max(locked_stop, entry_px) if pos == 1 else min(locked_stop, entry_px)
                            else:
                                if (pos == 1 and row["Close"] < vw) or (pos == -1 and row["Close"] > vw):
                                    exit_cond = True
                                    exit_px = row["Close"]
                                    reason = "VWAP_TRAIL"

                        if not exit_cond and t_str >= "15:00":
                            exit_cond = True
                            exit_px = row["Close"]
                            reason = "EOD"

                        if exit_cond:
                            qty = max(1, int(min(per_trade_risk_b / stop_dist, max_notional_b / entry_px)))
                            gross_pnl = pos * (exit_px - entry_px) * qty
                            cost = calc_nse_intraday_cost(entry_px, exit_px, qty, pos, slippage_bps, stress_mult)
                            net_pnl = gross_pnl - cost
                            day_pnl["B"] += net_pnl
                            b_trades_today += 1
                            trades.append(
                                {
                                    "Date": day.date(),
                                    "Sleeve": "B_NOISE_LEADER",
                                    "Symbol": sym,
                                    "Side": "LONG" if pos == 1 else "SHORT",
                                    "Qty": qty,
                                    "EntryTime": entry_time.strftime("%H:%M"),
                                    "ExitTime": t_str,
                                    "EntryPx": round(entry_px, 2),
                                    "ExitPx": round(exit_px, 2),
                                    "GrossPnL": round(gross_pnl, 2),
                                    "Cost": round(cost, 2),
                                    "NetPnL": round(net_pnl, 2),
                                    "Reason": reason,
                                    "Regime": regime,
                                }
                            )
                            pos = 0
                            if sum(day_pnl.values()) <= daily_kill_limit:
                                killed = True
                            break  # Max 1 entry per stock per day

        total_day = day_pnl["A"] + day_pnl["B"]
        equity += total_day
        peak_equity = max(peak_equity, equity)
        daily_records.append(
            {
                "Date": day,
                "Equity": equity,
                "PnL_A": day_pnl["A"],
                "PnL_B": day_pnl["B"],
                "TotalPnL": total_day,
                "Regime": regime,
            }
        )

    return pd.DataFrame(daily_records), pd.DataFrame(trades)


# ---------------------------------------------------------------------------
# INSTITUTIONAL VALIDATION & REPORTING
# ---------------------------------------------------------------------------
def compute_metrics(ret_series, trades_df, initial_capital):
    ret_series = ret_series.fillna(0.0)
    gross = trades_df["GrossPnL"].sum() if not trades_df.empty else 0.0
    cost = trades_df["Cost"].sum() if not trades_df.empty else 0.0
    net = trades_df["NetPnL"].sum() if not trades_df.empty else 0.0

    if ret_series.empty or ret_series.std() == 0:
        return {
            "GrossPnL": round(gross, 2),
            "Cost": round(cost, 2),
            "NetPnL": round(net, 2),
            "CAGR%": 0.0,
            "Sharpe": 0.0,
            "MaxDD%": 0.0,
            "Trades": len(trades_df),
            "WinRate%": 0.0,
            "PF": 0.0,
        }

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
        "GrossPnL": round(gross, 2),
        "Cost": round(cost, 2),
        "NetPnL": round(net, 2),
        "CAGR%": round(cagr, 2),
        "Sharpe": round(sharpe, 2),
        "MaxDD%": round(dd, 2),
        "Trades": len(trades_df),
        "WinRate%": round(win_rate, 1),
        "PF": round(pf, 2) if np.isfinite(pf) else 99.9,
    }


def block_bootstrap_p5_sharpe(ret_series, block_size=5, n_iter=1000):
    arr = ret_series.fillna(0.0).values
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
    parser = argparse.ArgumentParser(description="VORTEX-2 Friction-Hardened NSE Day Trading Backtester")
    parser.add_argument("--source", choices=["smartapi", "yfinance"], default="smartapi")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--capital", type=float, default=500000.0)
    parser.add_argument("--slippage-bps", type=float, default=6.0)
    args = parser.parse_args()

    data = load_market_data(args.source, args.days)
    stats = prepare_daily_stats(data)

    print("\n[RUN] Executing VORTEX-2 Baseline (1.0x NSE Friction)...")
    daily_df, trades_df = run_vortex2_backtest(
        data, stats, initial_capital=args.capital, slippage_bps=args.slippage_bps, stress_mult=1.0
    )

    print("[RUN] Executing VORTEX-2 Stress Test (1.5x NSE Friction)...")
    daily_stress, trades_stress = run_vortex2_backtest(
        data, stats, initial_capital=args.capital, slippage_bps=args.slippage_bps, stress_mult=1.5
    )

    if daily_df.empty:
        print("[ERROR] No simulated trading days produced.")
        return

    daily_df["Ret_Total"] = daily_df["TotalPnL"].fillna(0.0) / args.capital
    daily_df["Ret_A"] = daily_df["PnL_A"].fillna(0.0) / args.capital
    daily_df["Ret_B"] = daily_df["PnL_B"].fillna(0.0) / args.capital
    daily_stress["Ret_Total"] = daily_stress["TotalPnL"].fillna(0.0) / args.capital

    split_idx = int(len(daily_df) * 0.60)
    is_df = daily_df.iloc[:split_idx]
    oos_df = daily_df.iloc[split_idx:]
    oos_start = oos_df["Date"].iloc[0].date() if not oos_df.empty else None

    is_trades = trades_df[trades_df["Date"] < oos_start] if (not trades_df.empty and oos_start) else pd.DataFrame()
    oos_trades = trades_df[trades_df["Date"] >= oos_start] if (not trades_df.empty and oos_start) else pd.DataFrame()

    rows = []
    for label, col, sl_name in [
        ("Sleeve A (15m SIP-ORB)", "Ret_A", "A_SIP_ORB15"),
        ("Sleeve B (Noise Leader)", "Ret_B", "B_NOISE_LEADER"),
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

    cols = ["Engine", "GrossPnL", "Cost", "NetPnL", "CAGR%", "Sharpe", "MaxDD%", "Trades", "WinRate%", "PF"]
    summary_df = pd.DataFrame(rows)[cols]
    corr_val = round(float(daily_df["Ret_A"].corr(daily_df["Ret_B"])), 3)
    p5_sharpe = block_bootstrap_p5_sharpe(oos_df["Ret_Total"])
    regime_counts = daily_df["Regime"].value_counts().to_dict()

    report_lines = [
        "=" * 92,
        f"VORTEX-2 BACKTEST REPORT | Source: {args.source} | Capital: INR {args.capital:,.0f} | Slippage: {args.slippage_bps} bps",
        f"Period: {daily_df['Date'].iloc[0].date()} to {daily_df['Date'].iloc[-1].date()} ({len(daily_df)} trading days)",
        "=" * 92,
        summary_df.to_string(index=False),
        f"\n--- Sleeve A vs Sleeve B Daily Return Correlation: {corr_val} ---",
        f"--- Bootstrap 5th-Percentile OOS Sharpe (1,000 paths): {p5_sharpe} ---",
        f"--- Regime Distribution: {regime_counts} ---",
        "=" * 92,
    ]
    report_text = "\n".join(report_lines)
    print("\n" + report_text)

    os.makedirs("results", exist_ok=True)
    daily_df.to_csv("results/vortex2_daily_equity.csv", index=False)
    trades_df.to_csv("results/vortex2_trades.csv", index=False)
    with open("results/vortex2_summary.txt", "w") as f:
        f.write(report_text + "\n")
    print("[SAVED] Artifacts written to results/vortex2_*.csv and results/vortex2_summary.txt")


if __name__ == "__main__":
    main()
