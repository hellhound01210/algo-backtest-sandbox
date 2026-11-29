import argparse
import os
import time
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION (AUDIT-CLEAN ORVWB v6 — ALL 12 + 7 AUDIT FIXES VERIFIED)
# ==============================================================================
INIT_CAPITAL = 50000.0
MAX_RISK_PCT = 0.02          # Cap 1R per trade at 2.0% of account equity (₹1,000 on ₹50k)
MIN_STOP_PCT = 0.002         # Ignore micro-stops < 0.2%
MAX_STOP_PCT = 0.025         # Reject overly wide stops > 2.5%

MIN_PRICE = 100.0
MIN_ADR_PCT = 2.5            # Layer 1: Pre-market move capacity (ADR(20)% >= 2.5%)
MIN_OR_RVOL = 1.5            # Layer 2: 09:15 15m TOD-RVOL >= 1.5x
MAX_FUEL_USED = 0.80         # Layer 2: Total range consumed from PrevClose <= 0.80 * Daily_ATR(14)
MAX_SPLIT_GAP = 0.25         # Corporate-action / unadjusted split guard (>25% overnight jump)

WATCHLIST_TOP_K = 5          # Layer 3: Top-5 direction-aligned stocks per side
SIGNAL_BAR_TIMES = ("09:30", "09:45", "10:00")  # Confirming by 10:15 IST -> filled at Next-Bar Open
EOD_EXIT_BAR_TIME = "14:45"  # 14:45 15m bar closes at 15:00 IST (ahead of Angel One 3:05-3:10 PM CAS cutoff)

BAR_TOD_VOL_MULT = 1.15      # Same-HH:MM 20-day TOD bar volume >= 1.15x
MIN_BODY_RATIO = 0.45        # Breakout candle body >= 45% of bar range
CLOSE_LOC_THRESH = 0.35      # Close in top 35% (LONG) or bottom 35% (SHORT)

# 55 High-Beta Liquid NSE F&O Cash Equities (non-T2T/ESM, MIS-eligible)
NSE_FO_MIS_UNIVERSE = [
    "ADANIENT", "ADANIPORTS", "ANGELONE", "ASTRAL", "AUBANK",
    "AXISBANK", "BAJFINANCE", "BANKBARODA", "BEL", "BHARATFORG",
    "BHEL", "BSE", "CANBK", "CDSL", "CGPOWER",
    "CHOLAFIN", "COFORGE", "CUMMINSIND", "DIXON", "DLF",
    "FEDERALBNK", "GMRAIRPORT", "GODREJPROP", "HAL", "HAVELLS",
    "HINDALCO", "HINDPETRO", "ICICIBANK", "IDFCFIRSTB", "IEX",
    "INDHOTEL", "INDIGO", "INDUSTOWER", "IRCTC", "JINDALSTEL",
    "LAURUSLABS", "LUPIN", "MANAPPURAM", "MCX", "MOTHERSON",
    "NATIONALUM", "NMDC", "OBEROIRLTY", "PERSISTENT", "PFC",
    "PNB", "POLICYBZR", "POLYCAB", "RECLTD", "SBIN",
    "TATAPOWER", "TATASTEEL", "TMPV", "TRENT", "VEDL",
]


# ==============================================================================
# 2. EXACT 2026 ANGEL ONE INTRADAY (MIS) CHARGES (UNIFIED LONG & SHORT BILLING)
# ==============================================================================
def calc_angel_mis_charges(side: str, entry_val_exec: float, exit_legs: list) -> float:
    """
    Exact 2026 Angel One Equity Intraday (MIS) charge model:
    - Brokerage: lower of ₹20 or 0.1% (min ₹5) per executed order (entry + each exit leg)
    - STT: 0.025% on sell turnover only, rounded to nearest rupee
    - NSE Cash Txn (incl. IPFT): 0.00307% per side (effective Mar 1, 2026)
    - SEBI Fee: 0.0001% (₹10/Cr) per side
    - Stamp Duty: 0.003% on buy turnover only, rounded to nearest rupee
    - GST: 18% on (Brokerage + NSE Txn + SEBI)
    """
    exit_total = sum(v for v in exit_legs if v > 0)
    turnover = entry_val_exec + exit_total
    if turnover <= 0:
        return 0.0

    b_entry = max(5.0, min(20.0, entry_val_exec * 0.001))
    b_exits = sum(max(5.0, min(20.0, ev * 0.001)) for ev in exit_legs if ev > 0)
    brokerage = b_entry + b_exits

    if side == "LONG":
        buy_val, sell_val = entry_val_exec, exit_total
    else:
        sell_val, buy_val = entry_val_exec, exit_total

    stt = float(round(sell_val * 0.00025))
    txn = turnover * 0.0000307
    sebi = turnover * 0.000001
    stamp = float(round(buy_val * 0.00003))
    gst = 0.18 * (brokerage + txn + sebi)
    return float(brokerage + stt + txn + sebi + stamp + gst)


# ==============================================================================
# 3. LIVE DATA LOADERS (ANGEL ONE SMARTAPI 2-YR 15m OR YFINANCE 60-DAY 15m)
# ==============================================================================
def fetch_angel_scrip_tokens(symbols: list) -> dict:
    url = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    master = resp.json()
    wanted = {f"{s}-EQ": s for s in symbols}
    wanted["NIFTYBEES-EQ"] = "NIFTYBEES"  # Full 2-yr SmartAPI Nifty proxy fallback
    tokens = {}
    for row in master:
        if row.get("exch_seg") == "NSE":
            tsym = row.get("symbol", "")
            if tsym in wanted:
                tokens[wanted[tsym]] = str(row["token"])
    return tokens


def download_single_yf_15m(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="60d", interval="15m", auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
    if df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[(df["Open"] > 0) & (df["Close"] > 0) & (df["High"] >= df["Low"])]
    return df.between_time("09:15", "15:15")


def download_15m_angel(symbols: list, days_back: int = 730) -> tuple:
    import pyotp
    from SmartApi import SmartConnect

    api_key = os.environ.get("ANGEL_API_KEY", "").strip()
    client_id = os.environ.get("ANGEL_CLIENT_ID", "").strip()
    password = os.environ.get("ANGEL_PASSWORD", "").strip()
    totp_secret = os.environ.get("ANGEL_TOTP_SECRET", "").strip()
    if not all([api_key, client_id, password, totp_secret]):
        raise RuntimeError(
            "Missing Angel One secrets (ANGEL_API_KEY, ANGEL_CLIENT_ID, ANGEL_PASSWORD, ANGEL_TOTP_SECRET). "
            "Use --source yfinance for a 60-day credential-free smoke test."
        )

    smart = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret).now()
    session = smart.generateSession(client_id, password, totp)
    if not session or not session.get("status"):
        raise RuntimeError(f"Angel One login failed: {session}")

    tokens = fetch_angel_scrip_tokens(symbols)
    niftybees_tok = tokens.pop("NIFTYBEES", None)
    missing = [s for s in symbols if s not in tokens]
    print(f"SmartAPI logged in. Mapped {len(tokens)}/{len(symbols)} NSE-EQ tokens.")
    if missing:
        print(f"  [Unmapped symbols]: {', '.join(missing)}")

    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=days_back)
    dropped_chunks = 0

    def pull_token_15m(token: str, label: str) -> pd.DataFrame:
        nonlocal dropped_chunks
        chunks = []
        cur_start = start_dt
        # SmartAPI FIFTEEN_MINUTE allows up to 200 days/request -> 180d halves calls & throttle risk
        while cur_start < end_dt:
            cur_end = min(cur_start + timedelta(days=180), end_dt)
            params = {
                "exchange": "NSE",
                "symboltoken": token,
                "interval": "FIFTEEN_MINUTE",
                "fromdate": cur_start.strftime("%Y-%m-%d 09:15"),
                "todate": cur_end.strftime("%Y-%m-%d 15:30"),
            }
            chunk_ok = False
            for attempt in range(4):
                try:
                    res = smart.getCandleData(params)
                    if res and res.get("status"):
                        if res.get("data"):
                            chunks.extend(res["data"])
                        chunk_ok = True
                        break
                    # Soft rate-limit (AB1004 / status=False): back off and retry instead of silent drop
                    time.sleep(1.0 * (attempt + 1))
                except Exception:
                    time.sleep(1.0 * (attempt + 1))
            if not chunk_ok:
                dropped_chunks += 1
                print(f"  [WARN] Failed chunk for {label} ({cur_start.strftime('%Y-%m-%d')}..{cur_end.strftime('%Y-%m-%d')})")
            time.sleep(0.38)
            cur_start = cur_end + timedelta(days=1)

        if not chunks:
            return pd.DataFrame()
        df = pd.DataFrame(chunks, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
        df["Timestamp"] = pd.to_datetime(df["Timestamp"]).dt.tz_localize(None)
        df = df.drop_duplicates(subset=["Timestamp"]).sort_values("Timestamp").set_index("Timestamp")
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        df = df[(df["Open"] > 0) & (df["Close"] > 0) & (df["High"] >= df["Low"])]
        return df.between_time("09:15", "15:15")

    print("Pulling Nifty 50 (token 99926000) 15m bars from Angel One...")
    nifty_df = pull_token_15m("99926000", "NIFTY50")
    if len(nifty_df) < 1000 and niftybees_tok:
        print(f"  Nifty index 15m sparse ({len(nifty_df)}b); pulling full 2-yr NIFTYBEES-EQ proxy from SmartAPI...")
        nifty_df = pull_token_15m(niftybees_tok, "NIFTYBEES")
    if nifty_df.empty:
        print("  [WARN] SmartAPI Nifty/NIFTYBEES unavailable; falling back to 60-day yfinance ^NSEI.")
        nifty_df = download_single_yf_15m("^NSEI")

    stock_data = {}
    for idx, (sym, tok) in enumerate(tokens.items(), 1):
        df = pull_token_15m(tok, sym)
        if len(df) >= 600:
            stock_data[sym] = df
        if idx % 10 == 0 or idx == len(tokens):
            print(f"  Fetched {idx}/{len(tokens)} symbols ({len(stock_data)} valid, dropped_chunks={dropped_chunks})...")

    return nifty_df, stock_data


def download_15m_yfinance(symbols: list) -> tuple:
    print(f"Fetching fresh 60-day 15m data via yfinance (^NSEI + {len(symbols)} NSE F&O stocks)...")
    nifty_df = download_single_yf_15m("^NSEI")
    yf_tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(
        yf_tickers, period="60d", interval="15m", auto_adjust=True,
        group_by="ticker", threads=True, progress=False
    )

    stock_data = {}
    for sym in symbols:
        tk = f"{sym}.NS"
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if tk not in raw.columns.get_level_values(0):
                    continue
                df = raw[tk].copy()
            else:
                df = raw.copy()
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
            if df.index.tz is not None:
                df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df = df[(df["Open"] > 0) & (df["Close"] > 0) & (df["High"] >= df["Low"])]
            df = df.between_time("09:15", "15:15")
            if len(df) >= 500:
                stock_data[sym] = df
        except Exception:
            continue

    print(f"Loaded Nifty 50 ({len(nifty_df)} bars) + {len(stock_data)}/{len(symbols)} NSE equities (60d 15m).")
    return nifty_df, stock_data


# ==============================================================================
# 4. NON-LOOKAHEAD INTRADAY + DAILY FEATURE PRECOMPUTATION
# ==============================================================================
def build_daily_prior_stats(df_15m: pd.DataFrame) -> pd.DataFrame:
    g = df_15m.copy()
    g["DateStr"] = g.index.strftime("%Y-%m-%d")
    daily = g.groupby("DateStr").agg(
        D_Open=("Open", "first"),
        D_High=("High", "max"),
        D_Low=("Low", "min"),
        D_Close=("Close", "last"),
        D_Vol=("Volume", "sum"),
    )
    prev_c = daily["D_Close"].shift(1)
    tr = pd.concat([
        daily["D_High"] - daily["D_Low"],
        (daily["D_High"] - prev_c).abs(),
        (daily["D_Low"] - prev_c).abs(),
    ], axis=1).max(axis=1)

    daily["Daily_ATR14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    daily["Daily_ATR_Pct"] = (daily["Daily_ATR14"] / daily["D_Close"]) * 100.0
    daily["ADR20_Pct"] = ((daily["D_High"] - daily["D_Low"]) / daily["D_Close"] * 100.0).rolling(20, min_periods=14).mean()

    prior = pd.DataFrame(index=daily.index)
    prior["Prev_Close"] = daily["D_Close"].shift(1)
    prior["Prior_Daily_ATR"] = daily["Daily_ATR14"].shift(1)
    prior["Prior_ATR_Pct"] = daily["Daily_ATR_Pct"].shift(1)
    prior["Prior_ADR20_Pct"] = daily["ADR20_Pct"].shift(1)
    return prior


def enrich_intraday_15m(df_15m: pd.DataFrame) -> tuple:
    df = df_15m.copy()
    df["DateStr"] = df.index.strftime("%Y-%m-%d")
    df["HHMM"] = df.index.strftime("%H:%M")

    # Sanitize zero-volume glitch bars so they never depress TOD_AvgVol20
    clean_vol = df["Volume"].where(df["Volume"] > 0, np.nan)

    # 1. Pure intraday VWAP & Day Open (zero cross-day EMA20 pollution)
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["_tpv"] = typical * clean_vol.fillna(0.0)
    df["Cum_TPV"] = df.groupby("DateStr")["_tpv"].cumsum()
    df["Cum_Vol"] = df.groupby("DateStr")["Volume"].cumsum().replace(0.0, np.nan)
    df["VWAP"] = df["Cum_TPV"] / df["Cum_Vol"]
    df["Day_Open"] = df.groupby("DateStr")["Open"].transform("first")

    # 2. Strictly prior 20-day same-HH:MM TOD volume baseline (fixes U-shape bug)
    df["_clean_vol"] = clean_vol
    df["TOD_AvgVol20"] = (
        df.groupby("HHMM")["_clean_vol"]
        .transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
    )
    df["TOD_RVOL"] = clean_vol / df["TOD_AvgVol20"].replace(0.0, np.nan)

    # 3. Prior daily stats joined strictly by DateStr (zero lookahead)
    prior_daily = build_daily_prior_stats(df)
    df = df.join(prior_daily, on="DateStr")
    df = df.drop(columns=["_tpv", "_clean_vol", "Cum_TPV", "Cum_Vol"])

    by_day = {d: grp for d, grp in df.groupby("DateStr")}
    return by_day, prior_daily


# ==============================================================================
# 5. 3-LAYER 09:30 SELECTOR (DIRECTION-ALIGNED) & AUDIT-CLEAN 15m SIMULATOR
# ==============================================================================
def select_daily_watchlists(date_str: str, nifty_by_day: dict, stocks_by_day: dict) -> tuple:
    """
    Runs at 09:30 IST after the 09:15 15m Opening Range bar closes:
    - Layer 1 (Move Capacity): Prev_Close >= ₹100, Prior_ADR20_Pct >= 2.5%, no >25% split gap.
    - Layer 2 (Catalyst + Fuel): 09:15 TOD_RVOL >= 1.5x AND total range from Prev_Close <= 0.80 * Daily_ATR.
    - Layer 3 (Direction-Aligned Ranker): Splits bullish (Signed_Eff > 0 & RS_norm > 0) vs
      bearish (Signed_Eff < 0 & RS_norm < 0) BEFORE percentile ranking.
    """
    n_day = nifty_by_day.get(date_str)
    nifty_ret_pct = 0.0
    nifty_atr_pct = 1.0
    if n_day is not None and not n_day.empty:
        n_or = n_day[n_day["HHMM"] == "09:15"]
        if not n_or.empty:
            r0 = n_or.iloc[0]
            if pd.notna(r0["Prev_Close"]) and r0["Prev_Close"] > 0 and pd.notna(r0["Prior_ATR_Pct"]) and r0["Prior_ATR_Pct"] > 0:
                nifty_ret_pct = (r0["Close"] / r0["Prev_Close"] - 1.0) * 100.0
                nifty_atr_pct = float(r0["Prior_ATR_Pct"])

    nifty_rs_base = nifty_ret_pct / max(nifty_atr_pct, 0.25)

    rows = []
    for sym, by_day in stocks_by_day.items():
        day_df = by_day.get(date_str)
        if day_df is None or len(day_df) < 5:
            continue
        or_slice = day_df[day_df["HHMM"] == "09:15"]
        if or_slice.empty:
            continue
        r0 = or_slice.iloc[0]
        prev_c = r0["Prev_Close"]
        d_atr = r0["Prior_Daily_ATR"]
        d_atr_pct = r0["Prior_ATR_Pct"]
        adr_pct = r0["Prior_ADR20_Pct"]
        tod_rvol = r0["TOD_RVOL"]

        if any(pd.isna(x) for x in (prev_c, d_atr, d_atr_pct, adr_pct, tod_rvol)):
            continue
        if prev_c < MIN_PRICE or d_atr <= 0 or d_atr_pct <= 0:
            continue
        if abs(r0["Open"] / prev_c - 1.0) > MAX_SPLIT_GAP:
            continue
        if adr_pct < MIN_ADR_PCT or tod_rvol < MIN_OR_RVOL:
            continue

        tot_range = max(r0["High"], prev_c) - min(r0["Low"], prev_c)
        fuel_used = tot_range / d_atr
        if fuel_used > MAX_FUEL_USED:
            continue

        or_w = max(r0["High"] - r0["Low"], 1e-6)
        signed_eff = (r0["Close"] - r0["Open"]) / or_w
        stk_ret_pct = (r0["Close"] / prev_c - 1.0) * 100.0
        rs_norm = (stk_ret_pct / max(d_atr_pct, 0.25)) - nifty_rs_base

        rows.append({
            "Ticker": sym,
            "OR_High": float(r0["High"]),
            "OR_Low": float(r0["Low"]),
            "OR_Mid": float((r0["High"] + r0["Low"]) / 2.0),
            "Daily_ATR": float(d_atr),
            "TOD_RVOL": float(tod_rvol),
            "RS_norm": float(rs_norm),
            "Signed_Eff": float(signed_eff),
            "Fuel_Left": float(1.0 - fuel_used),
        })

    if not rows:
        return {}, {}

    cand_df = pd.DataFrame(rows)

    # Strict directional alignment BEFORE ranking (zero cross-direction contamination)
    long_pool = cand_df[(cand_df["Signed_Eff"] > 0.0) & (cand_df["RS_norm"] > 0.0)].copy()
    short_pool = cand_df[(cand_df["Signed_Eff"] < 0.0) & (cand_df["RS_norm"] < 0.0)].copy()

    long_map = {}
    if not long_pool.empty:
        long_pool["Score_LONG"] = (
            long_pool["RS_norm"].rank(pct=True)
            + long_pool["Signed_Eff"].rank(pct=True)
            + long_pool["Fuel_Left"].rank(pct=True)
        ) / 3.0
        for _, r in long_pool.sort_values("Score_LONG", ascending=False).head(WATCHLIST_TOP_K).iterrows():
            long_map[r["Ticker"]] = dict(r)

    short_map = {}
    if not short_pool.empty:
        short_pool["Score_SHORT"] = (
            (-short_pool["RS_norm"]).rank(pct=True)
            + (-short_pool["Signed_Eff"]).rank(pct=True)
            + short_pool["Fuel_Left"].rank(pct=True)
        ) / 3.0
        for _, r in short_pool.sort_values("Score_SHORT", ascending=False).head(WATCHLIST_TOP_K).iterrows():
            short_map[r["Ticker"]] = dict(r)

    return long_map, short_map


def simulate_trade_from_entry(
    day_df: pd.DataFrame,
    entry_pos: int,
    side: str,
    meta: dict,
    exit_variant: str,
    account_equity: float,
    notional_cap: float,
    slip_bps_side: float,
) -> dict | None:
    """
    Executes entry strictly at Next-Bar Open (day_df.iloc[entry_pos]):
    - Sizes with BOTH notional_cap AND account_equity * MAX_RISK_PCT (2.0% of actual account)
    - Resolves intra-bar stop vs target pessimistically (STOP CHECKED STRICTLY BEFORE TARGET)
    - Hard EOD exit at 14:45 15m bar close (15:00 IST, ahead of Angel One 3:05-3:10 PM CAS cutoff)
    """
    entry_row = day_df.iloc[entry_pos]
    raw_entry = float(entry_row["Open"])
    if raw_entry <= 0:
        return None

    or_mid = meta["OR_Mid"]
    d_atr = meta["Daily_ATR"]

    if side == "LONG":
        if raw_entry <= or_mid:
            return None
        stop_px = min(or_mid, raw_entry - 0.35 * d_atr)
        risk_ps = raw_entry - stop_px
    else:
        if raw_entry >= or_mid:
            return None
        stop_px = max(or_mid, raw_entry + 0.35 * d_atr)
        risk_ps = stop_px - raw_entry

    risk_pct = risk_ps / raw_entry
    if risk_pct < MIN_STOP_PCT or risk_pct > MAX_STOP_PCT:
        return None

    slip = slip_bps_side / 10000.0
    exec_entry = raw_entry * (1.0 + slip) if side == "LONG" else raw_entry * (1.0 - slip)

    max_risk_inr = account_equity * MAX_RISK_PCT
    qty_notional = int(notional_cap // (raw_entry * (1.0 + slip)))
    qty_risk = int(max_risk_inr // risk_ps)
    qty = min(qty_notional, qty_risk)
    if qty < 2:
        return None

    tp1_px = raw_entry + 1.0 * risk_ps if side == "LONG" else raw_entry - 1.0 * risk_ps
    tp2_mult = 1.75 if exit_variant == "E1_2Ord_TP175" else 2.00
    tp2_px = raw_entry + tp2_mult * risk_ps if side == "LONG" else raw_entry - tp2_mult * risk_ps

    active_stop = stop_px
    tp1_hit = False
    rem_qty = qty
    realized_gross = 0.0
    realized_slip = abs(exec_entry - raw_entry) * qty
    exit_legs = []
    status = "EOD 15:00"
    exit_time = EOD_EXIT_BAR_TIME
    last_exit_px = raw_entry

    for k in range(entry_pos, len(day_df)):
        bar = day_df.iloc[k]
        hhmm = bar["HHMM"]
        o_px, h_px, l_px, c_px = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
        is_entry_bar = (k == entry_pos)

        # 1. PESSIMISTIC STOP CHECK FIRST (including bar-open gap-through)
        stop_triggered = False
        raw_stop_fill = active_stop
        if side == "LONG":
            if (not is_entry_bar) and o_px <= active_stop:
                stop_triggered, raw_stop_fill = True, o_px
            elif l_px <= active_stop:
                stop_triggered, raw_stop_fill = True, active_stop
        else:
            if (not is_entry_bar) and o_px >= active_stop:
                stop_triggered, raw_stop_fill = True, o_px
            elif h_px >= active_stop:
                stop_triggered, raw_stop_fill = True, active_stop

        if stop_triggered:
            exec_exit = raw_stop_fill * (1.0 - slip) if side == "LONG" else raw_stop_fill * (1.0 + slip)
            pnl_leg = (raw_stop_fill - raw_entry) * rem_qty if side == "LONG" else (raw_entry - raw_stop_fill) * rem_qty
            realized_gross += pnl_leg
            realized_slip += abs(raw_stop_fill - exec_exit) * rem_qty
            exit_legs.append(exec_exit * rem_qty)
            status = ("Trail/BE Exit" if tp1_hit else "Stop Loss")
            exit_time = hhmm
            last_exit_px = raw_stop_fill
            rem_qty = 0
            break

        # 2. TARGET / TRAIL MANAGEMENT
        if exit_variant == "E1_2Ord_TP175":
            hit_tp = (h_px >= tp2_px) if side == "LONG" else (l_px <= tp2_px)
            if hit_tp:
                exec_exit = tp2_px * (1.0 - slip) if side == "LONG" else tp2_px * (1.0 + slip)
                pnl_leg = (tp2_px - raw_entry) * rem_qty if side == "LONG" else (raw_entry - tp2_px) * rem_qty
                realized_gross += pnl_leg
                realized_slip += abs(tp2_px - exec_exit) * rem_qty
                exit_legs.append(exec_exit * rem_qty)
                status = "Full TP (+1.75R)"
                exit_time = hhmm
                last_exit_px = tp2_px
                rem_qty = 0
                break
        elif exit_variant == "E2_2Ord_Trail035":
            hit_tp2 = (h_px >= tp2_px) if side == "LONG" else (l_px <= tp2_px)
            hit_tp1 = (h_px >= tp1_px) if side == "LONG" else (l_px <= tp1_px)
            if hit_tp2:
                exec_exit = tp2_px * (1.0 - slip) if side == "LONG" else tp2_px * (1.0 + slip)
                pnl_leg = (tp2_px - raw_entry) * rem_qty if side == "LONG" else (raw_entry - tp2_px) * rem_qty
                realized_gross += pnl_leg
                realized_slip += abs(tp2_px - exec_exit) * rem_qty
                exit_legs.append(exec_exit * rem_qty)
                status = "Full TP (+2.0R)"
                exit_time = hhmm
                last_exit_px = tp2_px
                rem_qty = 0
                break
            elif (not tp1_hit) and hit_tp1:
                tp1_hit = True
                active_stop = raw_entry + 0.35 * risk_ps if side == "LONG" else raw_entry - 0.35 * risk_ps
        else:  # E3_3Ord_35_65
            hit_tp1 = (h_px >= tp1_px) if side == "LONG" else (l_px <= tp1_px)
            hit_tp2 = (h_px >= tp2_px) if side == "LONG" else (l_px <= tp2_px)
            if (not tp1_hit) and hit_tp1:
                tp1_hit = True
                tp1_qty = max(1, int(round(qty * 0.35)))
                rem_qty = qty - tp1_qty
                exec_tp1 = tp1_px * (1.0 - slip) if side == "LONG" else tp1_px * (1.0 + slip)
                pnl_tp1 = (tp1_px - raw_entry) * tp1_qty if side == "LONG" else (raw_entry - tp1_px) * tp1_qty
                realized_gross += pnl_tp1
                realized_slip += abs(tp1_px - exec_tp1) * tp1_qty
                exit_legs.append(exec_tp1 * tp1_qty)
                active_stop = raw_entry + 0.15 * risk_ps if side == "LONG" else raw_entry - 0.15 * risk_ps
            if tp1_hit and rem_qty > 0 and hit_tp2:
                exec_tp2 = tp2_px * (1.0 - slip) if side == "LONG" else tp2_px * (1.0 + slip)
                pnl_tp2 = (tp2_px - raw_entry) * rem_qty if side == "LONG" else (raw_entry - tp2_px) * rem_qty
                realized_gross += pnl_tp2
                realized_slip += abs(tp2_px - exec_tp2) * rem_qty
                exit_legs.append(exec_tp2 * rem_qty)
                status = "Full TP2 (+2.0R)"
                exit_time = hhmm
                last_exit_px = tp2_px
                rem_qty = 0
                break

        # 3. MANDATORY 2026 CAS-SAFE EOD EXIT AT 15:00 IST (14:45 15m bar close)
        if hhmm >= EOD_EXIT_BAR_TIME:
            exec_eod = c_px * (1.0 - slip) if side == "LONG" else c_px * (1.0 + slip)
            pnl_eod = (c_px - raw_entry) * rem_qty if side == "LONG" else (raw_entry - c_px) * rem_qty
            realized_gross += pnl_eod
            realized_slip += abs(c_px - exec_eod) * rem_qty
            exit_legs.append(exec_eod * rem_qty)
            status = "TP1 + EOD 15:00" if tp1_hit else "EOD 15:00"
            exit_time = hhmm
            last_exit_px = c_px
            rem_qty = 0
            break

    if rem_qty > 0:
        last_bar = day_df.iloc[-1]
        c_px = float(last_bar["Close"])
        exec_eod = c_px * (1.0 - slip) if side == "LONG" else c_px * (1.0 + slip)
        pnl_eod = (c_px - raw_entry) * rem_qty if side == "LONG" else (raw_entry - c_px) * rem_qty
        realized_gross += pnl_eod
        realized_slip += abs(c_px - exec_eod) * rem_qty
        exit_legs.append(exec_eod * rem_qty)
        status = "TP1 + EOD 15:00" if tp1_hit else "EOD 15:00"
        exit_time = last_bar["HHMM"]
        last_exit_px = c_px

    charges = calc_angel_mis_charges(side=side, entry_val_exec=exec_entry * qty, exit_legs=exit_legs)
    net_pnl = realized_gross - realized_slip - charges
    one_r_inr = qty * risk_ps
    result_r = realized_gross / one_r_inr if one_r_inr > 0 else 0.0

    return {
        "Date": str(entry_row["DateStr"]),
        "Ticker": meta["Ticker"],
        "Side": side,
        "Entry_Time": str(entry_row["HHMM"]),
        "Exit_Time": str(exit_time),
        "Entry_Px": round(raw_entry, 2),
        "Stop_Px": round(stop_px, 2),
        "Exit_Px": round(last_exit_px, 2),
        "Qty": qty,
        "OneR_INR": round(one_r_inr, 2),
        "Risk_Pct": round(risk_pct * 100.0, 2),
        "Result_R": round(result_r, 3),
        "Gross_INR": round(realized_gross, 2),
        "Fees_INR": round(charges, 2),
        "Slip_INR": round(realized_slip, 2),
        "Net_INR": round(net_pnl, 2),
        "Orders": 1 + len(exit_legs),
        "Status": status,
        "Rank_Score": round(meta["Score_LONG"] if side == "LONG" else meta["Score_SHORT"], 3),
    }


def run_orvwb_clean_backtest(
    all_dates: list,
    nifty_by_day: dict,
    stocks_by_day: dict,
    exit_variant: str = "E1_2Ord_TP175",
    sides_allowed: tuple = ("LONG", "SHORT"),
    account_equity: float = INIT_CAPITAL,
    notional_cap: float = INIT_CAPITAL,
    slip_bps_side: float = 5.0,
) -> pd.DataFrame:
    trades = []

    for date_str in all_dates:
        long_wl, short_wl = select_daily_watchlists(date_str, nifty_by_day, stocks_by_day)
        if not long_wl and not short_wl:
            continue

        day_trade = None
        for sig_time in SIGNAL_BAR_TIMES:
            bar_triggers = []

            if "LONG" in sides_allowed:
                for sym, meta in long_wl.items():
                    day_df = stocks_by_day[sym][date_str]
                    matches = np.where(day_df["HHMM"].to_numpy() == sig_time)[0]
                    if len(matches) == 0:
                        continue
                    idx = int(matches[0])
                    if idx + 1 >= len(day_df):
                        continue
                    row = day_df.iloc[idx]
                    h, l, o, c = float(row["High"]), float(row["Low"]), float(row["Open"]), float(row["Close"])
                    rng = max(h - l, 1e-6)
                    body_ok = abs(c - o) / rng >= MIN_BODY_RATIO
                    close_top = ((h - c) / rng) <= CLOSE_LOC_THRESH
                    vol_ok = pd.notna(row["TOD_RVOL"]) and (float(row["TOD_RVOL"]) >= BAR_TOD_VOL_MULT)
                    if (
                        c > meta["OR_High"]
                        and pd.notna(row["VWAP"]) and c > float(row["VWAP"])
                        and c > float(row["Day_Open"])
                        and c > o
                        and body_ok and close_top and vol_ok
                    ):
                        bar_triggers.append((meta["Score_LONG"], sym, "LONG", idx + 1, meta))

            if "SHORT" in sides_allowed:
                for sym, meta in short_wl.items():
                    day_df = stocks_by_day[sym][date_str]
                    matches = np.where(day_df["HHMM"].to_numpy() == sig_time)[0]
                    if len(matches) == 0:
                        continue
                    idx = int(matches[0])
                    if idx + 1 >= len(day_df):
                        continue
                    row = day_df.iloc[idx]
                    h, l, o, c = float(row["High"]), float(row["Low"]), float(row["Open"]), float(row["Close"])
                    rng = max(h - l, 1e-6)
                    body_ok = abs(c - o) / rng >= MIN_BODY_RATIO
                    close_bot = ((c - l) / rng) <= CLOSE_LOC_THRESH
                    vol_ok = pd.notna(row["TOD_RVOL"]) and (float(row["TOD_RVOL"]) >= BAR_TOD_VOL_MULT)
                    if (
                        c < meta["OR_Low"]
                        and pd.notna(row["VWAP"]) and c < float(row["VWAP"])
                        and c < float(row["Day_Open"])
                        and c < o
                        and body_ok and close_bot and vol_ok
                    ):
                        bar_triggers.append((meta["Score_SHORT"], sym, "SHORT", idx + 1, meta))

            if bar_triggers:
                bar_triggers.sort(key=lambda x: x[0], reverse=True)
                for _, sym, side, entry_pos, meta in bar_triggers:
                    tr = simulate_trade_from_entry(
                        stocks_by_day[sym][date_str], entry_pos, side, meta,
                        exit_variant=exit_variant, account_equity=account_equity,
                        notional_cap=notional_cap, slip_bps_side=slip_bps_side,
                    )
                    if tr is not None:
                        day_trade = tr
                        break
            if day_trade is not None:
                break

        if day_trade is not None:
            trades.append(day_trade)

    return pd.DataFrame(trades)


# ==============================================================================
# 6. METRICS & GBM 15m SYNTHETIC NOISE CANARY (LOOKAHEAD DETECTOR)
# ==============================================================================
def pf_of(s: pd.Series) -> float:
    if s.empty:
        return 0.0
    gw = s[s > 0].sum()
    gl = abs(s[s <= 0].sum())
    return round(float(gw / gl), 2) if gl > 0 else (9.9 if gw > 0 else 0.0)


def summarize_trades(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"Trades": 0, "WR%": 0.0, "AvgR": 0.0, "Avg1R": 0.0, "GrPF": 0.0, "Gross₹": 0.0, "Fees₹": 0.0, "Slip₹": 0.0, "Net₹": 0.0, "NetPF": 0.0, "MaxDD₹": 0.0}
    eq = df["Net_INR"].cumsum()
    dd = float((eq - eq.cummax()).min())
    return {
        "Trades": len(df),
        "WR%": round((df["Net_INR"] > 0).mean() * 100.0, 1),
        "AvgR": round(df["Result_R"].mean(), 2),
        "Avg1R": round(df["OneR_INR"].mean(), 0),
        "GrPF": pf_of(df["Gross_INR"]),
        "Gross₹": round(df["Gross_INR"].sum(), 0),
        "Fees₹": round(df["Fees_INR"].sum(), 0),
        "Slip₹": round(df["Slip_INR"].sum(), 0),
        "Net₹": round(df["Net_INR"].sum(), 0),
        "NetPF": pf_of(df["Net_INR"]),
        "MaxDD₹": round(dd, 0),
    }


def run_gbm_15m_noise_canary(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n_days = 140
    bars_per_day = 24
    times = [f"{(9*60 + 15 + 15*i)//60:02d}:{(9*60 + 15 + 15*i)%60:02d}" for i in range(bars_per_day)]
    b_days = pd.bdate_range("2025-01-01", periods=n_days)
    idx = pd.DatetimeIndex([pd.Timestamp(f"{d.strftime('%Y-%m-%d')} {t}") for d in b_days for t in times])
    n_tot = len(idx)

    def make_path(vol_bar: float, base_px: float) -> pd.DataFrame:
        r = rng.normal(0.0, vol_bar, n_tot)
        c = base_px * np.exp(np.cumsum(r))
        o = np.roll(c, 1)
        o[0] = base_px
        h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, vol_bar * 0.5, n_tot)))
        l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, vol_bar * 0.5, n_tot)))
        v = rng.lognormal(mean=11.0, sigma=0.7, size=n_tot)
        return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=idx)

    n_by_day, _ = enrich_intraday_15m(make_path(0.0025, 24000.0))
    s_by_day = {f"NOISE_{i:02d}": enrich_intraday_15m(make_path(0.0075, 1000.0))[0] for i in range(30)}

    dates = sorted(n_by_day.keys())[25:]
    tr = run_orvwb_clean_backtest(
        dates, n_by_day, s_by_day, exit_variant="E1_2Ord_TP175",
        sides_allowed=("LONG", "SHORT"), account_equity=INIT_CAPITAL,
        notional_cap=INIT_CAPITAL, slip_bps_side=5.0,
    )
    st = summarize_trades(tr)
    return {"Trades": st["Trades"], "GrPF": st["GrPF"], "NetPF": st["NetPF"], "AvgR": st["AvgR"]}


def main():
    parser = argparse.ArgumentParser(description="Audit-Clean ORVWB v6 (15m, Direction-Aligned 3-Layer Funnel, 2026 CAS-Safe)")
    parser.add_argument("--source", choices=["angel", "yfinance"], default="angel", help="angel = full 2-yr 15m | yfinance = 60-day smoke test")
    parser.add_argument("--days", type=int, default=730, help="Lookback days for Angel One SmartAPI")
    args = parser.parse_args()

    print(f"=== ORVWB_v6_Audit_Clean (Source: {args.source.upper()} | 15m | Direction-Aligned Funnel | 15:00 CAS-Safe Exit) ===")
    if args.source == "angel":
        nifty_df, stock_data = download_15m_angel(NSE_FO_MIS_UNIVERSE, days_back=args.days)
    else:
        nifty_df, stock_data = download_15m_yfinance(NSE_FO_MIS_UNIVERSE)

    if len(stock_data) < 10:
        raise RuntimeError(f"Insufficient stocks downloaded ({len(stock_data)}).")

    nifty_by_day, _ = enrich_intraday_15m(nifty_df)
    stocks_by_day = {sym: enrich_intraday_15m(df)[0] for sym, df in stock_data.items()}

    all_dates = sorted(set().union(*(d.keys() for d in stocks_by_day.values())))
    eval_dates = all_dates[22:]
    if len(eval_dates) < 10:
        raise RuntimeError("Insufficient trading days after 22-day indicator warmup.")

    nifty_cov = sum(1 for d in eval_dates if d in nifty_by_day) / len(eval_dates) * 100.0
    split_date = eval_dates[len(eval_dates) // 2]
    print(f"Audit Window: {eval_dates[0]} to {eval_dates[-1]} ({len(eval_dates)} trading days) | Nifty RS Coverage: {nifty_cov:.1f}% | IS/OOS Split: {split_date}")
    if len(eval_dates) < 120:
        print("  [NOTE] Short sample (<120 trading days — yfinance 60d cap). Use --source angel (730d) for full statistical validity.")
    print()

    # Note: Acct2L = ₹2L standalone account (2% risk = ₹4k), NOT 4x MIS on a ₹50k account
    matrix_specs = [
        ("E1_Both_50k_5bps",    "E1_2Ord_TP175",    ("LONG", "SHORT"),  50000.0,  50000.0,  5.0),
        ("E1_Both_50k_10bps",   "E1_2Ord_TP175",    ("LONG", "SHORT"),  50000.0,  50000.0, 10.0),
        ("E1_Long_50k_5bps",    "E1_2Ord_TP175",    ("LONG",),          50000.0,  50000.0,  5.0),
        ("E1_Both_Acct2L_5bps", "E1_2Ord_TP175",    ("LONG", "SHORT"), 200000.0, 200000.0,  5.0),
        ("E2_Both_50k_5bps",    "E2_2Ord_Trail035", ("LONG", "SHORT"),  50000.0,  50000.0,  5.0),
        ("E2_Both_50k_10bps",   "E2_2Ord_Trail035", ("LONG", "SHORT"),  50000.0,  50000.0, 10.0),
        ("E2_Long_50k_5bps",    "E2_2Ord_Trail035", ("LONG",),          50000.0,  50000.0,  5.0),
        ("E3_3565_50k_5bps",    "E3_3Ord_35_65",    ("LONG", "SHORT"),  50000.0,  50000.0,  5.0),
        ("E3_3565_50k_10bps",   "E3_3Ord_35_65",    ("LONG", "SHORT"),  50000.0,  50000.0, 10.0),
        ("E3_3565_Acct2L_5bps", "E3_3Ord_35_65",    ("LONG", "SHORT"), 200000.0, 200000.0,  5.0),
    ]

    g1_rows = []
    saved_ledgers = {}
    for label, evar, sides, acct, notl, bps in matrix_specs:
        tr = run_orvwb_clean_backtest(
            eval_dates, nifty_by_day, stocks_by_day,
            exit_variant=evar, sides_allowed=sides,
            account_equity=acct, notional_cap=notl, slip_bps_side=bps,
        )
        st = summarize_trades(tr)
        st["Variant"] = label
        g1_rows.append(st)
        saved_ledgers[label] = tr
        if label in ("E1_Both_50k_5bps", "E2_Both_50k_5bps", "E3_3565_50k_5bps") and not tr.empty:
            tr.to_csv(f"ORVWB_Clean_{label}.csv", index=False)

    g1_cols = ["Variant", "Trades", "WR%", "AvgR", "Avg1R", "GrPF", "Gross₹", "Fees₹", "Slip₹", "Net₹", "NetPF", "MaxDD₹"]
    print("================ 1. AUDIT-CLEAN ORVWB v6: GROSS vs NET FRICTION MATRIX ================")
    print(pd.DataFrame(g1_rows)[g1_cols].to_string(index=False))

    g23_rows = []
    for label in ("E1_Both_50k_5bps", "E1_Long_50k_5bps", "E2_Both_50k_5bps", "E3_3565_50k_5bps", "E1_Both_Acct2L_5bps"):
        tr = saved_ledgers[label]
        if tr.empty:
            continue
        is_df = tr[tr["Date"] < split_date]
        oos_df = tr[tr["Date"] >= split_date]
        ex3 = tr.sort_values("Net_INR", ascending=False).iloc[3:] if len(tr) > 3 else pd.DataFrame()
        g23_rows.append({
            "Variant": label,
            "IS_N": len(is_df), "IS_GrPF": pf_of(is_df["Gross_INR"]), "IS_NetPF": pf_of(is_df["Net_INR"]),
            "OOS_N": len(oos_df), "OOS_GrPF": pf_of(oos_df["Gross_INR"]), "OOS_NetPF": pf_of(oos_df["Net_INR"]),
            "ex3_GrPF": pf_of(ex3["Gross_INR"]) if not ex3.empty else 0.0,
            "ex3_NetPF": pf_of(ex3["Net_INR"]) if not ex3.empty else 0.0,
        })
    print("\n================ 2. IS vs OOS STABILITY & EX-TOP 3 OUTLIER CHECK ================")
    print(pd.DataFrame(g23_rows).to_string(index=False))

    best_lbl = max(["E1_Both_50k_5bps", "E2_Both_50k_5bps", "E3_3565_50k_5bps"], key=lambda k: summarize_trades(saved_ledgers[k])["Net₹"])
    best_tr = saved_ledgers[best_lbl]
    if not best_tr.empty:
        print(f"\n================ 3. SIDE & EXIT BREAKDOWN ({best_lbl}) ================")
        side_rows = []
        for s_name, grp in best_tr.groupby("Side"):
            st = summarize_trades(grp)
            side_rows.append({"Side": s_name, "Trades": st["Trades"], "WR%": st["WR%"], "AvgR": st["AvgR"], "Gross₹": st["Gross₹"], "Net₹": st["Net₹"], "NetPF": st["NetPF"]})
        print(pd.DataFrame(side_rows).to_string(index=False))

        print("\n--- By Exit Status ---")
        stat_rows = []
        for st_name, grp in best_tr.groupby("Status"):
            st = summarize_trades(grp)
            stat_rows.append({"Status": st_name, "Trades": st["Trades"], "Share%": round(len(grp)/len(best_tr)*100.0, 1), "AvgR": st["AvgR"], "Gross₹": st["Gross₹"], "Net₹": st["Net₹"]})
        print(pd.DataFrame(stat_rows).to_string(index=False))

    print("\n================ 4. GBM 15m SYNTHETIC NOISE CANARY (EXPECT NetPF <= 1.05) ================")
    canary = run_gbm_15m_noise_canary()
    print(pd.DataFrame([{"Strategy": "ORVWB_Clean_15m_Canary", **canary}]).to_string(index=False))


if __name__ == "__main__":
    main()
