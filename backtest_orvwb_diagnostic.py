import os
import numpy as np
import pandas as pd

# ==============================================================================
# 1. CONFIGURATION (ZERO-DOWNLOAD DIAGNOSTIC ON CACHED 2-YEAR 5M SMARTAPI DATA)
# ==============================================================================
CACHE_DIR = "data_cache_5m"
MIN_COMPLETE_BARS = 20000

RVOL_WINDOW = 20            # 20-day strictly prior TOD baseline
TOP_N_RVOL = 6              # Daily Top 6 of 25 stocks by 09:30 RVOL
MIN_RVOL_0930 = 1.25
MIN_SHARE_PRICE = 100.0
SPLIT_GAP_GUARD = 0.25      # Skip stock-day if overnight gap > 25%

SLIPPAGE_PER_SIDE = 0.0005  # 0.05% per side = 0.10% round-trip slippage
NOTIONALS = [50000.0, 100000.0, 200000.0]  # 1x (₹50k), 2x MIS (₹1L), 4x MIS (₹2L)

UNIVERSE_25 = [
    "MCX", "CDSL", "BSE", "POLICYBZR", "LAURUSLABS",
    "JINDALSTEL", "VEDL", "BAJFINANCE", "SHRIRAMFIN",
    "TATASTEEL", "HINDALCO", "HAL", "BEL", "BHEL", "ADANIENT",
    "PERSISTENT", "COFORGE", "DIXON", "DLF", "INDHOTEL",
    "TRENT", "POLYCAB", "LUPIN", "M&M", "HDFCAMC",
]


# ==============================================================================
# 2. EXACT ANGEL ONE INTRADAY CHARGES & GROSS/NET DECOMPOSITION
# ==============================================================================
def calculate_angel_one_charges(
    buy_val: float, sell_val: float, orders: int = 2, side: str = "LONG"
) -> float:
    turnover = buy_val + sell_val
    if turnover <= 0:
        return 0.0

    if orders == 3:
        entry_val = buy_val if side == "LONG" else sell_val
        exit_val = sell_val if side == "LONG" else buy_val
        b1 = max(5.0, min(20.0, entry_val * 0.001))
        b2 = max(5.0, min(20.0, (exit_val * 0.35) * 0.001))
        b3 = max(5.0, min(20.0, (exit_val * 0.65) * 0.001))
        brokerage = b1 + b2 + b3
    else:
        b1 = max(5.0, min(20.0, buy_val * 0.001))
        b2 = max(5.0, min(20.0, sell_val * 0.001))
        brokerage = b1 + b2

    stt = sell_val * 0.00025
    exch_txn = turnover * 0.0000307
    sebi = turnover * 0.000001
    stamp = buy_val * 0.00003
    gst = 0.18 * (brokerage + exch_txn + sebi)
    return brokerage + stt + exch_txn + sebi + stamp + gst


def decompose_pnl(
    capital: float, entry_price: float, per_share_gross: float, side: str, orders: int
) -> tuple:
    qty = int(capital // entry_price)
    if qty < 1:
        return 0.0, 0.0, 0.0, 0.0, 0
    entry_val = qty * entry_price
    gross = per_share_gross * qty
    exit_val = (entry_val + gross) if side == "LONG" else (entry_val - gross)
    buy_val = entry_val if side == "LONG" else exit_val
    sell_val = exit_val if side == "LONG" else entry_val

    charges = calculate_angel_one_charges(buy_val, sell_val, orders=orders, side=side)
    slippage = (buy_val + sell_val) * SLIPPAGE_PER_SIDE
    net = gross - charges - slippage
    return round(gross, 2), round(charges, 2), round(slippage, 2), round(net, 2), qty


# ==============================================================================
# 3. CACHE LOADER, 15M RESAMPLING & CLEAN VS LEGACY INDICATORS
# ==============================================================================
def load_cached_df(label: str) -> pd.DataFrame:
    path = os.path.join(CACHE_DIR, f"{label}_5m.csv.gz")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, compression="gzip", parse_dates=["Timestamp"])
    df = df.set_index("Timestamp").sort_index()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[~df.index.duplicated(keep="last")]
    return df


def resample_to_15m(df_5m: pd.DataFrame) -> pd.DataFrame:
    # NSE opens at 09:15 (555m from midnight, divisible by 15) -> exact 09:15, 09:30, 09:45... bars
    r15 = df_5m.resample("15min", label="left", closed="left").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna(subset=["Open", "High", "Low", "Close"])
    return r15.between_time("09:15", "15:15")


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Date_str"] = df.index.strftime("%Y-%m-%d")
    df["Time_str"] = df.index.strftime("%H:%M")

    # --- LEGACY INDICATORS (with cross-day gap & U-shape avg_vol) ---
    hl = df["High"] - df["Low"]
    hc_leg = (df["High"] - df["Close"].shift(1)).abs()
    lc_leg = (df["Low"] - df["Close"].shift(1)).abs()
    tr_leg = pd.concat([hl, hc_leg, lc_leg], axis=1).max(axis=1)
    df["ATR_Leg"] = tr_leg.ewm(alpha=1 / 14, adjust=False).mean()
    df["EMA20_Leg"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["AVG_VOL_Leg"] = df["Volume"].rolling(20).mean()

    # --- FIXED INDICATORS (gap-cleaned intraday ATR + same-minute TOD bar volume) ---
    same_day_prev_c = df.groupby("Date_str")["Close"].shift(1)
    hc_cln = (df["High"] - same_day_prev_c).abs()
    lc_cln = (df["Low"] - same_day_prev_c).abs()
    tr_cln = pd.concat([hl, hc_cln, lc_cln], axis=1).max(axis=1)
    df["ATR_Clean"] = tr_cln.ewm(alpha=1 / 14, adjust=False).mean()

    # Strictly non-lookahead 20-day same-minute volume baseline (strips U-shape bias)
    df["TOD_AVG_VOL"] = df.groupby("Time_str")["Volume"].transform(
        lambda s: s.shift(1).rolling(RVOL_WINDOW, min_periods=5).mean()
    )

    # Pure intraday VWAP & Day Open
    df["Day_Open"] = df.groupby("Date_str")["Open"].transform("first")
    hlc3 = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["PV"] = hlc3 * df["Volume"]
    df["Cum_PV"] = df.groupby("Date_str")["PV"].cumsum()
    df["Cum_Vol"] = df.groupby("Date_str")["Volume"].cumsum()
    df["VWAP"] = np.where(df["Cum_Vol"] > 0, df["Cum_PV"] / df["Cum_Vol"], hlc3)
    return df


def build_rvol_and_gap_maps(stock_5m: dict) -> tuple:
    rvol_table = {}
    split_days = set()

    for sym, df in stock_5m.items():
        daily_o = df.groupby("Date_str")["Open"].first()
        daily_c = df.groupby("Date_str")["Close"].last()
        prev_c = daily_c.shift(1)
        gap_pct = (daily_o / prev_c - 1.0).abs()
        for d_str, gp in gap_pct.items():
            if pd.notna(gp) and gp > SPLIT_GAP_GUARD:
                split_days.add((sym, d_str))

        or_slice = df.between_time("09:15", "09:25")
        or_vol = or_slice.groupby("Date_str")["Volume"].sum()
        or_cnt = or_slice.groupby("Date_str")["Volume"].count()
        or_px = or_slice.groupby("Date_str")["Close"].last()

        avg_prior = or_vol.shift(1).rolling(RVOL_WINDOW, min_periods=5).mean()
        rvol_ser = (or_vol / avg_prior).replace([np.inf, -np.inf], np.nan)

        for d_str, rv in rvol_ser.items():
            if (sym, d_str) in split_days:
                continue
            if pd.notna(rv) and or_cnt.get(d_str, 0) >= 3:
                px = float(or_px.get(d_str, 0.0))
                rvol_table.setdefault(d_str, []).append((sym, round(float(rv), 2), px))

    return rvol_table, split_days


# ==============================================================================
# 4. UNIFIED DIAGNOSTIC SIMULATOR (5M & 15M, LEGACY vs CLEAN, CLOSE vs NEXT OPEN)
# ==============================================================================
def simulate_stock_day(
    day_df: pd.DataFrame,
    symbol: str,
    date_str: str,
    rvol_val: float,
    is_15m: bool = False,
    cutoff_time: str = "10:15",
    vol_mode: str = "legacy",       # "legacy", "tod", "none"
    clean_atr_trend: bool = False,  # False=legacy ATR+EMA20; True=gap-clean ATR+DayOpen/VWAP
    exit_mode: str = "tp1_tp2",     # "tp1_tp2" (35/65 2.5R), "no_tp1_3r" (100% 3R + BE), "no_tp1_eod" (100% EOD + BE)
    next_open_fill: bool = False,   # True = enter on next bar Open instead of signal bar Close
) -> dict | None:
    if is_15m:
        or_bars = day_df.between_time("09:15", "09:15")
        if len(or_bars) < 1:
            return None
        eod_cutoff = "15:00"
    else:
        or_bars = day_df.between_time("09:15", "09:25")
        if len(or_bars) < 3:
            return None
        eod_cutoff = "15:10"

    or_high = float(or_bars["High"].max())
    or_low = float(or_bars["Low"].min())
    or_mid = (or_high + or_low) * 0.5
    or_width = or_high - or_low

    active_bars = day_df.between_time("09:30", "15:15")
    if active_bars.empty:
        return None

    pos = 0
    pending_side = 0
    pending_sl = 0.0
    entry_price = active_stop = tp1_price = tp2_price = init_risk = 0.0
    tp1_hit = False
    be_armed = False
    entry_time = None
    realized_r = 0.0
    rem_weight = 1.0
    exit_reason = ""
    exit_price = 0.0

    for ts, row in active_bars.iterrows():
        t_str = row["Time_str"]
        c, h, l, o, v = (
            float(row["Close"]), float(row["High"]), float(row["Low"]),
            float(row["Open"]), float(row["Volume"]),
        )
        atr = float(row["ATR_Clean"] if clean_atr_trend else row["ATR_Leg"])
        vwap = float(row["VWAP"])
        ema20 = float(row["EMA20_Leg"])
        day_open = float(row["Day_Open"])
        avg_vol = float(row["TOD_AVG_VOL"] if vol_mode == "tod" else row["AVG_VOL_Leg"])

        if np.isnan(atr) or atr <= 0:
            continue
        if vol_mode != "none" and (np.isnan(avg_vol) or avg_vol <= 0):
            continue

        # Handle delayed Next-Bar Open entry if armed on previous bar
        if pending_side != 0 and pos == 0:
            if o < MIN_SHARE_PRICE:
                pending_side = 0
                continue
            if (pending_side == 1 and o > pending_sl) or (pending_side == -1 and o < pending_sl):
                pos = pending_side
                entry_time = t_str
                entry_price = o
                active_stop = pending_sl
                init_risk = max(abs(entry_price - active_stop), 0.05)
                tp1_price = entry_price + pos * 1.0 * init_risk
                tp_mult = 2.5 if exit_mode == "tp1_tp2" else (3.0 if exit_mode == "no_tp1_3r" else 999.0)
                tp2_price = entry_price + pos * tp_mult * init_risk
            pending_side = 0

        # Manage open position
        if pos != 0:
            if pos == 1:
                if l <= active_stop:
                    realized_r += rem_weight * ((active_stop - entry_price) / init_risk)
                    exit_price = active_stop
                    exit_reason = "BE Shield" if (tp1_hit or be_armed) else "Stop Loss"
                    pos = 0
                    break
                if not be_armed and h >= tp1_price:
                    be_armed = True
                    active_stop = entry_price + (0.15 * init_risk)
                    if exit_mode == "tp1_tp2":
                        realized_r += 0.35 * 1.0
                        rem_weight = 0.65
                        tp1_hit = True
                if exit_mode != "no_tp1_eod" and h >= tp2_price:
                    tp_mult = 2.5 if exit_mode == "tp1_tp2" else 3.0
                    realized_r += rem_weight * tp_mult
                    exit_price = tp2_price
                    exit_reason = f"Full TP2 (+{tp_mult:.1f}R)"
                    pos = 0
                    break
            elif pos == -1:
                if h >= active_stop:
                    realized_r += rem_weight * ((entry_price - active_stop) / init_risk)
                    exit_price = active_stop
                    exit_reason = "BE Shield" if (tp1_hit or be_armed) else "Stop Loss"
                    pos = 0
                    break
                if not be_armed and l <= tp1_price:
                    be_armed = True
                    active_stop = entry_price - (0.15 * init_risk)
                    if exit_mode == "tp1_tp2":
                        realized_r += 0.35 * 1.0
                        rem_weight = 0.65
                        tp1_hit = True
                if exit_mode != "no_tp1_eod" and l <= tp2_price:
                    tp_mult = 2.5 if exit_mode == "tp1_tp2" else 3.0
                    realized_r += rem_weight * tp_mult
                    exit_price = tp2_price
                    exit_reason = f"Full TP2 (-{tp_mult:.1f}R)"
                    pos = 0
                    break

            if t_str >= eod_cutoff:
                move = (c - entry_price) if pos == 1 else (entry_price - c)
                realized_r += rem_weight * (move / init_risk)
                exit_price = c
                exit_reason = "TP1 + EOD" if tp1_hit else "EOD Square-Off"
                pos = 0
                break

        # Evaluate new entry signal
        if pos == 0 and entry_time is None and pending_side == 0 and t_str <= cutoff_time:
            if c < MIN_SHARE_PRICE:
                continue

            bar_range = max(h - l, 0.05)
            body_pct = abs(c - o) / bar_range
            or_valid = 0 < or_width <= (3.4 * atr)

            if vol_mode == "none":
                has_vol = True
            elif vol_mode == "tod":
                has_vol = v >= (1.15 * avg_vol)
            else:
                has_vol = v >= (1.10 * avg_vol)

            strong_body = body_pct >= 0.45
            bull_top = ((h - c) / bar_range) <= 0.35
            bear_bot = ((c - l) / bar_range) <= 0.35

            if clean_atr_trend:
                trend_long = (c > vwap) and (c > day_open)
                trend_short = (c < vwap) and (c < day_open)
            else:
                trend_long = (c > vwap) and (c > ema20)
                trend_short = (c < vwap) and (c < ema20)

            long_sig = or_valid and has_vol and strong_body and bull_top and (c > or_high) and trend_long
            short_sig = or_valid and has_vol and strong_body and bear_bot and (c < or_low) and trend_short

            if long_sig:
                raw_sl = min(or_mid - 0.75 * atr, l - 0.30 * atr)
                cand_stop = min(raw_sl, c - 0.75 * atr)
                if next_open_fill:
                    pending_side = 1
                    pending_sl = cand_stop
                else:
                    pos = 1
                    entry_time = t_str
                    entry_price = c
                    active_stop = cand_stop
                    init_risk = max(entry_price - active_stop, 0.05)
                    tp1_price = entry_price + 1.0 * init_risk
                    tp_mult = 2.5 if exit_mode == "tp1_tp2" else (3.0 if exit_mode == "no_tp1_3r" else 999.0)
                    tp2_price = entry_price + tp_mult * init_risk
            elif short_sig:
                raw_sl = max(or_mid + 0.75 * atr, h + 0.30 * atr)
                cand_stop = max(raw_sl, c + 0.75 * atr)
                if next_open_fill:
                    pending_side = -1
                    pending_sl = cand_stop
                else:
                    pos = -1
                    entry_time = t_str
                    entry_price = c
                    active_stop = cand_stop
                    init_risk = max(active_stop - entry_price, 0.05)
                    tp1_price = entry_price - 1.0 * init_risk
                    tp_mult = 2.5 if exit_mode == "tp1_tp2" else (3.0 if exit_mode == "no_tp1_3r" else 999.0)
                    tp2_price = entry_price - tp_mult * init_risk

    if entry_time is None or exit_reason == "":
        return None

    side_str = "LONG" if (tp2_price > entry_price) else "SHORT"
    per_share_gross = realized_r * init_risk
    orders = 3 if tp1_hit else 2

    g50, f50, s50, n50, q50 = decompose_pnl(50000.0, entry_price, per_share_gross, side_str, orders)
    _, _, _, n100, _ = decompose_pnl(100000.0, entry_price, per_share_gross, side_str, orders)
    _, _, _, n200, _ = decompose_pnl(200000.0, entry_price, per_share_gross, side_str, orders)

    return {
        "Date": date_str,
        "Ticker": symbol,
        "Side": side_str,
        "Entry_Time": entry_time,
        "RVOL_0930": rvol_val,
        "Init_Risk_Pct": round((init_risk / entry_price) * 100.0, 2),
        "OneR_INR_50k": round(q50 * init_risk, 2),
        "Result_R": round(realized_r, 2),
        "Gross_50k": g50,
        "Fees_50k": f50,
        "Slip_50k": s50,
        "Net_50k": n50,
        "Net_100k": n100,
        "Net_200k": n200,
        "Orders": orders,
        "Status": exit_reason,
    }


def run_variant(
    name: str,
    stock_by_day: dict,
    rvol_table: dict,
    eval_dates: list,
    **sim_kwargs,
) -> pd.DataFrame:
    rows = []
    for d_str in eval_dates:
        cands = [x for x in rvol_table.get(d_str, []) if x[2] >= MIN_SHARE_PRICE and x[1] >= MIN_RVOL_0930]
        cands.sort(key=lambda x: x[1], reverse=True)
        for sym, rv, _ in cands[:TOP_N_RVOL]:
            day_df = stock_by_day.get(sym, {}).get(d_str)
            if day_df is None or day_df.empty:
                continue
            res = simulate_stock_day(day_df, sym, d_str, rv, **sim_kwargs)
            if res:
                res["Variant"] = name
                rows.append(res)
    return pd.DataFrame(rows)


def pick_max1(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    s = df.sort_values(
        by=["Date", "Entry_Time", "RVOL_0930", "Ticker"],
        ascending=[True, True, False, True],
    )
    return s.groupby("Date", as_index=False).first()


def pf_of(series: pd.Series) -> float:
    if series.empty:
        return 0.0
    gw = series[series > 0].sum()
    gl = abs(series[series <= 0].sum())
    return round(float(gw / gl), 2) if gl > 0 else (99.0 if gw > 0 else 0.0)


def max_dd(df: pd.DataFrame, col: str) -> float:
    if df.empty:
        return 0.0
    eq = df.groupby("Date")[col].sum().cumsum()
    return round(float((eq - eq.cummax()).min()), 2)


def main():
    print("=== ORVWB 2-Year Forensic Diagnostic (Zero-Download Cache Run: 5m vs 15m, Bug Fixes & Gross/Net) ===")
    stock_5m = {}
    stock_by_day_5m = {}
    stock_by_day_15m = {}

    for sym in UNIVERSE_25:
        raw = load_cached_df(sym)
        if raw.empty or len(raw) < MIN_COMPLETE_BARS:
            print(f"  [Miss] {sym} missing/short in {CACHE_DIR} ({len(raw)} bars)")
            continue
        df5 = add_indicators(raw)
        df15 = add_indicators(resample_to_15m(raw))
        stock_5m[sym] = df5
        stock_by_day_5m[sym] = {d: g for d, g in df5.groupby("Date_str")}
        stock_by_day_15m[sym] = {d: g for d, g in df15.groupby("Date_str")}

    if len(stock_5m) < 20:
        raise RuntimeError(f"Cache incomplete ({len(stock_5m)}/25 stocks). Ensure actions/cache restored data_cache_5m.")

    rvol_table, split_days = build_rvol_and_gap_maps(stock_5m)
    eval_dates = sorted(d for d in rvol_table.keys() if len(rvol_table[d]) >= 12)
    mid_idx = len(eval_dates) // 2
    split_date = eval_dates[mid_idx]

    print(f"Loaded {len(stock_5m)}/25 cached stocks | Split skips: {len(split_days)}")
    print(f"Full 2-Yr Window: {eval_dates[0]} to {eval_dates[-1]} ({len(eval_dates)} trading days)")
    print(f"Year 1 (IS): {eval_dates[0]}..{eval_dates[mid_idx - 1]} | Year 2 (OOS): {split_date}..{eval_dates[-1]}\n")

    variants = [
        ("D0_5m_Legacy_v6",         stock_by_day_5m,  dict(is_15m=False, cutoff_time="11:10", vol_mode="legacy", clean_atr_trend=False, exit_mode="tp1_tp2",    next_open_fill=False)),
        ("D1_5m_Prime1015_Leg",     stock_by_day_5m,  dict(is_15m=False, cutoff_time="10:15", vol_mode="legacy", clean_atr_trend=False, exit_mode="tp1_tp2",    next_open_fill=False)),
        ("D2_5m_Fix_TODVol",        stock_by_day_5m,  dict(is_15m=False, cutoff_time="10:15", vol_mode="tod",    clean_atr_trend=False, exit_mode="tp1_tp2",    next_open_fill=False)),
        ("D3_5m_Fix_CleanAll",      stock_by_day_5m,  dict(is_15m=False, cutoff_time="10:15", vol_mode="tod",    clean_atr_trend=True,  exit_mode="tp1_tp2",    next_open_fill=False)),
        ("D4_5m_Clean_NoBarVol",    stock_by_day_5m,  dict(is_15m=False, cutoff_time="10:15", vol_mode="none",   clean_atr_trend=True,  exit_mode="tp1_tp2",    next_open_fill=False)),
        ("D5_5m_Clean_NoTP1_EOD",   stock_by_day_5m,  dict(is_15m=False, cutoff_time="10:15", vol_mode="tod",    clean_atr_trend=True,  exit_mode="no_tp1_eod", next_open_fill=False)),
        ("D6_15m_Clean_35_65",      stock_by_day_15m, dict(is_15m=True,  cutoff_time="10:15", vol_mode="tod",    clean_atr_trend=True,  exit_mode="tp1_tp2",    next_open_fill=False)),
        ("D7_15m_Clean_NoTP1_3R",   stock_by_day_15m, dict(is_15m=True,  cutoff_time="10:15", vol_mode="tod",    clean_atr_trend=True,  exit_mode="no_tp1_3r",  next_open_fill=False)),
        ("D8_15m_Clean_NoTP1_EOD",  stock_by_day_15m, dict(is_15m=True,  cutoff_time="10:15", vol_mode="tod",    clean_atr_trend=True,  exit_mode="no_tp1_eod", next_open_fill=False)),
        ("D9_15m_NoTP1_EOD_NextOp", stock_by_day_15m, dict(is_15m=True,  cutoff_time="10:15", vol_mode="tod",    clean_atr_trend=True,  exit_mode="no_tp1_eod", next_open_fill=True)),
    ]

    decomp_rows, scale_rows, stab_rows, all_sig_rows = [], [], [], []
    m1_map = {}

    for name, day_map, kwargs in variants:
        tdf = run_variant(name, day_map, rvol_table, eval_dates, **kwargs)
        m1 = pick_max1(tdf)
        m1_map[name] = m1
        if not m1.empty:
            m1.to_csv(f"Diag_Max1_{name}.csv", index=False)

        decomp_rows.append({
            "Variant": name,
            "Trades": len(m1),
            "WR%": round((m1["Net_50k"] > 0).mean() * 100, 1) if not m1.empty else 0.0,
            "AvgR": round(m1["Result_R"].mean(), 2) if not m1.empty else 0.0,
            "Avg1R₹": round(m1["OneR_INR_50k"].mean(), 0) if not m1.empty else 0.0,
            "GrossPF": pf_of(m1["Gross_50k"]) if not m1.empty else 0.0,
            "Gross₹": round(m1["Gross_50k"].sum(), 0) if not m1.empty else 0.0,
            "Fees₹": round(m1["Fees_50k"].sum(), 0) if not m1.empty else 0.0,
            "Slip₹": round(m1["Slip_50k"].sum(), 0) if not m1.empty else 0.0,
            "Net50k₹": round(m1["Net_50k"].sum(), 0) if not m1.empty else 0.0,
            "NetPF": pf_of(m1["Net_50k"]) if not m1.empty else 0.0,
        })

        scale_rows.append({
            "Variant": name,
            "PF_50k": pf_of(m1["Net_50k"]) if not m1.empty else 0.0,
            "Net_50k": round(m1["Net_50k"].sum(), 0) if not m1.empty else 0.0,
            "DD_50k": round(max_dd(m1, "Net_50k"), 0) if not m1.empty else 0.0,
            "PF_1L": pf_of(m1["Net_100k"]) if not m1.empty else 0.0,
            "Net_1L": round(m1["Net_100k"].sum(), 0) if not m1.empty else 0.0,
            "PF_2L": pf_of(m1["Net_200k"]) if not m1.empty else 0.0,
            "Net_2L": round(m1["Net_200k"].sum(), 0) if not m1.empty else 0.0,
        })

        if not m1.empty:
            y1 = m1[m1["Date"] < split_date]
            y2 = m1[m1["Date"] >= split_date]
            ex3 = m1.sort_values("Net_50k", ascending=False).iloc[3:] if len(m1) > 3 else pd.DataFrame()
            stab_rows.append({
                "Variant": name,
                "Y1_GrPF": pf_of(y1["Gross_50k"]),
                "Y2_GrPF": pf_of(y2["Gross_50k"]),
                "Y1_NetPF": pf_of(y1["Net_50k"]),
                "Y2_NetPF": pf_of(y2["Net_50k"]),
                "ex3_GrPF": pf_of(ex3["Gross_50k"]) if not ex3.empty else 0.0,
                "ex3_NetPF": pf_of(ex3["Net_50k"]) if not ex3.empty else 0.0,
                "ex3_Net2L": round(ex3["Net_200k"].sum(), 0) if not ex3.empty else 0.0,
            })

        all_sig_rows.append({
            "Variant": name,
            "All_Tr": len(tdf),
            "All_GrPF": pf_of(tdf["Gross_50k"]) if not tdf.empty else 0.0,
            "All_NetPF50k": pf_of(tdf["Net_50k"]) if not tdf.empty else 0.0,
            "All_Net50k": round(tdf["Net_50k"].sum(), 0) if not tdf.empty else 0.0,
            "All_NetPF2L": pf_of(tdf["Net_200k"]) if not tdf.empty else 0.0,
        })

    print("================ 1. GROSS vs NET FRICTION DECOMPOSITION (MAX 1/DAY @ ₹50k 1x) ================")
    print(pd.DataFrame(decomp_rows).to_string(index=False))

    print("\n================ 2. CAPITAL SCALING TEST (MAX 1/DAY: ₹50k 1x vs ₹1L 2x vs ₹2L 4x) ================")
    print(pd.DataFrame(scale_rows).to_string(index=False))

    print("\n================ 3. YEAR 1 (IS) vs YEAR 2 (OOS) & EX-TOP3 OUTLIER CHECK ================")
    print(pd.DataFrame(stab_rows).to_string(index=False))

    print("\n================ 4. ALL SIGNALS SUMMARY (GROSS PF vs NET PF) ================")
    print(pd.DataFrame(all_sig_rows).to_string(index=False))

    best_row = max(decomp_rows, key=lambda r: r["NetPF"])
    best_name = best_row["Variant"]
    best_df = m1_map.get(best_name, pd.DataFrame())
    if not best_df.empty:
        print(f"\n================ 5. BEST VARIANT ({best_name}) BY SIDE & EXIT STATUS ================")
        print(best_df.groupby("Side").agg(
            Trades=("Net_50k", "count"),
            WR=("Net_50k", lambda s: round((s > 0).mean() * 100, 1)),
            AvgR=("Result_R", "mean"),
            Gross_50k=("Gross_50k", "sum"),
            Net_50k=("Net_50k", "sum"),
            Net_2L=("Net_200k", "sum"),
        ).round(2).to_string())
        print("\n--- By Exit Status ---")
        print(best_df.groupby("Status").agg(
            Trades=("Net_50k", "count"),
            AvgR=("Result_R", "mean"),
            Gross_50k=("Gross_50k", "sum"),
            Net_50k=("Net_50k", "sum"),
        ).round(2).to_string())


if __name__ == "__main__":
    main()
