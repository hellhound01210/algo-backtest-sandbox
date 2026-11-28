import os
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION (FRESH YFINANCE DAILY PULL — ZERO CACHE DEPENDENCY)
# ==============================================================================
START_DL = "2018-01-01"       # 1-year warmup for SMA(200) & 12-1 momentum
EVAL_START = "2019-01-01"     # 7+ year evaluation window (2019-2026)
SPLIT_DATE = "2024-01-01"     # 2019-2023 (higher survivorship risk) vs 2024-2026 (low risk)

INIT_CAPITAL = 50000.0
MAX_SLOTS = 2                 # 2 slots (~₹25k each)
MIN_PRICE = 100.0
MIN_MED_TURNOVER_20D = 2e8    # Trailing 20-day median rupee turnover >= ₹20 Cr
MAX_SINGLE_DAY_JUMP = 0.35    # Bad-tick / unadjusted split guard

# 142 Liquid NSE F&O Cash Equities (TATAMOTORS updated to post-demerger TMPV)
NSE_FO_UNIVERSE = [
    # Nifty 50 Core
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "BPCL", "BRITANNIA", "CIPLA", "COALINDIA", "DRREDDY",
    "EICHERMOT", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE",
    "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDUSINDBK",
    "INFY", "ITC", "JSWSTEEL", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "NESTLEIND", "NTPC", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN",
    "SUNPHARMA", "TATACONSUM", "TMPV", "TATASTEEL", "TCS",
    "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO",
    # Liquid F&O Next 50 & High-Beta Midcaps
    "ABB", "ALKEM", "AMBUJACEM", "ANGELONE", "ASTRAL",
    "AUROPHARMA", "AUBANK", "BANKBARODA", "BHARATFORG", "BHEL",
    "BIOCON", "BOSCHLTD", "BSE", "CANBK", "CDSL",
    "CGPOWER", "CHOLAFIN", "COFORGE", "COLPAL", "CONCOR",
    "CROMPTON", "CUMMINSIND", "DABUR", "DIXON", "DLF",
    "ESCORTS", "EXIDEIND", "FEDERALBNK", "GAIL", "GLENMARK",
    "GMRAIRPORT", "GODREJCP", "GODREJPROP", "GRANULES", "HAL",
    "HAVELLS", "HDFCAMC", "HINDPETRO", "ICICIGI", "ICICIPRULI",
    "IDFCFIRSTB", "IEX", "IGL", "INDHOTEL", "INDIGO",
    "INDUSTOWER", "IOC", "IRCTC", "JINDALSTEL", "JUBLFOOD",
    "LAURUSLABS", "LICHSGFIN", "LUPIN", "MANAPPURAM", "MARICO",
    "MCX", "MFSL", "MGL", "MOTHERSON", "MPHASIS",
    "MRF", "MUTHOOTFIN", "NATIONALUM", "NAUKRI", "NAVINFLUOR",
    "NMDC", "OBEROIRLTY", "OFSS", "PAGEIND", "PERSISTENT",
    "PETRONET", "PFC", "PIDILITIND", "PIIND", "PNB",
    "POLICYBZR", "POLYCAB", "RECLTD", "SAIL", "SIEMENS",
    "SRF", "SYNGENE", "TATACHEM", "TATACOMM", "TATAELXSI",
    "TATAPOWER", "TORNTPHARM", "TVSMOTOR", "UBL", "VEDL",
    "VOLTAS", "ZYDUSLIFE",
]


# ==============================================================================
# 2. EXACT 2026 INDIAN CNC DELIVERY CHARGES (ANGEL ONE vs ZERO-BROKERAGE)
# ==============================================================================
def calculate_cnc_charges(buy_val: float, sell_val: float, broker: str = "angel") -> float:
    turnover = buy_val + sell_val
    if turnover <= 0:
        return 0.0

    if broker == "angel":
        b1 = max(5.0, min(20.0, buy_val * 0.001))
        b2 = max(5.0, min(20.0, sell_val * 0.001))
        brokerage = b1 + b2
        dp_base = 20.0
    else:
        brokerage = 0.0
        dp_base = 13.0

    stt = round(buy_val * 0.001) + round(sell_val * 0.001)
    exch_txn = turnover * 0.0000307
    sebi = turnover * 0.000001
    stamp = round(buy_val * 0.00015)
    gst = 0.18 * (brokerage + exch_txn + sebi + dp_base)
    return float(brokerage + stt + exch_txn + sebi + stamp + dp_base + gst)


# ==============================================================================
# 3. FRESH YFINANCE DOWNLOADER & NON-LOOKAHEAD INDICATOR ENGINE
# ==============================================================================
def download_nse_daily(symbols: list, start: str = START_DL) -> tuple:
    symbols = list(dict.fromkeys(symbols))
    print(f"Fetching fresh daily data via yfinance: ^NSEI + {len(symbols)} NSE F&O stocks from {start}...")
    nifty_df = yf.download("^NSEI", start=start, auto_adjust=True, progress=False)
    if isinstance(nifty_df.columns, pd.MultiIndex):
        nifty_df.columns = nifty_df.columns.get_level_values(0)
    nifty_df = nifty_df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
    nifty_df.index = pd.to_datetime(nifty_df.index).tz_localize(None)

    yf_tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(
        yf_tickers, start=start, auto_adjust=True, group_by="ticker",
        threads=True, progress=False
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
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df = df[(df["Open"] > 0) & (df["Close"] > 0) & (df["High"] >= df["Low"]) & (df["Volume"] > 0)]
            if len(df) >= 260:
                stock_data[sym] = df
        except Exception:
            continue

    print(f"Loaded Nifty 50 ({len(nifty_df)} bars) + {len(stock_data)}/{len(symbols)} valid NSE equities.")
    return nifty_df, stock_data


def compute_wilder_rsi(close: pd.Series, period: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(100.0).where(avg_loss > 0, 100.0).where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)


def enrich_stock_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    prev_c = c.shift(1)

    df["Ret_1d"] = c / prev_c - 1.0
    df["Ret_3d"] = c / c.shift(3) - 1.0
    df["Prior_20d_Ret"] = c.shift(1) / c.shift(21) - 1.0
    df["Bad_Tick"] = df["Ret_1d"].abs() > MAX_SINGLE_DAY_JUMP

    df["Turnover"] = c * v
    df["Med_Turn_20d"] = df["Turnover"].rolling(20, min_periods=15).median()
    df["Avg_Vol_20d"] = v.shift(1).rolling(20, min_periods=15).mean()
    df["Vol_Ratio"] = v / df["Avg_Vol_20d"].replace(0.0, np.nan)

    df["SMA10"] = c.rolling(10).mean()
    df["SMA15"] = c.rolling(15).mean()
    df["EMA10"] = c.ewm(span=10, adjust=False).mean()
    df["EMA15"] = c.ewm(span=15, adjust=False).mean()
    df["SMA20"] = c.rolling(20).mean()
    df["SMA50"] = c.rolling(50).mean()
    df["SMA150"] = c.rolling(150).mean()

    df["High_20d_Prior"] = c.shift(1).rolling(20, min_periods=20).max()
    df["High_5d"] = h.rolling(5, min_periods=5).max()
    df["RSI2"] = compute_wilder_rsi(c, period=2)

    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    ret_12_1 = c.shift(21) / c.shift(252) - 1.0
    ret_6_1 = c.shift(21) / c.shift(126) - 1.0
    vol_60 = df["Ret_1d"].rolling(60, min_periods=40).std() * np.sqrt(252)
    df["Mom_Score"] = (0.5 * ret_12_1 + 0.5 * ret_6_1) / vol_60.replace(0.0, np.nan)
    return df


def prepare_aligned_panel(nifty_df: pd.DataFrame, stock_data: dict) -> tuple:
    nifty = nifty_df.copy()
    nifty["SMA200"] = nifty["Close"].rolling(200, min_periods=150).mean()
    nifty["Regime_On"] = nifty["Close"] > nifty["SMA200"]

    enriched = {sym: enrich_stock_df(df) for sym, df in stock_data.items()}
    all_dates = nifty.index.sort_values()

    close_mat = pd.DataFrame({s: d["Close"] for s, d in enriched.items()}).reindex(all_dates)
    sma50_mat = pd.DataFrame({s: d["SMA50"] for s, d in enriched.items()}).reindex(all_dates)
    valid_cnt = (close_mat.notna() & sma50_mat.notna()).sum(axis=1).replace(0, np.nan)
    nifty["Breadth_50"] = ((close_mat > sma50_mat).sum(axis=1) / valid_cnt).fillna(0.0)

    panel = {}
    cols = [
        "Open", "High", "Low", "Close", "Volume", "Ret_1d", "Ret_3d",
        "Prior_20d_Ret", "Bad_Tick", "Med_Turn_20d", "Vol_Ratio",
        "SMA10", "SMA15", "EMA10", "EMA15", "SMA20", "SMA50", "SMA150",
        "High_20d_Prior", "High_5d", "RSI2", "ATR14", "Mom_Score",
    ]
    for sym, df in enriched.items():
        re = df[cols].reindex(all_dates)
        panel[sym] = {col: re[col].to_numpy(dtype=float) for col in cols}

    nifty_pack = {
        "Close": nifty["Close"].to_numpy(dtype=float),
        "Regime_On": nifty["Regime_On"].fillna(False).to_numpy(dtype=bool),
        "Breadth_50": nifty["Breadth_50"].to_numpy(dtype=float),
    }
    return all_dates, nifty_pack, panel


# ==============================================================================
# 4. SIGNAL GENERATORS (UPGRADE A: EVSD T+2 & DAY-2 CONFIRM | UPGRADE B: LPA_LOWVOL)
# ==============================================================================
def get_evsd_candidates(
    t: int, panel: dict, nifty_pack: dict,
    vol_mult: float = 3.0, min_ret: float = 0.04, max_ret: float = 0.08,
    max_prior_20d: float = 0.15, use_macro_gate: bool = True,
    day2_confirm: bool = False
) -> list:
    if use_macro_gate and not nifty_pack["Regime_On"][t]:
        return []

    sig_idx = (t - 1) if day2_confirm else t
    if sig_idx < 25:
        return []

    cands = []
    for sym, arr in panel.items():
        c, h, l = arr["Close"][sig_idx], arr["High"][sig_idx], arr["Low"][sig_idx]
        if np.isnan(c) or c < MIN_PRICE or arr["Bad_Tick"][sig_idx] == 1.0:
            continue
        if np.isnan(arr["Med_Turn_20d"][sig_idx]) or arr["Med_Turn_20d"][sig_idx] < MIN_MED_TURNOVER_20D:
            continue

        vr = arr["Vol_Ratio"][sig_idx]
        ret1 = arr["Ret_1d"][sig_idx]
        pr20 = arr["Prior_20d_Ret"][sig_idx]
        h20 = arr["High_20d_Prior"][sig_idx]
        sma50 = arr["SMA50"][sig_idx]
        atr14 = arr["ATR14"][t]
        if any(np.isnan(x) for x in (vr, ret1, pr20, h20, sma50, atr14)):
            continue

        if c >= h and ret1 >= 0.095:
            continue

        rng = max(h - l, 1e-6)
        close_in_top30 = ((h - c) / rng) <= 0.30

        if not (
            vr >= vol_mult
            and (min_ret <= ret1 <= max_ret)
            and close_in_top30
            and (c > h20)
            and (c > sma50)
            and (pr20 < max_prior_20d)
        ):
            continue

        if day2_confirm:
            c2 = arr["Close"][t]
            if np.isnan(c2) or arr["Bad_Tick"][t] == 1.0:
                continue
            # Day 2 must hold above Event-Day Low and not run away > +5%
            if c2 <= l or (c2 / c - 1.0) > 0.05:
                continue
            ref_close = float(c2)
        else:
            ref_close = float(c)

        cands.append((sym, float(vr), float(l), ref_close, float(atr14)))

    cands.sort(key=lambda x: x[1], reverse=True)
    return cands


def get_lpa_lowvol_candidates(
    t: int, panel: dict, nifty_pack: dict,
    rsi_thresh: float = 10.0, atr_drop_mult: float = 1.5,
    max_vol_ratio: float = 1.0, use_macro_gate: bool = True
) -> list:
    if use_macro_gate and not nifty_pack["Regime_On"][t]:
        return []

    cands = []
    for sym, arr in panel.items():
        c = arr["Close"][t]
        if np.isnan(c) or c < MIN_PRICE or arr["Bad_Tick"][t] == 1.0:
            continue
        if np.isnan(arr["Med_Turn_20d"][t]) or arr["Med_Turn_20d"][t] < MIN_MED_TURNOVER_20D:
            continue

        sma50 = arr["SMA50"][t]
        sma150 = arr["SMA150"][t]
        rsi2 = arr["RSI2"][t]
        h5 = arr["High_5d"][t]
        atr14 = arr["ATR14"][t]
        vr = arr["Vol_Ratio"][t]
        ret3 = arr["Ret_3d"][t]
        if any(np.isnan(x) for x in (sma50, sma150, rsi2, h5, atr14, vr, ret3)) or atr14 <= 0:
            continue

        if (
            (c > sma150)
            and (sma50 > sma150)
            and (rsi2 < rsi_thresh)
            and (c <= h5 - atr_drop_mult * atr14)
            and (vr < max_vol_ratio)
        ):
            cands.append((sym, float(-ret3), float(c - 2.5 * atr14), float(c), float(atr14)))

    cands.sort(key=lambda x: x[1], reverse=True)
    return cands


# ==============================================================================
# 5. AUDIT-CLEAN PORTFOLIO SIMULATOR (T+1 SETTLEMENT, GAP STOPS, ZERO BTST)
# ==============================================================================
def simulate_strategy(
    strategy_type: str,
    all_dates: pd.DatetimeIndex,
    eval_start_idx: int,
    nifty_pack: dict,
    panel: dict,
    broker: str = "angel",
    slip_bps_side: float = 20.0,
    entry_delay: int = 1,
    max_slots: int = MAX_SLOTS,
    init_cap: float = INIT_CAPITAL,
    **params,
) -> tuple:
    slip = slip_bps_side / 10000.0
    n_days = len(all_dates)

    free_cash = init_cap
    pending_cash = []
    positions = {}
    pending_entries = []
    pending_exits = set()

    trades = []
    equity_curve = []

    for d in range(eval_start_idx, n_days):
        # 1. Unlock T+1 settled cash
        still_pending = []
        for unlock_d, amt in pending_cash:
            if d >= unlock_d:
                free_cash += amt
            else:
                still_pending.append((unlock_d, amt))
        pending_cash = still_pending

        # 2. Execute scheduled signal exits at Today's Open
        for sym in list(pending_exits):
            if sym not in positions:
                continue
            o_px = panel[sym]["Open"][d]
            if np.isnan(o_px) or o_px <= 0:
                continue
            pos = positions.pop(sym)
            exec_sell = o_px * (1.0 - slip)
            sell_val_exec = pos["qty"] * exec_sell
            gross_pnl = (o_px - pos["entry_px_raw"]) * pos["qty"]
            slip_cost = (pos["entry_px_exec"] - pos["entry_px_raw"]) * pos["qty"] + (o_px - exec_sell) * pos["qty"]
            charges = calculate_cnc_charges(pos["qty"] * pos["entry_px_exec"], sell_val_exec, broker=broker)
            net_proceeds = sell_val_exec - charges
            net_pnl = net_proceeds - (pos["qty"] * pos["entry_px_exec"])

            pending_cash.append((d + 1, net_proceeds))
            trades.append({
                "Entry_Date": all_dates[pos["entry_idx"]].strftime("%Y-%m-%d"),
                "Exit_Date": all_dates[d].strftime("%Y-%m-%d"),
                "Ticker": sym,
                "Hold_Days": d - pos["entry_idx"],
                "Entry_Px": round(pos["entry_px_exec"], 2),
                "Exit_Px": round(exec_sell, 2),
                "Qty": pos["qty"],
                "Gross_PnL": round(gross_pnl, 2),
                "Charges": round(charges, 2),
                "Slip_Cost": round(slip_cost, 2),
                "Net_PnL": round(net_pnl, 2),
                "Gross_Ret_Pct": round((o_px / pos["entry_px_raw"] - 1.0) * 100.0, 2),
                "Net_Ret_Pct": round((net_pnl / (pos["qty"] * pos["entry_px_exec"])) * 100.0, 2),
                "Reason": pos["exit_reason"],
            })
        pending_exits.clear()

        # 3. Execute scheduled entries at Today's Open
        todays_entries = [e for e in pending_entries if e[0] == d]
        pending_entries = [e for e in pending_entries if e[0] > d]

        for _, sym, stop_ref, sig_close, atr14, score in todays_entries:
            if len(positions) >= max_slots or sym in positions:
                continue
            arr = panel[sym]
            o_px, h_px, l_px = arr["Open"][d], arr["High"][d], arr["Low"][d]
            if any(np.isnan(x) for x in (o_px, h_px, l_px)) or o_px <= 0:
                continue
            if o_px == h_px == l_px:
                continue
            if (o_px / sig_close - 1.0) > 0.03:
                continue

            if strategy_type == "EVSD":
                if o_px <= stop_ref:
                    continue
                if (o_px - stop_ref) / o_px > 0.09:
                    continue
                init_stop = stop_ref
            else:
                init_stop = o_px - 2.5 * atr14
                if init_stop <= 0:
                    continue

            open_slots = max_slots - len(positions)
            alloc = free_cash / open_slots
            exec_buy = o_px * (1.0 + slip)
            qty = int(alloc // exec_buy)
            if qty < 1:
                continue
            free_cash -= qty * exec_buy
            positions[sym] = {
                "entry_idx": d,
                "entry_px_raw": o_px,
                "entry_px_exec": exec_buy,
                "qty": qty,
                "stop": init_stop,
                "exit_reason": "",
            }

        # 4. Gap-aware hard stop check
        for sym in list(positions.keys()):
            pos = positions[sym]
            arr = panel[sym]
            o_px, l_px, c_px = arr["Open"][d], arr["Low"][d], arr["Close"][d]
            if any(np.isnan(x) for x in (o_px, l_px, c_px)):
                continue

            stop_px = pos["stop"]
            hit_stop = False
            raw_exit = 0.0
            reason = ""
            if d > pos["entry_idx"] and o_px <= stop_px:
                hit_stop, raw_exit, reason = True, o_px, "Gap-Through Stop"
            elif l_px <= stop_px:
                hit_stop, raw_exit, reason = True, stop_px, "Hard Stop"

            if hit_stop:
                positions.pop(sym)
                exec_sell = raw_exit * (1.0 - slip)
                sell_val_exec = pos["qty"] * exec_sell
                gross_pnl = (raw_exit - pos["entry_px_raw"]) * pos["qty"]
                slip_cost = (pos["entry_px_exec"] - pos["entry_px_raw"]) * pos["qty"] + (raw_exit - exec_sell) * pos["qty"]
                charges = calculate_cnc_charges(pos["qty"] * pos["entry_px_exec"], sell_val_exec, broker=broker)
                net_proceeds = sell_val_exec - charges
                net_pnl = net_proceeds - (pos["qty"] * pos["entry_px_exec"])

                pending_cash.append((d + 1, net_proceeds))
                trades.append({
                    "Entry_Date": all_dates[pos["entry_idx"]].strftime("%Y-%m-%d"),
                    "Exit_Date": all_dates[d].strftime("%Y-%m-%d"),
                    "Ticker": sym,
                    "Hold_Days": d - pos["entry_idx"],
                    "Entry_Px": round(pos["entry_px_exec"], 2),
                    "Exit_Px": round(exec_sell, 2),
                    "Qty": pos["qty"],
                    "Gross_PnL": round(gross_pnl, 2),
                    "Charges": round(charges, 2),
                    "Slip_Cost": round(slip_cost, 2),
                    "Net_PnL": round(net_pnl, 2),
                    "Gross_Ret_Pct": round((raw_exit / pos["entry_px_raw"] - 1.0) * 100.0, 2),
                    "Net_Ret_Pct": round((net_pnl / (pos["qty"] * pos["entry_px_exec"])) * 100.0, 2),
                    "Reason": reason,
                })

        # 5. EOD signal exits (min hold >= 2 trading days -> zero BTST)
        if d < n_days - 1:
            for sym, pos in positions.items():
                hold_days = d - pos["entry_idx"]
                if hold_days < 1:
                    continue
                arr = panel[sym]
                c_px = arr["Close"][d]
                if np.isnan(c_px):
                    continue

                if strategy_type == "EVSD":
                    trail_col = params.get("trail_col", "EMA10")
                    trail_val = arr[trail_col][d]
                    stale_days = params.get("stale_days", 10)
                    if not np.isnan(trail_val) and c_px < trail_val:
                        pos["exit_reason"] = f"Trail < {trail_col}"
                        pending_exits.add(sym)
                    elif hold_days >= stale_days and c_px < pos["entry_px_raw"]:
                        pos["exit_reason"] = f"Stale Underwater ({stale_days}d)"
                        pending_exits.add(sym)
                else:
                    exit_col = params.get("exit_col", "SMA10")
                    exit_val = arr[exit_col][d]
                    max_hold = params.get("max_hold", 12)
                    if not np.isnan(exit_val) and c_px > exit_val:
                        pos["exit_reason"] = f"MeanRev > {exit_col}"
                        pending_exits.add(sym)
                    elif hold_days >= max_hold:
                        pos["exit_reason"] = f"Time Stop ({max_hold}d)"
                        pending_exits.add(sym)

        # 6. EOD signal scan
        fill_idx = d + entry_delay
        if fill_idx < n_days:
            settled_by_fill = free_cash + sum(amt for ud, amt in pending_cash if ud <= fill_idx)
            projected_occ = len(positions) - len(pending_exits) + len(pending_entries)
            if projected_occ < max_slots and settled_by_fill >= 5000.0:
                if strategy_type == "EVSD":
                    cands = get_evsd_candidates(
                        d, panel, nifty_pack,
                        vol_mult=params.get("vol_mult", 3.0),
                        min_ret=params.get("min_ret", 0.04),
                        max_ret=params.get("max_ret", 0.08),
                        max_prior_20d=params.get("max_prior_20d", 0.15),
                        use_macro_gate=params.get("use_macro_gate", True),
                        day2_confirm=params.get("day2_confirm", False),
                    )
                else:
                    cands = get_lpa_lowvol_candidates(
                        d, panel, nifty_pack,
                        rsi_thresh=params.get("rsi_thresh", 10.0),
                        atr_drop_mult=params.get("atr_drop_mult", 1.5),
                        max_vol_ratio=params.get("max_vol_ratio", 1.0),
                        use_macro_gate=params.get("use_macro_gate", True),
                    )

                existing_syms = set(positions.keys()) | {e[1] for e in pending_entries}
                slots_to_queue = max_slots - projected_occ
                queued = 0
                for sym, score, stop_ref, sig_c, atr14 in cands:
                    if sym in existing_syms:
                        continue
                    pending_entries.append((fill_idx, sym, stop_ref, sig_c, atr14, score))
                    existing_syms.add(sym)
                    queued += 1
                    if queued >= slots_to_queue:
                        break

        # 7. Daily MTM
        mtm = free_cash + sum(amt for _, amt in pending_cash)
        for sym, pos in positions.items():
            c_px = panel[sym]["Close"][d]
            mtm += pos["qty"] * (c_px if not np.isnan(c_px) else pos["entry_px_raw"])
        equity_curve.append((all_dates[d], mtm))

    return pd.DataFrame(trades), pd.DataFrame(equity_curve, columns=["Date", "Equity"]).set_index("Date")


# ==============================================================================
# 6. BENCHMARK: MOM_12SL (2-SLOT & 1-SLOT FOR HONEST PORTFOLIO DECOMPOSITION)
# ==============================================================================
def simulate_mom_12sl(
    all_dates: pd.DatetimeIndex,
    eval_start_idx: int,
    nifty_pack: dict,
    panel: dict,
    broker: str = "angel",
    slip_bps_side: float = 20.0,
    max_slots: int = 2,
    init_cap: float = INIT_CAPITAL,
    breadth_thresh: float = 0.50,
    sl_pct: float = 0.12,
) -> tuple:
    slip = slip_bps_side / 10000.0
    n_days = len(all_dates)
    free_cash = init_cap
    pending_cash = []
    positions = {}
    pending_exits = set()
    pending_buys = []
    trades = []
    eq_rows = []

    for d in range(eval_start_idx, n_days):
        still = []
        for ud, amt in pending_cash:
            if d >= ud:
                free_cash += amt
            else:
                still.append((ud, amt))
        pending_cash = still

        for sym in list(pending_exits):
            if sym not in positions:
                continue
            o_px = panel[sym]["Open"][d]
            if np.isnan(o_px) or o_px <= 0:
                continue
            pos = positions.pop(sym)
            exec_sell = o_px * (1.0 - slip)
            sell_exec = pos["qty"] * exec_sell
            charges = calculate_cnc_charges(pos["qty"] * pos["entry_px_exec"], sell_exec, broker=broker)
            net_proc = sell_exec - charges
            net_pnl = net_proc - pos["qty"] * pos["entry_px_exec"]
            pending_cash.append((d + 1, net_proc))
            trades.append({
                "Entry_Date": all_dates[pos["entry_idx"]].strftime("%Y-%m-%d"),
                "Exit_Date": all_dates[d].strftime("%Y-%m-%d"),
                "Ticker": sym,
                "Hold_Days": d - pos["entry_idx"],
                "Gross_PnL": round((o_px - pos["entry_px_raw"]) * pos["qty"], 2),
                "Net_PnL": round(net_pnl, 2),
                "Gross_Ret_Pct": round((o_px / pos["entry_px_raw"] - 1.0) * 100.0, 2),
                "Net_Ret_Pct": round((net_pnl / (pos["qty"] * pos["entry_px_exec"])) * 100.0, 2),
                "Reason": pos["reason"],
            })
        pending_exits.clear()

        still_buys = []
        for sym in pending_buys:
            if len(positions) >= max_slots or sym in positions:
                continue
            o_px = panel[sym]["Open"][d]
            if np.isnan(o_px) or o_px <= 0:
                continue
            slots_left = max_slots - len(positions)
            alloc = free_cash / slots_left
            exec_buy = o_px * (1.0 + slip)
            qty = int(alloc // exec_buy)
            if qty < 1:
                still_buys.append(sym)
                continue
            free_cash -= qty * exec_buy
            positions[sym] = {
                "entry_idx": d,
                "entry_px_raw": o_px,
                "entry_px_exec": exec_buy,
                "qty": qty,
                "stop": o_px * (1.0 - sl_pct),
                "reason": "",
            }
        pending_buys = still_buys[:max_slots]

        for sym in list(positions.keys()):
            pos = positions[sym]
            o_px, l_px = panel[sym]["Open"][d], panel[sym]["Low"][d]
            if np.isnan(o_px) or np.isnan(l_px):
                continue
            hit, raw_x = False, 0.0
            if d > pos["entry_idx"] and o_px <= pos["stop"]:
                hit, raw_x = True, o_px
            elif l_px <= pos["stop"]:
                hit, raw_x = True, pos["stop"]
            if hit:
                positions.pop(sym)
                exec_sell = raw_x * (1.0 - slip)
                sell_exec = pos["qty"] * exec_sell
                charges = calculate_cnc_charges(pos["qty"] * pos["entry_px_exec"], sell_exec, broker=broker)
                net_proc = sell_exec - charges
                net_pnl = net_proc - pos["qty"] * pos["entry_px_exec"]
                pending_cash.append((d + 1, net_proc))
                trades.append({
                    "Entry_Date": all_dates[pos["entry_idx"]].strftime("%Y-%m-%d"),
                    "Exit_Date": all_dates[d].strftime("%Y-%m-%d"),
                    "Ticker": sym,
                    "Hold_Days": d - pos["entry_idx"],
                    "Gross_PnL": round((raw_x - pos["entry_px_raw"]) * pos["qty"], 2),
                    "Net_PnL": round(net_pnl, 2),
                    "Gross_Ret_Pct": round((raw_x / pos["entry_px_raw"] - 1.0) * 100.0, 2),
                    "Net_Ret_Pct": round((net_pnl / (pos["qty"] * pos["entry_px_exec"])) * 100.0, 2),
                    "Reason": "12% Hard SL",
                })

        is_month_end = (d == n_days - 1) or (all_dates[d].month != all_dates[d + 1].month)
        if is_month_end and d < n_days - 1:
            breadth_ok = (nifty_pack["Regime_On"][d]) and (nifty_pack["Breadth_50"][d] >= breadth_thresh)
            if not breadth_ok:
                for sym, pos in positions.items():
                    pos["reason"] = "Breadth Off"
                    pending_exits.add(sym)
                pending_buys = []
            else:
                ranked = []
                for sym, arr in panel.items():
                    c = arr["Close"][d]
                    ms = arr["Mom_Score"][d]
                    sma50 = arr["SMA50"][d]
                    turn = arr["Med_Turn_20d"][d]
                    if any(np.isnan(x) for x in (c, ms, sma50, turn)):
                        continue
                    if c >= MIN_PRICE and turn >= MIN_MED_TURNOVER_20D and c > sma50 and ms > 0:
                        ranked.append((sym, float(ms)))
                ranked.sort(key=lambda x: x[1], reverse=True)
                target_syms = [x[0] for x in ranked[:max_slots]]
                keep_rank = {x[0] for x in ranked[:max_slots * 2]}

                for sym, pos in positions.items():
                    if sym not in keep_rank:
                        pos["reason"] = "Rebalance Out"
                        pending_exits.add(sym)
                pending_buys = [s for s in target_syms if s not in positions]

        mtm = free_cash + sum(amt for _, amt in pending_cash)
        for sym, pos in positions.items():
            c_px = panel[sym]["Close"][d]
            mtm += pos["qty"] * (c_px if not np.isnan(c_px) else pos["entry_px_raw"])
        eq_rows.append((all_dates[d], mtm))

    return pd.DataFrame(trades), pd.DataFrame(eq_rows, columns=["Date", "Equity"]).set_index("Date")


# ==============================================================================
# 7. METRICS, CANARY & FULL 6-GATE REPORT
# ==============================================================================
def compute_metrics(tr_df: pd.DataFrame, eq_df: pd.DataFrame, init_cap: float = INIT_CAPITAL) -> dict:
    if eq_df.empty:
        return {"Trades": 0, "WR%": 0.0, "Hold": 0.0, "GrExp%": 0.0, "NetExp%": 0.0, "GrPF": 0.0, "NetPF": 0.0, "CAGR%": 0.0, "MaxDD%": 0.0, "Sharpe": 0.0}

    eq = eq_df["Equity"]
    n_years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.25)
    cagr = ((eq.iloc[-1] / init_cap) ** (1.0 / n_years) - 1.0) * 100.0 if eq.iloc[-1] > 0 else -99.0
    dd = ((eq / eq.cummax()) - 1.0).min() * 100.0
    dret = eq.pct_change().dropna()
    sharpe = (dret.mean() / dret.std() * np.sqrt(252)) if (len(dret) > 20 and dret.std() > 0) else 0.0

    if tr_df.empty:
        return {"Trades": 0, "WR%": 0.0, "Hold": 0.0, "GrExp%": 0.0, "NetExp%": 0.0, "GrPF": 0.0, "NetPF": 0.0, "CAGR%": round(cagr, 2), "MaxDD%": round(dd, 2), "Sharpe": round(sharpe, 2)}

    wr = (tr_df["Net_PnL"] > 0).mean() * 100.0
    hold = tr_df["Hold_Days"].mean()
    gr_exp = tr_df["Gross_Ret_Pct"].mean()
    net_exp = tr_df["Net_Ret_Pct"].mean()

    gw = tr_df[tr_df["Gross_PnL"] > 0]["Gross_PnL"].sum()
    gl = abs(tr_df[tr_df["Gross_PnL"] <= 0]["Gross_PnL"].sum())
    gr_pf = (gw / gl) if gl > 0 else (9.9 if gw > 0 else 0.0)

    nw = tr_df[tr_df["Net_PnL"] > 0]["Net_PnL"].sum()
    nl = abs(tr_df[tr_df["Net_PnL"] <= 0]["Net_PnL"].sum())
    net_pf = (nw / nl) if nl > 0 else (9.9 if nw > 0 else 0.0)

    return {
        "Trades": len(tr_df),
        "WR%": round(wr, 1),
        "Hold": round(hold, 1),
        "GrExp%": round(gr_exp, 2),
        "NetExp%": round(net_exp, 2),
        "GrPF": round(gr_pf, 2),
        "NetPF": round(net_pf, 2),
        "CAGR%": round(cagr, 2),
        "MaxDD%": round(dd, 2),
        "Sharpe": round(sharpe, 2),
    }


def trade_slice_stats(tr_df: pd.DataFrame) -> dict:
    if tr_df.empty:
        return {"Trades": 0, "WR%": 0.0, "GrExp%": 0.0, "NetExp%": 0.0, "NetPF": 0.0, "NetINR": 0.0}
    nw = tr_df[tr_df["Net_PnL"] > 0]["Net_PnL"].sum()
    nl = abs(tr_df[tr_df["Net_PnL"] <= 0]["Net_PnL"].sum())
    pf = (nw / nl) if nl > 0 else (9.9 if nw > 0 else 0.0)
    return {
        "Trades": len(tr_df),
        "WR%": round((tr_df["Net_PnL"] > 0).mean() * 100.0, 1),
        "GrExp%": round(tr_df["Gross_Ret_Pct"].mean(), 2),
        "NetExp%": round(tr_df["Net_Ret_Pct"].mean(), 2),
        "NetPF": round(pf, 2),
        "NetINR": round(tr_df["Net_PnL"].sum(), 0),
    }


def run_gbm_noise_canary(strategy_type: str, entry_delay: int = 1, seed: int = 42, **params) -> dict:
    rng = np.random.default_rng(seed)
    n_syms, n_days = 60, 1200
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    nifty_c = 15000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n_days)))
    nifty_df = pd.DataFrame({
        "Open": nifty_c, "High": nifty_c * 1.005, "Low": nifty_c * 0.995,
        "Close": nifty_c, "Volume": np.full(n_days, 1e7),
    }, index=dates)

    syn_stocks = {}
    for i in range(n_syms):
        r = rng.normal(0.0, 0.022, n_days)
        c = 500.0 * np.exp(np.cumsum(r))
        o = np.roll(c, 1) * np.exp(rng.normal(0.0, 0.005, n_days))
        o[0] = 500.0
        h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.01, n_days)))
        l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.01, n_days)))
        v = rng.lognormal(mean=13.5, sigma=0.7, size=n_days)
        syn_stocks[f"NOISE_{i:02d}"] = pd.DataFrame(
            {"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=dates
        )

    all_d, n_pack, pnl = prepare_aligned_panel(nifty_df, syn_stocks)
    n_pack["Regime_On"] = np.ones(len(all_d), dtype=bool)
    tr, eq = simulate_strategy(
        strategy_type, all_d, 260, n_pack, pnl,
        broker="angel", slip_bps_side=5.0, entry_delay=entry_delay, **params
    )
    m = compute_metrics(tr, eq)
    return {"Trades": m["Trades"], "GrPF": m["GrPF"], "NetPF": m["NetPF"], "NetExp%": m["NetExp%"]}


def main():
    print("=== 7-YEAR 6-GATE UPGRADE AUDIT (FRESH YFINANCE): EVSD T+2, LPA_LOWVOL & 1-SLOT DECOMPOSITION ===")
    nifty_df, stock_data = download_nse_daily(NSE_FO_UNIVERSE, start=START_DL)
    if len(stock_data) < 30:
        raise RuntimeError(f"Insufficient stocks downloaded ({len(stock_data)}).")

    all_dates, nifty_pack, panel = prepare_aligned_panel(nifty_df, stock_data)
    eval_start_idx = int(np.searchsorted(all_dates, pd.Timestamp(EVAL_START)))
    print(f"Audit Window: {all_dates[eval_start_idx].strftime('%Y-%m-%d')} to {all_dates[-1].strftime('%Y-%m-%d')} ({len(all_dates) - eval_start_idx} trading days)\n")

    candidates = [
        # Upgrade A: EVSD T+2 Open & Day-2 Hold Confirmation
        ("EVSD_T1_Base_EMA10",      "EVSD", 1, dict(vol_mult=3.0, trail_col="EMA10", stale_days=10, day2_confirm=False)),
        ("EVSD_T2_Open_EMA10",      "EVSD", 2, dict(vol_mult=3.0, trail_col="EMA10", stale_days=10, day2_confirm=False)),
        ("EVSD_T2_HoldLow_EMA10",   "EVSD", 1, dict(vol_mult=3.0, trail_col="EMA10", stale_days=10, day2_confirm=True)),
        ("EVSD_T2_HoldLow_EMA15",   "EVSD", 1, dict(vol_mult=3.0, trail_col="EMA15", stale_days=10, day2_confirm=True)),
        # Upgrade B: LPA_LowVol Turnover Compression
        ("LPA_LV_RSI10_A15_SMA10",  "LPA",  1, dict(rsi_thresh=10.0, atr_drop_mult=1.5, max_vol_ratio=1.0, exit_col="SMA10", max_hold=12)),
        ("LPA_LV_RSI5_A15_SMA10",   "LPA",  1, dict(rsi_thresh=5.0,  atr_drop_mult=1.5, max_vol_ratio=1.0, exit_col="SMA10", max_hold=12)),
        ("LPA_LV_RSI5_A20_SMA15",   "LPA",  1, dict(rsi_thresh=5.0,  atr_drop_mult=2.0, max_vol_ratio=1.0, exit_col="SMA15", max_hold=15)),
        ("LPA_LV_RSI10_A20_SMA15",  "LPA",  1, dict(rsi_thresh=10.0, atr_drop_mult=2.0, max_vol_ratio=1.0, exit_col="SMA15", max_hold=15)),
    ]

    g1_rows = []
    primary_results = {}

    for label, stype, edelay, prm in candidates:
        for cost_tag, broker, bps in [("Angel_5bps", "angel", 5.0), ("Angel_20bps", "angel", 20.0), ("Zero_20bps", "zero", 20.0)]:
            tr, eq = simulate_strategy(stype, all_dates, eval_start_idx, nifty_pack, panel, broker=broker, slip_bps_side=bps, entry_delay=edelay, **prm)
            m = compute_metrics(tr, eq)
            m["Strategy"] = label
            m["Cost_Model"] = cost_tag
            g1_rows.append(m)
            if cost_tag == "Angel_20bps":
                primary_results[label] = (stype, edelay, prm, tr, eq, m)
                if not tr.empty:
                    tr.to_csv(f"Audit_V2_{label}_Angel20bps.csv", index=False)

    g1_cols = ["Strategy", "Cost_Model", "Trades", "WR%", "Hold", "GrExp%", "NetExp%", "GrPF", "NetPF", "CAGR%", "MaxDD%", "Sharpe"]
    print("================ GATE 1: 7-YR UPGRADE EXPECTANCY & FRICTION MATRIX (₹50k, 2 SLOTS) ================")
    print(pd.DataFrame(g1_rows)[g1_cols].to_string(index=False))

    g234_rows = []
    for label, (stype, edelay, prm, tr, eq, m) in primary_results.items():
        if tr.empty:
            continue
        p1 = trade_slice_stats(tr[tr["Entry_Date"] < SPLIT_DATE])
        p2 = trade_slice_stats(tr[tr["Entry_Date"] >= SPLIT_DATE])
        ex3 = trade_slice_stats(tr.sort_values("Net_PnL", ascending=False).iloc[3:]) if len(tr) > 3 else trade_slice_stats(pd.DataFrame())
        tr_dplus, eq_dplus = simulate_strategy(stype, all_dates, eval_start_idx, nifty_pack, panel, broker="angel", slip_bps_side=20.0, entry_delay=edelay + 1, **prm)
        m_dplus = compute_metrics(tr_dplus, eq_dplus)

        g234_rows.append({
            "Strategy": label,
            "19_23_N": p1["Trades"], "19_23_PF": p1["NetPF"], "19_23_Exp%": p1["NetExp%"],
            "24_26_N": p2["Trades"], "24_26_PF": p2["NetPF"], "24_26_Exp%": p2["NetExp%"],
            "exTop3_PF": ex3["NetPF"], "exTop3_Exp%": ex3["NetExp%"],
            "Plus1d_PF": m_dplus["NetPF"], "Plus1d_CAGR%": m_dplus["CAGR%"],
        })

    print("\n================ GATES 2, 3 & 4: SURVIVORSHIP SPLIT, EX-TOP3 & +1D DELAY (ANGEL 20bps) ================")
    print(pd.DataFrame(g234_rows).to_string(index=False))

    evsd_grid = []
    for vm in [2.5, 3.0, 3.5]:
        for tc in ["EMA10", "EMA15", "SMA20"]:
            tr, eq = simulate_strategy("EVSD", all_dates, eval_start_idx, nifty_pack, panel, broker="angel", slip_bps_side=20.0, entry_delay=1, vol_mult=vm, trail_col=tc, day2_confirm=True)
            m = compute_metrics(tr, eq)
            evsd_grid.append({"VolMult": vm, "Trail": tc, "Trades": m["Trades"], "NetPF": m["NetPF"], "CAGR%": m["CAGR%"], "MaxDD%": m["MaxDD%"], "Sharpe": m["Sharpe"]})

    lpa_grid = []
    for rt in [5.0, 10.0, 15.0]:
        for ad in [1.5, 2.0]:
            for ec, mh in [("SMA10", 12), ("SMA15", 15)]:
                tr, eq = simulate_strategy("LPA", all_dates, eval_start_idx, nifty_pack, panel, broker="angel", slip_bps_side=20.0, rsi_thresh=rt, atr_drop_mult=ad, max_vol_ratio=1.0, exit_col=ec, max_hold=mh)
                m = compute_metrics(tr, eq)
                lpa_grid.append({"RSI2<": rt, "ATR>=": ad, "Exit": ec, "Trades": m["Trades"], "GrPF": m["GrPF"], "NetPF": m["NetPF"], "CAGR%": m["CAGR%"], "Sharpe": m["Sharpe"]})

    print("\n================ GATE 5A: EVSD_T2_HoldLow PARAMETER PLATEAU (ANGEL 20bps) ================")
    print(pd.DataFrame(evsd_grid).to_string(index=False))

    print("\n================ GATE 5B: LPA_LowVol PARAMETER PLATEAU (ANGEL 20bps) ================")
    print(pd.DataFrame(lpa_grid).to_string(index=False))

    evsd_keys = ["EVSD_T2_Open_EMA10", "EVSD_T2_HoldLow_EMA10", "EVSD_T2_HoldLow_EMA15"]
    lpa_keys = ["LPA_LV_RSI10_A15_SMA10", "LPA_LV_RSI5_A15_SMA10", "LPA_LV_RSI5_A20_SMA15", "LPA_LV_RSI10_A20_SMA15"]
    best_evsd_lbl = max(evsd_keys, key=lambda k: primary_results[k][5]["Sharpe"])
    best_lpa_lbl = max(lpa_keys, key=lambda k: primary_results[k][5]["Sharpe"])

    for lbl in [best_evsd_lbl, best_lpa_lbl]:
        tr = primary_results[lbl][3]
        if not tr.empty:
            tr_c = tr.copy()
            tr_c["Year"] = tr_c["Entry_Date"].str[:4]
            print(f"\n================ YEAR-BY-YEAR BREAKDOWN: {lbl} (ANGEL 20bps) ================")
            yr_rows = []
            for yr, g in tr_c.groupby("Year"):
                st = trade_slice_stats(g)
                st["Year"] = yr
                yr_rows.append(st)
            print(pd.DataFrame(yr_rows)[["Year", "Trades", "WR%", "GrExp%", "NetExp%", "NetPF", "NetINR"]].to_string(index=False))

    print("\n================ GATE 6A: GBM SYNTHETIC NOISE CANARY (EXPECT NetPF <= 1.05) ================")
    c_evsd_t2 = run_gbm_noise_canary("EVSD", entry_delay=1, vol_mult=3.0, trail_col="EMA10", day2_confirm=True)
    c_lpa_lv = run_gbm_noise_canary("LPA", entry_delay=1, rsi_thresh=5.0, atr_drop_mult=2.0, max_vol_ratio=1.0, exit_col="SMA15", max_hold=15)
    print(pd.DataFrame([{"Strategy": "EVSD_T2_HoldLow_Canary", **c_evsd_t2}, {"Strategy": "LPA_LowVol_Canary", **c_lpa_lv}]).to_string(index=False))

    print("\n================ GATE 6B: FULL 1-SLOT vs 2-SLOT PORTFOLIO DECOMPOSITION (ANGEL 20bps) ================")
    tr_mom2, eq_mom2 = simulate_mom_12sl(all_dates, eval_start_idx, nifty_pack, panel, broker="angel", slip_bps_side=20.0, max_slots=2, init_cap=INIT_CAPITAL)
    tr_mom1, eq_mom1 = simulate_mom_12sl(all_dates, eval_start_idx, nifty_pack, panel, broker="angel", slip_bps_side=20.0, max_slots=1, init_cap=INIT_CAPITAL / 2.0)

    def sleeve_row(name, tr, eq, cap, ref_ret=None):
        m = compute_metrics(tr, eq, init_cap=cap)
        ex3 = trade_slice_stats(tr.sort_values("Net_PnL", ascending=False).iloc[3:]) if (not tr.empty and len(tr) > 3) else {"NetPF": 0.0}
        corr = eq["Equity"].pct_change().corr(ref_ret) if ref_ret is not None else 1.0
        return {
            "Portfolio / Standalone": name,
            "Trades": m["Trades"],
            "NetPF": m["NetPF"],
            "exTop3_PF": ex3["NetPF"] if not tr.empty else np.nan,
            "CAGR%": m["CAGR%"],
            "MaxDD%": m["MaxDD%"],
            "Sharpe": m["Sharpe"],
            "Corr_Mom1": round(float(corr), 3) if pd.notna(corr) else 0.0,
        }

    mom1_ret = eq_mom1["Equity"].pct_change()
    decomp = [
        sleeve_row("Standalone: Mom_2Slot_12SL (₹50k)", tr_mom2, eq_mom2, INIT_CAPITAL, mom1_ret),
        sleeve_row("Standalone: Mom_1Slot_12SL (₹25k)", tr_mom1, eq_mom1, INIT_CAPITAL / 2.0, mom1_ret),
    ]

    for lbl in ["EVSD_T1_Base_EMA10", best_evsd_lbl, best_lpa_lbl]:
        stype, edelay, prm, _, _, _ = primary_results[lbl]
        tr_s1, eq_s1 = simulate_strategy(stype, all_dates, eval_start_idx, nifty_pack, panel, broker="angel", slip_bps_side=20.0, entry_delay=edelay, max_slots=1, init_cap=INIT_CAPITAL / 2.0, **prm)
        decomp.append(sleeve_row(f"Standalone 1-Slot: {lbl} (₹25k)", tr_s1, eq_s1, INIT_CAPITAL / 2.0, mom1_ret))

        comb_eq = pd.DataFrame({"Equity": eq_mom1["Equity"] + eq_s1["Equity"]})
        comb_tr = pd.concat([tr_mom1, tr_s1], ignore_index=True) if (not tr_mom1.empty and not tr_s1.empty) else pd.DataFrame()
        decomp.append(sleeve_row(f"BLEND 50/50: Mom_1Slot + {lbl}", comb_tr, comb_eq, INIT_CAPITAL, mom1_ret))

    print(pd.DataFrame(decomp).to_string(index=False))


if __name__ == "__main__":
    main()
