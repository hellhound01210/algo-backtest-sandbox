import os
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION (FINAL AUDIT-CLEAN PRE-PRODUCTION — FRESH YFINANCE DAILY)
# ==============================================================================
START_DL = "2018-01-01"       # 1-year warmup for SMA(200) & 12-1 momentum
EVAL_START = "2019-01-01"     # 7+ year evaluation window (2019-2026)
SPLIT_DATE = "2024-01-01"     # 2019-2023 vs 2024-2026 (low survivorship risk)

INIT_CAPITAL = 50000.0
MIN_PRICE = 100.0
MIN_MED_TURNOVER_20D = 2e8    # Trailing 20-day median rupee turnover >= ₹20 Cr
MAX_SINGLE_DAY_JUMP = 0.35    # Bad-tick / unadjusted split guard
MIN_SLOT_FILL_RATIO = 0.60    # STUB-CASH FIX: require >= 60% of target slot size to buy
MIN_ABS_SLOT_INR = 5000.0     # Hard floor to prevent micro-position DP drag

# 142 Liquid NSE F&O Cash Equities (affordability filtered dynamically vs live slot budget)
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
# 2. EXACT 2026 INDIAN CHARGES (UPFRONT BUY LEG, CNC SELL LEG & SAME-DAY MIS)
# ==============================================================================
def calc_cnc_buy_charges(buy_val: float, broker: str = "angel") -> float:
    if buy_val <= 0:
        return 0.0
    brok = max(5.0, min(20.0, buy_val * 0.001)) if broker == "angel" else 0.0
    stt = round(buy_val * 0.001)
    txn = buy_val * 0.0000307
    sebi = buy_val * 0.000001
    stamp = round(buy_val * 0.00015)
    gst = 0.18 * (brok + txn + sebi)
    return float(brok + stt + txn + sebi + stamp + gst)


def calc_cnc_sell_charges(sell_val: float, broker: str = "angel") -> float:
    if sell_val <= 0:
        return 0.0
    brok = max(5.0, min(20.0, sell_val * 0.001)) if broker == "angel" else 0.0
    dp_base = 20.0 if broker == "angel" else 13.0
    stt = round(sell_val * 0.001)
    txn = sell_val * 0.0000307
    sebi = sell_val * 0.000001
    gst = 0.18 * (brok + txn + sebi + dp_base)
    return float(brok + stt + txn + sebi + dp_base + gst)


def calc_mis_roundtrip_charges(buy_val: float, sell_val: float, broker: str = "angel") -> float:
    """Exact intraday charges when a CNC position hits Hard Stop on Entry Day (Hold_Days == 0)."""
    turnover = buy_val + sell_val
    if turnover <= 0:
        return 0.0
    if broker == "angel":
        b1 = max(5.0, min(20.0, buy_val * 0.001))
        b2 = max(5.0, min(20.0, sell_val * 0.001))
        brok = b1 + b2
    else:
        b1 = min(20.0, buy_val * 0.0003)
        b2 = min(20.0, sell_val * 0.0003)
        brok = b1 + b2
    stt = round(sell_val * 0.00025)
    txn = turnover * 0.0000307
    sebi = turnover * 0.000001
    stamp = round(buy_val * 0.00003)
    gst = 0.18 * (brok + txn + sebi)
    return float(brok + stt + txn + sebi + stamp + gst)


def size_shares_with_upfront_fees(alloc: float, exec_buy: float, broker: str) -> tuple:
    """Finds max integer shares such that qty * exec_buy + buy_charges <= alloc."""
    qty = int(alloc // exec_buy)
    while qty > 0:
        bval = qty * exec_buy
        bchg = calc_cnc_buy_charges(bval, broker=broker)
        if bval + bchg <= alloc:
            return qty, bval, bchg
        qty -= 1
    return 0, 0.0, 0.0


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
    failed_syms, short_syms = [], []
    for sym in symbols:
        tk = f"{sym}.NS"
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if tk not in raw.columns.get_level_values(0):
                    failed_syms.append(sym)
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
            elif len(df) > 0:
                short_syms.append(f"{sym}({len(df)}b)")
            else:
                failed_syms.append(sym)
        except Exception:
            failed_syms.append(sym)

    print(f"Loaded Nifty 50 ({len(nifty_df)} bars) + {len(stock_data)}/{len(symbols)} valid NSE equities.")
    if failed_syms:
        print(f"  [Failed Download]: {', '.join(failed_syms)}")
    if short_syms:
        print(f"  [Short History <260b]: {', '.join(short_syms)}")
    return nifty_df, stock_data


def enrich_stock_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    prev_c = c.shift(1)

    df["Ret_1d"] = c / prev_c - 1.0
    df["Prior_20d_Ret"] = c.shift(1) / c.shift(21) - 1.0
    df["Bad_Tick"] = df["Ret_1d"].abs() > MAX_SINGLE_DAY_JUMP

    df["Turnover"] = c * v
    df["Med_Turn_20d"] = df["Turnover"].rolling(20, min_periods=15).median()
    df["Avg_Vol_20d"] = v.shift(1).rolling(20, min_periods=15).mean()
    df["Vol_Ratio"] = v / df["Avg_Vol_20d"].replace(0.0, np.nan)

    df["EMA10"] = c.ewm(span=10, adjust=False).mean()
    df["EMA15"] = c.ewm(span=15, adjust=False).mean()
    df["SMA20"] = c.rolling(20).mean()
    df["SMA50"] = c.rolling(50).mean()
    df["High_20d_Prior"] = c.shift(1).rolling(20, min_periods=20).max()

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
        "Open", "High", "Low", "Close", "Volume", "Ret_1d",
        "Prior_20d_Ret", "Bad_Tick", "Med_Turn_20d", "Vol_Ratio",
        "EMA10", "EMA15", "SMA20", "SMA50", "High_20d_Prior", "Mom_Score",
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
# 4. EXPLICIT EVSD T+2 SIGNAL ENGINE (EVALUATED ON DAY t CLOSE -> FILLED t+1 OPEN)
# ==============================================================================
def get_evsd_explicit_candidates(
    t: int, panel: dict, nifty_pack: dict,
    max_affordable_px: float,
    vol_mult: float = 3.0, min_ret: float = 0.04, max_ret: float = 0.08,
    max_prior_20d: float = 0.15, entry_mode: str = "T2_Explicit",
    require_hold_low: bool = True, max_2d_ext: float = 0.03,
    use_macro_gate: bool = True,
) -> list:
    if use_macro_gate and not nifty_pack["Regime_On"][t]:
        return []

    lag = 0 if entry_mode == "T1" else (1 if entry_mode == "T2_Explicit" else 2)
    sig_idx = t - lag
    if sig_idx < 25:
        return []

    cands = []
    for sym, arr in panel.items():
        c, h, l = arr["Close"][sig_idx], arr["High"][sig_idx], arr["Low"][sig_idx]
        c_now = arr["Close"][t]
        if any(np.isnan(x) for x in (c, h, l, c_now)) or c < MIN_PRICE or c_now > max_affordable_px:
            continue
        if arr["Bad_Tick"][sig_idx] == 1.0:
            continue
        if np.isnan(arr["Med_Turn_20d"][sig_idx]) or arr["Med_Turn_20d"][sig_idx] < MIN_MED_TURNOVER_20D:
            continue

        vr = arr["Vol_Ratio"][sig_idx]
        ret1 = arr["Ret_1d"][sig_idx]
        pr20 = arr["Prior_20d_Ret"][sig_idx]
        h20 = arr["High_20d_Prior"][sig_idx]
        sma50 = arr["SMA50"][sig_idx]
        if any(np.isnan(x) for x in (vr, ret1, pr20, h20, sma50)):
            continue

        if c >= h and ret1 >= 0.095:
            continue

        rng = max(h - l, 1e-6)
        if ((h - c) / rng) > 0.30:
            continue

        if not (
            vr >= vol_mult
            and (min_ret <= ret1 <= max_ret)
            and (c > h20)
            and (c > sma50)
            and (pr20 < max_prior_20d)
        ):
            continue

        valid_mid = True
        for mid_i in range(sig_idx + 1, t + 1):
            c_mid = arr["Close"][mid_i]
            if np.isnan(c_mid) or arr["Bad_Tick"][mid_i] == 1.0:
                valid_mid = False
                break
            if require_hold_low and c_mid <= l:
                valid_mid = False
                break
        if not valid_mid:
            continue

        cands.append((sym, float(vr), float(l), float(c), float(c_now)))

    cands.sort(key=lambda x: x[1], reverse=True)
    return cands


# ==============================================================================
# 5. STATEFUL SLEEVE ENGINE (SPLIT OPEN PHASE FOR LIVE PRE-BUY REBALANCE SWEEP)
# ==============================================================================
class SleeveEngine:
    def __init__(
        self, name: str, kind: str, max_slots: int, init_cap: float,
        broker: str = "angel", slip_bps_side: float = 20.0, **params
    ):
        self.name = name
        self.kind = kind
        self.max_slots = max_slots
        self.init_cap = init_cap
        self.broker = broker
        self.slip = slip_bps_side / 10000.0
        self.params = params

        self.free_cash = float(init_cap)
        self.pending_cash = []
        self.positions = {}
        self.pending_entries = []
        self.pending_buys = []
        self.pending_exits = set()

        self.trades = []
        self.stub_skips = 0
        self.overlap_blocks = 0

    def total_mtm(self, d: int, panel: dict, px_col: str = "Close") -> float:
        mtm = self.free_cash + sum(amt for _, amt in self.pending_cash)
        for sym, pos in self.positions.items():
            px = panel[sym][px_col][d]
            mtm += pos["qty"] * (px if (not np.isnan(px) and px > 0) else pos["entry_px_raw"])
        return float(mtm)

    def _close_position(self, d: int, sym: str, raw_exit: float, reason: str, all_dates: pd.DatetimeIndex):
        pos = self.positions.pop(sym)
        hold_days = d - pos["entry_idx"]
        exec_sell = raw_exit * (1.0 - self.slip)
        buy_val_exec = pos["buy_val_exec"]
        buy_chg = pos["buy_charges"]
        sell_val_exec = pos["qty"] * exec_sell

        if hold_days == 0:
            total_chg = calc_mis_roundtrip_charges(buy_val_exec, sell_val_exec, broker=self.broker)
            net_proceeds = sell_val_exec + buy_chg - total_chg
        else:
            sell_chg = calc_cnc_sell_charges(sell_val_exec, broker=self.broker)
            total_chg = buy_chg + sell_chg
            net_proceeds = sell_val_exec - sell_chg

        gross_pnl = (raw_exit - pos["entry_px_raw"]) * pos["qty"]
        slip_cost = (pos["entry_px_exec"] - pos["entry_px_raw"]) * pos["qty"] + (raw_exit - exec_sell) * pos["qty"]
        total_out = buy_val_exec + buy_chg
        net_pnl = net_proceeds - total_out

        self.pending_cash.append((d + 1, net_proceeds))
        self.trades.append({
            "Sleeve": self.name,
            "Entry_Date": all_dates[pos["entry_idx"]].strftime("%Y-%m-%d"),
            "Exit_Date": all_dates[d].strftime("%Y-%m-%d"),
            "Ticker": sym,
            "Hold_Days": hold_days,
            "Entry_Px": round(pos["entry_px_exec"], 2),
            "Exit_Px": round(exec_sell, 2),
            "Qty": pos["qty"],
            "Deployed_INR": round(total_out, 2),
            "Gross_PnL": round(gross_pnl, 2),
            "Charges": round(total_chg, 2),
            "Slip_Cost": round(slip_cost, 2),
            "Net_PnL": round(net_pnl, 2),
            "Gross_Ret_Pct": round((raw_exit / pos["entry_px_raw"] - 1.0) * 100.0, 2),
            "Net_Ret_Pct": round((net_pnl / total_out) * 100.0, 2),
            "Reason": reason,
        })

    def step_settle_and_exits(self, d: int, all_dates: pd.DatetimeIndex, panel: dict):
        """Phase 1 of Day d Open: unlock T+1 settled cash and execute scheduled Open exits."""
        still_cash = []
        for unlock_d, amt in self.pending_cash:
            if d >= unlock_d:
                self.free_cash += amt
            else:
                still_cash.append((unlock_d, amt))
        self.pending_cash = still_cash

        for sym in list(self.pending_exits):
            if sym not in self.positions:
                continue
            o_px = panel[sym]["Open"][d]
            if np.isnan(o_px) or o_px <= 0:
                continue
            reason = self.positions[sym]["exit_reason"]
            self._close_position(d, sym, float(o_px), reason, all_dates)
        self.pending_exits.clear()

    def step_entries_and_stops(
        self, d: int, all_dates: pd.DatetimeIndex, panel: dict, blocked_syms: set | None = None
    ):
        """Phase 2 of Day d: execute Open entries (stub-protected & overlap-protected) + intraday stops."""
        blocked = blocked_syms or set()
        mtm_open = self.total_mtm(d, panel, px_col="Open")
        min_req_alloc = max(MIN_ABS_SLOT_INR, MIN_SLOT_FILL_RATIO * (mtm_open / self.max_slots))

        if self.kind == "EVSD":
            max_2d_ext = self.params.get("max_2d_ext", 0.03)
            for sym, stop_ref, shock_close, prev_c_t, score in self.pending_entries:
                if len(self.positions) >= self.max_slots or sym in self.positions:
                    continue
                if sym in blocked:
                    self.overlap_blocks += 1
                    continue
                arr = panel[sym]
                o_px, h_px, l_px = arr["Open"][d], arr["High"][d], arr["Low"][d]
                if any(np.isnan(x) for x in (o_px, h_px, l_px)) or o_px <= 0:
                    continue
                if o_px == h_px == l_px:
                    continue
                if (o_px / shock_close - 1.0) > max_2d_ext:
                    continue
                if (o_px / prev_c_t - 1.0) > 0.03:
                    continue
                if o_px <= stop_ref or (o_px - stop_ref) / o_px > 0.09:
                    continue

                open_slots = self.max_slots - len(self.positions)
                alloc = self.free_cash / open_slots
                if alloc < min_req_alloc:
                    self.stub_skips += 1
                    continue

                exec_buy = o_px * (1.0 + self.slip)
                qty, bval, bchg = size_shares_with_upfront_fees(alloc, exec_buy, self.broker)
                if qty < 1:
                    continue
                self.free_cash -= (bval + bchg)
                self.positions[sym] = {
                    "entry_idx": d,
                    "entry_px_raw": float(o_px),
                    "entry_px_exec": float(exec_buy),
                    "qty": qty,
                    "buy_val_exec": bval,
                    "buy_charges": bchg,
                    "stop": float(stop_ref),
                    "exit_reason": "",
                }
            self.pending_entries = []
        else:
            sl_pct = self.params.get("sl_pct", 0.12)
            still_buys = []
            for sym, exp_d in self.pending_buys:
                if d > exp_d:
                    continue
                if len(self.positions) >= self.max_slots or sym in self.positions:
                    continue
                if sym in blocked:
                    self.overlap_blocks += 1
                    continue
                o_px = panel[sym]["Open"][d]
                if np.isnan(o_px) or o_px <= 0:
                    still_buys.append((sym, exp_d))
                    continue
                open_slots = self.max_slots - len(self.positions)
                alloc = self.free_cash / open_slots
                if alloc < min_req_alloc:
                    self.stub_skips += 1
                    still_buys.append((sym, exp_d))
                    continue

                exec_buy = o_px * (1.0 + self.slip)
                qty, bval, bchg = size_shares_with_upfront_fees(alloc, exec_buy, self.broker)
                if qty < 1:
                    continue
                self.free_cash -= (bval + bchg)
                self.positions[sym] = {
                    "entry_idx": d,
                    "entry_px_raw": float(o_px),
                    "entry_px_exec": float(exec_buy),
                    "qty": qty,
                    "buy_val_exec": bval,
                    "buy_charges": bchg,
                    "stop": float(o_px * (1.0 - sl_pct)),
                    "exit_reason": "",
                }
            self.pending_buys = still_buys[:self.max_slots * 3]

        # Gap-aware hard stop check
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            arr = panel[sym]
            o_px, l_px, c_px = arr["Open"][d], arr["Low"][d], arr["Close"][d]
            if any(np.isnan(x) for x in (o_px, l_px, c_px)):
                continue
            stop_px = pos["stop"]
            hit, raw_x, reason = False, 0.0, ""
            if d > pos["entry_idx"] and o_px <= stop_px:
                hit, raw_x, reason = True, float(o_px), "Gap-Through Stop"
            elif l_px <= stop_px:
                hit, raw_x, reason = True, float(stop_px), ("12% Hard SL" if self.kind == "MOM" else "Hard Stop")
            if hit:
                self._close_position(d, sym, raw_x, reason, all_dates)

    def step_eod_signals(
        self, d: int, n_days: int, all_dates: pd.DatetimeIndex, nifty_pack: dict,
        panel: dict, blocked_syms: set | None = None
    ):
        if d >= n_days - 1:
            return
        blocked = blocked_syms or set()
        mtm_now = self.total_mtm(d, panel)
        slot_budget = mtm_now / self.max_slots
        # Dynamic affordability cap prevents MRF/PAGEIND/BOSCHLTD dead-cash lock on ₹25k slots
        max_affordable_px = slot_budget / 1.05

        if self.kind == "EVSD":
            trail_col = self.params.get("trail_col", "EMA10")
            stale_days = self.params.get("stale_days", 10)
            for sym, pos in self.positions.items():
                hold_days = d - pos["entry_idx"]
                if hold_days < 1:
                    continue
                arr = panel[sym]
                c_px = arr["Close"][d]
                if np.isnan(c_px):
                    continue
                t_val = arr[trail_col][d]
                if not np.isnan(t_val) and c_px < t_val:
                    pos["exit_reason"] = f"Trail < {trail_col}"
                    self.pending_exits.add(sym)
                elif hold_days >= stale_days and c_px < pos["entry_px_raw"]:
                    pos["exit_reason"] = f"Stale Underwater ({stale_days}d)"
                    self.pending_exits.add(sym)

            settled_next = self.free_cash + sum(amt for ud, amt in self.pending_cash if ud <= d + 1)
            min_req = max(MIN_ABS_SLOT_INR, MIN_SLOT_FILL_RATIO * slot_budget)
            projected_occ = len(self.positions) - len(self.pending_exits)
            if projected_occ < self.max_slots and settled_next >= min_req:
                cands = get_evsd_explicit_candidates(
                    d, panel, nifty_pack,
                    max_affordable_px=max_affordable_px,
                    vol_mult=self.params.get("vol_mult", 3.0),
                    min_ret=self.params.get("min_ret", 0.04),
                    max_ret=self.params.get("max_ret", 0.08),
                    max_prior_20d=self.params.get("max_prior_20d", 0.15),
                    entry_mode=self.params.get("entry_mode", "T2_Explicit"),
                    require_hold_low=self.params.get("require_hold_low", True),
                    max_2d_ext=self.params.get("max_2d_ext", 0.03),
                    use_macro_gate=self.params.get("use_macro_gate", True),
                )
                existing = set(self.positions.keys()) | blocked
                queued = []
                for tup in cands:
                    if tup[0] in existing:
                        continue
                    queued.append((tup[0], tup[2], tup[3], tup[4], tup[1]))
                    if len(queued) >= (self.max_slots - projected_occ) * 3:
                        break
                self.pending_entries = queued
        else:
            is_month_end = (all_dates[d].month != all_dates[d + 1].month)
            if is_month_end:
                breadth_thresh = self.params.get("breadth_thresh", 0.50)
                breadth_ok = bool(nifty_pack["Regime_On"][d]) and (nifty_pack["Breadth_50"][d] >= breadth_thresh)
                if not breadth_ok:
                    for sym, pos in self.positions.items():
                        pos["exit_reason"] = "Breadth Off"
                        self.pending_exits.add(sym)
                    self.pending_buys = []
                else:
                    ranked = []
                    for sym, arr in panel.items():
                        c = arr["Close"][d]
                        ms = arr["Mom_Score"][d]
                        sma50 = arr["SMA50"][d]
                        turn = arr["Med_Turn_20d"][d]
                        if any(np.isnan(x) for x in (c, ms, sma50, turn)):
                            continue
                        if MIN_PRICE <= c <= max_affordable_px and turn >= MIN_MED_TURNOVER_20D and c > sma50 and ms > 0:
                            ranked.append((sym, float(ms)))
                    ranked.sort(key=lambda x: x[1], reverse=True)
                    keep_rank = {x[0] for x in ranked[:self.max_slots * 2]}

                    for sym, pos in self.positions.items():
                        if sym not in keep_rank:
                            pos["exit_reason"] = "Rebalance Out"
                            self.pending_exits.add(sym)
                    target_cands = [x[0] for x in ranked if x[0] not in self.positions and x[0] not in blocked]
                    self.pending_buys = [(s, d + 4) for s in target_cands[:self.max_slots * 3]]


def run_single_sleeve(
    sleeve: SleeveEngine, all_dates: pd.DatetimeIndex, eval_start_idx: int,
    nifty_pack: dict, panel: dict
) -> tuple:
    n_days = len(all_dates)
    eq_rows = []
    for d in range(eval_start_idx, n_days):
        sleeve.step_settle_and_exits(d, all_dates, panel)
        sleeve.step_entries_and_stops(d, all_dates, panel)
        sleeve.step_eod_signals(d, n_days, all_dates, nifty_pack, panel)
        eq_rows.append((all_dates[d], sleeve.total_mtm(d, panel)))
    return pd.DataFrame(sleeve.trades), pd.DataFrame(eq_rows, columns=["Date", "Equity"]).set_index("Date")


def run_quarterly_rebalanced_blend(
    sleeve_a: SleeveEngine, sleeve_b: SleeveEngine,
    all_dates: pd.DatetimeIndex, eval_start_idx: int,
    nifty_pack: dict, panel: dict, weight_a: float = 0.50,
    rebalance_mode: str = "quarterly_cash",
) -> tuple:
    n_days = len(all_dates)
    eq_rows = []
    tw_ret_a, tw_ret_b = [], []
    rebal_armed = False
    rebalance_events = 0

    prev_ea_post = sleeve_a.init_cap
    prev_eb_post = sleeve_b.init_cap

    for d in range(eval_start_idx, n_days):
        # Phase 1: Unlock T+1 cash and run Open exits
        sleeve_a.step_settle_and_exits(d, all_dates, panel)
        sleeve_b.step_settle_and_exits(d, all_dates, panel)

        ea_open = sleeve_a.total_mtm(d, panel, px_col="Open")
        eb_open = sleeve_b.total_mtm(d, panel, px_col="Open")

        if rebalance_mode == "quarterly_cash" and d > eval_start_idx:
            prev_q = (all_dates[d - 1].month - 1) // 3
            curr_q = (all_dates[d].month - 1) // 3
            if curr_q != prev_q:
                rebal_armed = True

        # Phase 1.5: Live-MTM-gated pre-buy cash sweep (zero reverse-direction sweeps)
        transfer_a_to_b = 0.0
        if rebalance_mode == "quarterly_cash" and rebal_armed:
            tot_open = ea_open + eb_open
            live_imb = ea_open - (weight_a * tot_open)
            if abs(live_imb) <= 250.0:
                rebal_armed = False
            elif live_imb > 250.0 and sleeve_a.free_cash > 0:
                amt = min(live_imb, sleeve_a.free_cash)
                sleeve_a.free_cash -= amt
                sleeve_b.free_cash += amt
                transfer_a_to_b = amt
                rebalance_events += 1
                if abs(live_imb - amt) <= 250.0:
                    rebal_armed = False
            elif live_imb < -250.0 and sleeve_b.free_cash > 0:
                amt = min(-live_imb, sleeve_b.free_cash)
                sleeve_b.free_cash -= amt
                sleeve_a.free_cash += amt
                transfer_a_to_b = -amt
                rebalance_events += 1
                if abs(-live_imb - amt) <= 250.0:
                    rebal_armed = False

        # Phase 2: Entries (strict cross-sleeve deduplication) + intraday stops
        sleeve_a.step_entries_and_stops(d, all_dates, panel, blocked_syms=set(sleeve_b.positions.keys()))
        sleeve_b.step_entries_and_stops(d, all_dates, panel, blocked_syms=set(sleeve_a.positions.keys()))

        # Phase 3: EOD signals
        sleeve_a.step_eod_signals(d, n_days, all_dates, nifty_pack, panel, blocked_syms=set(sleeve_b.positions.keys()))
        sleeve_b.step_eod_signals(
            d, n_days, all_dates, nifty_pack, panel,
            blocked_syms=set(sleeve_a.positions.keys()) | {s for s, _ in sleeve_a.pending_buys}
        )

        # True cash-flow-adjusted daily time-weighted returns
        ea_post = sleeve_a.total_mtm(d, panel)
        eb_post = sleeve_b.total_mtm(d, panel)
        denom_a = prev_ea_post - transfer_a_to_b
        denom_b = prev_eb_post + transfer_a_to_b
        tw_ret_a.append((ea_post / denom_a - 1.0) if denom_a > 0 else 0.0)
        tw_ret_b.append((eb_post / denom_b - 1.0) if denom_b > 0 else 0.0)
        prev_ea_post, prev_eb_post = ea_post, eb_post

        eq_rows.append((all_dates[d], ea_post + eb_post, ea_post, eb_post))

    eq_df = pd.DataFrame(eq_rows, columns=["Date", "Equity", "Eq_A", "Eq_B"]).set_index("Date")
    corr_tw = pd.Series(tw_ret_a).corr(pd.Series(tw_ret_b))
    tr_df = pd.DataFrame(sleeve_a.trades + sleeve_b.trades)
    if not tr_df.empty:
        tr_df = tr_df.sort_values("Entry_Date").reset_index(drop=True)
    ov_blocks = sleeve_a.overlap_blocks + sleeve_b.overlap_blocks
    return tr_df, eq_df, rebalance_events, (round(float(corr_tw), 3) if pd.notna(corr_tw) else 0.0), ov_blocks


# ==============================================================================
# 6. METRICS (EQUAL-WEIGHTED PCT PF, EX-TOP 5% PCT, CALMAR, YEAR-BY-YEAR, CANARY)
# ==============================================================================
def pct_pf(ret_series: pd.Series) -> float:
    if ret_series.empty:
        return 0.0
    gw = ret_series[ret_series > 0].sum()
    gl = abs(ret_series[ret_series <= 0].sum())
    return round(float(gw / gl), 2) if gl > 0 else (9.9 if gw > 0 else 0.0)


def rupee_pf(pnl_series: pd.Series) -> float:
    if pnl_series.empty:
        return 0.0
    gw = pnl_series[pnl_series > 0].sum()
    gl = abs(pnl_series[pnl_series <= 0].sum())
    return round(float(gw / gl), 2) if gl > 0 else (9.9 if gw > 0 else 0.0)


def compute_full_metrics(tr_df: pd.DataFrame, eq_df: pd.DataFrame, init_cap: float = INIT_CAPITAL) -> dict:
    eq = eq_df["Equity"]
    n_years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.25)
    cagr = ((eq.iloc[-1] / init_cap) ** (1.0 / n_years) - 1.0) * 100.0 if eq.iloc[-1] > 0 else -99.0
    max_dd = ((eq / eq.cummax()) - 1.0).min() * 100.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0
    dret = eq.pct_change().dropna()
    sharpe = (dret.mean() / dret.std() * np.sqrt(252)) if (len(dret) > 20 and dret.std() > 0) else 0.0

    if tr_df.empty:
        return {
            "Trades": 0, "WR%": 0.0, "NetExp%": 0.0, "PctPF": 0.0,
            "exT5%_PF": 0.0, "exT5%_Exp": 0.0, "RupeePF": 0.0,
            "CAGR%": round(cagr, 2), "MaxDD%": round(max_dd, 2),
            "Sharpe": round(sharpe, 2), "Calmar": round(calmar, 2),
        }

    k_drop = max(3, int(np.ceil(len(tr_df) * 0.05)))
    ex_top = tr_df.sort_values("Net_Ret_Pct", ascending=False).iloc[k_drop:] if len(tr_df) > k_drop else pd.DataFrame()

    return {
        "Trades": len(tr_df),
        "WR%": round((tr_df["Net_PnL"] > 0).mean() * 100.0, 1),
        "NetExp%": round(tr_df["Net_Ret_Pct"].mean(), 2),
        "PctPF": pct_pf(tr_df["Net_Ret_Pct"]),
        "exT5%_PF": pct_pf(ex_top["Net_Ret_Pct"]) if not ex_top.empty else 0.0,
        "exT5%_Exp": round(ex_top["Net_Ret_Pct"].mean(), 2) if not ex_top.empty else 0.0,
        "RupeePF": rupee_pf(tr_df["Net_PnL"]),
        "CAGR%": round(cagr, 2),
        "MaxDD%": round(max_dd, 2),
        "Sharpe": round(sharpe, 2),
        "Calmar": round(calmar, 2),
    }


def annual_equity_returns(eq_series: pd.Series, init_cap: float = INIT_CAPITAL) -> dict:
    """Exact calendar-year % return anchored to init_cap on Day 0 (includes Day-1 P&L)."""
    out = {}
    years = sorted(eq_series.index.year.unique())
    prev_end = float(init_cap)
    for yr in years:
        sub = eq_series[eq_series.index.year == yr]
        if sub.empty:
            continue
        end_val = float(sub.iloc[-1])
        out[str(yr)] = round((end_val / prev_end - 1.0) * 100.0, 1)
        prev_end = end_val
    return out


def run_gbm_noise_canary(seed: int = 42, **evsd_params) -> dict:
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
    slv = SleeveEngine("EVSD_Canary", "EVSD", max_slots=2, init_cap=INIT_CAPITAL, broker="angel", slip_bps_side=5.0, **evsd_params)
    tr, eq = run_single_sleeve(slv, all_d, 260, n_pack, pnl)
    m = compute_full_metrics(tr, eq)
    return {"Trades": m["Trades"], "PctPF": m["PctPF"], "RupeePF": m["RupeePF"], "NetExp%": m["NetExp%"]}


def main():
    print("=== AUDIT-CLEAN PRE-PRODUCTION: NIFTY 50 vs MOM_12SL vs EXPLICIT EVSD_T2 & QUARTERLY BLEND ===")
    nifty_df, stock_data = download_nse_daily(NSE_FO_UNIVERSE, start=START_DL)
    if len(stock_data) < 30:
        raise RuntimeError(f"Insufficient stocks downloaded ({len(stock_data)}).")

    all_dates, nifty_pack, panel = prepare_aligned_panel(nifty_df, stock_data)
    eval_start_idx = int(np.searchsorted(all_dates, pd.Timestamp(EVAL_START)))
    eval_dates = all_dates[eval_start_idx:]
    print(f"Audit Window: {eval_dates[0].strftime('%Y-%m-%d')} to {eval_dates[-1].strftime('%Y-%m-%d')} ({len(eval_dates)} trading days)\n")

    nifty_eval = nifty_pack["Close"][eval_start_idx:]
    eq_nifty = pd.DataFrame(
        {"Equity": INIT_CAPITAL * (nifty_eval / nifty_eval[0])},
        index=eval_dates,
    )
    m_nifty = compute_full_metrics(pd.DataFrame(), eq_nifty, INIT_CAPITAL)

    # All 1-slot standalone sleeves run at ₹25,000 (exact apples-to-apples match to 50/50 blend)
    core_specs = [
        ("Mom_2Slot_12SL_50k",       "MOM",  2, INIT_CAPITAL,       dict(sl_pct=0.12, breadth_thresh=0.50)),
        ("Mom_1Slot_12SL_25k",       "MOM",  1, INIT_CAPITAL / 2.0, dict(sl_pct=0.12, breadth_thresh=0.50)),
        ("EVSD_T1_2Slot_50k",        "EVSD", 2, INIT_CAPITAL,       dict(entry_mode="T1",          require_hold_low=False, max_2d_ext=0.03, vol_mult=3.0, trail_col="EMA10")),
        ("EVSD_T2_Exp3_Hold_2Slot",  "EVSD", 2, INIT_CAPITAL,       dict(entry_mode="T2_Explicit", require_hold_low=True,  max_2d_ext=0.03, vol_mult=3.0, trail_col="EMA10")),
        ("EVSD_T2_Exp3_NoHd_2Slot",  "EVSD", 2, INIT_CAPITAL,       dict(entry_mode="T2_Explicit", require_hold_low=False, max_2d_ext=0.03, vol_mult=3.0, trail_col="EMA10")),
        ("EVSD_T2_Exp3_Hold_1S_25k", "EVSD", 1, INIT_CAPITAL / 2.0, dict(entry_mode="T2_Explicit", require_hold_low=True,  max_2d_ext=0.03, vol_mult=3.0, trail_col="EMA10")),
        ("EVSD_T3_Delay_2Slot",      "EVSD", 2, INIT_CAPITAL,       dict(entry_mode="T3_Explicit", require_hold_low=True,  max_2d_ext=0.03, vol_mult=3.0, trail_col="EMA10")),
    ]

    t1_rows = [{"Strategy": "BENCHMARK: Nifty50_BH", "Broker": "Index", **m_nifty, "StubSkips": 0}]
    saved_eq = {"Nifty50_BH": (eq_nifty["Equity"], INIT_CAPITAL)}
    saved_tr = {}

    for label, kind, slots, cap, prm in core_specs:
        for b_tag, broker in [("Angel20", "angel"), ("Zero20", "zero")]:
            slv = SleeveEngine(label, kind, max_slots=slots, init_cap=cap, broker=broker, slip_bps_side=20.0, **prm)
            tr, eq = run_single_sleeve(slv, all_dates, eval_start_idx, nifty_pack, panel)
            m = compute_full_metrics(tr, eq, init_cap=cap)
            t1_rows.append({"Strategy": label, "Broker": b_tag, **m, "StubSkips": slv.stub_skips})
            if b_tag == "Angel20":
                saved_eq[label] = (eq["Equity"], cap)
                saved_tr[label] = tr
                if not tr.empty:
                    tr.to_csv(f"PreProd_{label}_Angel20bps.csv", index=False)

    t1_cols = ["Strategy", "Broker", "Trades", "WR%", "NetExp%", "PctPF", "exT5%_PF", "CAGR%", "MaxDD%", "Sharpe", "Calmar", "StubSkips"]
    print("================ 1. AUDIT-CLEAN BENCHMARK & SLEEVE SCORECARD (20bps/SIDE SLIPPAGE) ================")
    print(pd.DataFrame(t1_rows)[t1_cols].to_string(index=False))

    g2_rows = []
    for label in ["Mom_2Slot_12SL_50k", "Mom_1Slot_12SL_25k", "EVSD_T1_2Slot_50k", "EVSD_T2_Exp3_Hold_2Slot", "EVSD_T2_Exp3_NoHd_2Slot", "EVSD_T2_Exp3_Hold_1S_25k"]:
        tr = saved_tr.get(label, pd.DataFrame())
        if tr.empty:
            continue
        p1 = tr[tr["Entry_Date"] < SPLIT_DATE]
        p2 = tr[tr["Entry_Date"] >= SPLIT_DATE]
        g2_rows.append({
            "Strategy": label,
            "19_23_N": len(p1), "19_23_PctPF": pct_pf(p1["Net_Ret_Pct"]), "19_23_Exp%": round(p1["Net_Ret_Pct"].mean(), 2) if not p1.empty else 0.0,
            "24_26_N": len(p2), "24_26_PctPF": pct_pf(p2["Net_Ret_Pct"]), "24_26_Exp%": round(p2["Net_Ret_Pct"].mean(), 2) if not p2.empty else 0.0,
        })
    print("\n================ 2. SURVIVORSHIP SPLIT (2019-2023 vs 2024-2026, EQUAL-WEIGHTED PCT PF, ANGEL 20bps) ================")
    print(pd.DataFrame(g2_rows).to_string(index=False))

    p5a_rows = []
    for vm in [2.5, 3.0, 3.5]:
        for tc in ["EMA10", "EMA15", "SMA20"]:
            slv = SleeveEngine("G5A", "EVSD", max_slots=2, init_cap=INIT_CAPITAL, broker="angel", slip_bps_side=20.0,
                               entry_mode="T2_Explicit", require_hold_low=True, max_2d_ext=0.03, vol_mult=vm, trail_col=tc)
            tr, eq = run_single_sleeve(slv, all_dates, eval_start_idx, nifty_pack, panel)
            m = compute_full_metrics(tr, eq, INIT_CAPITAL)
            p5a_rows.append({"VolMult": vm, "Trail": tc, "Trades": m["Trades"], "PctPF": m["PctPF"], "exT5%_PF": m["exT5%_PF"], "CAGR%": m["CAGR%"], "MaxDD%": m["MaxDD%"], "Sharpe": m["Sharpe"]})

    print("\n================ 3A. GATE 5 PLATEAU ON EXPLICIT EVSD_T2 (VolMult x Trail @ max_2d_ext=3%, ANGEL 20bps) ================")
    print(pd.DataFrame(p5a_rows).to_string(index=False))

    p5b_rows = []
    for ext in [0.02, 0.03, 0.05]:
        for hlow in [True, False]:
            slv = SleeveEngine("G5B", "EVSD", max_slots=2, init_cap=INIT_CAPITAL, broker="angel", slip_bps_side=20.0,
                               entry_mode="T2_Explicit", require_hold_low=hlow, max_2d_ext=ext, vol_mult=3.0, trail_col="EMA10")
            tr, eq = run_single_sleeve(slv, all_dates, eval_start_idx, nifty_pack, panel)
            m = compute_full_metrics(tr, eq, INIT_CAPITAL)
            p5b_rows.append({"Max2dExt": f"+{int(ext*100)}%", "HoldLow": hlow, "Trades": m["Trades"], "PctPF": m["PctPF"], "exT5%_PF": m["exT5%_PF"], "CAGR%": m["CAGR%"], "MaxDD%": m["MaxDD%"], "Sharpe": m["Sharpe"]})

    print("\n================ 3B. GATE 5 SENSITIVITY ON EXPLICIT 2-DAY CAP (Max2dExt x HoldLow, ANGEL 20bps) ================")
    print(pd.DataFrame(p5b_rows).to_string(index=False))

    blend_rows = []
    blend_eq_map = {}

    for b_tag, broker in [("Angel20", "angel"), ("Zero20", "zero")]:
        for r_tag, r_mode in [("Unrebal_50_50", "none"), ("QtrRebal_50_50", "quarterly_cash")]:
            s_mom = SleeveEngine("Mom_1Slot", "MOM", max_slots=1, init_cap=INIT_CAPITAL / 2.0, broker=broker, slip_bps_side=20.0, sl_pct=0.12, breadth_thresh=0.50)
            s_evsd = SleeveEngine("EVSD_T2_1Slot", "EVSD", max_slots=1, init_cap=INIT_CAPITAL / 2.0, broker=broker, slip_bps_side=20.0,
                                  entry_mode="T2_Explicit", require_hold_low=True, max_2d_ext=0.03, vol_mult=3.0, trail_col="EMA10")
            tr_b, eq_b, rebal_cnt, corr_tw, ov_blocks = run_quarterly_rebalanced_blend(
                s_mom, s_evsd, all_dates, eval_start_idx, nifty_pack, panel,
                weight_a=0.50, rebalance_mode=r_mode
            )
            m_b = compute_full_metrics(tr_b, eq_b, INIT_CAPITAL)
            blend_rows.append({
                "Portfolio": f"Mom1+EVSD_T2 ({r_tag})", "Broker": b_tag,
                "Trades": m_b["Trades"], "PctPF": m_b["PctPF"], "exT5%_PF": m_b["exT5%_PF"],
                "CAGR%": m_b["CAGR%"], "MaxDD%": m_b["MaxDD%"], "Sharpe": m_b["Sharpe"],
                "Calmar": m_b["Calmar"], "Corr_TW": corr_tw, "Sweeps": rebal_cnt, "OvBlocks": ov_blocks,
            })
            if b_tag == "Angel20" and r_mode == "quarterly_cash":
                blend_eq_map["QtrRebal_Angel20"] = (eq_b["Equity"], INIT_CAPITAL)
                if not tr_b.empty:
                    tr_b.to_csv("PreProd_Blend_QtrRebal_Angel20bps.csv", index=False)
            elif b_tag == "Zero20" and r_mode == "quarterly_cash":
                blend_eq_map["QtrRebal_Zero20"] = (eq_b["Equity"], INIT_CAPITAL)

    print("\n================ 4. SYNCHRONIZED 50/50 BLENDS (DEDUPED, LIVE-GATED QUARTERLY SWEEP) ================")
    print(pd.DataFrame(blend_rows).to_string(index=False))

    yr_series = {
        "Nifty50_BH": saved_eq["Nifty50_BH"],
        "Mom_2Slot": saved_eq["Mom_2Slot_12SL_50k"],
        "Mom_1Slot25": saved_eq["Mom_1Slot_12SL_25k"],
        "EVSD_T2_2S": saved_eq["EVSD_T2_Exp3_Hold_2Slot"],
        "Blend_Qtr_AO": blend_eq_map["QtrRebal_Angel20"],
        "Blend_Qtr_ZB": blend_eq_map["QtrRebal_Zero20"],
    }
    yr_dict = {k: annual_equity_returns(eq_s, init_cap=cap_s) for k, (eq_s, cap_s) in yr_series.items()}
    yr_df = pd.DataFrame(yr_dict)
    yr_df.index.name = "Year"
    print("\n================ 5. YEAR-BY-YEAR EQUITY RETURN (%) vs NIFTY 50 (20bps SLIPPAGE) ================")
    print(yr_df.to_string())

    print("\n================ 6. GBM SYNTHETIC NOISE CANARY (EXPECT PctPF <= 1.05) ================")
    c_evsd = run_gbm_noise_canary(entry_mode="T2_Explicit", require_hold_low=True, max_2d_ext=0.03, vol_mult=3.0, trail_col="EMA10")
    print(pd.DataFrame([{"Strategy": "EVSD_T2_Explicit_Canary", **c_evsd}]).to_string(index=False))


if __name__ == "__main__":
    main()
