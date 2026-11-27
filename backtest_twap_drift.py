"""
TWAP_DRIFT_v1.0 — Post-Auction Institutional TWAP Leader Drift & 6-Gate Audit
Market: NSE Cash Equities (Intraday MIS, Long & Short Symmetric, 15m Bars)
Timeline: 09:15-10:30 Observe -> 10:30 Leader Scan -> 10:30-13:15 Pullback Trigger
          -> b+1 Open Fill -> EMA(8) Post-+1R Trail -> 15:00 Open Unconditional Flatten
"""

import argparse
import glob
import math
import os
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. NIFTY 50 MACRO-SECTOR MAP (As of Nov 2026)
# ==============================================================================
SECTOR_MAP: Dict[str, str] = {
    # Banking & Financials
    "HDFCBANK": "FIN", "ICICIBANK": "FIN", "SBIN": "FIN", "AXISBANK": "FIN",
    "KOTAKBANK": "FIN", "BAJFINANCE": "FIN", "BAJAJFINSV": "FIN", "SHRIRAMFIN": "FIN",
    "BSE": "FIN", "SBILIFE": "FIN", "HDFCLIFE": "FIN", "JIOFIN": "FIN",
    # IT
    "INFY": "IT", "TCS": "IT", "HCLTECH": "IT", "TECHM": "IT", "WIPRO": "IT",
    # Auto
    "M&M": "AUTO", "MARUTI": "AUTO", "BAJAJ-AUTO": "AUTO", "EICHERMOT": "AUTO",
    "TMPV": "AUTO", "HEROMOTOCO": "AUTO",
    # Pharma & Healthcare
    "SUNPHARMA": "PHARMA", "APOLLOHOSP": "PHARMA", "DRREDDY": "PHARMA",
    "CIPLA": "PHARMA", "MAXHEALTH": "PHARMA",
    # Metals & Mining
    "TATASTEEL": "METALS", "HINDALCO": "METALS", "JSWSTEEL": "METALS", "ADANIENT": "METALS",
    # Capital Goods & Construction
    "LT": "CAPGOODS", "BEL": "CAPGOODS",
    # Energy, Oil, Gas & Power
    "RELIANCE": "ENERGY", "NTPC": "ENERGY", "POWERGRID": "ENERGY",
    "COALINDIA": "ENERGY", "ONGC": "ENERGY",
    # FMCG & Consumer
    "ITC": "CONS", "TITAN": "CONS", "HINDUNILVR": "CONS", "ASIANPAINT": "CONS",
    "TRENT": "CONS", "NESTLEIND": "CONS", "TATACONSUM": "CONS", "ETERNAL": "CONS",
    # Infra, Cement & Services
    "ADANIPORTS": "INFRA", "ULTRACEMCO": "INFRA", "GRASIM": "INFRA", "INDIGO": "INFRA",
    # Telecom
    "BHARTIARTL": "TELECOM",
}


# ==============================================================================
# 2. EXACT NSE INTRADAY MIS COST MODEL (Effective Mar 1, 2026 — NSE/FA/73061)
#    STT (0.025%) strictly on SELL leg; Stamp Duty (0.003%) strictly on BUY leg.
# ==============================================================================
@dataclass
class MisCostConfig:
    slippage_one_way: float = 0.00040  # 4 bps each way (8 bps RT baseline)

    @staticmethod
    def buy_charges(gross_val: float) -> float:
        if gross_val <= 0:
            return 0.0
        stamp = gross_val * 0.0000300     # 0.003% Buy only
        exch = gross_val * 0.0000307      # ₹306.99 txn + ₹0.01 IPFT per crore
        sebi = gross_val * 0.0000010      # ₹10 per crore
        brok = min(20.0, gross_val * 0.0003)
        gst = 0.18 * (brok + exch + sebi)
        return stamp + exch + sebi + brok + gst

    @staticmethod
    def sell_charges(gross_val: float) -> float:
        if gross_val <= 0:
            return 0.0
        stt = round(gross_val * 0.00025)  # 0.025% Sell only, rounded to ₹1
        exch = gross_val * 0.0000307
        sebi = gross_val * 0.0000010
        brok = min(20.0, gross_val * 0.0003)
        gst = 0.18 * (brok + exch + sebi)
        return stt + exch + sebi + brok + gst


@dataclass
class TwapParams:
    tod_rvol_min: float = 1.50
    ema_period: int = 8               # Must be in {6, 8, 12} precomputed in cube
    stop_floor_atr: float = 0.35
    stop_cap_atr: float = 0.85
    move_min_atr: float = 0.35
    move_max_atr: float = 1.25
    morn_range_max_atr: float = 1.35
    max_morn_abs_ret: float = 0.06
    clv_morn_long: float = 0.60
    clv_morn_short: float = 0.40
    breadth_long: float = 0.55
    breadth_short: float = 0.45
    top_n_watchlist: int = 5
    max_slots: int = 4
    max_per_sector: int = 2
    risk_per_trade: float = 0.0050    # 0.50% DayStartEquity
    max_slot_notional_mult: float = 0.50
    max_gross_leverage: float = 2.00
    daily_kill_switch_pct: float = -0.0150
    min_ticket_inr: float = 25000.0
    delay_bars: int = 1               # 1 = b+1 Open (baseline), 2 = b+2 Open (delay audit)
    initial_capital: float = 500000.0


@dataclass
class IntradayPos:
    sym_idx: int
    symbol: str
    sector: str
    side: int                         # +1 Long, -1 Short
    entry_time: pd.Timestamp
    entry_bar_idx: int
    entry_price: float
    qty: int
    atr_prev: float
    r_unit: float
    stop: float
    best_close: float


# ==============================================================================
# 3. PARQUET LOADER (FLEXIBLE FOR EXISTING CACHE OR NEW NIFTY-50 CACHE)
# ==============================================================================
def normalize_symbol_name(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0].upper()
    for suffix in ("-EQ", "_EQ", ".NS", "_15M", "_15MIN"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def load_parquet_universe(cache_dir: str) -> Dict[str, pd.DataFrame]:
    paths = sorted(glob.glob(os.path.join(cache_dir, "*.parquet")))
    if not paths:
        raise FileNotFoundError(
            f"No .parquet files found in '{cache_dir}'. Run fetch_nifty50_15m_cache.py first."
        )

    stock_dfs: Dict[str, pd.DataFrame] = {}
    for path in paths:
        sym = normalize_symbol_name(path)
        df = pd.read_parquet(path)

        # Normalize timestamp column / index
        if isinstance(df.index, pd.DatetimeIndex):
            ts = df.index
        else:
            ts_col = next(
                (c for c in df.columns if c.lower() in ("timestamp", "datetime", "date", "time")),
                None,
            )
            if ts_col is None:
                continue
            ts = pd.to_datetime(df[ts_col])

        ts = pd.to_datetime(ts)
        if getattr(ts, "tz", None) is not None:
            ts = ts.tz_convert("Asia/Kolkata").tz_localize(None)
        elif hasattr(ts, "dt") and ts.dt.tz is not None:
            ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

        col_map = {c.lower(): c for c in df.columns}
        req = ["open", "high", "low", "close", "volume"]
        if not all(k in col_map for k in req):
            continue

        clean = pd.DataFrame({
            "Open": pd.to_numeric(df[col_map["open"]], errors="coerce").to_numpy(),
            "High": pd.to_numeric(df[col_map["high"]], errors="coerce").to_numpy(),
            "Low": pd.to_numeric(df[col_map["low"]], errors="coerce").to_numpy(),
            "Close": pd.to_numeric(df[col_map["close"]], errors="coerce").to_numpy(),
            "Volume": pd.to_numeric(df[col_map["volume"]], errors="coerce").to_numpy(),
        }, index=ts)

        clean = clean[~clean.index.duplicated(keep="last")].sort_index()
        # Filter regular NSE trading hours (09:15 to 15:15 15m bar opens)
        hhmm = clean.index.hour * 100 + clean.index.minute
        valid = (
            (hhmm >= 915)
            & (hhmm <= 1515)
            & (clean["Open"] > 0)
            & (clean["High"] > 0)
            & (clean["Low"] > 0)
            & (clean["Close"] > 0)
            & (clean["High"] >= clean["Low"])
            & (clean["Volume"] >= 0)
        )
        clean = clean.loc[valid]
        if len(clean) >= 500:
            stock_dfs[sym] = clean

    print(f"[DATA] Loaded {len(stock_dfs)} symbols from '{cache_dir}'.")
    return stock_dfs


# ==============================================================================
# 4. VECTORIZED FEATURE CUBE (STRICTLY LOOKAHEAD-FREE)
# ==============================================================================
def build_intraday_cube(
    stock_dfs: Dict[str, pd.DataFrame],
    eval_start: str = "2023-01-01",
    ema_periods: Tuple[int, ...] = (6, 8, 12),
) -> dict:
    symbols = sorted(stock_dfs.keys())
    sectors = [SECTOR_MAP.get(s, "OTHER") for s in symbols]

    # Build master 15-minute timestamp calendar from union of symbols
    all_ts = sorted(set().union(*(df.index for df in stock_dfs.values())))
    ts_index = pd.DatetimeIndex(all_ts)

    O_df = pd.DataFrame(index=ts_index, columns=symbols, dtype=float)
    H_df = pd.DataFrame(index=ts_index, columns=symbols, dtype=float)
    L_df = pd.DataFrame(index=ts_index, columns=symbols, dtype=float)
    C_df = pd.DataFrame(index=ts_index, columns=symbols, dtype=float)
    V_df = pd.DataFrame(index=ts_index, columns=symbols, dtype=float)

    for s in symbols:
        df = stock_dfs[s].reindex(ts_index)
        O_df[s], H_df[s], L_df[s], C_df[s], V_df[s] = (
            df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
        )

    # Continuous 15m EMAs across sessions (no morning NaN warm-up)
    ema_arrays: Dict[int, np.ndarray] = {}
    for p in ema_periods:
        ema_arrays[p] = (
            C_df.ffill().ewm(span=p, adjust=False, min_periods=p).mean().to_numpy(dtype=np.float64)
        )

    # Intraday VWAP reset daily at 09:15
    bar_dates = ts_index.normalize()
    tp_df = (H_df + L_df + C_df) / 3.0
    pv_df = (tp_df * V_df).fillna(0.0)
    v_fill = V_df.fillna(0.0)
    cum_pv = pv_df.groupby(bar_dates).cumsum()
    cum_v = v_fill.groupby(bar_dates).cumsum()
    vwap_df = cum_pv / cum_v.replace(0.0, np.nan)
    vwap_df = vwap_df.groupby(bar_dates).ffill()

    # Daily OHLCV aggregation strictly for d-1 anchors (PrevClose, ATR14, Beta60)
    daily_h = H_df.groupby(bar_dates).max()
    daily_l = L_df.groupby(bar_dates).min()
    daily_c = C_df.groupby(bar_dates).last()

    prev_dc = daily_c.shift(1)
    daily_tr = np.maximum(
        daily_h - daily_l,
        np.maximum((daily_h - prev_dc).abs(), (daily_l - prev_dc).abs()),
    )
    daily_atr14 = daily_tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    daily_atr14_pct = daily_atr14 / daily_c

    # Equal-weighted universe proxy for 60d rolling daily Beta
    daily_ret = daily_c.pct_change()
    mkt_daily_ret = daily_ret.mean(axis=1)
    cov60 = daily_ret.rolling(60, min_periods=45).cov(mkt_daily_ret)
    var60 = mkt_daily_ret.rolling(60, min_periods=45).var()
    beta60 = cov60.div(var60, axis=0).clip(0.30, 2.00)

    # SHIFT ALL DAILY ANCHORS BY +1 DAY -> day d strictly sees d-1
    prev_close_d = daily_c.shift(1)
    atr_prev_d = daily_atr14.shift(1)
    atr_pct_prev_d = daily_atr14_pct.shift(1)
    beta_prev_d = beta60.shift(1)

    # Morning window (09:15 to 10:15 bar opens, covering 09:15-10:30 IST)
    hhmm = ts_index.hour * 100 + ts_index.minute
    is_morn = (hhmm >= 915) & (hhmm <= 1015)

    morn_vol = V_df.loc[is_morn].groupby(bar_dates[is_morn]).sum(min_count=4)
    morn_vol = morn_vol.reindex(daily_c.index)
    # Lag-excluded 20-day median TOD baseline: [d-20 : d-1]
    tod_vol_base = morn_vol.rolling(20, min_periods=15).median().shift(1)
    tod_rvol_d = morn_vol / tod_vol_base.replace(0.0, np.nan)

    morn_h = H_df.loc[is_morn].groupby(bar_dates[is_morn]).max().reindex(daily_c.index)
    morn_l = L_df.loc[is_morn].groupby(bar_dates[is_morn]).min().reindex(daily_c.index)

    # Exact 10:15 bar close (= 10:30 IST snapshot)
    is_1015 = hhmm == 1015
    c_1015 = C_df.loc[is_1015].groupby(bar_dates[is_1015]).last().reindex(daily_c.index)
    vwap_1015 = vwap_df.loc[is_1015].groupby(bar_dates[is_1015]).last().reindex(daily_c.index)

    # Pre-index bar slices per trading date for ultra-fast day loop
    unique_days = daily_c.index
    day_to_bar_indices: List[np.ndarray] = []
    # Map each bar to its date ordinal
    day_codes = pd.Categorical(bar_dates, categories=unique_days).codes
    order = np.argsort(day_codes, kind="mergesort")
    sorted_codes = day_codes[order]
    splits = np.searchsorted(sorted_codes, np.arange(len(unique_days) + 1))
    for i in range(len(unique_days)):
        day_to_bar_indices.append(order[splits[i] : splits[i + 1]])

    eval_day_start = int(unique_days.searchsorted(pd.Timestamp(eval_start)))
    eval_day_start = max(eval_day_start, 61)

    return {
        "ts_index": ts_index,
        "hhmm": hhmm.to_numpy(dtype=np.int32),
        "days": unique_days,
        "day_bar_indices": day_to_bar_indices,
        "eval_day_start": eval_day_start,
        "symbols": symbols,
        "sectors": sectors,
        "O": O_df.to_numpy(dtype=np.float64),
        "H": H_df.to_numpy(dtype=np.float64),
        "L": L_df.to_numpy(dtype=np.float64),
        "C": C_df.to_numpy(dtype=np.float64),
        "VWAP": vwap_df.to_numpy(dtype=np.float64),
        "EMA": ema_arrays,
        "PrevClose": prev_close_d.to_numpy(dtype=np.float64),
        "ATR_prev": atr_prev_d.to_numpy(dtype=np.float64),
        "ATR_pct_prev": atr_pct_prev_d.to_numpy(dtype=np.float64),
        "Beta_prev": beta_prev_d.to_numpy(dtype=np.float64),
        "TOD_RVOL": tod_rvol_d.to_numpy(dtype=np.float64),
        "MornH": morn_h.to_numpy(dtype=np.float64),
        "MornL": morn_l.to_numpy(dtype=np.float64),
        "C_1015": c_1015.to_numpy(dtype=np.float64),
        "VWAP_1015": vwap_1015.to_numpy(dtype=np.float64),
    }


# ==============================================================================
# 5. CORE INTRADAY PORTFOLIO ENGINE (SYMMETRIC LONG & SHORT)
# ==============================================================================
def run_backtest(cube: dict, params: TwapParams, cost: MisCostConfig) -> dict:
    ts_index = cube["ts_index"]
    hhmm = cube["hhmm"]
    days = cube["days"]
    day_bar_indices = cube["day_bar_indices"]
    start_d = cube["eval_day_start"]
    symbols = cube["symbols"]
    sectors = cube["sectors"]

    O = cube["O"]
    H = cube["H"]
    L = cube["L"]
    C = cube["C"]
    VWAP = cube["VWAP"]
    EMA = cube["EMA"][params.ema_period]

    PrevClose = cube["PrevClose"]
    ATR_prev = cube["ATR_prev"]
    ATR_pct_prev = cube["ATR_pct_prev"]
    Beta_prev = cube["Beta_prev"]
    TOD_RVOL = cube["TOD_RVOL"]
    MornH = cube["MornH"]
    MornL = cube["MornL"]
    C_1015 = cube["C_1015"]
    VWAP_1015 = cube["VWAP_1015"]

    slip = cost.slippage_one_way
    equity = params.initial_capital
    trades: List[dict] = []
    daily_eq: List[Tuple[pd.Timestamp, float, int, int]] = []

    for d in range(start_d, len(days)):
        dt = days[d]
        bar_idxs = day_bar_indices[d]
        day_start_eq = equity
        if len(bar_idxs) < 8:
            daily_eq.append((dt, equity, 0, 0))
            continue

        # ------------------------------------------------------------------
        # STAGE A: 10:30 IST REGIME & TOP-5 LEADER SCAN
        # ------------------------------------------------------------------
        pc = PrevClose[d]
        atr_p = ATR_prev[d]
        atr_pct_p = ATR_pct_prev[d]
        beta_p = Beta_prev[d]
        c10 = C_1015[d]
        v10 = VWAP_1015[d]
        mh = MornH[d]
        ml = MornL[d]
        trvol = TOD_RVOL[d]

        active = (
            np.isfinite(pc) & (pc > 0)
            & np.isfinite(atr_p) & (atr_p > 0)
            & np.isfinite(atr_pct_p) & (atr_pct_p > 0)
            & np.isfinite(beta_p)
            & np.isfinite(c10) & (c10 > 0)
            & np.isfinite(v10) & (v10 > 0)
        )
        n_active = int(active.sum())
        if n_active < 10:
            daily_eq.append((dt, equity, 0, 0))
            continue

        stock_ret = np.where(active, (c10 / pc) - 1.0, np.nan)
        breadth = float(np.mean(c10[active] > v10[active]))
        mkt_ret = float(np.nanmean(stock_ret))

        if breadth >= params.breadth_long and mkt_ret > 0.0:
            regime_side = 1
        elif breadth <= params.breadth_short and mkt_ret < 0.0:
            regime_side = -1
        else:
            regime_side = 0

        if regime_side == 0:
            daily_eq.append((dt, equity, 0, 0))
            continue

        move_atr = np.where(active, (c10 - pc) / atr_p, np.nan)
        morn_rng = mh - ml
        morn_rng_atr = np.where(active & (morn_rng > 0), morn_rng / atr_p, np.nan)
        clv_morn = np.where(active & (morn_rng > 0), (c10 - ml) / morn_rng, np.nan)
        res_rs = np.where(active, (stock_ret - beta_p * mkt_ret) / atr_pct_p, np.nan)

        common_ok = (
            active
            & np.isfinite(trvol) & (trvol >= params.tod_rvol_min)
            & np.isfinite(morn_rng_atr) & (morn_rng_atr <= params.morn_range_max_atr)
            & (np.abs(stock_ret) <= params.max_morn_abs_ret)
            & np.isfinite(res_rs)
        )

        if regime_side == 1:
            qual = (
                common_ok
                & (move_atr >= params.move_min_atr) & (move_atr <= params.move_max_atr)
                & (c10 > v10)
                & (clv_morn >= params.clv_morn_long)
                & (res_rs > 0.0)
            )
            q_idxs = np.where(qual)[0]
            watchlist = sorted(q_idxs.tolist(), key=lambda i: res_rs[i], reverse=True)[: params.top_n_watchlist]
        else:
            qual = (
                common_ok
                & (move_atr <= -params.move_min_atr) & (move_atr >= -params.move_max_atr)
                & (c10 < v10)
                & (clv_morn <= params.clv_morn_short)
                & (res_rs < 0.0)
            )
            q_idxs = np.where(qual)[0]
            watchlist = sorted(q_idxs.tolist(), key=lambda i: res_rs[i])[: params.top_n_watchlist]

        if not watchlist:
            daily_eq.append((dt, equity, regime_side, 0))
            continue

        # Locate afternoon bars strictly from 10:30 onward
        day_hhmm = hhmm[bar_idxs]
        pos_1030 = np.where(day_hhmm >= 1030)[0]
        if len(pos_1030) < 3:
            daily_eq.append((dt, equity, regime_side, 0))
            continue

        # Flatten bar: first bar >= 15:00, else last bar of short session
        flat_candidates = np.where(day_hhmm >= 1500)[0]
        flatten_rel_idx = int(flat_candidates[0]) if len(flat_candidates) > 0 else (len(bar_idxs) - 1)

        positions: Dict[int, IntradayPos] = {}
        # queued[exec_rel_idx] = list of (sym_idx, sig_bar_global_idx, prev_bar_global_idx)
        entry_queue: Dict[int, List[Tuple[int, int, int]]] = {}
        traded_today = set()
        queued_today = set()
        realized_day_pnl = 0.0
        day_trade_count = 0

        def close_pos(p: IntradayPos, exit_ts: pd.Timestamp, exit_px: float, reason: str):
            nonlocal equity, realized_day_pnl
            entry_val = p.qty * p.entry_price
            exit_val = p.qty * exit_px
            if p.side == 1:
                chg = cost.buy_charges(entry_val) + cost.sell_charges(exit_val)
                gross_pnl = (exit_px - p.entry_price) * p.qty
                r_mult = (exit_px - p.entry_price) / p.r_unit
            else:
                # Short: opening is SELL (STT), covering is BUY (Stamp Duty)
                chg = cost.sell_charges(entry_val) + cost.buy_charges(exit_val)
                gross_pnl = (p.entry_price - exit_px) * p.qty
                r_mult = (p.entry_price - exit_px) / p.r_unit

            net_pnl = gross_pnl - chg
            equity += net_pnl
            realized_day_pnl += net_pnl
            trades.append({
                "date": dt,
                "symbol": p.symbol,
                "sector": p.sector,
                "side": "LONG" if p.side == 1 else "SHORT",
                "entry_time": p.entry_time,
                "exit_time": exit_ts,
                "qty": p.qty,
                "entry_price": round(p.entry_price, 2),
                "exit_price": round(exit_px, 2),
                "charges": round(chg, 2),
                "net_pnl": round(net_pnl, 2),
                "r_mult": round(r_mult, 3),
                "exit_reason": reason,
            })

        # ------------------------------------------------------------------
        # STAGES B, C & D: BAR-BY-BAR SIMULATION (10:30 -> 15:00 OPEN)
        # ------------------------------------------------------------------
        for rel_i in range(int(pos_1030[0]), flatten_rel_idx + 1):
            g_idx = int(bar_idxs[rel_i])
            bar_t = int(day_hhmm[rel_i])
            bar_ts = ts_index[g_idx]

            # 1. MANDATORY 15:00 OPEN FLATTEN
            if rel_i == flatten_rel_idx:
                for s_idx, pos in list(positions.items()):
                    px_ref = O[g_idx, s_idx] if bar_t >= 1500 else C[g_idx, s_idx]
                    if np.isnan(px_ref):
                        px_ref = pos.best_close
                    fill = px_ref * (1.0 - slip) if pos.side == 1 else px_ref * (1.0 + slip)
                    close_pos(pos, bar_ts, fill, "EOD_FLATTEN_1500")
                positions.clear()
                break

            # 2. GAP-AWARE BAR-OPEN STOP CHECKS FOR EXISTING POSITIONS
            for s_idx in list(positions.keys()):
                pos = positions[s_idx]
                o_px = O[g_idx, s_idx]
                if np.isnan(o_px):
                    continue
                if (pos.side == 1 and o_px <= pos.stop) or (pos.side == -1 and o_px >= pos.stop):
                    fill = o_px * (1.0 - slip) if pos.side == 1 else o_px * (1.0 + slip)
                    close_pos(pos, bar_ts, fill, "GAP_STOP_BAR")
                    del positions[s_idx]

            # 3. EXECUTE QUEUED ENTRIES AT BAR OPEN (IF KILL-SWITCH NOT HIT)
            if rel_i in entry_queue and realized_day_pnl > params.daily_kill_switch_pct * day_start_eq:
                sec_counts: Dict[str, int] = {}
                gross_notional = 0.0
                for p in positions.values():
                    sec_counts[p.sector] = sec_counts.get(p.sector, 0) + 1
                    gross_notional += p.qty * p.entry_price

                for s_idx, sig_g, prev_g in entry_queue[rel_i]:
                    if len(positions) >= params.max_slots:
                        break
                    if s_idx in positions or s_idx in traded_today:
                        continue
                    sec = sectors[s_idx]
                    if sec_counts.get(sec, 0) >= params.max_per_sector:
                        continue

                    o_exec = O[g_idx, s_idx]
                    sig_vwap = VWAP[sig_g, s_idx]
                    if np.isnan(o_exec) or np.isnan(sig_vwap):
                        continue

                    # Confirm structure still intact at execution bar Open
                    if regime_side == 1 and o_exec <= sig_vwap:
                        continue
                    if regime_side == -1 and o_exec >= sig_vwap:
                        continue

                    entry_px = o_exec * (1.0 + slip) if regime_side == 1 else o_exec * (1.0 - slip)
                    atr_sym = atr_p[s_idx]

                    if regime_side == 1:
                        swing_lvl = min(L[sig_g, s_idx], L[prev_g, s_idx])
                        struct_dist = entry_px - swing_lvl
                    else:
                        swing_lvl = max(H[sig_g, s_idx], H[prev_g, s_idx])
                        struct_dist = swing_lvl - entry_px

                    if np.isnan(struct_dist) or struct_dist <= 0.0 or struct_dist > params.stop_cap_atr * atr_sym:
                        continue

                    r_unit = max(struct_dist, params.stop_floor_atr * atr_sym)
                    init_stop = entry_px - r_unit if regime_side == 1 else entry_px + r_unit

                    qty_risk = (day_start_eq * params.risk_per_trade) / r_unit
                    qty_slot = (day_start_eq * params.max_slot_notional_mult) / entry_px
                    rem_bp = max(0.0, params.max_gross_leverage * day_start_eq - gross_notional)
                    qty_bp = rem_bp / entry_px
                    qty = int(math.floor(min(qty_risk, qty_slot, qty_bp)))

                    if qty <= 0 or (qty * entry_px) < params.min_ticket_inr:
                        continue

                    positions[s_idx] = IntradayPos(
                        sym_idx=s_idx,
                        symbol=symbols[s_idx],
                        sector=sec,
                        side=regime_side,
                        entry_time=bar_ts,
                        entry_bar_idx=g_idx,
                        entry_price=entry_px,
                        qty=qty,
                        atr_prev=atr_sym,
                        r_unit=r_unit,
                        stop=init_stop,
                        best_close=entry_px,
                    )
                    traded_today.add(s_idx)
                    day_trade_count += 1
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                    gross_notional += qty * entry_px

            # 4. INTRADAY BAR-RANGE STOP CHECKS (INCLUDES ENTRY-BAR PESSIMISM)
            for s_idx in list(positions.keys()):
                pos = positions[s_idx]
                if pos.side == 1:
                    lo = L[g_idx, s_idx]
                    if not np.isnan(lo) and lo <= pos.stop:
                        reason = "STOP_ENTRY_BAR" if g_idx == pos.entry_bar_idx else "STOP_INTRADAY"
                        close_pos(pos, bar_ts, pos.stop * (1.0 - slip), reason)
                        del positions[s_idx]
                else:
                    hi = H[g_idx, s_idx]
                    if not np.isnan(hi) and hi >= pos.stop:
                        reason = "STOP_ENTRY_BAR" if g_idx == pos.entry_bar_idx else "STOP_INTRADAY"
                        close_pos(pos, bar_ts, pos.stop * (1.0 + slip), reason)
                        del positions[s_idx]

            # 5. BAR-CLOSE POST-+1.0R INSTITUTIONAL EMA TRAIL UPDATE
            for s_idx, pos in positions.items():
                c_px = C[g_idx, s_idx]
                ema_px = EMA[g_idx, s_idx]
                if np.isnan(c_px) or np.isnan(ema_px):
                    continue
                if pos.side == 1:
                    if c_px > pos.best_close:
                        pos.best_close = c_px
                    if pos.best_close >= pos.entry_price + 1.0 * pos.r_unit:
                        trail = ema_px - 0.15 * pos.atr_prev
                        pos.stop = max(pos.stop, pos.entry_price, trail)
                else:
                    if c_px < pos.best_close:
                        pos.best_close = c_px
                    if pos.best_close <= pos.entry_price - 1.0 * pos.r_unit:
                        trail = ema_px + 0.15 * pos.atr_prev
                        pos.stop = min(pos.stop, pos.entry_price, trail)

            # 6. STAGE B: SCAN SHALLOW PULLBACK TRIGGERS (10:30 TO 13:15 BARS)
            if 1030 <= bar_t <= 1315 and rel_i >= 1:
                exec_rel = rel_i + params.delay_bars
                if exec_rel < flatten_rel_idx:
                    prev_g = int(bar_idxs[rel_i - 1])
                    for s_idx in watchlist:
                        if s_idx in positions or s_idx in traded_today or s_idx in queued_today:
                            continue
                        hi = H[g_idx, s_idx]
                        lo = L[g_idx, s_idx]
                        cl = C[g_idx, s_idx]
                        vw = VWAP[g_idx, s_idx]
                        em = EMA[g_idx, s_idx]
                        if np.isnan(hi) or np.isnan(lo) or np.isnan(cl) or np.isnan(vw) or np.isnan(em):
                            continue
                        rng = hi - lo
                        if rng <= 0.0:
                            continue
                        bar_clv = (cl - lo) / rng

                        triggered = False
                        if regime_side == 1:
                            if lo <= em and cl > vw and bar_clv >= 0.50:
                                triggered = True
                        else:
                            if hi >= em and cl < vw and bar_clv <= 0.50:
                                triggered = True

                        if triggered:
                            entry_queue.setdefault(exec_rel, []).append((s_idx, g_idx, prev_g))
                            queued_today.add(s_idx)

        daily_eq.append((dt, equity, regime_side, day_trade_count))

    trades_df = pd.DataFrame(trades)
    eq_df = pd.DataFrame(daily_eq, columns=["date", "equity", "regime", "day_trades"]).set_index("date")
    metrics = compute_metrics(eq_df, trades_df, params.initial_capital)
    return {"metrics": metrics, "trades": trades_df, "equity": eq_df}


# ==============================================================================
# 6. METRICS, DEFLATED SHARPE RATIO & 15-MINUTE GBM NOISE CANARY
# ==============================================================================
def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / (
            (((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0
        )
    if p <= 1.0 - 0.02425:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / (
            ((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / (
        (((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0
    )


def compute_dsr(daily_rets: pd.Series, trial_daily_sharpes: List[float]) -> float:
    r = daily_rets.dropna()
    T = len(r)
    if T < 30 or r.std(ddof=1) == 0:
        return 0.0
    sr_hat = float(r.mean() / r.std(ddof=1))
    skew = float(r.skew())
    kurt_full = float(r.kurt()) + 3.0

    n_trials = max(len(trial_daily_sharpes), 2)
    var_sr = float(np.var(trial_daily_sharpes, ddof=1)) if len(trial_daily_sharpes) > 1 else (1.0 / T)
    euler_gamma = 0.5772156649
    sr_0 = math.sqrt(max(var_sr, 1e-12)) * (
        (1.0 - euler_gamma) * _norm_ppf(1.0 - 1.0 / n_trials)
        + euler_gamma * _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    )
    denom_sq = 1.0 - skew * sr_hat + ((kurt_full - 1.0) / 4.0) * (sr_hat ** 2)
    if denom_sq <= 0:
        return 0.0
    return _norm_cdf((sr_hat - sr_0) * math.sqrt(T - 1) / math.sqrt(denom_sq))


def trade_subset_stats(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return {"trades": 0, "win_rate_pct": 0.0, "pf": 0.0, "avg_r": 0.0, "net_pnl": 0.0}
    wins = df.loc[df["net_pnl"] > 0, "net_pnl"]
    losses = df.loc[df["net_pnl"] <= 0, "net_pnl"]
    gw, gl = float(wins.sum()), float(abs(losses.sum()))
    pf = gw / gl if gl > 0 else (99.0 if gw > 0 else 0.0)
    return {
        "trades": n,
        "win_rate_pct": (len(wins) / n) * 100.0,
        "pf": pf,
        "avg_r": float(df["r_mult"].mean()),
        "net_pnl": float(df["net_pnl"].sum()),
    }


def compute_metrics(eq_df: pd.DataFrame, trades_df: pd.DataFrame, initial_cap: float) -> dict:
    daily_rets = eq_df["equity"].pct_change().dropna()
    years = max(len(eq_df) / 252.0, 1e-6)
    final_eq = float(eq_df["equity"].iloc[-1]) if len(eq_df) > 0 else initial_cap
    total_ret = (final_eq / initial_cap) - 1.0
    cagr = (final_eq / initial_cap) ** (1.0 / years) - 1.0 if final_eq > 0 else -1.0

    std_d = float(daily_rets.std(ddof=1)) if len(daily_rets) > 1 else 0.0
    daily_sharpe = float(daily_rets.mean() / std_d) if std_d > 0 else 0.0
    sharpe = daily_sharpe * math.sqrt(252.0)

    roll_max = eq_df["equity"].cummax()
    max_dd = float(((eq_df["equity"] / roll_max) - 1.0).min()) if len(eq_df) > 0 else 0.0

    st = trade_subset_stats(trades_df)
    charges = float(trades_df["charges"].sum()) if len(trades_df) > 0 else 0.0

    return {
        "final_equity": final_eq,
        "total_ret_pct": total_ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "sharpe": sharpe,
        "daily_sharpe": daily_sharpe,
        "max_dd_pct": max_dd * 100.0,
        "trades": st["trades"],
        "win_rate_pct": st["win_rate_pct"],
        "pf": st["pf"],
        "avg_r": st["avg_r"],
        "total_charges_inr": charges,
    }


def generate_intraday_gbm_canary(real_cube: dict, seed: int = 42) -> dict:
    """
    Zero-drift 15-minute synthetic GBM universe (40 symbols over the real calendar)
    with realistic U-shaped intraday volume noise so TOD-RVOL triggers naturally.
    An honest, leak-free engine MUST return PF < 1.00.
    """
    rng = np.random.default_rng(seed)
    ts_index = real_cube["ts_index"]
    n_bars = len(ts_index)
    hhmm = real_cube["hhmm"]
    is_open_bar = hhmm == 915
    symbols = real_cube["symbols"][:40]

    # Common market factor + idiosyncratic zero-drift returns so breadth oscillates realistically
    mkt_bar = rng.normal(0.0, 0.0018, size=n_bars)
    mkt_gap = np.where(is_open_bar, rng.normal(0.0, 0.0035, size=n_bars), 0.0)

    # U-shaped intraday volume profile
    u_shape = np.where(hhmm <= 1000, 2.2, np.where(hhmm >= 1430, 1.8, 1.0))

    stock_dfs: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        beta = rng.uniform(0.6, 1.4)
        gap_r = np.where(is_open_bar, beta * mkt_gap + rng.normal(0.0, 0.0035, size=n_bars), 0.0)
        bar_r = beta * mkt_bar + rng.normal(0.0, 0.0028, size=n_bars)
        log_c = np.cumsum(gap_r + bar_r)
        c = 1000.0 * np.exp(log_c)
        prev_c = np.concatenate(([1000.0], c[:-1]))
        o = prev_c * np.exp(gap_r)
        hi = np.maximum(o, c) * np.exp(np.abs(rng.normal(0.0, 0.0014, size=n_bars)))
        lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0.0, 0.0014, size=n_bars)))
        vol = u_shape * rng.lognormal(mean=np.log(80_000), sigma=0.65, size=n_bars)
        stock_dfs[sym] = pd.DataFrame(
            {"Open": o, "High": hi, "Low": lo, "Close": c, "Volume": vol},
            index=ts_index,
        )

    eval_start = str(real_cube["days"][real_cube["eval_day_start"]].date())
    return build_intraday_cube(stock_dfs, eval_start=eval_start)


# ==============================================================================
# 7. FULL 6-GATE FALSIFICATION SUITE
# ==============================================================================
def run_full_audit(args):
    os.makedirs("artifacts", exist_ok=True)
    stock_dfs = load_parquet_universe(args.cache_dir)
    cube = build_intraday_cube(stock_dfs, eval_start=args.start_date)

    base_params = TwapParams(initial_capital=args.capital)
    cost_base = MisCostConfig(slippage_one_way=0.00040)    # 8 bps RT slip (~16.3 bps all-in)
    cost_stress = MisCostConfig(slippage_one_way=0.00080)  # 16 bps RT slip (~24.3 bps all-in)

    # --- GATE 1: Baseline + Long/Short Split ---
    res_base = run_backtest(cube, base_params, cost_base)
    m1 = res_base["metrics"]
    tdf = res_base["trades"]
    long_st = trade_subset_stats(tdf[tdf["side"] == "LONG"]) if len(tdf) > 0 else trade_subset_stats(tdf)
    short_st = trade_subset_stats(tdf[tdf["side"] == "SHORT"]) if len(tdf) > 0 else trade_subset_stats(tdf)
    g1_pass = (m1["pf"] >= 1.30) and (m1["sharpe"] >= 1.00) and (abs(m1["max_dd_pct"]) <= 15.0)

    # --- GATE 2: 2x Slippage Stress ---
    res_stress = run_backtest(cube, base_params, cost_stress)
    m2 = res_stress["metrics"]
    g2_pass = (m2["pf"] >= 1.15) and (m2["cagr_pct"] > 0.0)

    # --- GATE 3: Execution Delay Audit (b+2 Open = +15m Delay) ---
    delay_params = TwapParams(initial_capital=args.capital, delay_bars=2)
    res_delay = run_backtest(cube, delay_params, cost_base)
    m3 = res_delay["metrics"]
    g3_pass = m3["pf"] > 1.05

    # --- GATE 4: 27-Point Parameter Plateau ---
    grid_rows = []
    trial_daily_sharpes = [m1["daily_sharpe"]]
    for trvol in [1.25, 1.50, 1.75]:
        for ema_p in [6, 8, 12]:
            for sfloor in [0.30, 0.35, 0.45]:
                gp = TwapParams(
                    tod_rvol_min=trvol,
                    ema_period=ema_p,
                    stop_floor_atr=sfloor,
                    initial_capital=args.capital,
                )
                rm = run_backtest(cube, gp, cost_base)["metrics"]
                trial_daily_sharpes.append(rm["daily_sharpe"])
                grid_rows.append({
                    "tod_rvol": trvol, "ema": ema_p, "stop_floor": sfloor,
                    "trades": rm["trades"], "pf": rm["pf"],
                    "cagr_pct": rm["cagr_pct"], "sharpe": rm["sharpe"],
                })
    grid_df = pd.DataFrame(grid_rows)
    prof_pct = float(((grid_df["pf"] > 1.0) & (grid_df["cagr_pct"] > 0.0)).mean() * 100.0)
    g4_pass = prof_pct >= 75.0

    # --- GATE 5: Top-5 Outlier Removal ---
    if len(tdf) > 5:
        trimmed = tdf.sort_values("net_pnl", ascending=False).iloc[5:]
        ts = trade_subset_stats(trimmed)
        trim_net, trim_pf = ts["net_pnl"], ts["pf"]
    else:
        trim_net, trim_pf = 0.0, 0.0
    g5_pass = (trim_net > 0.0) and (trim_pf >= 1.15)

    # --- GATE 6: DSR + Synthetic 15m GBM Noise Canary ---
    base_daily_rets = res_base["equity"]["equity"].pct_change().dropna()
    dsr = compute_dsr(base_daily_rets, trial_daily_sharpes)

    canary_cube = generate_intraday_gbm_canary(cube, seed=42)
    res_canary = run_backtest(canary_cube, base_params, cost_base)
    mc = res_canary["metrics"]
    g6_pass = (dsr >= 0.95) and (mc["pf"] < 1.00) and (mc["trades"] >= 30)

    # Year-by-year breakdown
    eq = res_base["equity"].copy()
    eq["year"] = eq.index.year
    yearly_lines = []
    for yr, grp in eq.groupby("year"):
        yr_ret = (grp["equity"].iloc[-1] / grp["equity"].iloc[0] - 1.0) * 100.0
        yr_dd = ((grp["equity"] / grp["equity"].cummax()) - 1.0).min() * 100.0
        yr_tr = tdf[pd.to_datetime(tdf["date"]).dt.year == yr] if len(tdf) > 0 else pd.DataFrame()
        ys = trade_subset_stats(yr_tr)
        yearly_lines.append(
            f"  {yr} | Return: {yr_ret:+7.2f}% | MaxDD: {yr_dd:6.2f}% | Trades: {ys['trades']:4d} | PF: {ys['pf']:5.2f}"
        )

    all_pass = all([g1_pass, g2_pass, g3_pass, g4_pass, g5_pass, g6_pass])
    verdict = "PASS — ELIGIBLE FOR PAPER TRADING" if all_pass else "REJECT / NEEDS INVESTIGATION — DO NOT DEPLOY"

    lines = [
        "=" * 78,
        f"TWAP_DRIFT_v1.0 AUDIT REPORT | Start: {args.start_date} | Cap: ₹{args.capital:,.0f}",
        f"Universe Loaded: {len(cube['symbols'])} NSE 15m tickers | Sessions: {len(eq)}",
        "=" * 78,
        "",
        f"[GATE 1: BASELINE MIS (8 bps RT Slip / ~16.3 bps All-In)] {'PASS' if g1_pass else 'FAIL'}",
        f"  CAGR: {m1['cagr_pct']:+.2f}% | Total Ret: {m1['total_ret_pct']:+.2f}% | Sharpe: {m1['sharpe']:.2f} | MaxDD: {m1['max_dd_pct']:.2f}%",
        f"  Trades: {m1['trades']} | WinRate: {m1['win_rate_pct']:.1f}% | PF: {m1['pf']:.2f} | AvgR: {m1['avg_r']:+.3f}",
        f"  Total Statutory + Brokerage Charges: ₹{m1['total_charges_inr']:,.2f}",
        f"  LONG  Book -> Trades: {long_st['trades']:4d} | WinRate: {long_st['win_rate_pct']:5.1f}% | PF: {long_st['pf']:5.2f} | AvgR: {long_st['avg_r']:+.3f} | Net: ₹{long_st['net_pnl']:+,.2f}",
        f"  SHORT Book -> Trades: {short_st['trades']:4d} | WinRate: {short_st['win_rate_pct']:5.1f}% | PF: {short_st['pf']:5.2f} | AvgR: {short_st['avg_r']:+.3f} | Net: ₹{short_st['net_pnl']:+,.2f}",
        "",
        f"[GATE 2: 2x SLIPPAGE STRESS (16 bps RT / ~24.3 bps All-In)] {'PASS' if g2_pass else 'FAIL'}",
        f"  CAGR: {m2['cagr_pct']:+.2f}% | PF: {m2['pf']:.2f} | Sharpe: {m2['sharpe']:.2f} | MaxDD: {m2['max_dd_pct']:.2f}%",
        "",
        f"[GATE 3: EXECUTION DELAY (b+2 Open / +15m Delay)]           {'PASS' if g3_pass else 'FAIL'}",
        f"  CAGR: {m3['cagr_pct']:+.2f}% | PF: {m3['pf']:.2f} | Sharpe: {m3['sharpe']:.2f} | Trades: {m3['trades']}",
        "",
        f"[GATE 4: PARAMETER PLATEAU (27-Pt Grid)]                    {'PASS' if g4_pass else 'FAIL'}",
        f"  Profitable Cells: {prof_pct:.1f}% (Req >= 75%) | Median PF: {grid_df['pf'].median():.2f} | Min/Max PF: {grid_df['pf'].min():.2f}/{grid_df['pf'].max():.2f}",
        "",
        f"[GATE 5: TOP-5 OUTLIER REMOVAL]                             {'PASS' if g5_pass else 'FAIL'}",
        f"  Trimmed Net P&L: ₹{trim_net:+,.2f} | Trimmed PF: {trim_pf:.2f} (Req >= 1.15)",
        "",
        f"[GATE 6: DSR & 15m GBM NOISE CANARY]                        {'PASS' if g6_pass else 'FAIL'}",
        f"  Deflated Sharpe Ratio (28 trials): {dsr:.4f} (Req >= 0.95)",
        f"  15m GBM Canary -> Trades: {mc['trades']} | PF: {mc['pf']:.2f} (Req < 1.00) | CAGR: {mc['cagr_pct']:+.2f}%",
        "",
        "YEAR-BY-YEAR REGIME BREAKDOWN (Baseline):",
        *yearly_lines,
        "",
        "EXIT REASON BREAKDOWN (Baseline):",
        *(
            [f"  {k:20s}: {v:4d} trades" for k, v in tdf["exit_reason"].value_counts().items()]
            if len(tdf) > 0 else ["  No trades."]
        ),
        "",
        "=" * 78,
        f"FINAL VERDICT: {verdict}",
        "=" * 78,
    ]

    report_text = "\n".join(lines)
    print(report_text)

    with open("artifacts/twap_drift_v1_audit_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)
    tdf.to_csv("artifacts/twap_drift_v1_trades.csv", index=False)
    res_base["equity"].to_csv("artifacts/twap_drift_v1_equity.csv")
    grid_df.to_csv("artifacts/twap_drift_v1_grid.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest & Audit TWAP_DRIFT_v1.0 on NSE 15m Equities")
    parser.add_argument("--cache-dir", type=str, default="data_cache/nifty50_15m")
    parser.add_argument("--start-date", type=str, default="2023-01-01")
    parser.add_argument("--capital", type=float, default=500000.0)
    run_full_audit(parser.parse_args())
