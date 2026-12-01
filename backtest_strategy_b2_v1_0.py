#!/usr/bin/env python3
"""
Strategy B2 v1.0.1 — OHLCV Sweep-and-Reclaim (NSE Nifty 50 Cash Equity MIS)
Standalone, leak-free, 1-minute event-chronological backtest & audit engine.

Fixes applied in v1.0.1:
  - Intact-level filtering (PDH >= ORH, PDL <= ORL) and fresh origin-inside sweep checks
  - Stop-width-matched Random Baseline (mirrors B2's exact pre_stop_pct schedule)
  - Strict IS > 0 AND Val > 0 Sharpe gate for oos_eligible
  - Raw-open SL/TP/BE trigger anchoring so 5 bps vs 10 bps stress tests identical trade paths
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Exact 75-bar NSE 5-minute clock grid (open times in minutes since midnight IST)
OPEN_MIN = 9 * 60 + 15          # 09:15 (555)
OR_END_MIN = 9 * 60 + 30        # 09:30 (570) -> OR bars are 09:15, 09:20, 09:25
SIG_START_5M_IDX = 3            # 09:30 bar open
SIG_END_5M_IDX = 26             # 11:25 bar open (fills at 11:30 open)
EOD_EXIT_MIN = 15 * 60 + 10     # 15:10 (910)
CLOSE_MIN = 15 * 60 + 29        # 15:29 (929)
N_5M_BARS = 75                  # 09:15..15:25
GRID_5M_MINS = np.arange(OPEN_MIN, OPEN_MIN + N_5M_BARS * 5, 5, dtype=np.int32)


# ---------------------------------------------------------------------------
# 1. Configuration & Data Structures
# ---------------------------------------------------------------------------

@dataclass
class StrategyB2Config:
    variant: str = "A"                  # "A" (static 1.5R TP) or "B" (+1.0R BE lock -> 15:10 EOD)
    side_mode: str = "both"             # "both", "long", "short"
    sizing_mode: str = "2b"             # "2b" (1.4x MIS, 0.60% floor) or "2a" (1.0x cash, 0.82% floor)
    broker_schedule: str = "A"          # "A" (Angel One) or "B" (Zerodha/Dhan)
    slippage_bps: float = 5.0           # 5.0 baseline, 10.0 stress
    entry_delay_bars: int = 0           # 0 -> Open[i+1], 1 -> Open[i+2] REST latency stress
    initial_equity: float = 1_000_000.0 # Tier-1 scale-neutral; override for Tier-2 live capital

    # Universe & Daily Quality Filters (strictly prior-day shift(1))
    min_adv20_inr: float = 20e7         # ₹20 Crore
    min_atr_pct: float = 0.015          # 1.5%
    max_atr_pct: float = 0.060          # 6.0%
    min_price_inr: float = 100.0        # Unadjusted SmartAPI floor
    max_overnight_gap_pct: float = 0.08 # 8% circuit/gap guard
    ca_anomaly_jump_pct: float = 0.25   # Automated unadjusted split/jump 20d exclusion
    or_min_atr_mult: float = 0.15       # Avoid dead-flat opening ranges

    # Sweep-and-Reclaim Rules
    level_merge_atr_mult: float = 0.25  # Merge PDH/ORH or PDL/ORL if within 0.25*ATR
    min_sweep_atr_mult: float = 0.05    # Minimum excursion beyond level to qualify as sweep
    stop_buf_atr_mult: float = 0.08     # Structural buffer beyond sweep extreme
    rvol_sweep_bar_min: float = 1.5     # Elevated bar TOD-RVOL during sweep
    rvol_cum_min: float = 1.2           # Minimum cumulative TOD-RVOL participation
    tp_r_mult: float = 1.5              # Variant A static take-profit multiple
    be_arm_r_mult: float = 1.0          # Variant B breakeven lock trigger (5m close)

    # Risk & Portfolio Sizing (reconciled by sizing_mode in __post_init__)
    risk_per_trade_pct: float = 0.0040  # 0.40% SOD equity per trade
    max_positions: int = 2
    cash_buffer_mult: float = 0.98
    mis_leverage: float = 1.40          # 1.40x for Mode 2B; 1.00x for Mode 2A
    min_stop_pct: float = 0.0060        # 0.60% for Mode 2B; 0.82% for Mode 2A
    max_stop_pct: float = 0.0200        # 2.00% ceiling (skip blown-out sweeps)
    daily_kill_r: float = -1.5          # Halt new entries at -1.5R realized gross P&L

    # Baseline switches
    use_rvol_filter: bool = True        # False -> Unfiltered Sweep Baseline (ADV_20 ranked)
    random_baseline_seed: Optional[int] = None
    random_schedule: Optional[Dict[Tuple[object, int], List[float]]] = None
    random_p_long: float = 0.5

    def __post_init__(self) -> None:
        if self.sizing_mode.lower() == "2a":
            self.sizing_mode = "2a"
            self.mis_leverage = 1.00
            self.min_stop_pct = 0.0082
        else:
            self.sizing_mode = "2b"
            self.mis_leverage = 1.40
            self.min_stop_pct = 0.0060


@dataclass
class PendingOrder:
    symbol: str
    side: str                           # "LONG" or "SHORT"
    signal_5m_idx: int
    fill_5m_idx: int
    fill_min: int
    pre_stop_dist: float
    sweep_extreme: Optional[float]      # Invalidates gap-through fills before entry
    qty: int
    rank_score: float
    signal_close: float


@dataclass
class OpenPosition:
    symbol: str
    side: str
    qty: int
    signal_5m_idx: int
    entry_min: int
    entry_5m_idx: int
    raw_entry: float                    # Slippage-free open used to anchor SL/TP/BE triggers
    filled_entry: float                 # Slippage-adjusted entry used for P&L & charges
    pre_stop_dist: float
    stop_price: float
    tp_price: Optional[float]
    risk_rs_planned: float
    actual_risk_rs: float
    be_armed: bool = False


@dataclass
class TradeRecord:
    date: str
    symbol: str
    side: str
    qty: int
    entry_time: str
    exit_time: str
    exit_reason: str
    filled_entry: float
    filled_exit: float
    stop_price: float
    pre_stop_dist: float
    notional_entry: float
    risk_rs_planned: float
    actual_risk_rs: float
    risk_util_pct: float
    gross_pnl: float
    charges: float
    net_pnl: float
    r_multiple: float
    small_leg_flag: bool                # True if entry notional < ₹50,000


@dataclass
class SymbolCache:
    symbol: str
    dates: np.ndarray
    date_to_idx: Dict[object, int]
    pdh: np.ndarray
    pdl: np.ndarray
    pdc: np.ndarray
    daily_atr14: np.ndarray
    adv20: np.ndarray
    ca_blocked: np.ndarray
    o5: np.ndarray
    h5: np.ndarray
    l5: np.ndarray
    c5: np.ndarray
    v5: np.ndarray
    is_synth5: np.ndarray
    rvol_cum5: np.ndarray
    rvol_bar5: np.ndarray
    or_valid: np.ndarray
    orh: np.ndarray
    orl: np.ndarray
    day_open: np.ndarray
    bars_1m: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )


# ---------------------------------------------------------------------------
# 2. Verified 2026 NSE Cash MIS Cost Calculator
# ---------------------------------------------------------------------------

def calc_nse_mis_charges(
    side: str,
    qty: int,
    entry_price: float,
    exit_price: float,
    broker_schedule: str = "A",
) -> float:
    if side == "LONG":
        buy_val = qty * entry_price
        sell_val = qty * exit_price
    else:
        sell_val = qty * entry_price
        buy_val = qty * exit_price

    turnover = buy_val + sell_val

    def leg_brok(notional: float) -> float:
        if broker_schedule.upper() == "A":
            return max(5.0, min(20.0, 0.001 * notional))
        return min(20.0, 0.0003 * notional)

    brokerage = leg_brok(buy_val) + leg_brok(sell_val)
    nse_etc_ipft = 0.0000307 * turnover
    sebi_fee = 0.000001 * turnover
    gst = 0.18 * (brokerage + nse_etc_ipft + sebi_fee)
    stt = float(math.floor(sell_val * 0.00025 + 0.5))
    stamp_duty = 0.00003 * buy_val
    return brokerage + nse_etc_ipft + sebi_fee + gst + stt + stamp_duty


# ---------------------------------------------------------------------------
# 3. Data Loading & Leak-Free Precomputation
# ---------------------------------------------------------------------------

def _standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    ts_col = next((c for c in ("datetime", "timestamp", "date", "time") if c in df.columns), None)
    if ts_col is None:
        if isinstance(df.index, pd.DatetimeIndex):
            df["datetime"] = df.index
            ts_col = "datetime"
        else:
            raise ValueError("Missing datetime/timestamp column.")

    dt = pd.to_datetime(df[ts_col])
    if dt.dt.tz is not None:
        dt = dt.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df["dt"] = dt

    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    df = df[["dt", "open", "high", "low", "close", "volume"]].dropna(subset=["dt", "open", "high", "low", "close"])
    df = df.sort_values("dt").drop_duplicates(subset=["dt"], keep="last")
    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    return df


def _wilders_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def load_symbol_cache(
    file_path: Path,
    daily_dir: Optional[Path],
    ca_dates: set,
    ca_anomaly_jump_pct: float = 0.25,
) -> Optional[SymbolCache]:
    symbol = file_path.stem.upper()
    raw = pd.read_parquet(file_path) if file_path.suffix.lower() == ".parquet" else pd.read_csv(file_path)
    df1 = _standardize_ohlcv(raw)

    # Regular NSE session 09:15..15:29 with strictly positive traded volume
    mins = df1["dt"].dt.hour * 60 + df1["dt"].dt.minute
    df1 = df1[(mins >= OPEN_MIN) & (mins <= CLOSE_MIN) & (df1["volume"] > 0.0)].copy()
    if df1.empty:
        return None

    df1["date"] = df1["dt"].dt.date
    df1["minute"] = df1["dt"].dt.hour * 60 + df1["dt"].dt.minute

    dates = np.array(sorted(df1["date"].unique()))
    n_days = len(dates)
    if n_days < 25:
        return None
    date_to_idx = {d: idx for idx, d in enumerate(dates)}
    regular_date_set = set(dates)
    first_1m_date, last_1m_date = dates[0], dates[-1]

    daily_from_1m = (
        df1.groupby("date", sort=True)
        .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
        .reset_index()
    )
    if daily_dir is not None:
        ext_path = next((p for p in (daily_dir / f"{symbol}.parquet", daily_dir / f"{symbol}.csv") if p.exists()), None)
        if ext_path is not None:
            d_raw = pd.read_parquet(ext_path) if ext_path.suffix.lower() == ".parquet" else pd.read_csv(ext_path)
            d_std = _standardize_ohlcv(d_raw)
            d_std["date"] = d_std["dt"].dt.date
            daily_ext = (
                d_std.groupby("date", sort=True)
                .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
                .reset_index()
            )
            keep_mask = (daily_ext["date"] < first_1m_date) | (
                (daily_ext["date"] >= first_1m_date)
                & (daily_ext["date"] <= last_1m_date)
                & (daily_ext["date"].isin(regular_date_set))
            )
            daily_df = daily_ext[keep_mask].sort_values("date").reset_index(drop=True)
        else:
            daily_df = daily_from_1m
    else:
        daily_df = daily_from_1m

    # Strictly prior-day (t-1) features via shift(1)
    daily_df["atr14"] = _wilders_atr(daily_df["high"], daily_df["low"], daily_df["close"], period=14)
    daily_df["val_traded"] = daily_df["close"] * daily_df["volume"]
    daily_df["adv20"] = daily_df["val_traded"].rolling(20, min_periods=20).mean()

    overnight_jump = (daily_df["open"] - daily_df["close"].shift(1)).abs() / daily_df["close"].shift(1)
    is_ca_event = daily_df["date"].isin(ca_dates) | (overnight_jump >= ca_anomaly_jump_pct)
    daily_df["ca_blocked"] = is_ca_event.rolling(21, min_periods=1).max().fillna(0).astype(bool)

    daily_df["pdh"] = daily_df["high"].shift(1)
    daily_df["pdl"] = daily_df["low"].shift(1)
    daily_df["pdc"] = daily_df["close"].shift(1)
    daily_df["prev_atr14"] = daily_df["atr14"].shift(1)
    daily_df["prev_adv20"] = daily_df["adv20"].shift(1)

    daily_indexed = daily_df.set_index("date").reindex(dates)
    pdh = daily_indexed["pdh"].to_numpy(dtype=np.float64)
    pdl = daily_indexed["pdl"].to_numpy(dtype=np.float64)
    pdc = daily_indexed["pdc"].to_numpy(dtype=np.float64)
    daily_atr14 = daily_indexed["prev_atr14"].to_numpy(dtype=np.float64)
    adv20 = daily_indexed["prev_adv20"].to_numpy(dtype=np.float64)
    ca_blocked = daily_indexed["ca_blocked"].fillna(False).to_numpy(dtype=bool)

    o5 = np.full((n_days, N_5M_BARS), np.nan, dtype=np.float64)
    h5 = np.full((n_days, N_5M_BARS), np.nan, dtype=np.float64)
    l5 = np.full((n_days, N_5M_BARS), np.nan, dtype=np.float64)
    c5 = np.full((n_days, N_5M_BARS), np.nan, dtype=np.float64)
    v5 = np.zeros((n_days, N_5M_BARS), dtype=np.float64)
    is_synth5 = np.ones((n_days, N_5M_BARS), dtype=bool)
    cumv5 = np.zeros((n_days, N_5M_BARS), dtype=np.float64)

    or_valid = np.zeros(n_days, dtype=bool)
    orh = np.full(n_days, np.nan, dtype=np.float64)
    orl = np.full(n_days, np.nan, dtype=np.float64)
    day_open = np.full(n_days, np.nan, dtype=np.float64)
    valid_baseline_day = np.zeros(n_days, dtype=bool)
    bars_1m: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for d, grp in df1.groupby("date", sort=False):
        d_idx = date_to_idx[d]
        m_offsets = grp["minute"].to_numpy(dtype=np.int32) - OPEN_MIN
        o1_arr = np.full(375, np.nan, dtype=np.float64)
        h1_arr = np.full(375, np.nan, dtype=np.float64)
        l1_arr = np.full(375, np.nan, dtype=np.float64)
        c1_arr = np.full(375, np.nan, dtype=np.float64)
        v1_arr = np.zeros(375, dtype=np.float64)
        val1_arr = np.zeros(375, dtype=bool)

        o1_arr[m_offsets] = grp["open"].to_numpy(dtype=np.float64)
        h1_arr[m_offsets] = grp["high"].to_numpy(dtype=np.float64)
        l1_arr[m_offsets] = grp["low"].to_numpy(dtype=np.float64)
        c1_arr[m_offsets] = grp["close"].to_numpy(dtype=np.float64)
        v1_arr[m_offsets] = grp["volume"].to_numpy(dtype=np.float64)
        val1_arr[m_offsets] = True
        bars_1m[d_idx] = (o1_arr, h1_arr, l1_arr, c1_arr, v1_arr, val1_arr)

        raw_5m_count = 0
        cum_v = 0.0
        for b in range(N_5M_BARS):
            s = b * 5
            e = s + 5
            mask = val1_arr[s:e]
            if mask.any():
                raw_5m_count += 1
                idxs = np.nonzero(mask)[0] + s
                o5[d_idx, b] = o1_arr[idxs[0]]
                h5[d_idx, b] = float(np.nanmax(h1_arr[idxs]))
                l5[d_idx, b] = float(np.nanmin(l1_arr[idxs]))
                c5[d_idx, b] = c1_arr[idxs[-1]]
                bv = float(np.sum(v1_arr[idxs]))
                v5[d_idx, b] = bv
                is_synth5[d_idx, b] = False
                cum_v += bv
            cumv5[d_idx, b] = cum_v

        if raw_5m_count >= 70 and not is_synth5[d_idx, 0]:
            valid_baseline_day[d_idx] = True

        if (
            not is_synth5[d_idx, 0]
            and not is_synth5[d_idx, 1]
            and not is_synth5[d_idx, 2]
            and v5[d_idx, 0] > 0.0
            and (h5[d_idx, 0] > l5[d_idx, 0])
            and (h5[d_idx, 1] > l5[d_idx, 1])
            and (h5[d_idx, 2] > l5[d_idx, 2])
        ):
            or_valid[d_idx] = True
            day_open[d_idx] = o5[d_idx, 0]
            orh[d_idx] = float(np.max(h5[d_idx, 0:3]))
            orl[d_idx] = float(np.min(l5[d_idx, 0:3]))

    # Backward-looking 20-valid-session clock-aligned median TOD-RVOL
    rvol_cum5 = np.full((n_days, N_5M_BARS), np.nan, dtype=np.float64)
    rvol_bar5 = np.full((n_days, N_5M_BARS), np.nan, dtype=np.float64)
    valid_hist: List[int] = []
    for d_idx in range(n_days):
        if len(valid_hist) >= 20:
            win = valid_hist[-20:]
            med_cum = np.median(cumv5[win, :], axis=0)
            med_bar = np.median(v5[win, :], axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                rvol_cum5[d_idx, :] = np.where(med_cum > 0.0, cumv5[d_idx, :] / med_cum, np.nan)
                rvol_bar5[d_idx, :] = np.where(med_bar > 0.0, v5[d_idx, :] / med_bar, np.nan)
        if valid_baseline_day[d_idx]:
            valid_hist.append(d_idx)

    return SymbolCache(
        symbol=symbol,
        dates=dates,
        date_to_idx=date_to_idx,
        pdh=pdh,
        pdl=pdl,
        pdc=pdc,
        daily_atr14=daily_atr14,
        adv20=adv20,
        ca_blocked=ca_blocked,
        o5=o5,
        h5=h5,
        l5=l5,
        c5=c5,
        v5=v5,
        is_synth5=is_synth5,
        rvol_cum5=rvol_cum5,
        rvol_bar5=rvol_bar5,
        or_valid=or_valid,
        orh=orh,
        orl=orl,
        day_open=day_open,
        bars_1m=bars_1m,
    )


def load_universe(
    data_dir: Path,
    daily_dir: Optional[Path] = None,
    ca_csv: Optional[Path] = None,
    ca_anomaly_jump_pct: float = 0.25,
) -> Dict[str, SymbolCache]:
    ca_map: Dict[str, set] = {}
    if ca_csv is not None and ca_csv.exists():
        ca_df = pd.read_csv(ca_csv)
        ca_df.columns = [c.strip().lower() for c in ca_df.columns]
        for row in ca_df.itertuples(index=False):
            sym = str(row.symbol).strip().upper()
            dt = pd.to_datetime(row.date).date()
            ca_map.setdefault(sym, set()).add(dt)

    files = sorted(list(data_dir.glob("*.parquet")) + list(data_dir.glob("*.csv")))
    if not files:
        raise FileNotFoundError(f"No .parquet or .csv files found in {data_dir}")

    universe: Dict[str, SymbolCache] = {}
    for fp in files:
        sym = fp.stem.upper()
        sc = load_symbol_cache(fp, daily_dir, ca_map.get(sym, set()), ca_anomaly_jump_pct)
        if sc is not None:
            universe[sc.symbol] = sc
    return universe


# ---------------------------------------------------------------------------
# 4. Sweep-and-Reclaim Detection & 1-Minute Event-Chronological Engine
# ---------------------------------------------------------------------------

def _fmt_min(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


def _build_levels(orh: float, orl: float, pdh: float, pdl: float, atr: float, merge_mult: float) -> Tuple[List[float], List[float]]:
    """
    Returns intact (upper_levels, lower_levels) known strictly at 09:30 IST.
    PDH is included only if intact at or above ORH; PDL only if intact at or below ORL.
    """
    merge_dist = merge_mult * atr
    if np.isfinite(pdh) and pdh >= orh:
        if (pdh - orh) <= merge_dist:
            up_lvls = [pdh]
        else:
            up_lvls = [pdh, orh]
    else:
        up_lvls = [orh]

    if np.isfinite(pdl) and pdl <= orl:
        if (orl - pdl) <= merge_dist:
            dn_lvls = [pdl]
        else:
            dn_lvls = [pdl, orl]
    else:
        dn_lvls = [orl]

    return up_lvls, dn_lvls


def _detect_sweep_reclaim(
    sc: SymbolCache,
    d_idx: int,
    b: int,
    up_lvls: List[float],
    dn_lvls: List[float],
    atr: float,
    cfg: StrategyB2Config,
) -> Optional[Tuple[str, float, float]]:
    """
    Checks closed 5m bar `b` (and fresh post-OR `b-1` for 2-bar failed breakout) for a Sweep-and-Reclaim.
    Enforces fresh origin-inside confirmation so stale breakouts/breakdowns never fire false sweeps.
    Returns (side, sweep_extreme, sweep_rvol_bar) or None.
    """
    bo = float(sc.o5[d_idx, b])
    bh = float(sc.h5[d_idx, b])
    bl = float(sc.l5[d_idx, b])
    bc = float(sc.c5[d_idx, b])
    bar_rng = max(bh - bl, 1e-9)
    rb_cur = float(sc.rvol_bar5[d_idx, b])
    rc_cur = float(sc.rvol_cum5[d_idx, b])

    has_prev_bar = (b >= 1) and (not sc.is_synth5[d_idx, b - 1])
    has_prev_sig = (b >= SIG_START_5M_IDX + 1) and has_prev_bar
    has_prev2_bar = (b >= 2) and (not sc.is_synth5[d_idx, b - 2])

    pc = float(sc.c5[d_idx, b - 1]) if has_prev_bar else float("nan")
    if has_prev_sig:
        po = float(sc.o5[d_idx, b - 1])
        ph = float(sc.h5[d_idx, b - 1])
        pl = float(sc.l5[d_idx, b - 1])
        rb_prev = float(sc.rvol_bar5[d_idx, b - 1])
    else:
        po = ph = pl = rb_prev = float("nan")
    p2c = float(sc.c5[d_idx, b - 2]) if has_prev2_bar else float("nan")

    min_sweep = cfg.min_sweep_atr_mult * atr
    short_hit: Optional[Tuple[float, float]] = None
    long_hit: Optional[Tuple[float, float]] = None

    # Upper liquidity sweep -> SHORT reclaim
    if cfg.side_mode in ("both", "short"):
        bear_reject = (bc < bo) or ((bh - bc) / bar_rng >= 0.50)
        for lvl in up_lvls:
            origin_in_1 = (bo <= lvl) or (has_prev_bar and pc <= lvl)
            one_bar = origin_in_1 and (bh >= lvl + min_sweep) and (bc < lvl) and bear_reject

            origin_in_2 = has_prev_sig and ((po <= lvl) or (has_prev2_bar and p2c <= lvl))
            two_bar = (
                origin_in_2
                and (pc > lvl)
                and (max(ph, bh) >= lvl + min_sweep)
                and (bc < lvl)
            )
            if one_bar or two_bar:
                ext = max(ph, bh) if two_bar else bh
                rvol_s = max(rb_cur, rb_prev) if (two_bar and np.isfinite(rb_prev)) else rb_cur
                short_hit = (ext, rvol_s)
                break

    # Lower liquidity sweep -> LONG reclaim
    if cfg.side_mode in ("both", "long"):
        bull_reject = (bc > bo) or ((bc - bl) / bar_rng >= 0.50)
        for lvl in dn_lvls:
            origin_in_1 = (bo >= lvl) or (has_prev_bar and pc >= lvl)
            one_bar = origin_in_1 and (bl <= lvl - min_sweep) and (bc > lvl) and bull_reject

            origin_in_2 = has_prev_sig and ((po >= lvl) or (has_prev2_bar and p2c >= lvl))
            two_bar = (
                origin_in_2
                and (pc < lvl)
                and (min(pl, bl) <= lvl - min_sweep)
                and (bc > lvl)
            )
            if one_bar or two_bar:
                ext = min(pl, bl) if two_bar else bl
                rvol_s = max(rb_cur, rb_prev) if (two_bar and np.isfinite(rb_prev)) else rb_cur
                long_hit = (ext, rvol_s)
                break

    # Ambiguous outside bar sweeping both upper and lower levels on same candle -> skip
    if short_hit and long_hit:
        return None
    if not short_hit and not long_hit:
        return None

    side = "SHORT" if short_hit else "LONG"
    sweep_ext, rvol_sweep = short_hit if short_hit else long_hit

    if cfg.use_rvol_filter:
        if not (np.isfinite(rvol_sweep) and np.isfinite(rc_cur)):
            return None
        if rvol_sweep < cfg.rvol_sweep_bar_min or rc_cur < cfg.rvol_cum_min:
            return None

    return side, sweep_ext, (rvol_sweep if np.isfinite(rvol_sweep) else 0.0)


def run_backtest(
    universe: Dict[str, SymbolCache],
    trading_dates: List[object],
    cfg: StrategyB2Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[Tuple[object, int], List[float]]]:
    slip = cfg.slippage_bps / 10_000.0
    rng = np.random.default_rng(cfg.random_baseline_seed) if cfg.random_baseline_seed is not None else None
    is_random = (rng is not None) and (cfg.random_schedule is not None)
    tp_label = f"TP_{cfg.tp_r_mult:.1f}R"

    equity = float(cfg.initial_equity)
    trades: List[TradeRecord] = []
    daily_rows: List[dict] = []
    entry_schedule: Dict[Tuple[object, int], List[float]] = {}

    def close_position(
        pos: OpenPosition,
        exit_min: int,
        raw_exit_px: float,
        reason: str,
        day_str: str,
    ) -> Tuple[float, float]:
        nonlocal equity
        filled_exit = raw_exit_px * (1.0 - slip) if pos.side == "LONG" else raw_exit_px * (1.0 + slip)
        gross = (filled_exit - pos.filled_entry) * pos.qty if pos.side == "LONG" else (pos.filled_entry - filled_exit) * pos.qty
        charges = calc_nse_mis_charges(pos.side, pos.qty, pos.filled_entry, filled_exit, cfg.broker_schedule)
        net = gross - charges
        equity += net
        r_mult = net / pos.risk_rs_planned if pos.risk_rs_planned > 0 else 0.0
        notional_entry = pos.qty * pos.filled_entry
        risk_util = (pos.actual_risk_rs / pos.risk_rs_planned * 100.0) if pos.risk_rs_planned > 0 else 0.0

        trades.append(
            TradeRecord(
                date=day_str,
                symbol=pos.symbol,
                side=pos.side,
                qty=pos.qty,
                entry_time=_fmt_min(pos.entry_min),
                exit_time=_fmt_min(exit_min),
                exit_reason=reason,
                filled_entry=round(pos.filled_entry, 4),
                filled_exit=round(filled_exit, 4),
                stop_price=round(pos.stop_price, 4),
                pre_stop_dist=round(pos.pre_stop_dist, 4),
                notional_entry=round(notional_entry, 2),
                risk_rs_planned=round(pos.risk_rs_planned, 2),
                actual_risk_rs=round(pos.actual_risk_rs, 2),
                risk_util_pct=round(risk_util, 2),
                gross_pnl=round(gross, 2),
                charges=round(charges, 2),
                net_pnl=round(net, 2),
                r_multiple=round(r_mult, 4),
                small_leg_flag=(notional_entry < 50_000.0),
            )
        )
        return gross, net

    for day in trading_dates:
        day_str = str(day)
        sod_equity = equity
        risk_rs = cfg.risk_per_trade_pct * sod_equity
        max_notional_slot = (cfg.cash_buffer_mult * cfg.mis_leverage * sod_equity) / float(cfg.max_positions)
        daily_kill_gross_inr = cfg.daily_kill_r * risk_rs

        eligible: Dict[str, Tuple[SymbolCache, int, List[float], List[float]]] = {}
        for sym, sc in universe.items():
            d_idx = sc.date_to_idx.get(day)
            if d_idx is None or not sc.or_valid[d_idx] or sc.ca_blocked[d_idx]:
                continue
            pdh = sc.pdh[d_idx]
            pdl = sc.pdl[d_idx]
            pdc = sc.pdc[d_idx]
            atr = sc.daily_atr14[d_idx]
            adv = sc.adv20[d_idx]
            d_open = sc.day_open[d_idx]

            if not np.isfinite(atr) or not np.isfinite(adv) or not np.isfinite(pdc) or pdc <= 0.0:
                continue
            if adv < cfg.min_adv20_inr:
                continue
            if cfg.min_price_inr > 0.0 and pdc < cfg.min_price_inr:
                continue
            atr_pct = atr / pdc
            if atr_pct < cfg.min_atr_pct or atr_pct > cfg.max_atr_pct:
                continue
            if abs(d_open - pdc) / pdc >= cfg.max_overnight_gap_pct:
                continue

            orh = sc.orh[d_idx]
            orl = sc.orl[d_idx]
            if (orh - orl) < cfg.or_min_atr_mult * atr:
                continue

            up_lvls, dn_lvls = _build_levels(orh, orl, pdh, pdl, atr, cfg.level_merge_atr_mult)
            eligible[sym] = (sc, d_idx, up_lvls, dn_lvls)

        if not eligible:
            daily_rows.append({"date": day_str, "sod_equity": sod_equity, "eod_equity": equity, "daily_pnl": 0.0, "daily_ret": 0.0, "trades": 0})
            continue

        open_positions: Dict[str, OpenPosition] = {}
        pending_entries: Dict[int, List[PendingOrder]] = {}
        traded_today: set = set()
        daily_realized_gross = 0.0
        kill_switch_hit = False
        day_trade_count = 0

        for m in range(OR_END_MIN, CLOSE_MIN + 1):
            m_off = m - OPEN_MIN

            # 1. Hard EOD square-off at open of 15:10+
            if m >= EOD_EXIT_MIN and open_positions:
                to_eod: List[Tuple[str, float]] = []
                for sym in list(open_positions.keys()):
                    sc, d_idx, _, _ = eligible[sym]
                    o1, _, _, _, _, val1 = sc.bars_1m[d_idx]
                    if val1[m_off]:
                        to_eod.append((sym, float(o1[m_off])))
                for sym, px in to_eod:
                    pos = open_positions.pop(sym)
                    gross, _ = close_position(pos, m, px, "EOD_1510", day_str)
                    daily_realized_gross += gross
                    day_trade_count += 1
                    if daily_realized_gross <= daily_kill_gross_inr:
                        kill_switch_hit = True

            # 2. Process pending entries scheduled for open of minute m
            if m in pending_entries:
                queued = pending_entries.pop(m)
                if not kill_switch_hit and m < EOD_EXIT_MIN:
                    candidates = sorted(queued, key=lambda x: x.rank_score, reverse=True)
                    for order in candidates:
                        if len(open_positions) >= cfg.max_positions:
                            break
                        if order.symbol in traded_today or order.symbol in open_positions:
                            continue
                        sc, d_idx, _, _ = eligible[order.symbol]
                        o1, _, _, _, v1, val1 = sc.bars_1m[d_idx]
                        if not val1[m_off] or v1[m_off] <= 0.0:
                            continue

                        raw_open = float(o1[m_off])
                        # Invalidate fill if opening tick already broke back past sweep extreme
                        if order.sweep_extreme is not None:
                            if order.side == "SHORT" and raw_open >= order.sweep_extreme:
                                continue
                            if order.side == "LONG" and raw_open <= order.sweep_extreme:
                                continue

                        filled_entry = raw_open * (1.0 + slip) if order.side == "LONG" else raw_open * (1.0 - slip)
                        deployed = sum(p.qty * p.filled_entry for p in open_positions.values())
                        avail_bp = max(0.0, cfg.cash_buffer_mult * cfg.mis_leverage * min(sod_equity, equity) - deployed)
                        qty = min(order.qty, int(math.floor(avail_bp / filled_entry)))
                        if qty < 1:
                            continue

                        # Anchor SL/TP triggers to raw_open so slippage stress tests identical price paths
                        if order.side == "LONG":
                            stop_px = raw_open - order.pre_stop_dist
                            tp_px = (raw_open + cfg.tp_r_mult * order.pre_stop_dist) if cfg.variant.upper() == "A" else None
                        else:
                            stop_px = raw_open + order.pre_stop_dist
                            tp_px = (raw_open - cfg.tp_r_mult * order.pre_stop_dist) if cfg.variant.upper() == "A" else None

                        open_positions[order.symbol] = OpenPosition(
                            symbol=order.symbol,
                            side=order.side,
                            qty=qty,
                            signal_5m_idx=order.signal_5m_idx,
                            entry_min=m,
                            entry_5m_idx=order.fill_5m_idx,
                            raw_entry=raw_open,
                            filled_entry=filled_entry,
                            pre_stop_dist=order.pre_stop_dist,
                            stop_price=stop_px,
                            tp_price=tp_px,
                            risk_rs_planned=risk_rs,
                            actual_risk_rs=qty * order.pre_stop_dist,
                        )
                        traded_today.add(order.symbol)
                        entry_schedule.setdefault((day, order.signal_5m_idx), []).append(order.pre_stop_dist / raw_open)

            # 3. 1-minute Hard SL & Static TP checks (conservative: SL always precedes TP on same 1m bar)
            to_close_1m: List[Tuple[str, float, str]] = []
            for sym, pos in open_positions.items():
                sc, d_idx, _, _ = eligible[sym]
                o1, h1, l1, _, _, val1 = sc.bars_1m[d_idx]
                if not val1[m_off]:
                    continue
                bo = float(o1[m_off])
                bh = float(h1[m_off])
                bl = float(l1[m_off])

                if pos.side == "LONG":
                    if bo <= pos.stop_price:
                        to_close_1m.append((sym, bo, "BE_SL_GAP" if pos.be_armed else "HARD_SL_GAP"))
                    elif pos.tp_price is not None and bo >= pos.tp_price:
                        to_close_1m.append((sym, bo, "TP_GAP"))
                    elif bl <= pos.stop_price:
                        to_close_1m.append((sym, pos.stop_price, "BE_SL" if pos.be_armed else "HARD_SL"))
                    elif pos.tp_price is not None and bh >= pos.tp_price:
                        to_close_1m.append((sym, pos.tp_price, tp_label))
                else:
                    if bo >= pos.stop_price:
                        to_close_1m.append((sym, bo, "BE_SL_GAP" if pos.be_armed else "HARD_SL_GAP"))
                    elif pos.tp_price is not None and bo <= pos.tp_price:
                        to_close_1m.append((sym, bo, "TP_GAP"))
                    elif bh >= pos.stop_price:
                        to_close_1m.append((sym, pos.stop_price, "BE_SL" if pos.be_armed else "HARD_SL"))
                    elif pos.tp_price is not None and bl <= pos.tp_price:
                        to_close_1m.append((sym, pos.tp_price, tp_label))

            for sym, px, reason in to_close_1m:
                pos = open_positions.pop(sym)
                gross, _ = close_position(pos, m, px, reason, day_str)
                daily_realized_gross += gross
                day_trade_count += 1
                if daily_realized_gross <= daily_kill_gross_inr:
                    kill_switch_hit = True

            # 4. At 5-minute bar closes (09:34, 09:39, ..., 15:29)
            if (m_off % 5) == 4:
                closed_5m = m_off // 5

                # 4a. Variant B (+1.0R Breakeven stop lock anchored to raw_entry for next minute onward)
                if cfg.variant.upper() == "B" and m < EOD_EXIT_MIN:
                    for sym, pos in open_positions.items():
                        if pos.be_armed or closed_5m < pos.entry_5m_idx:
                            continue
                        sc, d_idx, _, _ = eligible[sym]
                        if sc.is_synth5[d_idx, closed_5m]:
                            continue
                        bc = float(sc.c5[d_idx, closed_5m])
                        if pos.side == "LONG" and bc >= pos.raw_entry + cfg.be_arm_r_mult * pos.pre_stop_dist:
                            pos.be_armed = True
                            pos.stop_price = pos.raw_entry
                        elif pos.side == "SHORT" and bc <= pos.raw_entry - cfg.be_arm_r_mult * pos.pre_stop_dist:
                            pos.be_armed = True
                            pos.stop_price = pos.raw_entry

                # 4b. Sweep-and-Reclaim Entry Scan (09:30..11:25 -> idx 3..26)
                if SIG_START_5M_IDX <= closed_5m <= SIG_END_5M_IDX:
                    fill_5m = closed_5m + 1 + cfg.entry_delay_bars
                    fill_min = int(GRID_5M_MINS[fill_5m]) if fill_5m < N_5M_BARS else EOD_EXIT_MIN

                    if is_random:
                        sched_stops = cfg.random_schedule.get((day, closed_5m), [])
                        if sched_stops and not kill_switch_hit:
                            pool_syms = [
                                s for s, (sc, d_idx, _, _) in eligible.items()
                                if s not in traded_today
                                and s not in open_positions
                                and not sc.is_synth5[d_idx, closed_5m]
                            ]
                            if pool_syms:
                                perm = rng.permutation(len(pool_syms))
                                for idx_i in range(min(len(sched_stops), len(perm))):
                                    sym = pool_syms[int(perm[idx_i])]
                                    if cfg.side_mode == "long":
                                        side = "LONG"
                                    elif cfg.side_mode == "short":
                                        side = "SHORT"
                                    else:
                                        side = "LONG" if rng.random() < cfg.random_p_long else "SHORT"
                                    sc, d_idx, _, _ = eligible[sym]
                                    bc = float(sc.c5[d_idx, closed_5m])
                                    pre_stop = sched_stops[idx_i] * bc
                                    if pre_stop <= 0.0:
                                        continue
                                    qty = min(
                                        int(math.floor(risk_rs / pre_stop)),
                                        int(math.floor(max_notional_slot / bc)),
                                    )
                                    if qty >= 1:
                                        pending_entries.setdefault(fill_min, []).append(
                                            PendingOrder(
                                                symbol=sym,
                                                side=side,
                                                signal_5m_idx=closed_5m,
                                                fill_5m_idx=fill_5m,
                                                fill_min=fill_min,
                                                pre_stop_dist=pre_stop,
                                                sweep_extreme=None,
                                                qty=qty,
                                                rank_score=float(rng.random()),
                                                signal_close=bc,
                                            )
                                        )
                    else:
                        if not kill_switch_hit:
                            for sym, (sc, d_idx, up_lvls, dn_lvls) in eligible.items():
                                if sym in traded_today or sym in open_positions:
                                    continue
                                if sc.is_synth5[d_idx, closed_5m]:
                                    continue
                                atr = float(sc.daily_atr14[d_idx])
                                hit = _detect_sweep_reclaim(sc, d_idx, closed_5m, up_lvls, dn_lvls, atr, cfg)
                                if hit is None:
                                    continue

                                side, sweep_ext, sweep_rvol = hit
                                bc = float(sc.c5[d_idx, closed_5m])
                                buf = cfg.stop_buf_atr_mult * atr
                                raw_stop_dist = (sweep_ext + buf - bc) if side == "SHORT" else (bc - (sweep_ext - buf))

                                # Never tighten a stop inside the sweep wick; skip blown-out candles > 2.0%
                                if raw_stop_dist <= 0.0 or raw_stop_dist > cfg.max_stop_pct * bc:
                                    continue
                                pre_stop = max(raw_stop_dist, cfg.min_stop_pct * bc)

                                qty = min(
                                    int(math.floor(risk_rs / pre_stop)),
                                    int(math.floor(max_notional_slot / bc)),
                                )
                                if qty < 1:
                                    continue

                                rank_score = sweep_rvol if cfg.use_rvol_filter else float(sc.adv20[d_idx])
                                pending_entries.setdefault(fill_min, []).append(
                                    PendingOrder(
                                        symbol=sym,
                                        side=side,
                                        signal_5m_idx=closed_5m,
                                        fill_5m_idx=fill_5m,
                                        fill_min=fill_min,
                                        pre_stop_dist=pre_stop,
                                        sweep_extreme=sweep_ext,
                                        qty=qty,
                                        rank_score=rank_score,
                                        signal_close=bc,
                                    )
                                )

        # Safety net square-off for symbols halted through 15:10..15:29
        for sym in list(open_positions.keys()):
            pos = open_positions.pop(sym)
            sc, d_idx, _, _ = eligible[sym]
            _, _, _, c1, _, val1 = sc.bars_1m[d_idx]
            valid_idxs = np.nonzero(val1)[0]
            fallback_idx = int(valid_idxs[-1])
            close_position(pos, OPEN_MIN + fallback_idx, float(c1[fallback_idx]), "EOD_FALLBACK", day_str)
            day_trade_count += 1

        daily_ret = (equity - sod_equity) / sod_equity if sod_equity > 0 else 0.0
        daily_rows.append(
            {
                "date": day_str,
                "sod_equity": round(sod_equity, 2),
                "eod_equity": round(equity, 2),
                "daily_pnl": round(equity - sod_equity, 2),
                "daily_ret": daily_ret,
                "trades": day_trade_count,
            }
        )

    trades_df = pd.DataFrame([asdict(t) for t in trades])
    daily_df = pd.DataFrame(daily_rows)
    return trades_df, daily_df, entry_schedule


# ---------------------------------------------------------------------------
# 5. Metrics, Splits & Audit Suite
# ---------------------------------------------------------------------------

def summarize_run(trades_df: pd.DataFrame, daily_df: pd.DataFrame) -> dict:
    n_trades = len(trades_df)
    active_days = int((daily_df["trades"] > 0).sum()) if not daily_df.empty else 0
    total_days = len(daily_df)

    if daily_df.empty:
        return {"trades": 0, "active_days": 0, "pf": 0.0, "exp_r": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0}

    eq = daily_df["eod_equity"].to_numpy(dtype=np.float64)
    rets = daily_df["daily_ret"].to_numpy(dtype=np.float64)
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    max_dd_pct = float(abs(dd.min()) * 100.0) if len(dd) else 0.0

    std = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float((np.mean(rets) / std) * math.sqrt(252.0)) if std > 1e-12 else 0.0
    total_ret_pct = float(((eq[-1] / daily_df["sod_equity"].iloc[0]) - 1.0) * 100.0)

    if n_trades == 0:
        return {
            "total_days": total_days,
            "active_days": 0,
            "trades": 0,
            "win_rate_pct": 0.0,
            "pf": 0.0,
            "gross_exp_r": 0.0,
            "avg_charges_r": 0.0,
            "exp_r": 0.0,
            "sharpe": round(sharpe, 3),
            "total_ret_pct": round(total_ret_pct, 2),
            "max_dd_pct": round(max_dd_pct, 2),
            "avg_risk_util_pct": 0.0,
            "small_leg_pct": 0.0,
        }

    wins = trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"].sum()
    losses = abs(trades_df.loc[trades_df["net_pnl"] < 0, "net_pnl"].sum())
    pf = round(float(wins / losses), 3) if losses > 0 else (999.0 if wins > 0 else 0.0)
    win_rate = float((trades_df["net_pnl"] > 0).mean() * 100.0)
    gross_exp_r = float((trades_df["gross_pnl"] / trades_df["risk_rs_planned"]).mean())
    avg_charges_r = float((trades_df["charges"] / trades_df["risk_rs_planned"]).mean())
    exp_r = float(trades_df["r_multiple"].mean())
    avg_risk_util = float(trades_df["risk_util_pct"].mean())
    small_leg_pct = float(trades_df["small_leg_flag"].mean() * 100.0)

    return {
        "total_days": total_days,
        "active_days": active_days,
        "trades": n_trades,
        "win_rate_pct": round(win_rate, 2),
        "pf": pf,
        "gross_exp_r": round(gross_exp_r, 4),
        "avg_charges_r": round(avg_charges_r, 4),
        "exp_r": round(exp_r, 4),
        "sharpe": round(sharpe, 3),
        "total_ret_pct": round(total_ret_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "avg_risk_util_pct": round(avg_risk_util, 1),
        "small_leg_pct": round(small_leg_pct, 1),
    }


def split_dates_50_20_30(eval_dates: List[object]) -> Tuple[List[object], List[object], List[object]]:
    n = len(eval_dates)
    i1 = int(n * 0.50)
    i2 = int(n * 0.70)
    return eval_dates[:i1], eval_dates[i1:i2], eval_dates[i2:]


def run_audit_suite(args: argparse.Namespace) -> None:
    universe = load_universe(
        data_dir=Path(args.data_dir),
        daily_dir=Path(args.daily_dir) if args.daily_dir else None,
        ca_csv=Path(args.ca_csv) if args.ca_csv else None,
    )
    all_dates = sorted({d for sc in universe.values() for d in sc.dates})
    if len(all_dates) <= 60:
        raise ValueError("Insufficient history: need > 60 trading dates (20-day warm-up + splits).")

    eval_dates = all_dates[20:]
    is_dates, val_dates, oos_dates = split_dates_50_20_30(eval_dates)
    print(
        f"Loaded {len(universe)} symbols | {len(eval_dates)} post-warmup dates "
        f"(IS: {len(is_dates)}, Val: {len(val_dates)}, OOS: {len(oos_dates)}) | "
        f"Sizing Mode: {args.sizing_mode.upper()}"
    )

    base_kw = dict(
        sizing_mode=args.sizing_mode,
        broker_schedule=args.broker,
        min_price_inr=0.0 if args.split_adjusted else 100.0,
        initial_equity=1_000_000.0,
    )

    # 1. IS + Validation Selection Matrix
    print("\n--- Strategy B2 v1.0.1 IS + Validation Selection (Scale-Neutral ₹10L, 5 bps) ---")
    selection_results = []
    selection_json = []
    for var in ("A", "B"):
        for side_mode in ("both", "long", "short"):
            cfg = StrategyB2Config(variant=var, side_mode=side_mode, slippage_bps=5.0, **base_kw)
            t_is, d_is, _ = run_backtest(universe, is_dates, cfg)
            t_val, d_val, _ = run_backtest(universe, val_dates, cfg)
            s_is = summarize_run(t_is, d_is)
            s_val = summarize_run(t_val, d_val)
            selection_results.append((var, side_mode, s_is, s_val))
            selection_json.append({"variant": var, "side_mode": side_mode, "is": s_is, "val": s_val})
            print(
                f"Var {var} | {side_mode:5s} | "
                f"IS: {s_is['trades']:4d} tr, WR {s_is['win_rate_pct']:5.1f}%, PF {s_is['pf']:.2f}, "
                f"Gr {s_is['gross_exp_r']:+.3f}R, Chg {s_is['avg_charges_r']:.3f}R, Net {s_is['exp_r']:+.3f}R, Sh {s_is['sharpe']:+.2f} | "
                f"Val: {s_val['trades']:4d} tr, WR {s_val['win_rate_pct']:5.1f}%, PF {s_val['pf']:.2f}, "
                f"Gr {s_val['gross_exp_r']:+.3f}R, Chg {s_val['avg_charges_r']:.3f}R, Net {s_val['exp_r']:+.3f}R, Sh {s_val['sharpe']:+.2f}"
            )

    req_var = None if (args.variant is None or args.variant.lower() == "auto") else args.variant.upper()
    req_side = None if (args.side_mode is None or args.side_mode.lower() == "auto") else args.side_mode.lower()

    filtered = selection_results
    if req_var:
        filtered = [r for r in filtered if r[0] == req_var]
    if req_side:
        filtered = [r for r in filtered if r[1] == req_side]

    # Strict OOS eligibility: positive Sharpe on BOTH IS and Validation + >=30 Val trades
    valid_cands = [r for r in filtered if r[2]["sharpe"] > 0.0 and r[3]["sharpe"] > 0.0 and r[3]["trades"] >= 30]
    if valid_cands:
        oos_eligible = True
        best = max(valid_cands, key=lambda r: r[3]["sharpe"])
        chosen_var, chosen_side = best[0], best[1]
        print(f"\nLocked Viable Candidate for Plateau & OOS: Variant {chosen_var}, Side={chosen_side}")
    else:
        oos_eligible = False
        best = max(filtered, key=lambda r: r[3]["exp_r"])
        chosen_var, chosen_side = best[0], best[1]
        print(
            f"\n[NO_VIABLE_CANDIDATE] Zero configs achieved positive IS & Val Sharpe + >=30 Val trades. "
            f"Running diagnostic plateau on highest Val net exp_r sleeve: Variant {chosen_var}, Side={chosen_side}"
        )

    # 2. Parameter Plateau Check strictly on Validation split (3x3 sweep RVOL x stop buffer)
    print("\n--- Parameter Plateau Check (Validation Split) ---")
    plateau_rows = []
    for rvol_s in (1.2, 1.5, 2.0):
        for buf_m in (0.05, 0.08, 0.12):
            pcfg = StrategyB2Config(
                variant=chosen_var,
                side_mode=chosen_side,
                rvol_sweep_bar_min=rvol_s,
                stop_buf_atr_mult=buf_m,
                **base_kw,
            )
            pt, pd_df, _ = run_backtest(universe, val_dates, pcfg)
            ps = summarize_run(pt, pd_df)
            plateau_rows.append({"rvol_sweep": rvol_s, "stop_buf_atr": buf_m, **ps})
            print(
                f"SweepRVOL>={rvol_s:.1f} | Buf={buf_m:.2f}*ATR -> "
                f"Trades={ps['trades']:4d}, WR={ps['win_rate_pct']:5.1f}%, PF={ps['pf']:.2f}, "
                f"Gr={ps['gross_exp_r']:+.3f}R, Chg={ps['avg_charges_r']:.3f}R, Net={ps['exp_r']:+.3f}R"
            )

    plateau_pass = all((row["trades"] > 0 and row["exp_r"] > 0.0) for row in plateau_rows)
    print(f"Validation Plateau Gate (all 9 neighbors net positive): {plateau_pass}")

    summary_out = {
        "strategy": "B2_v1_0_1_Sweep_and_Reclaim",
        "sizing_mode": args.sizing_mode.upper(),
        "symbols_loaded": len(universe),
        "post_warmup_dates": len(eval_dates),
        "split_counts": {"is": len(is_dates), "val": len(val_dates), "oos": len(oos_dates)},
        "selection_matrix": selection_json,
        "oos_eligible": oos_eligible,
        "locked_variant": chosen_var,
        "locked_side_mode": chosen_side,
        "plateau_validation": plateau_rows,
        "plateau_val_all_positive": plateau_pass,
        "oos_executed": False,
    }

    out = Path(args.out_dir) if args.out_dir else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    if not args.run_oos:
        if out is not None:
            (out / "audit_summary.json").write_text(json.dumps(summary_out, indent=2))
            print(f"\n[HOLD] OOS split untouched. IS/Val report saved to {out / 'audit_summary.json'}")
        return

    if not oos_eligible:
        summary_out["verdict"] = "NO_VIABLE_CANDIDATE_OOS_BLOCKED"
        if out is not None:
            (out / "audit_summary.json").write_text(json.dumps(summary_out, indent=2))
        print("\n[BLOCKED] OOS execution refused because zero configurations achieved positive IS & Val Sharpe.")
        return

    # 3. Single-Pass Out-of-Sample Audit & Mandatory Baselines
    print("\n=== SINGLE-PASS OUT-OF-SAMPLE (OOS) AUDIT ===")
    summary_out["oos_executed"] = True
    oos_base_cfg = StrategyB2Config(variant=chosen_var, side_mode=chosen_side, slippage_bps=5.0, **base_kw)
    t_oos, d_oos, oos_schedule = run_backtest(universe, oos_dates, oos_base_cfg)
    s_oos_5 = summarize_run(t_oos, d_oos)

    # 10 bps slippage stress
    t10, d10, _ = run_backtest(universe, oos_dates, StrategyB2Config(variant=chosen_var, side_mode=chosen_side, slippage_bps=10.0, **base_kw))
    s_oos_10 = summarize_run(t10, d10)

    # 1-bar REST latency delay stress (Open[i+2])
    tdel, ddel, _ = run_backtest(universe, oos_dates, StrategyB2Config(variant=chosen_var, side_mode=chosen_side, slippage_bps=5.0, entry_delay_bars=1, **base_kw))
    s_oos_delay = summarize_run(tdel, ddel)

    # Unfiltered Sweep Baseline (no TOD-RVOL filter, ADV_20 tie-breaker)
    tunf, dunf, _ = run_backtest(universe, oos_dates, StrategyB2Config(variant=chosen_var, side_mode=chosen_side, slippage_bps=5.0, use_rvol_filter=False, **base_kw))
    s_unfilt = summarize_run(tunf, dunf)

    # Timestamp-, count-, and stop-width-matched Random Baseline (30 Monte Carlo seeds)
    oos_p_long = float((t_oos["side"] == "LONG").mean()) if not t_oos.empty else 0.5
    n_seeds = 30
    rand_sharpes, rand_pfs, rand_exps = [], [], []
    for seed in range(n_seeds):
        tr, dr, _ = run_backtest(
            universe,
            oos_dates,
            StrategyB2Config(
                variant=chosen_var,
                side_mode=chosen_side,
                slippage_bps=5.0,
                random_baseline_seed=2000 + seed,
                random_schedule=oos_schedule,
                random_p_long=oos_p_long,
                **base_kw,
            ),
        )
        rs = summarize_run(tr, dr)
        rand_sharpes.append(rs["sharpe"])
        rand_pfs.append(rs["pf"])
        rand_exps.append(rs["exp_r"])

    p_val_sharpe = (sum(1 for x in rand_sharpes if x >= s_oos_5["sharpe"]) + 1.0) / (n_seeds + 1.0)
    s_rand = {
        "seeds": n_seeds,
        "unconditional_p_long": round(oos_p_long, 3),
        "median_sharpe": round(float(np.median(rand_sharpes)), 3),
        "median_pf": round(float(np.median(rand_pfs)), 3),
        "median_exp_r": round(float(np.median(rand_exps)), 4),
        "bootstrap_p_value": round(p_val_sharpe, 4),
    }

    # Tier-2 Live Capital Viability Check
    live_kw = dict(base_kw)
    live_kw["initial_equity"] = float(args.live_capital)
    tlive, dlive, _ = run_backtest(universe, oos_dates, StrategyB2Config(variant=chosen_var, side_mode=chosen_side, slippage_bps=5.0, **live_kw))
    s_live = summarize_run(tlive, dlive)

    alpha_gates = {
        "plateau_val_all_positive": plateau_pass,
        "active_days_ge_100": s_oos_5["active_days"] >= 100,
        "trades_ge_150": s_oos_5["trades"] >= 150,
        "pf_5bps_ge_1_25": s_oos_5["pf"] >= 1.25,
        "pf_10bps_gt_1_05": s_oos_10["pf"] > 1.05,
        "delay_1bar_exp_gt_0": s_oos_delay["exp_r"] > 0.0,
        "exp_5bps_ge_0_10R": s_oos_5["exp_r"] >= 0.10,
        "sharpe_beats_baselines": (s_oos_5["sharpe"] > 0) and (s_oos_5["sharpe"] > s_rand["median_sharpe"]) and (s_oos_5["sharpe"] > s_unfilt["sharpe"]),
        "max_dd_lt_15pct": s_oos_5["max_dd_pct"] < 15.0,
    }
    live_gates = {
        "live_pf_ge_1_15": s_live["pf"] >= 1.15,
        "live_exp_ge_0_05R": s_live["exp_r"] >= 0.05,
    }

    if not all(alpha_gates.values()):
        verdict = "REJECT_NO_ALPHA"
    elif not all(live_gates.values()):
        verdict = "ALPHA_PASS_BUT_FAILS_LIVE_CAPITAL_FEES"
    else:
        verdict = "PASS_TO_PAPER_TRADE"

    print(f"OOS Baseline (5 bps, ₹10L): {s_oos_5}")
    print(f"OOS Stress  (10 bps, ₹10L): {s_oos_10}")
    print(f"OOS 1-Bar Delay (Open+2)  : {s_oos_delay}")
    print(f"OOS Unfiltered Sweep      : {s_unfilt}")
    print(f"OOS Random Matched (30x)  : {s_rand}")
    print(f"OOS Live Capital (₹{args.live_capital:,.0f}): {s_live}")
    print(f"\nALPHA GATES: {json.dumps(alpha_gates, indent=2)}")
    print(f"LIVE CAPITAL GATES: {json.dumps(live_gates, indent=2)}")
    print(f"FINAL VERDICT: {verdict}")

    if out is not None:
        t_oos.to_csv(out / "oos_trades.csv", index=False)
        d_oos.to_csv(out / "oos_daily_equity.csv", index=False)
        summary_out.update(
            {
                "oos_baseline_5bps": s_oos_5,
                "oos_stress_10bps": s_oos_10,
                "oos_delay_1bar": s_oos_delay,
                "oos_unfiltered_sweep": s_unfilt,
                "oos_random_matched_baseline": s_rand,
                "oos_live_capital": s_live,
                "alpha_gates": alpha_gates,
                "live_gates": live_gates,
                "verdict": verdict,
            }
        )
        (out / "audit_summary.json").write_text(json.dumps(summary_out, indent=2))
        print(f"Artifacts saved to {out}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strategy B2 v1.0.1 Standalone NSE MIS Backtest Engine")
    p.add_argument("--data-dir", required=True, help="Directory with cached 1m symbol .parquet files")
    p.add_argument("--daily-dir", default=None, help="Directory with cached 1d warm-up .parquet files")
    p.add_argument("--ca-csv", default=None, help="Optional corporate actions CSV (symbol,date)")
    p.add_argument("--sizing-mode", choices=["2b", "2a"], default="2b", help="2b=1.4x MIS 0.60%% floor (default), 2a=1x cash 0.82%% floor")
    p.add_argument("--broker", choices=["A", "B"], default="A", help="A=Angel One, B=Zerodha/Dhan")
    p.add_argument("--live-capital", type=float, default=100_000.0, help="Tier-2 live deployment capital in INR")
    p.add_argument("--variant", choices=["auto", "A", "B"], default="auto", help="A=1.5R TP, B=+1R BE lock->EOD")
    p.add_argument("--side-mode", choices=["auto", "both", "long", "short"], default="auto")
    p.add_argument("--split-adjusted", action="store_true", help="Omit ₹100 price floor for split-adjusted history")
    p.add_argument("--run-oos", action="store_true", help="Unlock and run single-pass OOS audit")
    p.add_argument("--out-dir", default="results_strategy_b2_v1_0", help="Output directory for CSV/JSON artifacts")
    return p.parse_args()


if __name__ == "__main__":
    run_audit_suite(parse_args())
