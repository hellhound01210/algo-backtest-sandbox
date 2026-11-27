"""
RVCS_v1.0 — Residual Volatility-Compression Swing Backtest & 6-Gate Audit
Market: NSE Cash Equities (CNC Delivery, Long-Only, Unlevered)
Timeline: Stage A (T-1 Close) -> Stage B (T Close) -> Stage C (T+1 Open) -> Stage D (d >= T+1)
"""

import argparse
import math
import os
import pickle
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. UNIVERSE & MACRO-SECTOR MAP (~115 Liquid NSE Equities)
#    Includes current Nifty 100 leaders + liquid F&O/midcap & historical dropouts
#    Eligibility on any date T-1 is strictly gated by rolling 20d ₹50 Cr turnover.
# ==============================================================================
UNIVERSE_SECTORS: Dict[str, str] = {
    # Banking & Financials
    "HDFCBANK.NS": "FIN", "ICICIBANK.NS": "FIN", "SBIN.NS": "FIN",
    "KOTAKBANK.NS": "FIN", "AXISBANK.NS": "FIN", "BAJFINANCE.NS": "FIN",
    "BAJAJFINSV.NS": "FIN", "SHRIRAMFIN.NS": "FIN", "CHOLAFIN.NS": "FIN",
    "BANKBARODA.NS": "FIN", "PNB.NS": "FIN", "CANBK.NS": "FIN",
    "UNIONBANK.NS": "FIN", "INDUSINDBK.NS": "FIN", "FEDERALBNK.NS": "FIN",
    "IDFCFIRSTB.NS": "FIN", "AUBANK.NS": "FIN", "SBILIFE.NS": "FIN",
    "HDFCLIFE.NS": "FIN", "HDFCAMC.NS": "FIN", "MUTHOOTFIN.NS": "FIN",
    "PFC.NS": "FIN", "RECLTD.NS": "FIN", "JIOFIN.NS": "FIN",
    "BSE.NS": "FIN", "IRFC.NS": "FIN", "ABCAPITAL.NS": "FIN",
    # IT & Tech Services
    "TCS.NS": "IT", "INFY.NS": "IT", "HCLTECH.NS": "IT",
    "WIPRO.NS": "IT", "TECHM.NS": "IT", "LTIM.NS": "IT",
    "PERSISTENT.NS": "IT", "COFORGE.NS": "IT", "MPHASIS.NS": "IT",
    "OFSS.NS": "IT",
    # Auto & Ancillaries
    "M&M.NS": "AUTO", "MARUTI.NS": "AUTO", "BAJAJ-AUTO.NS": "AUTO",
    "EICHERMOT.NS": "AUTO", "TVSMOTOR.NS": "AUTO", "HEROMOTOCO.NS": "AUTO",
    "TMPV.NS": "AUTO", "TMCV.NS": "AUTO", "HYUNDAI.NS": "AUTO",
    "MOTHERSON.NS": "AUTO", "BOSCHLTD.NS": "AUTO", "ASHOKLEY.NS": "AUTO",
    "BHARATFORG.NS": "AUTO",
    # Pharma & Healthcare
    "SUNPHARMA.NS": "PHARMA", "CIPLA.NS": "PHARMA", "DRREDDY.NS": "PHARMA",
    "DIVISLAB.NS": "PHARMA", "APOLLOHOSP.NS": "PHARMA", "TORNTPHARM.NS": "PHARMA",
    "ZYDUSLIFE.NS": "PHARMA", "MAXHEALTH.NS": "PHARMA", "LUPIN.NS": "PHARMA",
    "AUROPHARMA.NS": "PHARMA", "BIOCON.NS": "PHARMA",
    # Metals & Mining
    "TATASTEEL.NS": "METALS", "JSWSTEEL.NS": "METALS", "HINDALCO.NS": "METALS",
    "VEDL.NS": "METALS", "JINDALSTEL.NS": "METALS", "HINDZINC.NS": "METALS",
    "NMDC.NS": "METALS", "SAIL.NS": "METALS",
    # Capital Goods, Defence & Industrials
    "LT.NS": "CAPGOODS", "HAL.NS": "CAPGOODS", "BEL.NS": "CAPGOODS",
    "SIEMENS.NS": "CAPGOODS", "ABB.NS": "CAPGOODS", "CGPOWER.NS": "CAPGOODS",
    "CUMMINSIND.NS": "CAPGOODS", "POLYCAB.NS": "CAPGOODS", "MAZDOCK.NS": "CAPGOODS",
    "SOLARINDS.NS": "CAPGOODS", "BHEL.NS": "CAPGOODS", "POWERINDIA.NS": "CAPGOODS",
    "DIXON.NS": "CAPGOODS",
    # Energy, Oil, Gas & Utilities
    "RELIANCE.NS": "ENERGY", "NTPC.NS": "ENERGY", "POWERGRID.NS": "ENERGY",
    "ONGC.NS": "ENERGY", "COALINDIA.NS": "ENERGY", "BPCL.NS": "ENERGY",
    "IOC.NS": "ENERGY", "GAIL.NS": "ENERGY", "TATAPOWER.NS": "ENERGY",
    "ADANIPOWER.NS": "ENERGY", "ADANIGREEN.NS": "ENERGY", "ADANIENSOL.NS": "ENERGY",
    "PETRONET.NS": "ENERGY", "IGL.NS": "ENERGY",
    # FMCG & Consumer
    "HINDUNILVR.NS": "CONS", "ITC.NS": "CONS", "NESTLEIND.NS": "CONS",
    "BRITANNIA.NS": "CONS", "TATACONSUM.NS": "CONS", "GODREJCP.NS": "CONS",
    "VBL.NS": "CONS", "TITAN.NS": "CONS", "ASIANPAINT.NS": "CONS",
    "PIDILITIND.NS": "CONS", "DMART.NS": "CONS", "TRENT.NS": "CONS",
    "UNITDSPR.NS": "CONS", "VOLTAS.NS": "CONS", "INDHOTEL.NS": "CONS",
    # Infra, Cement, Logistics & Realty
    "ULTRACEMCO.NS": "INFRA", "GRASIM.NS": "INFRA", "AMBUJACEM.NS": "INFRA",
    "SHREECEM.NS": "INFRA", "ADANIPORTS.NS": "INFRA", "ADANIENT.NS": "INFRA",
    "DLF.NS": "INFRA", "LODHA.NS": "INFRA", "INDIGO.NS": "INFRA",
    "CONCOR.NS": "INFRA",
    # Telecom & Digital Platforms
    "BHARTIARTL.NS": "TELECOM", "ETERNAL.NS": "TELECOM", "TATACOMM.NS": "TELECOM",
    "IRCTC.NS": "TELECOM",
}

BENCHMARK_TICKER = "^NSEI"


# ==============================================================================
# 2. EXACT NSE CNC COST MODEL (Effective Mar 1, 2026 — NSE/FA/73061)
# ==============================================================================
@dataclass
class CostConfig:
    preset: str = "A"             # "A" = Capped (Angel One style), "B" = Zero Delivery
    slippage_one_way: float = 0.00075  # 7.5 bps each way (15 bps RT baseline)

    def buy_charges(self, gross_val: float) -> float:
        if gross_val <= 0:
            return 0.0
        stt = round(gross_val * 0.00100)
        stamp = gross_val * 0.00015
        exch = gross_val * 0.0000307      # ₹306.99 txn + ₹0.01 IPFT per crore
        sebi = gross_val * 0.0000010      # ₹10 per crore
        brok = max(5.0, min(20.0, gross_val * 0.001)) if self.preset == "A" else 0.0
        gst = 0.18 * (brok + exch + sebi)
        return stt + stamp + exch + sebi + brok + gst

    def sell_charges(self, gross_val: float) -> float:
        if gross_val <= 0:
            return 0.0
        stt = round(gross_val * 0.00100)
        exch = gross_val * 0.0000307
        sebi = gross_val * 0.0000010
        brok = max(5.0, min(20.0, gross_val * 0.001)) if self.preset == "A" else 0.0
        gst = 0.18 * (brok + exch + sebi)
        dp = 23.60 if self.preset == "A" else 15.34
        return stt + exch + sebi + brok + gst + dp


@dataclass
class StrategyParams:
    comp_max: float = 0.75
    rvol_min: float = 1.50
    atr_mult: float = 1.50
    res_rs_pct_min: float = 0.75
    clv_min: float = 0.65
    gap_band: float = 0.50
    time_stop_day: int = 7
    time_stop_r_min: float = 0.75
    delay_bars: int = 1           # 1 = T+1 Open (baseline), 2 = T+2 Open (delay audit)
    min_ticket_inr: float = 25000.0
    max_per_sector: int = 2
    initial_capital: float = 500000.0


@dataclass
class Position:
    sym_idx: int
    symbol: str
    sector: str
    entry_date: pd.Timestamp
    entry_price: float
    qty: int
    buy_charges: float
    r_unit: float
    stop: float
    highest_close: float
    hold_days: int = 0
    pending_time_exit: bool = False


# ==============================================================================
# 3. DATA LOADER & CACHE
# ==============================================================================
def fetch_or_load_data(
    start_download: str = "2018-06-01",
    end_download: Optional[str] = None,
    cache_path: str = "data_cache/rvcs_daily_cache.pkl",
    force_refresh: bool = False,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    if not force_refresh and os.path.exists(cache_path):
        print(f"[DATA] Loading cached daily OHLCV from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tickers = list(UNIVERSE_SECTORS.keys())
    print(f"[DATA] Downloading {len(tickers)} NSE equities + {BENCHMARK_TICKER} from {start_download}...")

    bench_raw = yf.download(
        BENCHMARK_TICKER,
        start=start_download,
        end=end_download,
        auto_adjust=True,
        progress=False,
    )
    if isinstance(bench_raw.columns, pd.MultiIndex):
        bench_raw.columns = bench_raw.columns.get_level_values(0)
    bench_df = bench_raw[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    bench_df.index = pd.to_datetime(bench_df.index).tz_localize(None)

    raw = yf.download(
        tickers,
        start=start_download,
        end=end_download,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )

    stock_dfs: Dict[str, pd.DataFrame] = {}
    for sym in tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if sym not in raw.columns.get_level_values(0):
                    continue
                df = raw[sym][["Open", "High", "Low", "Close", "Volume"]].copy()
            else:
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None)
            # Clean corrupted ticks
            valid = (
                (df["Open"] > 0)
                & (df["High"] > 0)
                & (df["Low"] > 0)
                & (df["Close"] > 0)
                & (df["High"] >= df["Low"])
                & (df["Volume"] >= 0)
            )
            df = df.loc[valid]
            if len(df) >= 80:
                stock_dfs[sym] = df
        except Exception:
            continue

    print(f"[DATA] Loaded {len(stock_dfs)} valid NSE tickers across {len(bench_df)} Nifty sessions.")
    with open(cache_path, "wb") as f:
        pickle.dump((stock_dfs, bench_df), f)
    return stock_dfs, bench_df


# ==============================================================================
# 4. VECTORIZED PRECOMPUTATION (STRICTLY LOOKAHEAD-FREE)
# ==============================================================================
def build_feature_cube(
    stock_dfs: Dict[str, pd.DataFrame],
    bench_df: pd.DataFrame,
    eval_start: str = "2019-01-01",
) -> dict:
    dates = bench_df.index.sort_values().unique()
    symbols = sorted(stock_dfs.keys())
    sectors = [UNIVERSE_SECTORS.get(s, "OTHER") for s in symbols]

    # Align all fields strictly to benchmark trading calendar
    O = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    H = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    L = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    C = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    V = pd.DataFrame(index=dates, columns=symbols, dtype=float)

    for s in symbols:
        df = stock_dfs[s].reindex(dates)
        O[s], H[s], L[s], C[s], V[s] = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]

    nifty_c = bench_df["Close"].reindex(dates)
    nifty_sma50 = nifty_c.rolling(50, min_periods=50).mean()
    nifty_ret = nifty_c.pct_change()
    nifty_ret20 = nifty_c / nifty_c.shift(20) - 1.0

    # True Range & ATR variants
    prev_c = C.shift(1)
    tr = np.maximum(
        H - L,
        np.maximum((H - prev_c).abs(), (L - prev_c).abs()),
    )
    tr_sma5 = tr.rolling(5, min_periods=5).mean()
    tr_sma20 = tr.rolling(20, min_periods=20).mean()
    comp_ratio = tr_sma5 / tr_sma20

    # Wilder's RMA ATR(14): ewm(alpha=1/14, adjust=False)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    atr20_pct = tr_sma20 / C

    # Trend & Liquidity (evaluated at T-1 in Stage A)
    sma50 = C.rolling(50, min_periods=50).mean()
    sma50_slope_ok = sma50 > sma50.shift(10)
    turnover = C * V
    med_turn20 = turnover.rolling(20, min_periods=20).median()
    valid_bars = C.notna().cumsum()

    liq_mask = (med_turn20 >= 5e8) & (C >= 50.0) & (valid_bars >= 65)

    # Volatility-Adjusted Residual RS (60d Beta, 20d Return, normalized by 20d ATR%)
    stock_ret = C.pct_change()
    cov60 = stock_ret.rolling(60, min_periods=45).cov(nifty_ret)
    var60 = nifty_ret.rolling(60, min_periods=45).var()
    beta60 = cov60.div(var60, axis=0).clip(0.30, 2.00)

    ret20 = C / C.shift(20) - 1.0
    excess_ret20 = ret20.sub(beta60.mul(nifty_ret20, axis=0))
    res_rs = excess_ret20 / atr20_pct.replace(0, np.nan)

    # Cross-sectional percentile STRICTLY among liquidity-eligible stocks on that day
    res_rs_elig = res_rs.where(liq_mask)
    res_rs_pct = res_rs_elig.rank(axis=1, pct=True)

    # Stage B Trigger arrays (evaluated at T)
    high5_prev = H.rolling(5, min_periods=5).max().shift(1)
    med_vol20_prev = V.rolling(20, min_periods=20).median().shift(1)
    rvol = V / med_vol20_prev.replace(0, np.nan)
    bar_range = (H - L).replace(0, np.nan)
    clv = (C - L) / bar_range
    day_ret = C / prev_c - 1.0

    # Market Breadth at T: % of Stage A (T-1) liquidity-eligible stocks with Close[T] > SMA50[T]
    liq_prev = liq_mask.shift(1, fill_value=False)
    breadth_num = ((C > sma50) & liq_prev).sum(axis=1)
    breadth_den = liq_prev.sum(axis=1).replace(0, np.nan)
    breadth = (breadth_num / breadth_den).fillna(0.0)
    nifty_trend = (nifty_c > nifty_sma50).fillna(False)

    # Forward-filled close strictly for mark-to-market valuation if a symbol has a single missing bar
    C_mtm = C.ffill()

    eval_start_idx = int(dates.searchsorted(pd.Timestamp(eval_start)))
    eval_start_idx = max(eval_start_idx, 65)

    return {
        "dates": dates,
        "symbols": symbols,
        "sectors": sectors,
        "eval_start_idx": eval_start_idx,
        "O": O.to_numpy(dtype=np.float64),
        "H": H.to_numpy(dtype=np.float64),
        "L": L.to_numpy(dtype=np.float64),
        "C": C.to_numpy(dtype=np.float64),
        "C_mtm": C_mtm.to_numpy(dtype=np.float64),
        "ATR14": atr14.to_numpy(dtype=np.float64),
        "ATR20_pct": atr20_pct.to_numpy(dtype=np.float64),
        "SMA50": sma50.to_numpy(dtype=np.float64),
        "SMA50_slope": sma50_slope_ok.fillna(False).to_numpy(dtype=bool),
        "CompRatio": comp_ratio.to_numpy(dtype=np.float64),
        "LiqMask": liq_mask.fillna(False).to_numpy(dtype=bool),
        "ResRS": res_rs.to_numpy(dtype=np.float64),
        "ResRS_pct": res_rs_pct.to_numpy(dtype=np.float64),
        "High5_prev": high5_prev.to_numpy(dtype=np.float64),
        "RVOL": rvol.to_numpy(dtype=np.float64),
        "CLV": clv.to_numpy(dtype=np.float64),
        "DayRet": day_ret.to_numpy(dtype=np.float64),
        "NiftyTrend": nifty_trend.to_numpy(dtype=bool),
        "Breadth": breadth.to_numpy(dtype=np.float64),
    }


# ==============================================================================
# 5. CORE EVENT-DRIVEN PORTFOLIO ENGINE
# ==============================================================================
def run_backtest(cube: dict, params: StrategyParams, cost: CostConfig) -> dict:
    dates = cube["dates"]
    symbols = cube["symbols"]
    sectors = cube["sectors"]
    start_i = cube["eval_start_idx"]
    n_dates = len(dates)

    O = cube["O"]
    H = cube["H"]
    L = cube["L"]
    C = cube["C"]
    C_mtm = cube["C_mtm"]
    ATR14 = cube["ATR14"]
    ATR20_pct = cube["ATR20_pct"]
    SMA50 = cube["SMA50"]
    SMA50_slope = cube["SMA50_slope"]
    CompRatio = cube["CompRatio"]
    LiqMask = cube["LiqMask"]
    ResRS = cube["ResRS"]
    ResRS_pct = cube["ResRS_pct"]
    High5_prev = cube["High5_prev"]
    RVOL = cube["RVOL"]
    CLV = cube["CLV"]
    DayRet = cube["DayRet"]
    NiftyTrend = cube["NiftyTrend"]
    Breadth = cube["Breadth"]

    cash = params.initial_capital
    pending_cash_next_open = 0.0
    prev_eod_equity = params.initial_capital

    positions: Dict[int, Position] = {}
    # Queued entries: map execution_day_idx -> list of (sym_idx, signal_day_t, res_rs_score)
    entry_queue: Dict[int, List[Tuple[int, int, float]]] = {}

    trades: List[dict] = []
    equity_records: List[Tuple[pd.Timestamp, float, int]] = []

    slip = cost.slippage_one_way

    def close_position(pos: Position, exit_date: pd.Timestamp, exit_px: float, reason: str, is_open_exit: bool):
        nonlocal cash, pending_cash_next_open
        gross_sell = pos.qty * exit_px
        sell_chg = cost.sell_charges(gross_sell)
        net_proceeds = gross_sell - sell_chg

        # SEBI T+1 80/20 Early Pay-In Realism
        if is_open_exit:
            cash += 0.80 * net_proceeds
            pending_cash_next_open += 0.20 * net_proceeds
        else:
            # Intraday stop exit unlocks 100% at next morning's Open
            pending_cash_next_open += net_proceeds

        gross_buy = pos.qty * pos.entry_price
        net_pnl = net_proceeds - (gross_buy + pos.buy_charges)
        ret_pct = net_pnl / (gross_buy + pos.buy_charges)
        r_mult = (exit_px - pos.entry_price) / pos.r_unit if pos.r_unit > 0 else 0.0

        trades.append({
            "symbol": pos.symbol,
            "sector": pos.sector,
            "entry_date": pos.entry_date,
            "exit_date": exit_date,
            "hold_days": pos.hold_days,
            "qty": pos.qty,
            "entry_price": round(pos.entry_price, 2),
            "exit_price": round(exit_px, 2),
            "buy_charges": round(pos.buy_charges, 2),
            "sell_charges": round(sell_chg, 2),
            "net_pnl": round(net_pnl, 2),
            "ret_pct": round(ret_pct * 100.0, 3),
            "r_mult": round(r_mult, 3),
            "exit_reason": reason,
        })

    for d in range(start_i, n_dates):
        dt = dates[d]

        # ------------------------------------------------------------------
        # STEP 1: Unlock settled T+1 cash at Open[d]
        # ------------------------------------------------------------------
        cash += pending_cash_next_open
        pending_cash_next_open = 0.0

        # ------------------------------------------------------------------
        # STEP 2: Open[d] Exits (Gap-through stops & Day-7 time-stops)
        # ------------------------------------------------------------------
        to_remove = []
        for s_idx, pos in positions.items():
            open_px = O[d, s_idx]
            if np.isnan(open_px):
                continue
            if pos.pending_time_exit:
                fill = open_px * (1.0 - slip)
                close_position(pos, dt, fill, "TIME_STOP_D8_OPEN", is_open_exit=True)
                to_remove.append(s_idx)
            elif open_px <= pos.stop:
                fill = open_px * (1.0 - slip)
                close_position(pos, dt, fill, "GAP_STOP_OPEN", is_open_exit=True)
                to_remove.append(s_idx)
        for s_idx in to_remove:
            del positions[s_idx]

        # ------------------------------------------------------------------
        # STEP 3: Execute Queued Entries at Open[d]
        # ------------------------------------------------------------------
        if d in entry_queue:
            # Regime was evaluated at signal day T = d - delay_bars
            sig_t = d - params.delay_bars
            trend_ok = bool(NiftyTrend[sig_t])
            breadth_ok = bool(Breadth[sig_t] >= 0.45)

            if trend_ok and breadth_ok:
                max_slots, r_risk, w_max = 5, 0.0060, 0.20
            elif trend_ok or breadth_ok:
                max_slots, r_risk, w_max = 3, 0.0035, 0.15
            else:
                max_slots, r_risk, w_max = 0, 0.0, 0.0

            if max_slots > 0 and len(positions) < max_slots:
                # Count current sectors
                sec_counts: Dict[str, int] = {}
                for p in positions.values():
                    sec_counts[p.sector] = sec_counts.get(p.sector, 0) + 1

                # Candidates already sorted descending by ResRS[T-1]
                for s_idx, t_day, _score in entry_queue[d]:
                    if len(positions) >= max_slots:
                        break
                    if s_idx in positions:
                        continue
                    sec = sectors[s_idx]
                    if sec_counts.get(sec, 0) >= params.max_per_sector:
                        continue

                    open_exec = O[d, s_idx]
                    atr_sig = ATR14[t_day, s_idx]
                    close_sig = C[t_day, s_idx]
                    if np.isnan(open_exec) or np.isnan(atr_sig) or atr_sig <= 0 or np.isnan(close_sig):
                        continue

                    # Gap filter always anchored to T+1 Open vs Close[T]
                    gap_check_day = t_day + 1
                    open_t1 = O[gap_check_day, s_idx]
                    if np.isnan(open_t1):
                        continue
                    gap_atr = (open_t1 - close_sig) / atr_sig
                    if abs(gap_atr) > params.gap_band:
                        continue

                    entry_px = open_exec * (1.0 + slip)
                    stop_dist = params.atr_mult * atr_sig
                    if stop_dist <= 0:
                        continue

                    qty_risk = (prev_eod_equity * r_risk) / stop_dist
                    qty_cap = (prev_eod_equity * w_max) / entry_px
                    qty_cash = (cash * 0.997) / entry_px
                    qty = int(math.floor(min(qty_risk, qty_cap, qty_cash)))

                    # Ensure exact cash sufficiency after statutory buy charges
                    while qty > 0 and (qty * entry_px + cost.buy_charges(qty * entry_px)) > cash:
                        qty -= 1

                    if qty <= 0 or (qty * entry_px) < params.min_ticket_inr:
                        continue

                    buy_chg = cost.buy_charges(qty * entry_px)
                    cash -= (qty * entry_px + buy_chg)

                    positions[s_idx] = Position(
                        sym_idx=s_idx,
                        symbol=symbols[s_idx],
                        sector=sec,
                        entry_date=dt,
                        entry_price=entry_px,
                        qty=qty,
                        buy_charges=buy_chg,
                        r_unit=stop_dist,
                        stop=entry_px - stop_dist,
                        highest_close=entry_px,
                        hold_days=0,
                    )
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1

        # ------------------------------------------------------------------
        # STEP 4: Intraday Stop Exits on Day d (Includes Entry-Bar Pessimism)
        # ------------------------------------------------------------------
        to_remove = []
        for s_idx, pos in positions.items():
            low_px = L[d, s_idx]
            if np.isnan(low_px):
                continue
            if low_px <= pos.stop:
                fill = pos.stop * (1.0 - slip)
                reason = "STOP_ENTRY_BAR" if pos.hold_days == 0 else "STOP_INTRADAY"
                close_position(pos, dt, fill, reason, is_open_exit=False)
                to_remove.append(s_idx)
        for s_idx in to_remove:
            del positions[s_idx]

        # ------------------------------------------------------------------
        # STEP 5: EOD Position Management (Ratcheting Trail & Day-7 Check)
        # ------------------------------------------------------------------
        mtm_value = 0.0
        for s_idx, pos in positions.items():
            pos.hold_days += 1
            c_px = C[d, s_idx]
            c_val = C_mtm[d, s_idx]
            atr_d = ATR14[d, s_idx]

            if not np.isnan(c_px):
                if c_px > pos.highest_close:
                    pos.highest_close = c_px

                # Continuous Phase-2 Trail once +1.0R achieved
                if (
                    pos.highest_close >= pos.entry_price + 1.0 * pos.r_unit
                    and not np.isnan(atr_d)
                    and atr_d > 0
                ):
                    trail_lvl = pos.highest_close - params.atr_mult * atr_d
                    pos.stop = max(pos.stop, pos.entry_price, trail_lvl)

                # Dead-money time-stop evaluated at Day 7 EOD -> executes Day 8 Open
                if (
                    pos.hold_days == params.time_stop_day
                    and c_px < pos.entry_price + params.time_stop_r_min * pos.r_unit
                ):
                    pos.pending_time_exit = True

            mtm_value += pos.qty * (c_val if not np.isnan(c_val) else pos.entry_price)

        prev_eod_equity = cash + pending_cash_next_open + mtm_value
        equity_records.append((dt, prev_eod_equity, len(positions)))

        # ------------------------------------------------------------------
        # STEP 6: Scan Stage A (T-1) + Stage B (T = d) Signals for d + delay
        # ------------------------------------------------------------------
        exec_day = d + params.delay_bars
        if exec_day < n_dates and d >= 1:
            t_prev = d - 1
            # Stage A strictly at T-1
            stage_a = (
                LiqMask[t_prev]
                & (C[t_prev] > SMA50[t_prev])
                & SMA50_slope[t_prev]
                & (CompRatio[t_prev] <= params.comp_max)
                & (ResRS[t_prev] > 0.0)
                & (ResRS_pct[t_prev] >= params.res_rs_pct_min)
            )
            # Stage B strictly at T = d
            stage_b = (
                stage_a
                & (C[d] > High5_prev[d])
                & (H[d] > L[d])
                & (CLV[d] >= params.clv_min)
                & (RVOL[d] >= params.rvol_min)
                & (DayRet[d] <= 0.08)
                & (DayRet[d] <= 2.5 * ATR20_pct[t_prev])
            )
            cand_indices = np.where(stage_b)[0]
            if len(cand_indices) > 0:
                cands = [(int(i), d, float(ResRS[t_prev, i])) for i in cand_indices]
                cands.sort(key=lambda x: x[2], reverse=True)
                entry_queue[exec_day] = cands

    # Flatten any open positions at final bar close to reconcile trade log
    if positions:
        final_dt = dates[-1]
        for s_idx, pos in list(positions.items()):
            px = C_mtm[-1, s_idx]
            close_position(pos, final_dt, px * (1.0 - slip), "END_OF_TEST", is_open_exit=False)
        positions.clear()

    trades_df = pd.DataFrame(trades)
    eq_df = pd.DataFrame(equity_records, columns=["date", "equity", "open_positions"]).set_index("date")
    metrics = compute_metrics(eq_df, trades_df, params.initial_capital)
    return {"metrics": metrics, "trades": trades_df, "equity": eq_df}


# ==============================================================================
# 6. METRICS, DEFLATED SHARPE RATIO & SYNTHETIC GBM NOISE CANARY
# ==============================================================================
def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam inverse standard normal CDF (zero external dependencies)."""
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / (
            (((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0
        )
    if p <= p_high:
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
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio."""
    r = daily_rets.dropna()
    T = len(r)
    if T < 30 or r.std(ddof=1) == 0:
        return 0.0
    sr_hat = float(r.mean() / r.std(ddof=1))
    skew = float(r.skew())
    kurt_full = float(r.kurt()) + 3.0  # pandas .kurt() is excess kurtosis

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
    z = (sr_hat - sr_0) * math.sqrt(T - 1) / math.sqrt(denom_sq)
    return _norm_cdf(z)


def compute_metrics(eq_df: pd.DataFrame, trades_df: pd.DataFrame, initial_cap: float) -> dict:
    daily_rets = eq_df["equity"].pct_change().dropna()
    n_days = len(eq_df)
    years = max(n_days / 252.0, 1e-6)
    final_eq = float(eq_df["equity"].iloc[-1]) if n_days > 0 else initial_cap
    total_ret = (final_eq / initial_cap) - 1.0
    cagr = (final_eq / initial_cap) ** (1.0 / years) - 1.0 if final_eq > 0 else -1.0

    std_d = float(daily_rets.std(ddof=1)) if len(daily_rets) > 1 else 0.0
    daily_sharpe = float(daily_rets.mean() / std_d) if std_d > 0 else 0.0
    sharpe = daily_sharpe * math.sqrt(252.0)

    roll_max = eq_df["equity"].cummax()
    dd = (eq_df["equity"] / roll_max) - 1.0
    max_dd = float(dd.min()) if len(dd) > 0 else 0.0

    n_trades = len(trades_df)
    if n_trades > 0:
        wins = trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"]
        losses = trades_df.loc[trades_df["net_pnl"] <= 0, "net_pnl"]
        gross_win = float(wins.sum())
        gross_loss = float(abs(losses.sum()))
        pf = gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
        win_rate = len(wins) / n_trades
        avg_r = float(trades_df["r_mult"].mean())
        avg_hold = float(trades_df["hold_days"].mean())
        total_charges = float((trades_df["buy_charges"] + trades_df["sell_charges"]).sum())
    else:
        pf = win_rate = avg_r = avg_hold = total_charges = 0.0

    return {
        "final_equity": final_eq,
        "total_ret_pct": total_ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "sharpe": sharpe,
        "daily_sharpe": daily_sharpe,
        "max_dd_pct": max_dd * 100.0,
        "trades": n_trades,
        "win_rate_pct": win_rate * 100.0,
        "pf": pf,
        "avg_r": avg_r,
        "avg_hold": avg_hold,
        "total_charges_inr": total_charges,
    }


def generate_gbm_noise_cube(real_cube: dict, seed: int = 42) -> dict:
    """
    Zero-drift synthetic GBM OHLCV universe matching NSE liquidity (~₹150 Cr turnover)
    so signals actively fire on pure randomness. An honest engine MUST yield PF < 1.0.
    """
    rng = np.random.default_rng(seed)
    dates = real_cube["dates"]
    symbols = real_cube["symbols"][:60]  # 60 synthetic stocks for fast canary
    n_t = len(dates)

    # Synthetic zero-drift Nifty benchmark
    n_ret = rng.normal(0.0, 0.010, size=n_t)
    n_close = 15000.0 * np.exp(np.cumsum(n_ret))
    bench_df = pd.DataFrame({
        "Open": n_close, "High": n_close * 1.005, "Low": n_close * 0.995,
        "Close": n_close, "Volume": 1e8,
    }, index=dates)

    stock_dfs: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        gap = rng.normal(0.0, 0.004, size=n_t)
        intraday = rng.normal(0.0, 0.017, size=n_t)
        log_c = np.cumsum(gap + intraday)
        c = 500.0 * np.exp(log_c)
        prev_c = np.concatenate(([500.0], c[:-1]))
        o = prev_c * np.exp(gap)
        hi = np.maximum(o, c) * np.exp(np.abs(rng.normal(0.0, 0.006, size=n_t)))
        lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0.0, 0.006, size=n_t)))
        vol = rng.lognormal(mean=np.log(3_000_000), sigma=0.55, size=n_t)  # ~₹150 Cr median turnover
        stock_dfs[sym] = pd.DataFrame(
            {"Open": o, "High": hi, "Low": lo, "Close": c, "Volume": vol},
            index=dates,
        )

    eval_start = str(dates[real_cube["eval_start_idx"]].date())
    return build_feature_cube(stock_dfs, bench_df, eval_start=eval_start)


# ==============================================================================
# 7. FULL 6-GATE FALSIFICATION SUITE
# ==============================================================================
def run_full_audit(args):
    os.makedirs("artifacts", exist_ok=True)
    stock_dfs, bench_df = fetch_or_load_data(
        start_download="2018-06-01",
        cache_path="data_cache/rvcs_daily_cache.pkl",
        force_refresh=args.refresh_data,
    )
    cube = build_feature_cube(stock_dfs, bench_df, eval_start=args.start_date)

    base_params = StrategyParams(initial_capital=args.capital)
    cost_base = CostConfig(preset=args.preset, slippage_one_way=0.00075)   # 15 bps RT slip
    cost_stress = CostConfig(preset=args.preset, slippage_one_way=0.00150) # 30 bps RT slip
    cost_zero = CostConfig(preset="B", slippage_one_way=0.00075)           # Preset B reference

    # --- GATE 1: Baseline ---
    res_base = run_backtest(cube, base_params, cost_base)
    m1 = res_base["metrics"]
    g1_pass = (m1["pf"] >= 1.35) and (m1["sharpe"] >= 1.0) and (abs(m1["max_dd_pct"]) <= 20.0)

    res_preset_b = run_backtest(cube, base_params, cost_zero)
    mb = res_preset_b["metrics"]

    # --- GATE 2: 2x Slippage Stress ---
    res_stress = run_backtest(cube, base_params, cost_stress)
    m2 = res_stress["metrics"]
    g2_pass = (m2["pf"] >= 1.20) and (m2["cagr_pct"] > 0.0)

    # --- GATE 3: Execution Delay Audit (T+2 Open) ---
    delay_params = StrategyParams(initial_capital=args.capital, delay_bars=2)
    res_delay = run_backtest(cube, delay_params, cost_base)
    m3 = res_delay["metrics"]
    g3_pass = m3["pf"] > 1.05

    # --- GATE 4: 27-Point Parameter Plateau (+/- 20% Grid) ---
    grid_rows = []
    trial_daily_sharpes = [m1["daily_sharpe"]]
    for comp in [0.65, 0.75, 0.85]:
        for rvol in [1.25, 1.50, 1.75]:
            for amult in [1.25, 1.50, 1.75]:
                gp = StrategyParams(
                    comp_max=comp, rvol_min=rvol, atr_mult=amult,
                    initial_capital=args.capital,
                )
                rm = run_backtest(cube, gp, cost_base)["metrics"]
                trial_daily_sharpes.append(rm["daily_sharpe"])
                grid_rows.append({
                    "comp": comp, "rvol": rvol, "atr_mult": amult,
                    "trades": rm["trades"], "pf": rm["pf"],
                    "cagr_pct": rm["cagr_pct"], "sharpe": rm["sharpe"],
                })
    grid_df = pd.DataFrame(grid_rows)
    prof_pct = float(((grid_df["pf"] > 1.0) & (grid_df["cagr_pct"] > 0.0)).mean() * 100.0)
    g4_pass = prof_pct >= 75.0

    # --- GATE 5: Top-3 Outlier Removal ---
    tdf = res_base["trades"]
    if len(tdf) > 3:
        trimmed = tdf.sort_values("net_pnl", ascending=False).iloc[3:]
        t_win = float(trimmed.loc[trimmed["net_pnl"] > 0, "net_pnl"].sum())
        t_loss = float(abs(trimmed.loc[trimmed["net_pnl"] <= 0, "net_pnl"].sum()))
        trim_net = float(trimmed["net_pnl"].sum())
        trim_pf = t_win / t_loss if t_loss > 0 else 0.0
    else:
        trim_net, trim_pf = 0.0, 0.0
    g5_pass = (trim_net > 0.0) and (trim_pf >= 1.15)

    # --- GATE 6: DSR + Regime-Year Breakdown + GBM Noise Canary ---
    base_daily_rets = res_base["equity"]["equity"].pct_change().dropna()
    dsr = compute_dsr(base_daily_rets, trial_daily_sharpes)

    canary_cube = generate_gbm_noise_cube(cube, seed=42)
    res_canary = run_backtest(canary_cube, base_params, cost_base)
    mc = res_canary["metrics"]
    g6_pass = (dsr >= 0.95) and (mc["pf"] < 1.0) and (mc["trades"] >= 20)

    # Yearly breakdown
    eq = res_base["equity"].copy()
    eq["year"] = eq.index.year
    yearly_lines = []
    for yr, grp in eq.groupby("year"):
        yr_ret = (grp["equity"].iloc[-1] / grp["equity"].iloc[0] - 1.0) * 100.0
        yr_dd = ((grp["equity"] / grp["equity"].cummax()) - 1.0).min() * 100.0
        yr_tr = tdf[pd.to_datetime(tdf["entry_date"]).dt.year == yr] if len(tdf) > 0 else pd.DataFrame()
        n_tr = len(yr_tr)
        if n_tr > 0:
            w = yr_tr.loc[yr_tr["net_pnl"] > 0, "net_pnl"].sum()
            l = abs(yr_tr.loc[yr_tr["net_pnl"] <= 0, "net_pnl"].sum())
            ypf = w / l if l > 0 else (99.0 if w > 0 else 0.0)
        else:
            ypf = 0.0
        yearly_lines.append(
            f"  {yr} | Return: {yr_ret:+7.2f}% | MaxDD: {yr_dd:6.2f}% | Trades: {n_tr:3d} | PF: {ypf:5.2f}"
        )

    all_pass = all([g1_pass, g2_pass, g3_pass, g4_pass, g5_pass, g6_pass])
    verdict = "PASS — ELIGIBLE FOR PAPER TRADING" if all_pass else "REJECT / NEEDS INVESTIGATION — DO NOT DEPLOY"

    # Build Report
    lines = [
        "=" * 78,
        f"RVCS_v1.0 AUDIT REPORT | Preset {args.preset} | Start: {args.start_date} | Cap: ₹{args.capital:,.0f}",
        f"Universe Loaded: {len(cube['symbols'])} NSE tickers | Note: Residual survivorship bias applies.",
        "=" * 78,
        "",
        f"[GATE 1: BASELINE (15 bps RT Slip)]          {'PASS' if g1_pass else 'FAIL'}",
        f"  CAGR: {m1['cagr_pct']:+.2f}% | Total Ret: {m1['total_ret_pct']:+.2f}% | Sharpe: {m1['sharpe']:.2f} | MaxDD: {m1['max_dd_pct']:.2f}%",
        f"  Trades: {m1['trades']} | WinRate: {m1['win_rate_pct']:.1f}% | PF: {m1['pf']:.2f} | AvgR: {m1['avg_r']:+.2f} | AvgHold: {m1['avg_hold']:.1f}d",
        f"  Total Statutory+Brok+DP Charges: ₹{m1['total_charges_inr']:,.2f}",
        f"  (Ref Preset B Zero-Brok -> CAGR: {mb['cagr_pct']:+.2f}% | PF: {mb['pf']:.2f} | Sharpe: {mb['sharpe']:.2f})",
        "",
        f"[GATE 2: 2x SLIPPAGE STRESS (30 bps RT)]     {'PASS' if g2_pass else 'FAIL'}",
        f"  CAGR: {m2['cagr_pct']:+.2f}% | PF: {m2['pf']:.2f} | Sharpe: {m2['sharpe']:.2f} | MaxDD: {m2['max_dd_pct']:.2f}%",
        "",
        f"[GATE 3: EXECUTION DELAY (T+2 Open)]         {'PASS' if g3_pass else 'FAIL'}",
        f"  CAGR: {m3['cagr_pct']:+.2f}% | PF: {m3['pf']:.2f} | Sharpe: {m3['sharpe']:.2f} | Trades: {m3['trades']}",
        "",
        f"[GATE 4: PARAMETER PLATEAU (27-Pt Grid)]     {'PASS' if g4_pass else 'FAIL'}",
        f"  Profitable Cells: {prof_pct:.1f}% (Req >= 75%) | Median PF: {grid_df['pf'].median():.2f} | Min/Max PF: {grid_df['pf'].min():.2f}/{grid_df['pf'].max():.2f}",
        "",
        f"[GATE 5: TOP-3 OUTLIER REMOVAL]              {'PASS' if g5_pass else 'FAIL'}",
        f"  Trimmed Net P&L: ₹{trim_net:+,.2f} | Trimmed PF: {trim_pf:.2f} (Req >= 1.15)",
        "",
        f"[GATE 6: DSR & GBM NOISE CANARY]             {'PASS' if g6_pass else 'FAIL'}",
        f"  Deflated Sharpe Ratio (28 trials): {dsr:.4f} (Req >= 0.95)",
        f"  GBM Noise Canary -> Trades: {mc['trades']} | PF: {mc['pf']:.2f} (Req < 1.00) | CAGR: {mc['cagr_pct']:+.2f}%",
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

    with open("artifacts/rvcs_v1_audit_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)
    res_base["trades"].to_csv("artifacts/rvcs_v1_trades.csv", index=False)
    res_base["equity"].to_csv("artifacts/rvcs_v1_equity.csv")
    grid_df.to_csv("artifacts/rvcs_v1_grid.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest & Audit RVCS_v1.0 on NSE Cash Equities")
    parser.add_argument("--start-date", type=str, default="2019-01-01")
    parser.add_argument("--capital", type=float, default=500000.0)
    parser.add_argument("--preset", type=str, default="A", choices=["A", "B"])
    parser.add_argument("--refresh-data", action="store_true")
    run_full_audit(parser.parse_args())
