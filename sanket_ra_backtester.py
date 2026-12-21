#!/usr/bin/env python3
"""
Sanket-RA: Survivorship-Bias-Free Multi-Stock & Walk-Forward NSE Backtester
===========================================================================
Usage:
  python3 sanket_ra_backtester.py --demo-wf
  python3 sanket_ra_backtester.py --csv-dir ./nse_1m_csvs --fno-membership ./nse_fno_history.csv --walk-forward
"""

from __future__ import annotations

import argparse
import bisect
import itertools
import math
from dataclasses import dataclass, replace
from datetime import date, time
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 500_000.0
    segment: str = "equity_mis"          # "equity_mis" | "index_futures" | "index_options"
    risk_per_trade_pct: float = 0.0075   # 0.75% capital risk per trade
    max_daily_loss_pct: float = 0.02     # 2.0% daily portfolio kill-switch
    max_trades_per_day: int = 4
    max_consecutive_losses: int = 2
    max_concurrent_positions: int = 3
    max_mis_leverage: float = 5.0
    min_friction_multiple: float = 4.0

    # Pre-open Top-N Watchlist filters (9:08 AM IST)
    watchlist_top_n: int = 6
    preopen_gap_min_pct: float = 0.005
    preopen_gap_max_pct: float = 0.035
    preopen_rvol_min: float = 2.0
    min_prior_atr_pct: float = 0.018

    # Regime & indicator thresholds
    orr_trend_low: float = 0.25
    orr_trend_high: float = 0.55
    orr_range_max: float = 0.25
    rvol_threshold: float = 1.8
    rvol_lookback_days: int = 20
    atr_daily_period: int = 14
    atr_5m_period: int = 14
    vwap_sigma_mult: float = 2.0
    vix_standdown_pct: float = 12.0

    # Execution & exit parameters
    partial_scale_r: float = 1.5
    time_stop_minutes: int = 45
    time_stop_min_r: float = 0.5
    hard_exit_time: time = time(15, 5)

    # Cost model overrides
    brokerage_per_order: float = 20.0
    equity_brokerage_pct: float = 0.0003
    slippage_bps_roundtrip: Optional[float] = None


@dataclass(frozen=True)
class CostBreakdown:
    stt: float
    exchange_txn: float
    sebi_fee: float
    stamp_duty: float
    brokerage: float
    gst: float
    slippage: float

    @property
    def total(self) -> float:
        return (
            self.stt
            + self.exchange_txn
            + self.sebi_fee
            + self.stamp_duty
            + self.brokerage
            + self.gst
            + self.slippage
        )


class StatutoryCostModel2026:
    """FY 2026-27 NSE statutory charges (effective April 1, 2026)."""

    RATES: Dict[str, Dict[str, float]] = {
        "equity_mis": {
            "stt_sell": 0.00025,
            "nse_txn": 306.99 / 1e7,
            "stamp_buy": 0.00003,
            "default_slip_rt": 0.0003,
        },
        "index_futures": {
            "stt_sell": 0.00050,
            "nse_txn": 182.99 / 1e7,
            "stamp_buy": 0.00002,
            "default_slip_rt": 0.0002,
        },
        "index_options": {
            "stt_sell": 0.00150,
            "nse_txn": 3552.0 / 1e7,
            "stamp_buy": 0.00003,
            "default_slip_rt": 0.0040,
        },
    }
    SEBI_RATE: float = 10.0 / 1e7
    GST_RATE: float = 0.18

    def __init__(self, cfg: BacktestConfig) -> None:
        if cfg.segment not in self.RATES:
            raise ValueError(f"Unsupported segment '{cfg.segment}'.")
        self.cfg = cfg
        self.rates = self.RATES[cfg.segment]

    def calculate(self, buy_value: float, sell_value: float, orders: int = 2) -> CostBreakdown:
        turnover = buy_value + sell_value
        stt = round(sell_value * self.rates["stt_sell"])
        exchange_txn = turnover * self.rates["nse_txn"]
        sebi_fee = turnover * self.SEBI_RATE
        stamp_duty = buy_value * self.rates["stamp_buy"]

        if self.cfg.segment == "equity_mis":
            avg_leg = turnover / max(orders, 1)
            brok_per_order = min(self.cfg.brokerage_per_order, avg_leg * self.cfg.equity_brokerage_pct)
            brokerage = brok_per_order * orders
        else:
            brokerage = self.cfg.brokerage_per_order * orders

        gst = self.GST_RATE * (brokerage + exchange_txn + sebi_fee)
        slip_rate = (
            self.cfg.slippage_bps_roundtrip / 10_000.0
            if self.cfg.slippage_bps_roundtrip is not None
            else self.rates["default_slip_rt"]
        )
        slippage = (turnover / 2.0) * slip_rate

        return CostBreakdown(
            stt=float(stt),
            exchange_txn=exchange_txn,
            sebi_fee=sebi_fee,
            stamp_duty=stamp_duty,
            brokerage=brokerage,
            gst=gst,
            slippage=slippage,
        )


def normalize_symbol(raw: str) -> str:
    s = str(raw).strip().upper()
    return s[:-3] if s.endswith("-EQ") else s


class FnOMembershipCalendar:
    """Causal point-in-time NSE F&O membership filter (interval or snapshot CSV)."""

    def __init__(
        self,
        mode: str,
        intervals: Optional[Dict[str, List[Tuple[date, Optional[date]]]]] = None,
        snapshot_dates: Optional[List[date]] = None,
        snapshots: Optional[Dict[date, FrozenSet[str]]] = None,
    ) -> None:
        self.mode = mode
        self._intervals = intervals or {}
        self._snapshot_dates = snapshot_dates or []
        self._snapshots = snapshots or {}
        self._cache: Dict[date, FrozenSet[str]] = {}

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "FnOMembershipCalendar":
        work = df.copy()
        work.columns = [c.strip().lower() for c in work.columns]
        if "symbol" not in work.columns:
            raise ValueError("F&O membership CSV must contain a 'symbol' column.")
        work["symbol"] = work["symbol"].map(normalize_symbol)

        if "start_date" in work.columns:
            work["start_date"] = pd.to_datetime(work["start_date"], format="mixed").dt.date
            if "end_date" in work.columns:
                end_parsed = pd.to_datetime(work["end_date"], format="mixed", errors="coerce")
                work["end_date"] = [d.date() if pd.notna(d) else None for d in end_parsed]
            else:
                work["end_date"] = None

            intervals: Dict[str, List[Tuple[date, Optional[date]]]] = {}
            for sym, s_d, e_d in zip(work["symbol"], work["start_date"], work["end_date"]):
                if pd.isna(s_d):
                    continue
                if e_d is not None and e_d < s_d:
                    raise ValueError(f"Invalid F&O interval for {sym}: {e_d} < {s_d}")
                intervals.setdefault(sym, []).append((s_d, e_d))
            return cls(mode="interval", intervals=intervals)

        if "date" in work.columns:
            work["date"] = pd.to_datetime(work["date"], format="mixed").dt.date
            work = work.dropna(subset=["date"])
            snapshots: Dict[date, FrozenSet[str]] = {
                d: frozenset(g["symbol"].unique()) for d, g in work.groupby("date")
            }
            return cls(mode="snapshot", snapshot_dates=sorted(snapshots.keys()), snapshots=snapshots)

        raise ValueError("F&O CSV must use (symbol,start_date,end_date) or (date,symbol).")

    @classmethod
    def from_csv(cls, csv_path: str | Path) -> "FnOMembershipCalendar":
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"F&O membership CSV not found: {path}")
        return cls.from_dataframe(pd.read_csv(path))

    def eligible_on(self, trading_day: date) -> FrozenSet[str]:
        cached = self._cache.get(trading_day)
        if cached is not None:
            return cached
        if self.mode == "interval":
            active: Set[str] = set()
            for sym, spans in self._intervals.items():
                for s_d, e_d in spans:
                    if s_d <= trading_day and (e_d is None or trading_day <= e_d):
                        active.add(sym)
                        break
            res = frozenset(active)
        else:
            idx = bisect.bisect_right(self._snapshot_dates, trading_day) - 1
            res = self._snapshots[self._snapshot_dates[idx]] if idx >= 0 else frozenset()
        self._cache[trading_day] = res
        return res

    def is_eligible(self, symbol: str, trading_day: date) -> bool:
        return normalize_symbol(symbol) in self.eligible_on(trading_day)


@dataclass
class PreparedSymbolData:
    symbol: str
    daily: pd.DataFrame
    bars_1m_by_day: Dict[date, Dict[str, np.ndarray]]
    bars_5m_by_day: Dict[date, Dict[int, Tuple[float, ...]]]


class FeatureEngine:
    REQUIRED_COLS = {"timestamp", "open", "high", "low", "close", "volume"}

    def __init__(self, cfg: BacktestConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def load_csv(csv_path: str | Path) -> Tuple[str, pd.DataFrame]:
        path = Path(csv_path)
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
        missing = FeatureEngine.REQUIRED_COLS - set(df.columns)
        if missing:
            raise ValueError(f"{path.name} missing required columns: {sorted(missing)}")
        raw_sym = str(df["symbol"].iloc[0]) if "symbol" in df.columns else path.stem
        symbol = normalize_symbol(raw_sym)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        if df["timestamp"].dt.tz is not None:
            df["timestamp"] = df["timestamp"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        t = df["timestamp"].dt.time
        df = df[(t >= time(9, 15)) & (t <= time(15, 29))].reset_index(drop=True)
        return symbol, df

    @staticmethod
    def load_folder(csv_dir: str | Path) -> Dict[str, pd.DataFrame]:
        folder = Path(csv_dir)
        if not folder.is_dir():
            raise FileNotFoundError(f"CSV directory not found: {folder}")
        csv_files = sorted(folder.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No .csv files found in {folder}")
        universe: Dict[str, pd.DataFrame] = {}
        for fpath in csv_files:
            sym, df = FeatureEngine.load_csv(fpath)
            if not df.empty:
                universe[sym] = df
        return universe

    def prepare_symbol(self, symbol: str, df_1m: pd.DataFrame) -> PreparedSymbolData:
        sym_norm = normalize_symbol(symbol)
        df = df_1m.copy()
        df["date"] = df["timestamp"].dt.date
        df["minute_of_day"] = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute

        tp = (df["high"] + df["low"] + df["close"]) / 3.0
        pv = tp * df["volume"]
        pv2 = (tp ** 2) * df["volume"]

        df["cum_vol"] = df.groupby("date")["volume"].cumsum().replace(0, np.nan)
        df["cum_pv"] = pv.groupby(df["date"]).cumsum()
        df["cum_pv2"] = pv2.groupby(df["date"]).cumsum()
        df["vwap"] = df["cum_pv"] / df["cum_vol"]
        variance = (df["cum_pv2"] / df["cum_vol"]) - (df["vwap"] ** 2)
        df["vwap_std"] = np.sqrt(np.maximum(variance.fillna(0.0), 0.0))

        daily = (
            df.groupby("date")
            .agg(
                day_open=("open", "first"),
                day_high=("high", "max"),
                day_low=("low", "min"),
                day_close=("close", "last"),
                day_vol=("volume", "sum"),
                open_bar_vol=("volume", "first"),
            )
            .reset_index()
        )
        if "preopen_volume" in df.columns:
            po_vol = df.groupby("date")["preopen_volume"].first().reset_index()
            daily = daily.merge(po_vol, on="date", how="left")
            daily["preopen_vol_metric"] = daily["preopen_volume"].fillna(daily["open_bar_vol"])
        else:
            daily["preopen_vol_metric"] = daily["open_bar_vol"]

        daily["prev_close"] = daily["day_close"].shift(1)
        tr = np.maximum(
            daily["day_high"] - daily["day_low"],
            np.maximum((daily["day_high"] - daily["prev_close"]).abs(), (daily["day_low"] - daily["prev_close"]).abs()),
        )
        daily["atr_14_raw"] = tr.rolling(self.cfg.atr_daily_period, min_periods=5).mean()
        daily["prior_atr_14"] = daily["atr_14_raw"].shift(1)
        daily["prior_atr_pct"] = daily["prior_atr_14"] / daily["prev_close"]
        daily["open_gap_pct"] = (daily["day_open"] - daily["prev_close"]) / daily["prev_close"]
        daily["open_gap_atr"] = (daily["day_open"] - daily["prev_close"]) / daily["prior_atr_14"]
        daily["preopen_vol_avg20"] = daily["preopen_vol_metric"].shift(1).rolling(self.cfg.rvol_lookback_days, min_periods=5).mean()
        daily["preopen_rvol"] = daily["preopen_vol_metric"] / daily["preopen_vol_avg20"].replace(0, np.nan)

        or_mask = (df["minute_of_day"] >= 555) & (df["minute_of_day"] < 585)
        ib_mask = (df["minute_of_day"] >= 555) & (df["minute_of_day"] < 615)
        or_stats = df[or_mask].groupby("date").agg(or_high=("high", "max"), or_low=("low", "min"), or_close=("close", "last")).reset_index()
        ib_stats = df[ib_mask].groupby("date").agg(ib_high=("high", "max"), ib_low=("low", "min")).reset_index()
        daily = daily.merge(or_stats, on="date", how="left").merge(ib_stats, on="date", how="left")

        for col in ("adv_dec_ratio", "vix_chg_pct"):
            if col in df.columns:
                at_945 = df[df["minute_of_day"] <= 585].groupby("date")[col].last().reset_index()
                daily = daily.merge(at_945, on="date", how="left")

        daily["orr"] = (daily["or_high"] - daily["or_low"]) / daily["prior_atr_14"]
        daily["symbol"] = sym_norm
        daily = daily.set_index("date")

        df_idx = df.set_index("timestamp")
        agg_dict: Dict[str, str] = {
            "open": "first", "high": "max", "low": "min", "close": "last",
            "volume": "sum", "vwap": "last", "vwap_std": "last",
        }
        if "nifty_close" in df.columns:
            agg_dict["nifty_close"] = "last"

        df_5m = (
            df_idx.resample("5min", origin="start_day", offset="15min", label="right", closed="left")
            .agg(agg_dict)
            .dropna(subset=["open", "close"])
            .reset_index()
        )
        df_5m["date"] = df_5m["timestamp"].dt.date
        df_5m["minute_of_day"] = df_5m["timestamp"].dt.hour * 60 + df_5m["timestamp"].dt.minute

        prev_c5 = df_5m.groupby("date")["close"].shift(1)
        tr5 = np.maximum(
            df_5m["high"] - df_5m["low"],
            np.maximum((df_5m["high"] - prev_c5).abs(), (df_5m["low"] - prev_c5).abs()),
        )
        df_5m["atr_5m"] = tr5.groupby(df_5m["date"]).transform(lambda s: s.rolling(self.cfg.atr_5m_period, min_periods=3).mean())
        df_5m["ema_9"] = df_5m.groupby("date")["close"].transform(lambda s: s.ewm(span=9, adjust=False).mean())
        df_5m["tod_avg_vol"] = df_5m.groupby("minute_of_day")["volume"].transform(
            lambda s: s.shift(1).rolling(self.cfg.rvol_lookback_days, min_periods=5).mean()
        )
        df_5m["rvol"] = df_5m["volume"] / df_5m["tod_avg_vol"].replace(0, np.nan)

        if "nifty_close" in df_5m.columns:
            day_open_px = df_5m.groupby("date")["open"].transform("first")
            day_open_nifty = df_5m.groupby("date")["nifty_close"].transform("first")
            df_5m["rs_vs_nifty"] = (df_5m["close"] / day_open_px) - (df_5m["nifty_close"] / day_open_nifty)
        else:
            df_5m["rs_vs_nifty"] = np.nan

        bars_1m_by_day: Dict[date, Dict[str, np.ndarray]] = {}
        for d, g in df.groupby("date"):
            bars_1m_by_day[d] = {
                "ts": g["timestamp"].to_numpy(),
                "mod": g["minute_of_day"].to_numpy(dtype=np.int32),
                "open": g["open"].to_numpy(dtype=np.float64),
                "high": g["high"].to_numpy(dtype=np.float64),
                "low": g["low"].to_numpy(dtype=np.float64),
                "close": g["close"].to_numpy(dtype=np.float64),
                "vwap": g["vwap"].to_numpy(dtype=np.float64),
            }

        bars_5m_by_day: Dict[date, Dict[int, Tuple[float, ...]]] = {}
        for d, g in df_5m.groupby("date"):
            d_map: Dict[int, Tuple[float, ...]] = {}
            for row in zip(
                g["minute_of_day"].to_numpy(dtype=np.int32),
                g["high"].to_numpy(dtype=np.float64),
                g["low"].to_numpy(dtype=np.float64),
                g["close"].to_numpy(dtype=np.float64),
                g["vwap"].to_numpy(dtype=np.float64),
                g["vwap_std"].to_numpy(dtype=np.float64),
                g["atr_5m"].to_numpy(dtype=np.float64),
                g["ema_9"].to_numpy(dtype=np.float64),
                g["rvol"].to_numpy(dtype=np.float64),
                g["rs_vs_nifty"].to_numpy(dtype=np.float64),
            ):
                d_map[int(row[0])] = row[1:]
            bars_5m_by_day[d] = d_map

        return PreparedSymbolData(symbol=sym_norm, daily=daily, bars_1m_by_day=bars_1m_by_day, bars_5m_by_day=bars_5m_by_day)


class PreOpenWatchlistRanker:
    def __init__(self, cfg: BacktestConfig) -> None:
        self.cfg = cfg

    def select_top_n(
        self,
        day: date,
        prepared: Dict[str, PreparedSymbolData],
        eligible_symbols: Optional[FrozenSet[str]] = None,
    ) -> List[str]:
        candidates: List[Tuple[str, float]] = []
        allowed = eligible_symbols if eligible_symbols is not None else frozenset(prepared.keys())
        for sym in allowed:
            pdata = prepared.get(sym)
            if pdata is None or day not in pdata.daily.index:
                continue
            r = pdata.daily.loc[day]
            gap_abs = abs(float(r["open_gap_pct"])) if not pd.isna(r["open_gap_pct"]) else np.nan
            po_rvol = float(r["preopen_rvol"]) if not pd.isna(r["preopen_rvol"]) else np.nan
            atr_pct = float(r["prior_atr_pct"]) if not pd.isna(r["prior_atr_pct"]) else np.nan
            if math.isnan(gap_abs) or math.isnan(po_rvol) or math.isnan(atr_pct):
                continue
            if (
                self.cfg.preopen_gap_min_pct <= gap_abs <= self.cfg.preopen_gap_max_pct
                and po_rvol >= self.cfg.preopen_rvol_min
                and atr_pct >= self.cfg.min_prior_atr_pct
            ):
                gap_fit = 1.0 - min(abs(gap_abs - 0.015) / 0.02, 1.0)
                score = 0.50 * min(po_rvol / 4.0, 2.0) + 0.30 * min(atr_pct / 0.03, 2.0) + 0.20 * gap_fit
                candidates.append((sym, score))

        if not candidates:
            if len(prepared) == 1:
                only_sym = next(iter(prepared.keys()))
                return [only_sym] if only_sym in allowed else []
            return []

        candidates.sort(key=lambda x: x[1], reverse=True)
        return [c[0] for c in candidates[: self.cfg.watchlist_top_n]]


class RegimeClassifier:
    def __init__(self, cfg: BacktestConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def compute_universe_breadth_945(
        day: date,
        prepared: Dict[str, PreparedSymbolData],
        eligible_symbols: Optional[FrozenSet[str]] = None,
    ) -> float:
        adv, dec = 0, 0
        allowed = eligible_symbols if eligible_symbols is not None else frozenset(prepared.keys())
        for sym in allowed:
            pdata = prepared.get(sym)
            if pdata is None or day not in pdata.daily.index:
                continue
            r = pdata.daily.loc[day]
            if pd.isna(r["or_close"]) or pd.isna(r["prev_close"]):
                continue
            if float(r["or_close"]) > float(r["prev_close"]):
                adv += 1
            elif float(r["or_close"]) < float(r["prev_close"]):
                dec += 1
        return float("nan") if (adv + dec < 3) else adv / max(dec, 1)

    def classify(self, row: pd.Series, universe_ad_ratio: float = float("nan")) -> str:
        if pd.isna(row.get("prior_atr_14")) or pd.isna(row.get("orr")) or float(row["prior_atr_14"]) <= 0:
            return "STANDDOWN"
        vix_chg = row.get("vix_chg_pct", np.nan)
        if not pd.isna(vix_chg) and float(vix_chg) > self.cfg.vix_standdown_pct:
            return "STANDDOWN"

        orr = float(row["orr"])
        gap_atr = float(row.get("open_gap_atr", 0.0) or 0.0)
        ad_ratio = row.get("adv_dec_ratio", np.nan)
        if pd.isna(ad_ratio):
            ad_ratio = universe_ad_ratio

        if self.cfg.orr_trend_low <= orr <= self.cfg.orr_trend_high:
            if not pd.isna(ad_ratio):
                if float(ad_ratio) >= 2.0 or float(ad_ratio) <= 0.5:
                    return "TREND"
            else:
                or_span = max(float(row["or_high"]) - float(row["or_low"]), 1e-6)
                close_pos = (float(row["or_close"]) - float(row["or_low"])) / or_span
                if close_pos >= 0.70 or close_pos <= 0.30:
                    return "TREND"

        if orr < self.cfg.orr_range_max or abs(gap_atr) > 0.8:
            if pd.isna(ad_ratio) or (0.7 <= float(ad_ratio) <= 1.4):
                return "RANGE"

        return "NEUTRAL"


@dataclass
class Trade:
    date: date
    symbol: str
    regime: str
    engine: str
    direction: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    qty: int
    risk_rupees: float
    gross_pnl: float
    costs: CostBreakdown
    net_pnl: float
    r_multiple_net: float
    exit_reason: str
    tod_bucket: str


class MultiStockPortfolioBacktester:
    def __init__(self, cfg: BacktestConfig) -> None:
        self.cfg = cfg
        self.cost_model = StatutoryCostModel2026(cfg)
        self.ranker = PreOpenWatchlistRanker(cfg)
        self.classifier = RegimeClassifier(cfg)
        self.hard_exit_mod = cfg.hard_exit_time.hour * 60 + cfg.hard_exit_time.minute

    @staticmethod
    def _tod_bucket(ts: pd.Timestamp) -> str:
        mod = ts.hour * 60 + ts.minute
        if mod < 690:
            return "09:45-11:30 (Morning)"
        if mod < 810:
            return "11:30-13:30 (Midday)"
        return "13:30-15:05 (Afternoon)"

    def _position_size(self, equity: float, free_notional: float, entry_px: float, stop_px: float) -> int:
        risk_dist = abs(entry_px - stop_px)
        if risk_dist <= 0 or entry_px <= 0 or free_notional <= 0:
            return 0
        qty_by_risk = int(math.floor((equity * self.cfg.risk_per_trade_pct) / risk_dist))
        qty_by_margin = int(math.floor(free_notional / entry_px))
        return max(0, min(qty_by_risk, qty_by_margin))

    def _passes_friction_gate(self, entry_px: float, target_px: float, qty: int) -> bool:
        if qty <= 0:
            return False
        est_gross = abs(target_px - entry_px) * qty
        est_cost = self.cost_model.calculate(entry_px * qty, target_px * qty, orders=2).total
        return est_gross >= self.cfg.min_friction_multiple * est_cost

    def run_prepared(
        self,
        prepared: Dict[str, PreparedSymbolData],
        membership: Optional[FnOMembershipCalendar] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        starting_equity: Optional[float] = None,
    ) -> Tuple[List[Trade], pd.DataFrame]:
        all_days = sorted({d for p in prepared.values() for d in p.daily.index})
        if start_date is not None:
            all_days = [d for d in all_days if d >= start_date]
        if end_date is not None:
            all_days = [d for d in all_days if d <= end_date]

        trades: List[Trade] = []
        equity = self.cfg.initial_capital if starting_equity is None else starting_equity
        equity_curve: List[Dict[str, object]] = []

        for day in all_days:
            day_start_equity = equity
            day_pnl, day_trades, consec_losses = 0.0, 0, 0
            eligible_today = (
                membership.eligible_on(day) & frozenset(prepared.keys())
                if membership is not None
                else frozenset(prepared.keys())
            )
            watchlist = self.ranker.select_top_n(day, prepared, eligible_symbols=eligible_today)
            if not watchlist:
                equity_curve.append({"date": day, "eligible_fno_count": len(eligible_today), "watchlist_size": 0, "day_net_pnl": 0.0, "equity": equity})
                continue

            univ_ad = self.classifier.compute_universe_breadth_945(day, prepared, eligible_symbols=eligible_today)
            active_syms: Dict[str, Dict[str, object]] = {}
            for sym in watchlist:
                pdata = prepared[sym]
                if day not in pdata.bars_1m_by_day or day not in pdata.bars_5m_by_day:
                    continue
                drow = pdata.daily.loc[day]
                regime = self.classifier.classify(drow, universe_ad_ratio=univ_ad)
                if regime in ("TREND", "RANGE"):
                    arrs = pdata.bars_1m_by_day[day]
                    active_syms[sym] = {
                        "regime": regime,
                        "or_high": float(drow["or_high"]), "or_low": float(drow["or_low"]),
                        "ib_high": float(drow["ib_high"]), "ib_low": float(drow["ib_low"]),
                        "arrs": arrs,
                        "mod_to_idx": {int(m): idx for idx, m in enumerate(arrs["mod"])},
                        "b5": pdata.bars_5m_by_day[day],
                        "breakout_dir": 0, "pending": None,
                    }

            if not active_syms:
                equity_curve.append({"date": day, "eligible_fno_count": len(eligible_today), "watchlist_size": len(watchlist), "day_net_pnl": 0.0, "equity": equity})
                continue

            minute_grid = sorted({m for s in active_syms.values() for m in s["mod_to_idx"] if 585 <= m <= 910})
            open_positions: Dict[str, Dict[str, object]] = {}

            for mod in minute_grid:
                kill_switch_hit = (
                    day_trades >= self.cfg.max_trades_per_day
                    or consec_losses >= self.cfg.max_consecutive_losses
                    or day_pnl <= -(day_start_equity * self.cfg.max_daily_loss_pct)
                )

                if not kill_switch_hit and mod < 885:
                    for sym, st in active_syms.items():
                        sig = st["pending"]
                        if sig is None:
                            continue
                        st["pending"] = None
                        if sym in open_positions or len(open_positions) >= self.cfg.max_concurrent_positions:
                            continue
                        idx = st["mod_to_idx"].get(mod)
                        if idx is None:
                            continue
                        arrs = st["arrs"]
                        entry_px = float(arrs["open"][idx])
                        stop_px, target_px = float(sig["stop_price"]), float(sig["target_price"])
                        direction = int(sig["direction"])
                        if not ((direction == 1 and stop_px < entry_px) or (direction == -1 and stop_px > entry_px)):
                            continue
                        used_notional = sum(float(p["entry_price"]) * int(p["rem_qty"]) for p in open_positions.values())
                        free_notional = max(0.0, equity * self.cfg.max_mis_leverage - used_notional)
                        qty = self._position_size(equity, free_notional, entry_px, stop_px)
                        if not self._passes_friction_gate(entry_px, target_px, qty):
                            continue
                        open_positions[sym] = {
                            "regime": st["regime"], "engine": sig["engine"], "direction": direction,
                            "entry_time": pd.Timestamp(arrs["ts"][idx]), "entry_mod": mod,
                            "entry_price": entry_px, "stop_price": stop_px, "initial_stop": stop_px,
                            "target_price": target_px, "qty": qty, "rem_qty": qty, "scaled": False,
                            "realized_gross": 0.0,
                            "realized_buy_val": entry_px * qty if direction == 1 else 0.0,
                            "realized_sell_val": entry_px * qty if direction == -1 else 0.0,
                            "orders": 1, "risk_per_share": abs(entry_px - stop_px),
                        }
                else:
                    for st in active_syms.values():
                        st["pending"] = None

                closed_syms: List[str] = []
                for sym, pos in open_positions.items():
                    st = active_syms[sym]
                    idx = st["mod_to_idx"].get(mod)
                    if idx is None:
                        continue
                    arrs = st["arrs"]
                    high_px, low_px, close_px, vwap_now = (
                        float(arrs["high"][idx]), float(arrs["low"][idx]),
                        float(arrs["close"][idx]), float(arrs["vwap"][idx]),
                    )
                    direction, stop_px, rps, rem_qty = int(pos["direction"]), float(pos["stop_price"]), float(pos["risk_per_share"]), int(pos["rem_qty"])
                    exit_px: Optional[float] = None
                    exit_reason = ""

                    if mod >= self.hard_exit_mod:
                        exit_px, exit_reason = close_px, "EOD_1505"
                    else:
                        if (direction == 1 and low_px <= stop_px) or (direction == -1 and high_px >= stop_px):
                            exit_px, exit_reason = stop_px, "STOP_LOSS"
                        elif pos["engine"] == "Engine1_Trend":
                            scale_px = float(pos["entry_price"]) + direction * self.cfg.partial_scale_r * rps
                            if not pos["scaled"] and rem_qty >= 2 and ((direction == 1 and high_px >= scale_px) or (direction == -1 and low_px <= scale_px)):
                                scale_qty = rem_qty // 2
                                pos["realized_gross"] = float(pos["realized_gross"]) + direction * (scale_px - float(pos["entry_price"])) * scale_qty
                                if direction == 1:
                                    pos["realized_sell_val"] = float(pos["realized_sell_val"]) + scale_px * scale_qty
                                else:
                                    pos["realized_buy_val"] = float(pos["realized_buy_val"]) + scale_px * scale_qty
                                pos["rem_qty"] = rem_qty - scale_qty
                                pos["orders"] = int(pos["orders"]) + 1
                                pos["scaled"] = True
                                pos["stop_price"] = float(pos["entry_price"])
                            if pos["scaled"] and mod in st["b5"]:
                                ema9 = float(st["b5"][mod][6])
                                if direction == 1 and ema9 > float(pos["stop_price"]):
                                    pos["stop_price"] = ema9
                                elif direction == -1 and ema9 < float(pos["stop_price"]):
                                    pos["stop_price"] = ema9
                        elif pos["engine"] == "Engine2_Reversion":
                            if (direction == 1 and high_px >= vwap_now) or (direction == -1 and low_px <= vwap_now):
                                exit_px, exit_reason = vwap_now, "VWAP_TARGET"
                            else:
                                elapsed = mod - int(pos["entry_mod"])
                                unreal_r = direction * (close_px - float(pos["entry_price"])) / max(rps, 1e-6)
                                if elapsed >= self.cfg.time_stop_minutes and unreal_r < self.cfg.time_stop_min_r:
                                    exit_px, exit_reason = close_px, "TIME_STOP_45M"

                    if exit_px is not None:
                        rem_qty = int(pos["rem_qty"])
                        gross_total = float(pos["realized_gross"]) + direction * (exit_px - float(pos["entry_price"])) * rem_qty
                        buy_val = float(pos["realized_buy_val"]) + (exit_px * rem_qty if direction == -1 else 0.0)
                        sell_val = float(pos["realized_sell_val"]) + (exit_px * rem_qty if direction == 1 else 0.0)
                        costs = self.cost_model.calculate(buy_val, sell_val, orders=int(pos["orders"]) + 1)
                        net_pnl = gross_total - costs.total
                        risk_rupees = rps * int(pos["qty"])
                        trades.append(Trade(
                            date=day, symbol=sym, regime=str(pos["regime"]), engine=str(pos["engine"]),
                            direction=direction, entry_time=pos["entry_time"], exit_time=pd.Timestamp(arrs["ts"][idx]),
                            entry_price=float(pos["entry_price"]), exit_price=exit_px, stop_price=float(pos["initial_stop"]),
                            target_price=float(pos["target_price"]), qty=int(pos["qty"]), risk_rupees=risk_rupees,
                            gross_pnl=gross_total, costs=costs, net_pnl=net_pnl, r_multiple_net=net_pnl / max(risk_rupees, 1e-6),
                            exit_reason=exit_reason, tod_bucket=self._tod_bucket(pos["entry_time"]),
                        ))
                        equity += net_pnl
                        day_pnl += net_pnl
                        day_trades += 1
                        consec_losses = consec_losses + 1 if net_pnl < 0 else 0
                        st["breakout_dir"] = 0
                        closed_syms.append(sym)

                for sym in closed_syms:
                    del open_positions[sym]

                if (
                    day_trades >= self.cfg.max_trades_per_day
                    or consec_losses >= self.cfg.max_consecutive_losses
                    or day_pnl <= -(day_start_equity * self.cfg.max_daily_loss_pct)
                    or len(open_positions) >= self.cfg.max_concurrent_positions
                ):
                    continue

                for sym, st in active_syms.items():
                    if sym in open_positions or mod not in st["b5"]:
                        continue
                    h5, l5, c5, vwap5, vstd5, atr5, _ema9, rvol5, rs_nifty = st["b5"][mod]
                    if math.isnan(atr5) or atr5 <= 0 or math.isnan(vwap5):
                        continue
                    rvol_val = 0.0 if math.isnan(rvol5) else rvol5

                    if st["regime"] == "TREND" and ((585 <= mod < 690) or (810 <= mod < 885)):
                        rs_long_ok = math.isnan(rs_nifty) or rs_nifty > 0
                        rs_short_ok = math.isnan(rs_nifty) or rs_nifty < 0
                        or_high, or_low = float(st["or_high"]), float(st["or_low"])
                        if st["breakout_dir"] == 0:
                            if c5 > or_high and c5 > vwap5 and rvol_val >= self.cfg.rvol_threshold and rs_long_ok:
                                st["breakout_dir"] = 1
                            elif c5 < or_low and c5 < vwap5 and rvol_val >= self.cfg.rvol_threshold and rs_short_ok:
                                st["breakout_dir"] = -1
                        else:
                            if st["breakout_dir"] == 1 and c5 > vwap5 and (l5 <= or_high + 0.35 * atr5 or l5 <= vwap5 + 0.35 * atr5):
                                stop_px = min(vwap5 - 0.25 * atr5, l5 - 0.1 * atr5)
                                st["pending"] = {"engine": "Engine1_Trend", "direction": 1, "stop_price": stop_px, "target_price": c5 + 2.0 * max(c5 - stop_px, 1e-6)}
                            elif st["breakout_dir"] == -1 and c5 < vwap5 and (h5 >= or_low - 0.35 * atr5 or h5 >= vwap5 - 0.35 * atr5):
                                stop_px = max(vwap5 + 0.25 * atr5, h5 + 0.1 * atr5)
                                st["pending"] = {"engine": "Engine1_Trend", "direction": -1, "stop_price": stop_px, "target_price": c5 - 2.0 * max(stop_px - c5, 1e-6)}

                    elif st["regime"] == "RANGE" and (615 <= mod < 855) and vstd5 > 0:
                        upper_band = vwap5 + self.cfg.vwap_sigma_mult * vstd5
                        lower_band = vwap5 - self.cfg.vwap_sigma_mult * vstd5
                        ib_high, ib_low = float(st["ib_high"]), float(st["ib_low"])
                        if (h5 >= upper_band or h5 >= ib_high) and c5 < upper_band and c5 > vwap5 + 0.5 * atr5 and rvol_val < 1.5:
                            st["pending"] = {"engine": "Engine2_Reversion", "direction": -1, "stop_price": h5 + 0.3 * atr5, "target_price": vwap5}
                        elif (l5 <= lower_band or l5 <= ib_low) and c5 > lower_band and c5 < vwap5 - 0.5 * atr5 and rvol_val < 1.5:
                            st["pending"] = {"engine": "Engine2_Reversion", "direction": 1, "stop_price": l5 - 0.3 * atr5, "target_price": vwap5}

            equity_curve.append({"date": day, "eligible_fno_count": len(eligible_today), "watchlist_size": len(watchlist), "day_net_pnl": day_pnl, "equity": equity})

        return trades, pd.DataFrame(equity_curve)


@dataclass
class WalkForwardFoldResult:
    fold: int
    is_start: date
    is_end: date
    oos_start: date
    oos_end: date
    best_rvol: float
    best_sigma: float
    best_orr_low: float
    is_trades: int
    is_net_pf: float
    oos_trades: int
    oos_net_pf: float
    oos_net_pnl: float


class WalkForwardValidator:
    def __init__(self, base_cfg: BacktestConfig, is_months: int = 12, oos_months: int = 3, min_is_trades: int = 15) -> None:
        self.base_cfg = base_cfg
        self.is_months = is_months
        self.oos_months = oos_months
        self.min_is_trades = min_is_trades

    @staticmethod
    def _net_profit_factor(trades: Sequence[Trade]) -> float:
        if not trades:
            return 0.0
        wins = sum(t.net_pnl for t in trades if t.net_pnl > 0)
        losses = abs(sum(t.net_pnl for t in trades if t.net_pnl < 0))
        return (5.0 if wins > 0 else 0.0) if losses == 0 else wins / losses

    def _generate_folds(self, all_days: Sequence[date]) -> List[Tuple[date, date, date, date]]:
        if not all_days:
            return []
        first_ts, last_ts = pd.Timestamp(all_days[0]), pd.Timestamp(all_days[-1])
        folds, cursor = [], first_ts
        while True:
            is_end_ts = cursor + pd.DateOffset(months=self.is_months) - pd.Timedelta(days=1)
            oos_start_ts = is_end_ts + pd.Timedelta(days=1)
            oos_end_ts = oos_start_ts + pd.DateOffset(months=self.oos_months) - pd.Timedelta(days=1)
            if oos_start_ts > last_ts:
                break
            folds.append((cursor.date(), is_end_ts.date(), oos_start_ts.date(), min(oos_end_ts, last_ts).date()))
            cursor = cursor + pd.DateOffset(months=self.oos_months)
        return folds

    def run(
        self,
        prepared: Dict[str, PreparedSymbolData],
        membership: Optional[FnOMembershipCalendar] = None,
        rvol_grid: Iterable[float] = (1.5, 1.8, 2.2),
        sigma_grid: Iterable[float] = (1.8, 2.0, 2.2),
        orr_low_grid: Iterable[float] = (0.20, 0.25),
    ) -> Tuple[List[WalkForwardFoldResult], List[Trade], pd.DataFrame]:
        all_days = sorted({d for p in prepared.values() for d in p.daily.index})
        folds = self._generate_folds(all_days)
        if not folds:
            raise ValueError(f"Dataset span ({all_days[0]} to {all_days[-1]}) shorter than {self.is_months}m IS + OOS.")

        param_combos = list(itertools.product(rvol_grid, sigma_grid, orr_low_grid))
        fold_results: List[WalkForwardFoldResult] = []
        stitched_oos_trades: List[Trade] = []
        stitched_oos_eq: List[pd.DataFrame] = []
        running_equity = self.base_cfg.initial_capital

        for idx, (is_s, is_e, oos_s, oos_e) in enumerate(folds, start=1):
            evaluated: List[Tuple[BacktestConfig, int, float]] = []
            for rvol_t, sig_m, orr_l in param_combos:
                cand_cfg = replace(self.base_cfg, rvol_threshold=rvol_t, vwap_sigma_mult=sig_m, orr_trend_low=orr_l)
                is_trades, _ = MultiStockPortfolioBacktester(cand_cfg).run_prepared(
                    prepared, membership=membership, start_date=is_s, end_date=is_e, starting_equity=self.base_cfg.initial_capital
                )
                evaluated.append((cand_cfg, len(is_trades), self._net_profit_factor(is_trades)))

            qualified = [e for e in evaluated if e[1] >= self.min_is_trades]
            if qualified:
                best_cfg, best_is_trades, best_is_pf = max(qualified, key=lambda x: (x[2], x[1]))
            else:
                best_cfg, best_is_trades, best_is_pf = max(evaluated, key=lambda x: min(x[2], 3.0) * math.log1p(x[1]))

            oos_trades, oos_eq = MultiStockPortfolioBacktester(best_cfg).run_prepared(
                prepared, membership=membership, start_date=oos_s, end_date=oos_e, starting_equity=running_equity
            )
            oos_pf = self._net_profit_factor(oos_trades)
            oos_pnl = sum(t.net_pnl for t in oos_trades)
            if not oos_eq.empty:
                running_equity = float(oos_eq["equity"].iloc[-1])
                stitched_oos_eq.append(oos_eq)
            stitched_oos_trades.extend(oos_trades)

            fold_results.append(WalkForwardFoldResult(
                fold=idx, is_start=is_s, is_end=is_e, oos_start=oos_s, oos_end=oos_e,
                best_rvol=best_cfg.rvol_threshold, best_sigma=best_cfg.vwap_sigma_mult, best_orr_low=best_cfg.orr_trend_low,
                is_trades=best_is_trades, is_net_pf=round(best_is_pf, 2),
                oos_trades=len(oos_trades), oos_net_pf=round(oos_pf, 2), oos_net_pnl=round(oos_pnl, 2),
            ))

        eq_df = pd.concat(stitched_oos_eq, ignore_index=True) if stitched_oos_eq else pd.DataFrame()
        return fold_results, stitched_oos_trades, eq_df


class PerformanceReporter:
    @staticmethod
    def to_dataframe(trades: Sequence[Trade]) -> pd.DataFrame:
        if not trades:
            return pd.DataFrame()
        return pd.DataFrame([
            {
                "date": t.date, "symbol": t.symbol, "regime": t.regime, "engine": t.engine,
                "direction": "LONG" if t.direction == 1 else "SHORT",
                "entry_time": t.entry_time, "exit_time": t.exit_time,
                "entry_price": round(t.entry_price, 2), "exit_price": round(t.exit_price, 2), "qty": t.qty,
                "gross_pnl": round(t.gross_pnl, 2), "stt": round(t.costs.stt, 2),
                "total_cost": round(t.costs.total, 2), "net_pnl": round(t.net_pnl, 2),
                "r_net": round(t.r_multiple_net, 3), "exit_reason": t.exit_reason, "tod_bucket": t.tod_bucket,
            }
            for t in trades
        ])

    @staticmethod
    def _group_stats(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
        rows = []
        for key, g in df.groupby(group_col):
            gw = g.loc[g["net_pnl"] > 0, "net_pnl"].sum()
            gl = abs(g.loc[g["net_pnl"] < 0, "net_pnl"].sum())
            pf = gw / gl if gl > 0 else float("inf")
            rows.append({
                group_col: key, "Trades": len(g), "Avg R (Net)": round(g["r_net"].mean(), 3),
                "Expectancy (Rs)": round(g["net_pnl"].mean(), 2), "Friction (Rs)": round(g["total_cost"].sum(), 2),
                "Net P&L (Rs)": round(g["net_pnl"].sum(), 2), "Net PF": round(pf, 2),
            })
        return pd.DataFrame(rows)

    @classmethod
    def print_report(
        cls,
        trades: Sequence[Trade],
        eq_df: pd.DataFrame,
        cfg: BacktestConfig,
        membership: Optional[FnOMembershipCalendar] = None,
        title: str = "SANKET-RA BACKTEST REPORT",
    ) -> None:
        tdf = cls.to_dataframe(trades)
        print("\n" + "=" * 84)
        print(f"{title}  |  Segment: {cfg.segment}  |  Capital: Rs {cfg.initial_capital:,.0f}")
        print("=" * 84)
        if tdf.empty or eq_df.empty:
            print("No trades triggered under current filters.")
            return

        total_gross, total_cost, total_net = tdf["gross_pnl"].sum(), tdf["total_cost"].sum(), tdf["net_pnl"].sum()
        gw = tdf.loc[tdf["net_pnl"] > 0, "net_pnl"].sum()
        gl = abs(tdf.loc[tdf["net_pnl"] < 0, "net_pnl"].sum())
        pf = gw / gl if gl > 0 else float("inf")

        eq = eq_df["equity"].to_numpy(dtype=float)
        peak = np.maximum.accumulate(eq)
        dd_pct = 100.0 * float(np.min((eq - peak) / np.maximum(peak, 1e-6)))
        daily_ret = eq_df["day_net_pnl"] / eq_df["equity"].shift(1).fillna(cfg.initial_capital)
        sharpe = (daily_ret.mean() / daily_ret.std() * math.sqrt(252)) if daily_ret.std() > 0 else 0.0

        fno_status = (
            f"ACTIVE ({membership.mode}, avg {eq_df['eligible_fno_count'].mean():.1f} eligible/day)"
            if membership is not None else "OFF (all loaded symbols)"
        )
        print(f"F&O Membership   : {fno_status}")
        print(f"Sessions Tested  : {len(eq_df):<6} |   Symbols Traded : {tdf['symbol'].nunique():<4} |   Total Trades: {len(tdf)}")
        print(f"Gross P&L        : Rs {total_gross:>11,.2f}   |   Total Friction : Rs {total_cost:>10,.2f} (STT: Rs {tdf['stt'].sum():,.0f})")
        print(f"Net P&L          : Rs {total_net:>11,.2f}   |   Net PF         : {pf:.2f}   |   Avg Net R: {tdf['r_net'].mean():+.3f}R")
        print(f"Max Drawdown     : {dd_pct:.2f}%           |   Ann. Sharpe    : {sharpe:.2f}")
        print("\n--- REGIME / ENGINE ATTRIBUTION ---")
        print(cls._group_stats(tdf, "engine").to_string(index=False))
        print("\n--- TIME-OF-DAY EXPECTANCY REPORT (IST) ---")
        print(cls._group_stats(tdf, "tod_bucket").to_string(index=False))
        print("=" * 84 + "\n")

    @staticmethod
    def print_walk_forward_summary(folds: Sequence[WalkForwardFoldResult]) -> None:
        print("\n" + "=" * 96)
        print("ROLLING WALK-FORWARD VALIDATION SUMMARY (IS -> OOS)")
        print("=" * 96)
        fdf = pd.DataFrame([
            {
                "Fold": f.fold, "IS Window": f"{f.is_start}..{f.is_end}", "OOS Window": f"{f.oos_start}..{f.oos_end}",
                "RVOL": f.best_rvol, "Sigma": f.best_sigma, "ORR_L": f.best_orr_low,
                "IS Trd": f.is_trades, "IS PF": f.is_net_pf,
                "OOS Trd": f.oos_trades, "OOS PF": f.oos_net_pf, "OOS Net (Rs)": f.oos_net_pnl,
            }
            for f in folds
        ])
        print(fdf.to_string(index=False))
        print("=" * 96)


def generate_demo_nse_universe(
    symbols: Sequence[str] = ("RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "SBIN", "LT", "AXISBANK", "BHARTIARTL", "TATAMOTORS"),
    n_days: int = 65,
    start_date: str = "2025-04-02",
    seed: int = 42,
) -> Tuple[Dict[str, pd.DataFrame], FnOMembershipCalendar]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, periods=n_days)
    m_per_day = 375
    m_idx = np.arange(m_per_day)
    u_shape = 1.0 + 1.8 * ((m_idx - 187.0) / 187.0) ** 2
    day_types = np.where(np.arange(n_days) % 2 == 0, 1, 0)
    mkt_dirs = rng.choice([-1, 1], size=n_days)
    all_ts = np.concatenate([pd.date_range(f"{d.date()} 09:15:00", periods=m_per_day, freq="1min").to_numpy() for d in dates])

    universe: Dict[str, pd.DataFrame] = {}
    for s_idx, sym in enumerate(symbols):
        px = 600.0 + 180.0 * s_idx
        opens, highs, lows, closes = (np.empty(n_days * m_per_day, dtype=np.float64) for _ in range(4))
        vols, po_vols = (np.empty(n_days * m_per_day, dtype=np.int64) for _ in range(2))
        for d_i in range(n_days):
            sl = slice(d_i * m_per_day, (d_i + 1) * m_per_day)
            is_trend = day_types[d_i] == 1
            d_dir = int(mkt_dirs[d_i])
            in_play = (d_i + s_idx) % 5 == 0
            px = max(100.0, px * (1.0 + (0.014 * d_dir if in_play else 0.002 * d_dir) + rng.normal(0.0, 0.003)))
            anchor = px
            vol_day = np.maximum(500, (rng.lognormal(8.8, 0.35, size=m_per_day) * u_shape).astype(np.int64))
            po_v = int(rng.lognormal(9.0, 0.20) * (3.2 if in_play else 0.9))
            if is_trend:
                drift = np.full(m_per_day, 0.00004 * d_dir)
                drift[:30], drift[30:40], drift[40:50], drift[50:145] = 0.00022 * d_dir, 0.00048 * d_dir, -0.00028 * d_dir, 0.00018 * d_dir
                vol_day[30:40] = (vol_day[30:40] * 2.7).astype(np.int64)
                sigma = 0.0012
            else:
                drift, sigma = 0.00042 * np.sin(m_idx / 26.0), 0.0010
            rets = drift + rng.normal(0.0, sigma, size=m_per_day)
            day_o, day_c = np.empty(m_per_day, dtype=np.float64), np.empty(m_per_day, dtype=np.float64)
            cur = px
            for k in range(m_per_day):
                day_o[k] = cur
                r_k = rets[k] if is_trend else rets[k] - 0.035 * ((cur - anchor) / anchor)
                cur = max(50.0, cur * (1.0 + r_k))
                day_c[k] = cur
            px = cur
            wick = np.abs(rng.normal(0.0, sigma * 0.65, size=m_per_day))
            opens[sl], closes[sl] = np.round(day_o, 2), np.round(day_c, 2)
            highs[sl], lows[sl] = np.round(np.maximum(day_o, day_c) * (1.0 + wick), 2), np.round(np.minimum(day_o, day_c) * (1.0 - wick), 2)
            vols[sl], po_vols[sl] = vol_day, po_v

        universe[sym] = pd.DataFrame({
            "timestamp": all_ts, "symbol": sym, "open": opens, "high": highs, "low": lows,
            "close": closes, "volume": vols, "preopen_volume": po_vols, "vix_chg_pct": 2.0,
        })

    first_d, mid_d = dates[0].date(), dates[len(dates) // 2].date()
    rows = []
    for idx, sym in enumerate(symbols):
        if len(symbols) >= 10 and idx in (8, 9):
            rows.append({"symbol": sym, "start_date": first_d, "end_date": mid_d})
        elif len(symbols) >= 10 and idx in (6, 7):
            rows.append({"symbol": sym, "start_date": mid_d, "end_date": None})
        else:
            rows.append({"symbol": sym, "start_date": first_d, "end_date": None})
    return universe, FnOMembershipCalendar.from_dataframe(pd.DataFrame(rows))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sanket-RA Survivorship-Bias-Free NSE Intraday Backtester")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=str)
    src.add_argument("--csv-dir", type=str)
    src.add_argument("--demo", action="store_true")
    src.add_argument("--demo-portfolio", action="store_true")
    src.add_argument("--demo-wf", action="store_true")
    p.add_argument("--fno-membership", type=str, default=None)
    p.add_argument("--capital", type=float, default=500_000.0)
    p.add_argument("--segment", choices=["equity_mis", "index_futures", "index_options"], default="equity_mis")
    p.add_argument("--risk", type=float, default=0.0075)
    p.add_argument("--top-n", type=int, default=6)
    p.add_argument("--walk-forward", action="store_true")
    p.add_argument("--is-months", type=int, default=12)
    p.add_argument("--oos-months", type=int, default=3)
    p.add_argument("--export-trades", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = BacktestConfig(initial_capital=args.capital, segment=args.segment, risk_per_trade_pct=args.risk, watchlist_top_n=args.top_n)
    membership = FnOMembershipCalendar.from_csv(args.fno_membership) if args.fno_membership else None

    if args.csv:
        sym, df = FeatureEngine.load_csv(args.csv)
        raw_universe = {sym: df}
    elif args.csv_dir:
        raw_universe = FeatureEngine.load_folder(args.csv_dir)
    elif args.demo:
        raw_universe, _ = generate_demo_nse_universe(symbols=("RELIANCE",), n_days=65)
    elif args.demo_portfolio:
        raw_universe, demo_mem = generate_demo_nse_universe(n_days=65)
        membership = membership or demo_mem
    else:
        raw_universe, demo_mem = generate_demo_nse_universe(n_days=390, start_date="2025-04-02")
        membership = membership or demo_mem

    fe = FeatureEngine(cfg)
    prepared = {sym: fe.prepare_symbol(sym, df) for sym, df in raw_universe.items()}

    if args.walk_forward or args.demo_wf:
        wf = WalkForwardValidator(cfg, is_months=args.is_months, oos_months=args.oos_months)
        folds, oos_trades, oos_eq = wf.run(prepared, membership=membership)
        PerformanceReporter.print_walk_forward_summary(folds)
        PerformanceReporter.print_report(oos_trades, oos_eq, cfg, membership=membership, title="SANKET-RA STITCHED OUT-OF-SAMPLE (OOS) REPORT")
        trades_to_export = oos_trades
    else:
        trades, eq_df = MultiStockPortfolioBacktester(cfg).run_prepared(prepared, membership=membership)
        PerformanceReporter.print_report(trades, eq_df, cfg, membership=membership)
        trades_to_export = trades

    if args.export_trades and trades_to_export:
        PerformanceReporter.to_dataframe(trades_to_export).to_csv(args.export_trades, index=False)
        print(f"Saved trade log to {args.export_trades}")


if __name__ == "__main__":
    main()
